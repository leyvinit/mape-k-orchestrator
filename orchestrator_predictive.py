# orchestrator_predictive.py
# This is the PREDICTIVE counterpart to orchestrator.py.
#
# Same 4-phase MAPE-K loop, but the ANALYZE phase is swapped:
#
#   REACTIVE  (orchestrator.py):
#     MONITOR → detector.py (autoencoder, current reading)
#             → PLAN acts on CURRENT cpu/memory values
#             → EXECUTE reacts AFTER a threshold is crossed
#
#   PREDICTIVE (this file):
#     MONITOR → detector_lstm.py (LSTM, forecasts NEXT reading)
#             → PLAN acts on PREDICTED cpu/memory values
#             → EXECUTE acts BEFORE the threshold is actually crossed
#
# plan/rules.py and execute/healer.py are reused UNCHANGED — rules.py
# only ever reads pod/cpu_usage/memory_usage out of whatever DataFrame
# it's given, so handing it FORECASTED values instead of live ones
# is enough to make it plan preventively, with zero changes needed
# on that end.
#
# orchestrator.py itself is left completely untouched by this file,
# so your validated reactive experiments (tagged reactive-v1-complete)
# keep working exactly as before. Run this file separately to test
# the predictive path; a future orchestrator_hybrid.py can combine
# both detectors' plans into one merged cycle.

import time
import os
import sys
import pandas as pd
from datetime import datetime

# ─────────────────────────────────────────────
# IMPORT OUR MODULES
# ─────────────────────────────────────────────

# Monitor phase — identical to the reactive orchestrator
from monitor.collector import collect_all_metrics, save_to_csv, PROMETHEUS_URL

# Analyze phase — PREDICTIVE (LSTM) instead of the autoencoder
from analyze.detector_lstm import (
    load_model, get_running_pods_with_limits, get_latest_windows,
    detect_predicted_danger, print_results
)

# Plan phase — SAME rules.py as the reactive system, unchanged
from plan.rules import decide_healing_actions, print_plans

# Execute phase — SAME healer.py as the reactive system, unchanged
from execute.healer import execute_plans, DRY_RUN

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

CYCLE_INTERVAL = 10

# The LSTM needs a full WINDOW_SIZE (12) readings before it can
# forecast anything at all — shorter than that, every pod gets
# skipped by get_latest_windows(). This is a longer warmup than
# the reactive orchestrator's WARMUP_CYCLES=3, because a window-
# based forecaster needs more history than a single-reading model.
WARMUP_CYCLES = 13  # 12 readings needed + 1 buffer cycle


# ─────────────────────────────────────────────
# STARTUP BANNER
# ─────────────────────────────────────────────

def print_banner():
    print("=" * 65)
    print("  MAPE-K PREDICTIVE Orchestrator (LSTM-based)")
    print("  Forecasts pod metrics and heals BEFORE thresholds are hit")
    print("=" * 65)
    print(f"  Prometheus URL : {PROMETHEUS_URL}")
    print(f"  Cycle interval : {CYCLE_INTERVAL} seconds")
    print(f"  Executor mode  : {'DRY RUN (simulation)' if DRY_RUN else 'LIVE (real Kubernetes)'}")
    print(f"  Started at     : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 65)
    print()


def print_cycle_header(cycle_number):
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"\n{'─' * 65}")
    print(f"  PREDICTIVE CYCLE #{cycle_number:04d} | {timestamp}")
    print(f"{'─' * 65}")


# ─────────────────────────────────────────────
# CONVERT LSTM OUTPUT INTO rules.py's EXPECTED SHAPE
# ─────────────────────────────────────────────

def build_predictive_anomaly_results(prediction_results):
    """
    rules.py's decide_healing_actions() expects a list of dicts shaped
    like detector.py's output: {pod, reconstruction_error, is_anomaly}.

    detect_predicted_danger() (from detector_lstm.py) returns a
    differently-shaped dict: {pod, predicted_cpu, predicted_memory,
    is_predicted_danger, severity_ratio, status}.

    This translates one into the other so rules.py can be reused
    completely unchanged. "reconstruction_error" is repurposed here as
    detect_predicted_danger()'s own severity_ratio — how far over THAT
    POD'S OWN resource-limit-based threshold the forecast is (see
    DANGER_PERCENT_OF_LIMIT in detector_lstm.py) — purely for
    informative logging. rules.py only actually branches on is_anomaly
    plus the real cpu/memory values in the metrics DataFrame, so this
    number doesn't drive any decision, just makes the printed reason
    readable.
    """
    anomaly_results = []
    for r in prediction_results:
        anomaly_results.append({
            "pod": r["pod"],
            "reconstruction_error": r["severity_ratio"],
            "is_anomaly": r["is_predicted_danger"],
        })
    return anomaly_results


def build_predicted_metrics_df(prediction_results):
    """
    rules.py reads pod/cpu_usage/memory_usage straight out of a
    DataFrame to decide WHICH action to take (scale_up vs restart_pod
    vs restart_deployment). Feeding it a DataFrame built from the
    LSTM's FORECASTED values instead of live ones is what actually
    makes this preventive — rules.py has no idea (and doesn't need to
    know) the numbers came from a forecast rather than a live scrape.

    http_errors is intentionally left out — collector.py never
    collected it (see analyze/evaluate_lstm.py's findings), and the
    LSTM was never trained to forecast it either, so rules.py's
    http_errors branch simply won't fire here, same as it currently
    can't fire in the reactive path either.
    """
    return pd.DataFrame([
        {
            "pod": r["pod"],
            "cpu_usage": r["predicted_cpu"],
            "memory_usage": r["predicted_memory"],
        }
        for r in prediction_results
    ])


# ─────────────────────────────────────────────
# SINGLE PREDICTIVE MAPE-K CYCLE
# ─────────────────────────────────────────────

def run_single_cycle(cycle_number, model, norm_info, feature_columns, window_size, pending_predictions):
    """
    Runs one complete predictive MAPE-K cycle. Mirrors orchestrator.py's
    run_single_cycle() structure (including the same 2-cycle confirmation
    mechanism, kept separate from the reactive orchestrator's own
    pending_anomalies so the two never interfere if run side by side),
    but with a predictive ANALYZE phase.
    """

    # ── PHASE 1: MONITOR ──────────────────────
    print(f"\n  [M] MONITOR — Collecting metrics...")
    rows = collect_all_metrics()
    save_to_csv(rows)

    if not rows:
        print("  [M] No metrics collected this cycle — skipping analysis.")
        return 0, {}

    if cycle_number <= WARMUP_CYCLES:
        remaining = WARMUP_CYCLES - cycle_number
        print(f"  [M] Warmup cycle {cycle_number}/{WARMUP_CYCLES} — "
              f"the LSTM needs {window_size} readings of history before "
              f"it can forecast ({remaining} more cycles needed)...")
        return 0, {}

    # ── PHASE 2: ANALYZE (predictive) ─────────
    print(f"\n  [A] ANALYZE — Forecasting next readings with the LSTM...")
    running_pods, pod_limits = get_running_pods_with_limits()
    windows, skipped = get_latest_windows(feature_columns, window_size, norm_info, running_pods)

    if not windows:
        print("  [A] No pods have enough history to forecast yet.")
        return 0, {}

    prediction_results = detect_predicted_danger(
        model, norm_info, feature_columns, windows, pod_limits
    )
    detection_start_time = time.time()
    print_results(prediction_results, skipped)

    current_predicted_danger = {
        r["pod"]: r for r in prediction_results if r["is_predicted_danger"]
    }

    if not current_predicted_danger:
        if pending_predictions:
            print(f"\n  [A] Previously flagged pods are no longer trending toward danger.")
        else:
            print(f"\n  [P] PLAN — No pods trending toward danger, skipping planning.")
        print("  [E] EXECUTE — Nothing to execute.")
        return 0, {}

    # ── CONFIRMATION CHECK ─────────────────────
    # Same 2-consecutive-cycles pattern as the reactive orchestrator,
    # to avoid acting on a single noisy forecast.
    confirmed_predictions = []
    new_pending = {}

    for pod, result in current_predicted_danger.items():
        if pod in pending_predictions:
            print(f"  [A] CONFIRMED predicted danger: {pod} "
                  f"(CPU→{result['predicted_cpu']:.2f}, MEM→{result['predicted_memory']:,.0f}) — acting now")
            confirmed_predictions.append(result)
        else:
            print(f"  [A] PENDING predicted danger: {pod} — waiting to confirm")
            new_pending[pod] = result

    if not confirmed_predictions:
        print(f"\n  [P] PLAN — Predictions pending confirmation, skipping this cycle.")
        print("  [E] EXECUTE — Waiting for confirmation.")
        return len(current_predicted_danger), new_pending

    # ── PHASE 3: PLAN ─────────────────────────
    # Reusing rules.py completely unchanged — just handing it
    # forecasted values dressed up in the same shape it already knows.
    print(f"\n  [P] PLAN — Deciding PREVENTIVE healing actions...")
    anomaly_results = build_predictive_anomaly_results(confirmed_predictions)
    predicted_metrics_df = build_predicted_metrics_df(confirmed_predictions)

    plans = decide_healing_actions(anomaly_results, predicted_metrics_df)

    # Tag each plan's reason as predictive BEFORE it reaches execute_plans().
    # rules.py generates the reason text internally (e.g. "CPU usage at
    # 91.00%, above 85% threshold") with no indication of whether that
    # number came from a live reading or an LSTM forecast. Without this
    # tag, healing_log.txt would be indistinguishable between the
    # reactive and predictive orchestrators — this preserves that
    # distinction for the results chapter, without needing to touch
    # rules.py or healer.py at all.
    for plan in plans:
        plan["reason"] = f"[PREDICTIVE] {plan['reason']}"

    print_plans(plans)

    if not plans:
        print("  [P] No healing plans generated.")
        return len(current_predicted_danger), new_pending

    # ── PHASE 4: EXECUTE ──────────────────────
    print(f"\n  [E] EXECUTE — Applying PREVENTIVE healing actions...")
    detection_time = time.time() - detection_start_time
    execute_plans(plans, detection_time=detection_time)

    return len(current_predicted_danger), new_pending


# ─────────────────────────────────────────────
# STATISTICS TRACKER
# ─────────────────────────────────────────────

class OrchestrationStats:
    def __init__(self):
        self.total_cycles = 0
        self.total_predictions_flagged = 0
        self.start_time = datetime.now()

    def update(self, flagged_this_cycle):
        self.total_cycles += 1
        self.total_predictions_flagged += flagged_this_cycle

    def print_summary(self):
        runtime = datetime.now() - self.start_time
        print(f"\n{'=' * 65}")
        print(f"  PREDICTIVE ORCHESTRATION SUMMARY")
        print(f"{'=' * 65}")
        print(f"  Runtime                 : {str(runtime).split('.')[0]}")
        print(f"  Total cycles             : {self.total_cycles}")
        print(f"  Pods flagged (predictive): {self.total_predictions_flagged}")
        print(f"  Avg flagged/cycle        : "
              f"{self.total_predictions_flagged/max(self.total_cycles,1):.2f}")
        print(f"{'=' * 65}")


# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────

def run_orchestrator():
    print_banner()

    print("  Loading LSTM forecasting model...")
    model, norm_info, feature_columns, window_size = load_model()

    if model is None:
        print("\n  ERROR: Could not load model.")
        print("  Please run 'python analyze/train_lstm.py' first!")
        sys.exit(1)

    print("  Model loaded successfully ✅")
    print(f"  Starting predictive MAPE-K loop in {WARMUP_CYCLES} warmup cycles...\n")

    stats = OrchestrationStats()
    cycle_number = 0
    pending_predictions = {}

    while True:
        try:
            cycle_number += 1
            print_cycle_header(cycle_number)

            flagged, pending_predictions = run_single_cycle(
                cycle_number, model, norm_info, feature_columns, window_size, pending_predictions
            )

            stats.update(flagged)

            print(f"\n  ⏳ Next cycle in {CYCLE_INTERVAL} seconds...")
            time.sleep(CYCLE_INTERVAL)

        except KeyboardInterrupt:
            print("\n\n  [INFO] Predictive orchestrator stopped by user.")
            stats.print_summary()
            break

        except Exception as e:
            print(f"\n  [ERROR] Unexpected error in cycle {cycle_number}: {e}")
            print("  Continuing to next cycle...")
            time.sleep(CYCLE_INTERVAL)


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    run_orchestrator()