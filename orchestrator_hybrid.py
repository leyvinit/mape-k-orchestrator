# orchestrator_hybrid.py
# This is the HYBRID counterpart to orchestrator.py and orchestrator_predictive.py.
#
# Runs BOTH detectors every cycle:
#   REACTIVE   (detector.py)      -- autoencoder reconstruction error on the
#                                    CURRENT reading
#   PREDICTIVE (detector_lstm.py) -- LSTM forecast + live-threshold hybrid
#                                    check (Section 4.6.4 / 6.5)
#
# Design rationale (from the validation trials in Section 6.5 of the thesis):
# predictive's THRESHOLD-triggered detections matched reactive's detection
# speed rather than exceeding it, while predictive's FORECAST mechanism
# consistently under-reacted. So neither detector is simply "better" --
# they're complementary. This orchestrator therefore does NOT pick one
# winner; it surfaces BOTH signals every cycle, and any pod flagged by
# EITHER (confirmed over 2 consecutive cycles, same policy as both existing
# orchestrators) gets exactly ONE healing plan -- never two, even if both
# detectors flag the same pod in the same cycle.
#
# Each resulting plan is tagged with WHICH detector(s) actually confirmed
# it -- [HYBRID-REACTIVE], [HYBRID-PREDICTIVE], or [HYBRID-BOTH] -- so
# healing_log.txt stays analyzable: you can filter afterward to see
# whether the predictive signal ever caught something reactive alone
# would have missed, or vice versa.
#
# plan/rules.py and execute/healer.py are reused COMPLETELY UNCHANGED,
# same as both existing orchestrators -- this file only combines and
# reshapes detector output before handing it to them.
#
# orchestrator.py and orchestrator_predictive.py are left completely
# untouched by this file. All three can be run independently; this one
# additionally requires both a trained autoencoder (analyze/model.pth)
# and a trained LSTM (analyze/lstm_model.pth) to already exist.

import time
import os
import sys
import pandas as pd
from datetime import datetime

# ─────────────────────────────────────────────
# IMPORT OUR MODULES
# ─────────────────────────────────────────────

from monitor.collector import collect_all_metrics, save_to_csv, PROMETHEUS_URL

# Reactive detector -- aliased to avoid name collisions with the
# predictive detector's identically-named functions below.
from analyze.detector import (
    load_model as load_reactive_model,
    get_latest_metrics,
    detect_anomalies,
    print_results as print_reactive_results,
)

# Predictive detector -- same aliasing pattern.
from analyze.detector_lstm import (
    load_model as load_predictive_model,
    get_running_pods_with_limits,
    get_latest_windows,
    detect_predicted_danger,
    print_results as print_predictive_results,
)

# Plan and Execute -- identical to both other orchestrators, unchanged.
from plan.rules import decide_healing_actions, print_plans
from execute.healer import execute_plans, DRY_RUN

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

CYCLE_INTERVAL = 10

# Use the LARGER of the two orchestrators' warmup requirements. Reactive
# only needs a handful of baseline readings (3 cycles); predictive needs
# a full 12-reading window (13 cycles) before it can forecast at all. A
# single shared warmup gate keeps both detectors meaningful from the
# first analyzed cycle, rather than reactive producing results the
# predictive side can't yet corroborate.
WARMUP_CYCLES = 13


# ─────────────────────────────────────────────
# STARTUP BANNER
# ─────────────────────────────────────────────

def print_banner():
    print("=" * 65)
    print("  MAPE-K HYBRID Orchestrator (Reactive + Predictive)")
    print("  Runs the autoencoder AND the LSTM every cycle")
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
    print(f"  HYBRID CYCLE #{cycle_number:04d} | {timestamp}")
    print(f"{'─' * 65}")


# ─────────────────────────────────────────────
# MERGE REACTIVE + PREDICTIVE SIGNALS FOR PLANNING
# ─────────────────────────────────────────────

def merge_confirmed_signals(confirmed_reactive, confirmed_predictive):
    """
    Combines two independently-confirmed detection dicts into ONE
    anomaly_results list shaped for rules.py's decide_healing_actions(),
    with exactly one entry per pod even if BOTH detectors confirmed it
    (never two plans for the same pod in the same cycle).

    Returns (anomaly_results, sources) where sources maps
    pod_name -> "REACTIVE" | "PREDICTIVE" | "BOTH", used afterward to
    tag each resulting plan with which detector(s) actually caught it.
    """
    sources = {}
    for pod in confirmed_reactive:
        sources[pod] = "REACTIVE"
    for pod in confirmed_predictive:
        sources[pod] = "BOTH" if pod in sources else "PREDICTIVE"

    anomaly_results = []
    for pod, source in sources.items():
        if pod in confirmed_reactive:
            # Reactive's own reconstruction error, when available, is the
            # more established severity signal -- prefer it even for BOTH.
            severity = confirmed_reactive[pod]["reconstruction_error"]
        else:
            severity = confirmed_predictive[pod]["severity_ratio"]

        anomaly_results.append({
            "pod": pod,
            "reconstruction_error": severity,
            "is_anomaly": True,
        })

    return anomaly_results, sources


# ─────────────────────────────────────────────
# SINGLE HYBRID MAPE-K CYCLE
# ─────────────────────────────────────────────

def run_single_cycle(cycle_number, reactive_model, reactive_scaler, reactive_features,
                      predictive_model, predictive_norm_info, predictive_features,
                      predictive_window_size, pending_reactive, pending_predictive):
    """
    Runs one complete hybrid MAPE-K cycle. Mirrors both other
    orchestrators' run_single_cycle() structure, but the ANALYZE phase
    runs both detectors, and PLAN/EXECUTE operate on the merged,
    deduplicated result.

    pending_reactive / pending_predictive are tracked as two SEPARATE
    dicts (same 2-cycle confirmation policy each already uses
    standalone), so a pod pending on one detector doesn't accidentally
    confirm because the OTHER detector happened to fire once.
    """

    # ── PHASE 1: MONITOR ──────────────────────
    print(f"\n  [M] MONITOR — Collecting metrics...")
    rows = collect_all_metrics()
    save_to_csv(rows)

    if not rows:
        print("  [M] No metrics collected this cycle — skipping analysis.")
        return 0, {}, {}

    if cycle_number <= WARMUP_CYCLES:
        remaining = WARMUP_CYCLES - cycle_number
        print(f"  [M] Warmup cycle {cycle_number}/{WARMUP_CYCLES} — "
              f"the LSTM needs {predictive_window_size} readings of history "
              f"before either detector's results are meaningful "
              f"({remaining} more cycles needed)...")
        return 0, {}, {}

    # ── PHASE 2a: ANALYZE — REACTIVE ──────────
    print(f"\n  [A] ANALYZE (reactive) — Autoencoder reconstruction error...")
    df_metrics = get_latest_metrics(reactive_features)

    reactive_results = []
    if df_metrics is not None and len(df_metrics) > 0:
        reactive_results = detect_anomalies(reactive_model, reactive_scaler, reactive_features, df_metrics)
        print_reactive_results(reactive_results)
    else:
        print("  [A] No metrics available for reactive analysis.")

    current_reactive = {r["pod"]: r for r in reactive_results if r["is_anomaly"]}

    # ── PHASE 2b: ANALYZE — PREDICTIVE ────────
    print(f"\n  [A] ANALYZE (predictive) — LSTM forecast + threshold...")
    running_pods, pod_limits = get_running_pods_with_limits()
    windows, skipped = get_latest_windows(
        predictive_features, predictive_window_size, predictive_norm_info, running_pods
    )

    prediction_results = []
    if windows:
        prediction_results = detect_predicted_danger(
            predictive_model, predictive_norm_info, predictive_features, windows, pod_limits
        )
        print_predictive_results(prediction_results, skipped)
    else:
        print("  [A] No pods have enough history to forecast yet.")

    current_predictive = {r["pod"]: r for r in prediction_results if r["is_predicted_danger"]}

    if not current_reactive and not current_predictive:
        if pending_reactive or pending_predictive:
            print(f"\n  [A] Previously flagged pods have recovered — no action needed.")
        else:
            print(f"\n  [P] PLAN — No anomalies detected by either detector, skipping planning.")
        print("  [E] EXECUTE — Nothing to execute.")
        return 0, {}, {}

    # ── CONFIRMATION CHECK (separate per detector) ─────
    confirmed_reactive = {}
    new_pending_reactive = {}
    for pod, r in current_reactive.items():
        if pod in pending_reactive:
            print(f"  [A] CONFIRMED reactive anomaly: {pod} "
                  f"(error={r['reconstruction_error']:.4f}) — acting now")
            confirmed_reactive[pod] = r
        else:
            print(f"  [A] PENDING reactive anomaly: {pod} — waiting to confirm")
            new_pending_reactive[pod] = r

    confirmed_predictive = {}
    new_pending_predictive = {}
    for pod, r in current_predictive.items():
        if pod in pending_predictive:
            print(f"  [A] CONFIRMED predictive danger: {pod} "
                  f"[{r['trigger']}] (CPU→{r['predicted_cpu']:.2f}, "
                  f"MEM→{r['predicted_memory']:,.0f}) — acting now")
            confirmed_predictive[pod] = r
        else:
            print(f"  [A] PENDING predictive danger: {pod} [{r['trigger']}] — waiting to confirm")
            new_pending_predictive[pod] = r

    total_flagged = len(current_reactive) + len(current_predictive) - \
        len(set(current_reactive) & set(current_predictive))

    if not confirmed_reactive and not confirmed_predictive:
        print(f"\n  [P] PLAN — Anomalies pending confirmation, skipping this cycle.")
        print("  [E] EXECUTE — Waiting for confirmation.")
        return total_flagged, new_pending_reactive, new_pending_predictive

    # ── PHASE 3: PLAN ─────────────────────────
    print(f"\n  [P] PLAN — Merging reactive + predictive signals...")
    anomaly_results, sources = merge_confirmed_signals(confirmed_reactive, confirmed_predictive)

    both_count = sum(1 for s in sources.values() if s == "BOTH")
    if both_count:
        print(f"  [P] {both_count} pod(s) confirmed by BOTH detectors — planning once per pod, not twice.")

    plans = decide_healing_actions(anomaly_results, df_metrics)

    # Tag each plan with which detector(s) actually confirmed it, so
    # healing_log.txt stays analyzable after the fact (see module docstring).
    # The escalation plan targets "cluster", not a real pod, so it isn't in
    # `sources` -- tag it with the distinct set of detectors that
    # contributed to the escalation instead of falling through to "UNKNOWN".
    contributing_sources = sorted(set(sources.values()))
    escalation_tag = "+".join(contributing_sources) if contributing_sources else "UNKNOWN"

    for plan in plans:
        if plan["target_pod"] == "cluster":
            source = escalation_tag
        else:
            source = sources.get(plan["target_pod"], "UNKNOWN")
        plan["reason"] = f"[HYBRID-{source}] {plan['reason']}"

    print_plans(plans)

    if not plans:
        print("  [P] No healing plans generated.")
        return total_flagged, new_pending_reactive, new_pending_predictive

    # ── PHASE 4: EXECUTE ──────────────────────
    print(f"\n  [E] EXECUTE — Applying healing actions...")
    detection_start_time = time.time()
    detection_time = time.time() - detection_start_time
    execute_plans(plans, detection_time=detection_time)

    return total_flagged, new_pending_reactive, new_pending_predictive


# ─────────────────────────────────────────────
# STATISTICS TRACKER
# ─────────────────────────────────────────────

class OrchestrationStats:
    def __init__(self):
        self.total_cycles = 0
        self.total_flagged = 0
        self.start_time = datetime.now()

    def update(self, flagged_this_cycle):
        self.total_cycles += 1
        self.total_flagged += flagged_this_cycle

    def print_summary(self):
        runtime = datetime.now() - self.start_time
        print(f"\n{'=' * 65}")
        print(f"  HYBRID ORCHESTRATION SUMMARY")
        print(f"{'=' * 65}")
        print(f"  Runtime           : {str(runtime).split('.')[0]}")
        print(f"  Total cycles       : {self.total_cycles}")
        print(f"  Pods flagged total : {self.total_flagged}")
        print(f"  Avg flagged/cycle  : "
              f"{self.total_flagged/max(self.total_cycles,1):.2f}")
        print(f"{'=' * 65}")


# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────

def run_orchestrator():
    print_banner()

    print("  Loading reactive (autoencoder) model...")
    reactive_model, reactive_scaler, reactive_features = load_reactive_model()
    if reactive_model is None:
        print("\n  ERROR: Could not load reactive model.")
        print("  Please run 'python analyze/train.py' first!")
        sys.exit(1)
    print("  Reactive model loaded ✅")

    print("  Loading predictive (LSTM) model...")
    predictive_model, predictive_norm_info, predictive_features, predictive_window_size = load_predictive_model()
    if predictive_model is None:
        print("\n  ERROR: Could not load predictive model.")
        print("  Please run 'python analyze/train_lstm.py' first!")
        sys.exit(1)
    print("  Predictive model loaded ✅")

    print(f"\n  Starting hybrid MAPE-K loop in {WARMUP_CYCLES} warmup cycles...\n")

    stats = OrchestrationStats()
    cycle_number = 0
    pending_reactive = {}
    pending_predictive = {}

    while True:
        try:
            cycle_number += 1
            print_cycle_header(cycle_number)

            flagged, pending_reactive, pending_predictive = run_single_cycle(
                cycle_number, reactive_model, reactive_scaler, reactive_features,
                predictive_model, predictive_norm_info, predictive_features,
                predictive_window_size, pending_reactive, pending_predictive
            )

            stats.update(flagged)

            print(f"\n  ⏳ Next cycle in {CYCLE_INTERVAL} seconds...")
            time.sleep(CYCLE_INTERVAL)

        except KeyboardInterrupt:
            print("\n\n  [INFO] Hybrid orchestrator stopped by user.")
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