# orchestrator.py
# This is the MAIN LOOP of the entire MAPE-K system.
#
# What this file does:
# Connects all 4 phases into one autonomous loop that runs forever:
#
#   ┌─────────────────────────────────────────┐
#   │                                         │
#   │  MONITOR → ANALYZE → PLAN → EXECUTE     │
#   │      ↑                         │        │
#   │      └─────────────────────────┘        │
#   │           (repeats every 10s)           │
#   └─────────────────────────────────────────┘
#
# This is the file you run to start the entire system.
# Everything else is called from here automatically.
#
# Think of this as the hospital's central command center
# that coordinates the nurse, doctor, and surgeon
# all working together automatically.

import time
import os
import sys
from datetime import datetime

# ─────────────────────────────────────────────
# IMPORT OUR MODULES
# ─────────────────────────────────────────────

# Monitor phase
from monitor.collector import collect_all_metrics, save_to_csv, PROMETHEUS_URL

# Analyze phase
from analyze.detector import (
    load_model, get_latest_metrics,
    detect_anomalies, print_results
)

# Plan phase
from plan.rules import decide_healing_actions, print_plans

# Execute phase
from execute.healer import execute_plans, DRY_RUN

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

# How long to wait between each full MAPE-K cycle (seconds)
CYCLE_INTERVAL = 10

# How many cycles to collect data before starting detection
# We need at least a few cycles of fresh data before analyzing
WARMUP_CYCLES = 3

# ─────────────────────────────────────────────
# STARTUP BANNER
# ─────────────────────────────────────────────

def print_banner():
    print("=" * 65)
    print("  MAPE-K Self-Healing Microservice Orchestrator")
    print("  Autonomous Fault Detection and Recovery System")
    print("=" * 65)
    print(f"  Prometheus URL : {PROMETHEUS_URL}")
    print(f"  Cycle interval : {CYCLE_INTERVAL} seconds")
    print(f"  Executor mode  : {'DRY RUN (simulation)' if DRY_RUN else 'LIVE (real Kubernetes)'}")
    print(f"  Started at     : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 65)
    print()


# ─────────────────────────────────────────────
# CYCLE HEADER
# Prints a clear separator between cycles
# so the output is easy to read
# ─────────────────────────────────────────────

def print_cycle_header(cycle_number):
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"\n{'─' * 65}")
    print(f"  CYCLE #{cycle_number:04d} | {timestamp}")
    print(f"{'─' * 65}")


# ─────────────────────────────────────────────
# SINGLE MAPE-K CYCLE
# This function runs once per cycle.
# It executes all 4 phases in sequence.
# ─────────────────────────────────────────────

def run_single_cycle(cycle_number, model, scaler, feature_columns):
    """
    Runs one complete MAPE-K cycle:
    1. MONITOR  — collect fresh metrics from Prometheus
    2. ANALYZE  — detect anomalies in the latest metrics
    3. PLAN     — decide what healing actions to take
    4. EXECUTE  — apply the healing actions

    Parameters:
    - cycle_number: which cycle we're on (for display)
    - model: the loaded PyTorch autoencoder
    - scaler: the fitted MinMaxScaler
    - feature_columns: list of metric names the model uses

    Returns:
    - number of anomalies detected this cycle
    """

    # ── PHASE 1: MONITOR ──────────────────────
    print(f"\n  [M] MONITOR — Collecting metrics...")
    rows = collect_all_metrics()
    save_to_csv(rows)

    if not rows:
        print("  [M] No metrics collected this cycle — skipping analysis.")
        return 0

    # Skip analysis during warmup
    if cycle_number <= WARMUP_CYCLES:
        remaining = WARMUP_CYCLES - cycle_number
        print(f"  [M] Warmup cycle {cycle_number}/{WARMUP_CYCLES} — "
              f"collecting baseline data ({remaining} more needed)...")
        return 0

    # ── PHASE 2: ANALYZE ──────────────────────
    print(f"\n  [A] ANALYZE — Running anomaly detection...")
    df_metrics = get_latest_metrics(feature_columns)

    if df_metrics is None or len(df_metrics) == 0:
        print("  [A] No metrics available for analysis.")
        return 0

    anomaly_results = detect_anomalies(model, scaler, feature_columns, df_metrics)
    print_results(anomaly_results)

    anomalous_pods = [r for r in anomaly_results if r["is_anomaly"]]

    if not anomalous_pods:
        print("\n  [P] PLAN — No anomalies detected, skipping planning.")
        print("  [E] EXECUTE — Nothing to execute.")
        return 0

    # ── PHASE 3: PLAN ─────────────────────────
    print(f"\n  [P] PLAN — Deciding healing actions...")
    plans = decide_healing_actions(anomaly_results, df_metrics)
    print_plans(plans)

    if not plans:
        print("  [P] No healing plans generated.")
        return len(anomalous_pods)

    # ── PHASE 4: EXECUTE ──────────────────────
    print(f"\n  [E] EXECUTE — Applying healing actions...")
    execute_plans(plans)

    return len(anomalous_pods)


# ─────────────────────────────────────────────
# STATISTICS TRACKER
# Keeps running totals so we can show a summary
# This data will be important for your thesis!
# ─────────────────────────────────────────────

class OrchestrationStats:
    def __init__(self):
        self.total_cycles = 0
        self.total_anomalies_detected = 0
        self.total_healing_actions = 0
        self.start_time = datetime.now()

    def update(self, anomalies_this_cycle):
        self.total_cycles += 1
        self.total_anomalies_detected += anomalies_this_cycle

    def print_summary(self):
        runtime = datetime.now() - self.start_time
        print(f"\n{'=' * 65}")
        print(f"  ORCHESTRATION SUMMARY")
        print(f"{'=' * 65}")
        print(f"  Runtime          : {str(runtime).split('.')[0]}")
        print(f"  Total cycles     : {self.total_cycles}")
        print(f"  Anomalies found  : {self.total_anomalies_detected}")
        print(f"  Avg anomalies/cycle: "
              f"{self.total_anomalies_detected/max(self.total_cycles,1):.2f}")
        print(f"{'=' * 65}")


# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────

def run_orchestrator():
    """
    The main entry point.
    Loads the model once, then runs MAPE-K cycles forever.
    Press Ctrl+C to stop and see the summary.
    """
    print_banner()

    # Load the trained model once at startup
    print("  Loading anomaly detection model...")
    model, scaler, feature_columns = load_model()

    if model is None:
        print("\n  ERROR: Could not load model.")
        print("  Please run 'python analyze/train.py' first!")
        sys.exit(1)

    print("  Model loaded successfully ✅")
    print(f"  Starting MAPE-K loop in {WARMUP_CYCLES} warmup cycles...\n")

    # Initialize statistics tracker
    stats = OrchestrationStats()
    cycle_number = 0

    # Main loop
    while True:
        try:
            cycle_number += 1
            print_cycle_header(cycle_number)

            # Run one full MAPE-K cycle
            anomalies = run_single_cycle(
                cycle_number, model, scaler, feature_columns
            )

            # Update statistics
            stats.update(anomalies)

            # Wait before next cycle
            print(f"\n  ⏳ Next cycle in {CYCLE_INTERVAL} seconds...")
            time.sleep(CYCLE_INTERVAL)

        except KeyboardInterrupt:
            print("\n\n  [INFO] Orchestrator stopped by user.")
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