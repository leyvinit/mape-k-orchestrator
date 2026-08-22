# analyze/detector_lstm.py
# This is the PREDICTIVE counterpart to detector.py.
#
# What this file does:
# 1. Loads the trained LSTM (from train_lstm.py) and per-pod scalers
# 2. Connects to the metric collector
# 3. Every 10 seconds, takes each pod's last WINDOW_SIZE readings
# 4. Forecasts what that pod's NEXT reading will be
# 5. If the FORECAST crosses a critical threshold → fires an ALERT
#    (before the pod actually gets there, not after)
#
# Difference from detector.py (autoencoder / reactive):
#   detector.py looks at the pod's CURRENT reading and asks
#   "does this look abnormal right now?" (reconstruction error).
#
#   detector_lstm.py looks at the pod's RECENT TREND (last 12
#   readings) and asks "where is this pod headed next?" — so it
#   can act before a threshold is actually crossed, not after.
#
# Think of detector.py as the doctor checking today's vitals.
# detector_lstm.py is the doctor looking at the chart over the
# last few visits and warning you before things get critical.

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import pickle
import time
import os
from datetime import datetime
from kubernetes import client, config

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

MODEL_FILE = "analyze/lstm_model.pth"
SCALERS_FILE = "analyze/lstm_scalers.pkl"
METRICS_FILE = "monitor/metrics_log.csv"

# How often we check for predicted danger (seconds) — same cadence
# as detector.py so both can run side by side against the same data.
CHECK_INTERVAL = 10

# Flag danger at this fraction of a pod's OWN configured Kubernetes
# resource limit, instead of one fixed absolute number for every pod.
#
# Why: rules.py / orchestrator.py use fixed absolute thresholds
# (per-pod resource limit percentage, see DANGER_PERCENT_OF_LIMIT below)
# to decide WHICH healing action to take once something is already
# confirmed anomalous — that's fine, since the reactive autoencoder's
# actual anomaly TRIGGER is a relative reconstruction-error signal,
# not these absolute numbers.
#
# But this predictive detector's trigger IS these numbers directly —
# and real per-pod Kubernetes limits in this cluster are mostly far
# below them (e.g. adservice is capped at 300Mi memory / 300m CPU;
# most other services are capped even lower). A pod capped at 300Mi
# can never naturally reach a 500MB absolute threshold — Kubernetes
# will throttle or OOM-kill it long before that. Using fixed absolute
# thresholds here would mean this detector could almost never fire on
# real data, regardless of how hard a pod is actually stressed.
#
# So instead: forecast is compared against DANGER_PERCENT_OF_LIMIT of
# THAT POD'S OWN real configured limit (queried live from Kubernetes),
# same as how real production alerting is usually set up (e.g. "page
# when a pod crosses 80% of its memory limit").
DANGER_PERCENT_OF_LIMIT = 0.80

# Fallback absolute thresholds — used ONLY if a pod's real Kubernetes
# limit can't be determined (e.g. no limit set on the container, or
# the Kubernetes query fails). Same values rules.py already uses, so
# behavior degrades to the old fixed-threshold approach rather than
# silently never firing for that pod.
FALLBACK_CPU_THRESHOLD = 0.85            # cores
FALLBACK_MEMORY_THRESHOLD = 500_000_000  # bytes

# Namespace to check for currently-running pods (used to filter out
# dead/replaced pod incarnations from the display — see
# get_running_pods_with_limits() below).
NAMESPACE = "default"

config.load_kube_config()
core_api = client.CoreV1Api()

# Pods excluded from training (see train_lstm.py) won't have a
# fitted scaler and are automatically skipped here too — nothing
# extra to configure, they just won't appear in scalers.pkl.


# ─────────────────────────────────────────────
# PARSE KUBERNETES RESOURCE QUANTITIES
# ─────────────────────────────────────────────

def parse_cpu_quantity(cpu_str):
    """
    Converts a Kubernetes CPU quantity string into a float number of
    cores. Handles both forms Kubernetes uses:
      "300m" -> 0.3   (millicores)
      "1"    -> 1.0   (whole cores)
    Returns None if cpu_str is None/empty (no limit set on the pod).
    """
    if not cpu_str:
        return None
    if cpu_str.endswith("m"):
        return float(cpu_str[:-1]) / 1000.0
    return float(cpu_str)


def parse_memory_quantity(mem_str):
    """
    Converts a Kubernetes memory quantity string into a float number
    of bytes. Handles the binary (Ki/Mi/Gi/Ti) and decimal (K/M/G/T)
    suffixes Kubernetes uses, e.g.:
      "300Mi" -> 314,572,800
      "1Gi"   -> 1,073,741,824
      "500M"  -> 500,000,000
    Returns None if mem_str is None/empty (no limit set on the pod).
    """
    if not mem_str:
        return None

    binary_units = {"Ki": 1024, "Mi": 1024**2, "Gi": 1024**3, "Ti": 1024**4}
    decimal_units = {"K": 1000, "M": 1000**2, "G": 1000**3, "T": 1000**4}

    for suffix, multiplier in binary_units.items():
        if mem_str.endswith(suffix):
            return float(mem_str[:-len(suffix)]) * multiplier

    for suffix, multiplier in decimal_units.items():
        if mem_str.endswith(suffix):
            return float(mem_str[:-len(suffix)]) * multiplier

    # No suffix — already a plain byte count
    return float(mem_str)


# ─────────────────────────────────────────────
# MODEL DEFINITION
# (must match train_lstm.py's MetricLSTM exactly)
# ─────────────────────────────────────────────

class MetricLSTM(nn.Module):
    def __init__(self, num_features, hidden_size, num_layers):
        super(MetricLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )
        self.output_layer = nn.Linear(hidden_size, num_features)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_step = lstm_out[:, -1, :]
        return self.output_layer(last_step)


# ─────────────────────────────────────────────
# LOAD MODEL AND SCALERS
# ─────────────────────────────────────────────

def load_model():
    """
    Loads the trained LSTM and per-pod scalers from disk.
    These were saved by train_lstm.py.

    Unlike detector.py's single global scaler, this returns a DICT
    of scalers — one per pod, keyed by pod name — because each pod
    was normalized against its own baseline during training.
    """
    if not os.path.exists(MODEL_FILE):
        print(f"ERROR: Model not found at {MODEL_FILE}")
        print("Please run train_lstm.py first!")
        return None, None, None, None

    if not os.path.exists(SCALERS_FILE):
        print(f"ERROR: Scalers not found at {SCALERS_FILE}")
        print("Please run train_lstm.py first!")
        return None, None, None, None

    checkpoint = torch.load(MODEL_FILE, weights_only=False)
    feature_columns = checkpoint["feature_columns"]
    window_size = checkpoint["window_size"]
    hidden_size = checkpoint["hidden_size"]
    num_layers = checkpoint["num_layers"]
    num_features = checkpoint["num_features"]

    model = MetricLSTM(num_features, hidden_size, num_layers)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    with open(SCALERS_FILE, "rb") as f:
        scalers = pickle.load(f)

    print(f"✅ Model loaded from {MODEL_FILE}")
    print(f"   Features: {feature_columns}")
    print(f"   Window size: {window_size} readings")
    print(f"   Pods with a fitted baseline: {len(scalers)}")
    print(f"   Danger threshold: {DANGER_PERCENT_OF_LIMIT:.0%} of each pod's own resource limit")
    print(f"   Fallback threshold (if limit unknown): {FALLBACK_CPU_THRESHOLD} cores / "
          f"{FALLBACK_MEMORY_THRESHOLD:,} bytes")

    return model, scalers, feature_columns, window_size


# ─────────────────────────────────────────────
# CHECK WHICH PODS ARE RUNNING + THEIR REAL RESOURCE LIMITS
# ─────────────────────────────────────────────

def get_running_pods_with_limits():
    """
    Single Kubernetes query that returns both:
    1. The set of currently-Running pod names (same purpose as before
       — filtering dead/replaced incarnations out of the display)
    2. Each running pod's ACTUAL configured cpu/memory limits, parsed
       into {pod_name: {"cpu_cores": float|None, "memory_bytes": float|None}}

    Combined into one call (rather than two separate ones) since
    list_namespaced_pod() already returns everything needed for both —
    no reason to hit the Kubernetes API twice per cycle.

    A pod with no limit set on its container gets None for that
    resource, signaling callers to fall back to the absolute threshold
    instead (see DANGER_PERCENT_OF_LIMIT usage in detect_predicted_danger).
    """
    try:
        pods = core_api.list_namespaced_pod(namespace=NAMESPACE)
    except Exception as e:
        print(f"  ⚠️  Could not query Kubernetes ({e}) — "
              f"showing all pods and using fallback absolute thresholds instead.")
        return None, {}

    running_pods = set()
    pod_limits = {}

    for pod in pods.items:
        if pod.status.phase != "Running":
            continue

        name = pod.metadata.name
        running_pods.add(name)

        cpu_limit = None
        memory_limit = None
        if pod.spec.containers:
            limits = pod.spec.containers[0].resources.limits or {}
            cpu_limit = parse_cpu_quantity(limits.get("cpu"))
            memory_limit = parse_memory_quantity(limits.get("memory"))

        pod_limits[name] = {"cpu_cores": cpu_limit, "memory_bytes": memory_limit}

    return running_pods, pod_limits


# ─────────────────────────────────────────────
# GET LATEST WINDOW PER POD
# ─────────────────────────────────────────────

def get_latest_windows(feature_columns, window_size, scalers, running_pods=None):
    """
    Reads metrics_log.csv and, for each pod that has BOTH a fitted
    scaler (i.e. it had enough data during training) AND at least
    window_size readings available now, returns its most recent
    window of readings.

    Unlike detector.py's get_latest_metrics() (single latest row per
    pod), this needs a whole ROLLING WINDOW per pod, because the LSTM
    forecasts the next reading FROM a sequence of past readings, not
    from a single snapshot.

    If running_pods is provided (a set of currently-Running pod names
    from Kubernetes), pods NOT in that set are treated as dead/replaced
    incarnations and skipped — their last window is permanently frozen
    from before they were killed, so forecasting on them forever isn't
    useful. Pass running_pods=None to disable this filter (show
    everything found in the CSV, old behavior).

    Returns a dict: { pod_name: window_array of shape (window_size, num_features) }
    Pods without enough history, pods never seen during training
    (no scaler), and dead pods (if filtering) are skipped and reported
    separately.
    """
    if not os.path.exists(METRICS_FILE):
        print(f"ERROR: {METRICS_FILE} not found!")
        return {}, []

    df = pd.read_csv(METRICS_FILE)

    df_pivot = df.pivot_table(
        index=["timestamp", "pod"],
        columns="metric",
        values="value",
        aggfunc="mean"
    ).reset_index()

    available = [c for c in feature_columns if c in df_pivot.columns]
    missing = [c for c in feature_columns if c not in df_pivot.columns]
    for col in missing:
        df_pivot[col] = 0.0

    # Fill individual missing CELLS too, not just entirely-missing columns.
    # A pod can have a NaN cpu_usage or memory_usage reading at a specific
    # timestamp (e.g. a metric scrape landing right as the pod is being
    # killed) even though the column itself exists and is populated for
    # other rows. Without this, a single NaN reading silently poisons the
    # whole window once it reaches the model, producing NaN predictions
    # for that pod. This matches the fillna(0) step train_lstm.py already
    # does during training — detector_lstm.py needs the same treatment
    # at inference time for consistency.
    df_pivot[feature_columns] = df_pivot[feature_columns].fillna(0)

    df_pivot = df_pivot.sort_values(["pod", "timestamp"]).reset_index(drop=True)

    windows = {}
    skipped = []

    for pod_name, group in df_pivot.groupby("pod"):
        if running_pods is not None and pod_name not in running_pods:
            # Old/replaced incarnation — its window is permanently frozen
            # from right before it was killed. Skip it from the live view.
            skipped.append((pod_name, "not currently running (dead/replaced pod)"))
            continue

        if pod_name not in scalers:
            # Never seen during training (e.g. excluded like loadgenerator,
            # or a pod that didn't exist yet when train_lstm.py ran) —
            # no baseline to compare against, so we can't forecast for it.
            skipped.append((pod_name, "no fitted baseline"))
            continue

        if len(group) < window_size:
            skipped.append((pod_name, f"only {len(group)}/{window_size} readings"))
            continue

        recent = group[feature_columns].tail(window_size).values
        windows[pod_name] = recent

    return windows, skipped


# ─────────────────────────────────────────────
# FORECAST + CHECK FOR PREDICTED DANGER
# ─────────────────────────────────────────────

def detect_predicted_danger(model, scalers, feature_columns, windows, pod_limits=None):
    """
    For each pod's window, forecasts the NEXT reading and checks
    whether that FORECAST crosses DANGER_PERCENT_OF_LIMIT of THAT
    POD'S OWN real Kubernetes resource limit — flagging pods heading
    toward danger before they actually get there.

    pod_limits: {pod_name: {"cpu_cores": float|None, "memory_bytes": float|None}}
    from get_running_pods_with_limits(). If a pod's limit is unknown
    (missing from pod_limits, or that specific resource has no limit
    set on the container), falls back to the fixed absolute thresholds
    (FALLBACK_CPU_THRESHOLD / FALLBACK_MEMORY_THRESHOLD) for that one
    resource only, so a single missing limit doesn't disable the whole
    check for that pod.
    """
    results = []
    pod_limits = pod_limits or {}

    for pod_name, raw_window in windows.items():
        scaler = scalers[pod_name]

        # Normalize using THIS POD'S OWN scaler (not a shared one),
        # matching how it was trained.
        normalized_window = scaler.transform(raw_window)
        window_tensor = torch.FloatTensor(normalized_window).unsqueeze(0)  # (1, window_size, num_features)

        with torch.no_grad():
            predicted_normalized = model(window_tensor).numpy()  # shape (1, num_features)

        # Undo normalization to get the forecast back in real units
        # (e.g. actual CPU fraction, actual memory bytes).
        predicted_real = scaler.inverse_transform(predicted_normalized)[0]

        predicted_values = dict(zip(feature_columns, predicted_real))

        predicted_cpu = predicted_values.get("cpu_usage", 0.0)
        predicted_memory = predicted_values.get("memory_usage", 0.0)

        limits = pod_limits.get(pod_name, {})
        cpu_limit = limits.get("cpu_cores")
        memory_limit = limits.get("memory_bytes")

        cpu_threshold = (
            cpu_limit * DANGER_PERCENT_OF_LIMIT if cpu_limit is not None
            else FALLBACK_CPU_THRESHOLD
        )
        memory_threshold = (
            memory_limit * DANGER_PERCENT_OF_LIMIT if memory_limit is not None
            else FALLBACK_MEMORY_THRESHOLD
        )

        cpu_danger = predicted_cpu > cpu_threshold
        memory_danger = predicted_memory > memory_threshold
        is_predicted_danger = cpu_danger or memory_danger

        # Severity ratio: how far over ITS OWN threshold the forecast is.
        # Used by orchestrator_predictive.py for informative logging —
        # replaces the old fixed-threshold ratio calculation that used
        # to live there, since thresholds are now per-pod.
        cpu_ratio = predicted_cpu / cpu_threshold if cpu_threshold else 0
        mem_ratio = predicted_memory / memory_threshold if memory_threshold else 0
        severity_ratio = round(float(max(cpu_ratio, mem_ratio)), 4)

        reasons = []
        if cpu_danger:
            limit_note = f"/{cpu_limit:.2f} limit" if cpu_limit is not None else " (fallback threshold)"
            reasons.append(f"CPU→{predicted_cpu:.2f}{limit_note}")
        if memory_danger:
            limit_note = f"/{memory_limit:,.0f} limit" if memory_limit is not None else " (fallback threshold)"
            reasons.append(f"MEM→{predicted_memory:,.0f}{limit_note}")

        results.append({
            "pod": pod_name,
            "predicted_cpu": round(float(predicted_cpu), 4),
            "predicted_memory": round(float(predicted_memory), 2),
            "is_predicted_danger": is_predicted_danger,
            "severity_ratio": severity_ratio,
            "status": (
                f"🔮 PREDICTED DANGER ({', '.join(reasons)})"
                if is_predicted_danger else "✅ Normal trend"
            )
        })

    return results


# ─────────────────────────────────────────────
# PRINT RESULTS
# ─────────────────────────────────────────────

def print_results(results, skipped):
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Predictive Detection Results:")
    print(f"{'Pod':<35} {'Pred. CPU':>10} {'Pred. Mem':>14}  {'Status'}")
    print("-" * 80)

    warnings = []
    for r in results:
        print(f"{r['pod']:<35} {r['predicted_cpu']:>10.4f} {r['predicted_memory']:>14,.0f}  {r['status']}")
        if r["is_predicted_danger"]:
            warnings.append(r["pod"])

    print("-" * 80)

    # Dead/replaced pods just get a one-line count, not an ever-growing
    # list — otherwise every kill_pod.py run adds one more permanent
    # line to this output forever.
    dead_skips = [s for s in skipped if "dead/replaced" in s[1]]
    other_skips = [s for s in skipped if "dead/replaced" not in s[1]]

    if other_skips:
        print(f"[INFO] Skipped {len(other_skips)} pod(s):")
        for pod, reason in other_skips:
            print(f"   - {pod}: {reason}")
    if dead_skips:
        print(f"[INFO] Hiding {len(dead_skips)} dead/replaced pod incarnation(s) from view")

    if warnings:
        print(f"\n🔮 PREDICTIVE ALERT: {len(warnings)} pod(s) trending toward danger:")
        for pod in warnings:
            print(f"   → {pod}")
    else:
        print("\n✅ No pods are trending toward danger.")


# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────

def run_detector():
    """
    Main loop — loads the model once, then forecasts every
    CHECK_INTERVAL seconds forever, same skeleton as detector.py's
    run_detector() so both can be read/maintained side by side.
    """
    print("=" * 60)
    print("MAPE-K Analyzer - Predictive (LSTM) Detector Started")
    print(f"Check interval: {CHECK_INTERVAL} seconds")
    print("Press Ctrl+C to stop.")
    print("=" * 60)

    model, scalers, feature_columns, window_size = load_model()
    if model is None:
        return

    while True:
        try:
            running_pods, pod_limits = get_running_pods_with_limits()
            windows, skipped = get_latest_windows(
                feature_columns, window_size, scalers, running_pods
            )

            if windows:
                results = detect_predicted_danger(
                    model, scalers, feature_columns, windows, pod_limits
                )
                print_results(results, skipped)
            else:
                print("  [INFO] No pods have enough history to forecast yet.")
                if skipped:
                    for pod, reason in skipped:
                        print(f"   - {pod}: {reason}")

            time.sleep(CHECK_INTERVAL)

        except KeyboardInterrupt:
            print("\n[INFO] Predictive detector stopped by user.")
            break


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    run_detector()