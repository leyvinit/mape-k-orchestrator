# analyze/detector_lstm.py
# This is the PREDICTIVE counterpart to detector.py.
#
# What this file does:
# 1. Loads the trained LSTM (from train_lstm.py) and normalization info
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
# extra to configure, they just won't appear in lstm_scalers.pkl.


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


def service_name_from_pod(pod_name):
    """
    Strips Kubernetes' generated suffixes to get the stable SERVICE name.
      'redis-cart-6899b65948-kfg57'  -> 'redis-cart'
    Must match train_lstm.py's version exactly — this is how we look
    up a pod's normalization info despite its pod name changing on
    every restart (norm_info is keyed by SERVICE name, not pod name).
    """
    parts = pod_name.split("-")
    if len(parts) >= 3:
        return "-".join(parts[:-2])
    return pod_name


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
# LOAD MODEL AND NORMALIZATION INFO
# ─────────────────────────────────────────────

def load_model():
    """
    Loads the trained LSTM and normalization info from disk.
    These were saved by train_lstm.py.

    norm_info is keyed by SERVICE name (not pod name), e.g.:
      {'redis-cart': {'cpu_usage': {'divisor': 0.125, 'source': 'k8s_limit'},
                       'memory_usage': {'divisor': 268435456.0, 'source': 'k8s_limit'}}}
    Each raw value is normalized as value/divisor — either the pod's
    real Kubernetes limit (source='k8s_limit') or, if no limit was
    configured at training time, its observed max (source='observed_max').

    Also compares the LIMITS EMBEDDED IN THE CHECKPOINT (from training
    time) against LIVE-queried limits, and warns loudly if they've
    drifted — using mismatched divisors at inference vs. training would
    silently corrupt every prediction for that service.
    """
    if not os.path.exists(MODEL_FILE):
        print(f"ERROR: Model not found at {MODEL_FILE}")
        print("Please run train_lstm.py first!")
        return None, None, None, None

    if not os.path.exists(SCALERS_FILE):
        print(f"ERROR: Normalization info not found at {SCALERS_FILE}")
        print("Please run train_lstm.py first!")
        return None, None, None, None

    checkpoint = torch.load(MODEL_FILE, weights_only=False)
    feature_columns = checkpoint["feature_columns"]
    window_size = checkpoint["window_size"]
    hidden_size = checkpoint["hidden_size"]
    num_layers = checkpoint["num_layers"]
    num_features = checkpoint["num_features"]
    checkpoint_norm_info = checkpoint.get("norm_info", {})

    model = MetricLSTM(num_features, hidden_size, num_layers)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    with open(SCALERS_FILE, "rb") as f:
        norm_info = pickle.load(f)

    print(f"✅ Model loaded from {MODEL_FILE}")
    print(f"   Features: {feature_columns}")
    print(f"   Window size: {window_size} readings")
    print(f"   Services with a fitted baseline: {len(norm_info)}")
    print(f"   Danger threshold: {DANGER_PERCENT_OF_LIMIT:.0%} of each pod's own resource limit")
    print(f"   Fallback threshold (if limit unknown): {FALLBACK_CPU_THRESHOLD} cores / "
          f"{FALLBACK_MEMORY_THRESHOLD:,} bytes")

    # ── Checkpoint-vs-live limit mismatch check ──
    _, live_pod_limits = get_running_pods_with_limits()
    if live_pod_limits:
        seen_services = set()
        mismatches = []
        for pod_name, live_limits in live_pod_limits.items():
            svc = service_name_from_pod(pod_name)
            if svc in seen_services or svc not in checkpoint_norm_info:
                continue
            seen_services.add(svc)

            trained_mem = checkpoint_norm_info[svc].get("memory_usage", {})
            trained_cpu = checkpoint_norm_info[svc].get("cpu_usage", {})

            live_mem = live_limits.get("memory_bytes")
            live_cpu = live_limits.get("cpu_cores")

            if trained_mem.get("source") == "k8s_limit" and live_mem is not None:
                if abs(trained_mem["divisor"] - live_mem) > 1024:  # >1KB drift
                    mismatches.append(
                        f"{svc}/memory: trained against {trained_mem['divisor']:,.0f}B, "
                        f"live limit is now {live_mem:,.0f}B"
                    )
            if trained_cpu.get("source") == "k8s_limit" and live_cpu is not None:
                if abs(trained_cpu["divisor"] - live_cpu) > 0.001:
                    mismatches.append(
                        f"{svc}/cpu: trained against {trained_cpu['divisor']:.3f} cores, "
                        f"live limit is now {live_cpu:.3f} cores"
                    )

        if mismatches:
            print(f"   ⚠️  WARNING: {len(mismatches)} service(s) have LIVE Kubernetes limits "
                  f"that differ from training time — predictions for these will be skewed "
                  f"until retrained:")
            for m in mismatches:
                print(f"      - {m}")

    return model, norm_info, feature_columns, window_size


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

def get_latest_windows(feature_columns, window_size, norm_info, running_pods=None):
    """
    Reads metrics_log.csv and, for each pod whose SERVICE has fitted
    normalization info (i.e. it had enough data during training) AND
    has at least window_size readings available now, returns its most
    recent window of readings.

    Looked up by SERVICE name (via service_name_from_pod), not full pod
    name — pod names change on every restart, but norm_info is keyed
    by the stable service name, so a freshly-restarted pod still gets
    a valid baseline immediately instead of needing a retrain first.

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
    Pods without enough history, pods whose service was never seen
    during training (no norm_info), and dead pods (if filtering) are
    skipped and reported separately.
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

        service = service_name_from_pod(pod_name)
        if service not in norm_info:
            # Service never seen during training (e.g. excluded like
            # loadgenerator, or genuinely new) — no baseline to compare
            # against, so we can't forecast for it.
            skipped.append((pod_name, f"no fitted baseline for service '{service}'"))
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

DEBUG_LOGGING = False  # set True to print raw/forecast/threshold per pod per cycle


def detect_predicted_danger(model, norm_info, feature_columns, windows, pod_limits=None):
    """
    HYBRID detection: for each pod's window, checks TWO independent
    signals and flags danger if EITHER fires:

    1. FORECAST check — the LSTM's prediction for the NEXT reading
       crosses DANGER_PERCENT_OF_LIMIT of the pod's real limit. This
       is the genuinely PREDICTIVE signal: it can fire before the
       actual value gets there.

    2. THRESHOLD check — the pod's most RECENT ACTUAL reading (the
       last row of its window, not a forecast) already crosses the
       same threshold. This is a safety net: LSTMs trained mostly on
       idle-state data can under-react to rare, extreme excursions
       (empirically confirmed — see train_lstm.py's module docstring
       for the redis-cart case where the forecast stayed flat at 12MB
       while the real reading hit 241MB). Without this check, a
       genuine emergency could be reported as "Normal trend" purely
       because the model didn't extrapolate it.

    Each result reports WHICH mechanism fired — "FORECAST" (caught
    before the actual value arrived — the ideal case), "THRESHOLD"
    (model missed the trend, but the safety net caught the real
    value), or "BOTH". This distinction matters for reporting: only
    FORECAST-only detections are genuine advance warnings.

    Normalization: value / divisor, where divisor is EITHER the pod's
    real Kubernetes limit (source='k8s_limit') or its observed max at
    training time (source='observed_max', fallback only) — see
    train_lstm.py's module docstring for why this replaced per-pod
    MinMaxScaler(fit to observed history), which collapsed forecasts
    for values outside a pod's historical range.

    pod_limits: {pod_name: {"cpu_cores": float|None, "memory_bytes": float|None}}
    from get_running_pods_with_limits(). Used for the DANGER threshold
    (a live value, always most current). norm_info's divisors (from
    training time) are used for the model's input/output scale, which
    must stay FIXED to match what the model learned — see load_model()'s
    checkpoint-vs-live mismatch warning for when these two drift apart.
    """
    results = []
    pod_limits = pod_limits or {}

    for pod_name, raw_window in windows.items():
        service = service_name_from_pod(pod_name)
        service_norm = norm_info[service]

        divisors = np.array([
            service_norm.get(feat, {}).get("divisor", 1.0) or 1.0
            for feat in feature_columns
        ], dtype=np.float64)

        normalized_window = raw_window / divisors
        window_tensor = torch.FloatTensor(normalized_window).unsqueeze(0)  # (1, window_size, num_features)

        with torch.no_grad():
            predicted_normalized = model(window_tensor).numpy()[0]  # shape (num_features,)

        predicted_real = predicted_normalized * divisors
        predicted_values = dict(zip(feature_columns, predicted_real))

        predicted_cpu = predicted_values.get("cpu_usage", 0.0)
        predicted_memory = predicted_values.get("memory_usage", 0.0)

        # THRESHOLD check inputs: the most recent ACTUAL reading,
        # not a forecast — this is what makes it a safety net rather
        # than just re-running the same forecast logic twice.
        raw_values = dict(zip(feature_columns, raw_window[-1]))
        actual_cpu = raw_values.get("cpu_usage", 0.0)
        actual_memory = raw_values.get("memory_usage", 0.0)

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

        forecast_danger = (predicted_cpu > cpu_threshold) or (predicted_memory > memory_threshold)
        threshold_danger = (actual_cpu > cpu_threshold) or (actual_memory > memory_threshold)
        is_predicted_danger = forecast_danger or threshold_danger

        if forecast_danger and threshold_danger:
            trigger = "BOTH"
        elif forecast_danger:
            trigger = "FORECAST"
        elif threshold_danger:
            trigger = "THRESHOLD"
        else:
            trigger = None

        if DEBUG_LOGGING:
            print(f"[DEBUG] {pod_name} | Raw last: CPU={actual_cpu:.4f} MEM={actual_memory:,.0f} "
                  f"| Forecast: CPU={predicted_cpu:.4f} MEM={predicted_memory:,.0f} "
                  f"| Thresholds: CPU={cpu_threshold:.4f} MEM={memory_threshold:,.0f} "
                  f"| Trigger: {trigger}")

        # Severity ratio: how far over ITS OWN threshold the WORSE of
        # (forecast, actual) is. Used by orchestrator_predictive.py for
        # informative logging.
        cpu_ratio = max(predicted_cpu, actual_cpu) / cpu_threshold if cpu_threshold else 0
        mem_ratio = max(predicted_memory, actual_memory) / memory_threshold if memory_threshold else 0
        severity_ratio = round(float(max(cpu_ratio, mem_ratio)), 4)

        reasons = []
        if predicted_cpu > cpu_threshold or actual_cpu > cpu_threshold:
            limit_note = f"/{cpu_limit:.2f} limit" if cpu_limit is not None else " (fallback threshold)"
            reasons.append(f"CPU forecast={predicted_cpu:.2f} actual={actual_cpu:.2f}{limit_note}")
        if predicted_memory > memory_threshold or actual_memory > memory_threshold:
            limit_note = f"/{memory_limit:,.0f} limit" if memory_limit is not None else " (fallback threshold)"
            reasons.append(f"MEM forecast={predicted_memory:,.0f} actual={actual_memory:,.0f}{limit_note}")

        status_icon = {"FORECAST": "🔮", "THRESHOLD": "🚨", "BOTH": "🔮🚨"}.get(trigger, "✅")
        status_label = f"PREDICTED DANGER [{trigger}]" if trigger else "Normal trend"

        results.append({
            "pod": pod_name,
            "predicted_cpu": round(float(predicted_cpu), 4),
            "predicted_memory": round(float(predicted_memory), 2),
            "actual_cpu": round(float(actual_cpu), 4),
            "actual_memory": round(float(actual_memory), 2),
            "is_predicted_danger": is_predicted_danger,
            "trigger": trigger,
            "severity_ratio": severity_ratio,
            "status": (
                f"{status_icon} {status_label} ({', '.join(reasons)})"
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
            warnings.append((r["pod"], r["trigger"]))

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
        for pod, trigger in warnings:
            print(f"   → {pod} [{trigger}]")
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

    model, norm_info, feature_columns, window_size = load_model()
    if model is None:
        return

    while True:
        try:
            running_pods, pod_limits = get_running_pods_with_limits()
            windows, skipped = get_latest_windows(
                feature_columns, window_size, norm_info, running_pods
            )

            if windows:
                results = detect_predicted_danger(
                    model, norm_info, feature_columns, windows, pod_limits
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