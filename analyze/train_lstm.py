# analyze/train_lstm.py
# This is the PREDICTIVE extension of the ANALYZE phase of MAPE-K.
#
# What this file does:
# 1. Reads the same metrics_log.csv that train.py (autoencoder) uses
# 2. Reshapes it the same way (pivot: rows = timestamp+pod, cols = metrics)
# 3. Normalizes each pod's metrics against ITS KUBERNETES RESOURCE LIMIT
#    (0 = idle, 1.0 = at the configured limit)
# 4. Builds sliding windows of past readings -> next reading, per pod
# 5. Trains ONE shared LSTM on the pooled, limit-normalized windows
# 6. Saves the trained model + the limits used, so inference matches
#
# WHY LIMIT-BASED NORMALIZATION (changed from per-pod MinMaxScaler):
#   The original approach fitted each pod's scaler to its OBSERVED
#   min/max history. That worked for detecting relative anomalies, but
#   had a fatal blind spot for this project's actual goal: when a pod
#   genuinely spiked far outside its historical range, normalization
#   mapped it to a value far outside [0,1] — wildly out-of-distribution
#   for the model — and the LSTM collapsed back toward its learned
#   baseline instead of extrapolating.
#
#   Observed live: redis-cart's memory ramped 14MB -> 241MB (real,
#   confirmed in metrics_log.csv), but the LSTM kept forecasting ~12MB
#   the entire time, because its scaler was fitted on an 11-15MB range.
#   The signal was destroyed by normalization before the model saw it.
#
#   Normalizing against the Kubernetes LIMIT instead keeps extreme
#   values in range (241MB / 268MB limit = 0.90) AND makes the
#   normalized value directly meaningful: 0.8 literally means "80% of
#   capacity", so danger thresholds become natural constants in the
#   model's own units.
#
# Difference from train.py (autoencoder):
#   train.py learns what a SINGLE reading looks like when normal.
#   train_lstm.py learns what the NEXT reading should look like,
#   given the recent trend — so it can flag a pod heading toward
#   danger BEFORE it actually crosses a threshold.
#
# After running this file once, the model is saved and ready.
# We never need to run this again unless we want to retrain.

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, random_split
import pickle
import os
import re
from kubernetes import client, config

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

# Where our collected metrics are (same file train.py reads)
METRICS_FILE = "monitor/metrics_log.csv"

# Where we save the trained model
MODEL_FILE = "analyze/lstm_model.pth"

# Where we save the normalization info (limits per service + fallbacks)
SCALERS_FILE = "analyze/lstm_scalers.pkl"

# Same feature columns as train.py, so both models see the same metrics
FEATURE_COLUMNS = ["cpu_usage", "memory_usage", "http_errors", "http_requests"]

NAMESPACE = "default"

# How many past readings the LSTM looks at before predicting the next one.
# At CYCLE_INTERVAL=10s, WINDOW_SIZE=12 = last 2 minutes of history.
WINDOW_SIZE = 12

# A pod needs at least this many readings before we build windows for it.
# Pods with too little history (e.g. just-created replacements) are skipped.
MIN_READINGS_PER_POD = WINDOW_SIZE + 10

# Model settings
HIDDEN_SIZE = 32
NUM_LAYERS = 2

# Training settings (same names/values as train.py where they overlap)
EPOCHS = 50
LEARNING_RATE = 0.001
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2


# ─────────────────────────────────────────────
# KUBERNETES RESOURCE LIMITS
# ─────────────────────────────────────────────

def service_name_from_pod(pod_name):
    """
    Strips Kubernetes' generated suffixes to get the stable SERVICE name.
      'redis-cart-6899b65948-kfg57'  -> 'redis-cart'
      'adservice-5f7c6d967f-95d22'   -> 'adservice'

    This matters because pod names change on EVERY restart. Keying
    limits by full pod name would mean every restarted pod loses its
    limit and silently falls back to observed-max scaling — exactly
    the failure mode this whole change exists to fix.
    """
    # Deployment pods are named <service>-<replicaset-hash>-<pod-id>
    parts = pod_name.split("-")
    if len(parts) >= 3:
        return "-".join(parts[:-2])
    return pod_name


def parse_cpu_quantity(cpu_str):
    """'300m' -> 0.3 cores; '1' -> 1.0 cores; None if unset."""
    if not cpu_str:
        return None
    if cpu_str.endswith("m"):
        return float(cpu_str[:-1]) / 1000.0
    return float(cpu_str)


def parse_memory_quantity(mem_str):
    """'300Mi' -> 314572800.0 bytes; '1Gi' -> 1073741824.0; None if unset."""
    if not mem_str:
        return None
    binary_units = {"Ki": 1024, "Mi": 1024**2, "Gi": 1024**3, "Ti": 1024**4}
    decimal_units = {"K": 1000, "M": 1000**2, "G": 1000**3, "T": 1000**4}
    for suffix, mult in binary_units.items():
        if mem_str.endswith(suffix):
            return float(mem_str[:-len(suffix)]) * mult
    for suffix, mult in decimal_units.items():
        if mem_str.endswith(suffix):
            return float(mem_str[:-len(suffix)]) * mult
    return float(mem_str)


def fetch_service_limits():
    """
    Queries Kubernetes once and returns limits keyed by SERVICE name:
      { 'redis-cart': {'cpu_usage': 0.125, 'memory_usage': 268435456.0}, ... }

    Returns an empty dict if Kubernetes is unreachable — callers then
    fall back to observed-max scaling for every pod (and say so).
    """
    try:
        config.load_kube_config()
        core_api = client.CoreV1Api()
        pods = core_api.list_namespaced_pod(namespace=NAMESPACE)
    except Exception as e:
        print(f"      WARNING: could not reach Kubernetes ({e})")
        print(f"      Falling back to observed-max scaling for ALL pods.")
        return {}

    limits = {}
    for pod in pods.items:
        if not pod.spec.containers:
            continue
        svc = service_name_from_pod(pod.metadata.name)
        if svc in limits:
            continue
        res = pod.spec.containers[0].resources.limits or {}
        cpu = parse_cpu_quantity(res.get("cpu"))
        mem = parse_memory_quantity(res.get("memory"))
        limits[svc] = {"cpu_usage": cpu, "memory_usage": mem}

    return limits


# ─────────────────────────────────────────────
# STEP 1: LOAD AND PREPARE DATA
# ─────────────────────────────────────────────

def load_and_prepare_data():
    """
    Reads the CSV file and converts it into per-pod time series,
    normalized against each pod's KUBERNETES RESOURCE LIMIT.

    Same pivot as train.py:
    Before:                        After:
    pod      | metric    | value   pod       | cpu  | memory | errors
    frontend | cpu_usage | 0.12    frontend  | 0.12 | 50MB   | 0.001
    frontend | memory    | 50MB    cartserv  | 0.08 | 40MB   | 0.000
    ...                            ...

    Then, instead of train.py's single global scaler OR the previous
    per-pod observed-min/max scaler, each pod's values are divided by
    its configured Kubernetes limit, so 1.0 == "at the limit". See the
    module docstring for why observed-range scaling failed here.

    Pods whose service has no configured limit fall back to
    observed-max scaling (value / max observed), which preserves the
    old behaviour for them rather than dropping them entirely.
    """
    print("[1/5] Loading data from CSV...")

    if not os.path.exists(METRICS_FILE):
        print(f"ERROR: {METRICS_FILE} not found!")
        print("Please run collector.py first to generate data.")
        return None, None, None, None

    df = pd.read_csv(METRICS_FILE)
    print(f"      Loaded {len(df)} rows, {df['pod'].nunique()} pods")

    print("[2/5] Reshaping data...")
    df_pivot = df.pivot_table(
        index=["timestamp", "pod"],
        columns="metric",
        values="value",
        aggfunc="mean"
    ).reset_index()

    # Keep only feature columns that actually exist in this data
    feature_columns = [c for c in FEATURE_COLUMNS if c in df_pivot.columns]
    df_pivot[feature_columns] = df_pivot[feature_columns].fillna(0)

    # Exclude loadgenerator — it's the traffic generator, not a target
    # microservice the orchestrator would ever try to heal. Including its
    # metrics would just add irrelevant forecasting noise.
    before_count = df_pivot["pod"].nunique()
    df_pivot = df_pivot[~df_pivot["pod"].str.contains("loadgenerator", case=False)]
    after_count = df_pivot["pod"].nunique()
    if before_count != after_count:
        print(f"      Excluded loadgenerator pod(s): {before_count - after_count} removed "
              f"({after_count} pods remaining)")

    # Sort so each pod's readings are in time order before windowing
    df_pivot = df_pivot.sort_values(["pod", "timestamp"]).reset_index(drop=True)

    print(f"      Features used: {feature_columns}")

    # ─── Limit-based normalization + sliding windows ───
    print("[3/5] Normalizing against Kubernetes limits and building windows...")

    service_limits = fetch_service_limits()
    if service_limits:
        print(f"      Fetched limits for {len(service_limits)} service(s) from Kubernetes")

    all_X, all_y = [], []
    norm_info = {}          # service_name -> {feature: {'divisor': float, 'source': str}}
    skipped_pods = []
    fallback_services = set()

    for pod_name, group in df_pivot.groupby("pod"):
        values = group[feature_columns].values

        if len(values) < MIN_READINGS_PER_POD:
            skipped_pods.append((pod_name, len(values)))
            continue

        svc = service_name_from_pod(pod_name)
        limits = service_limits.get(svc, {})

        # Build a divisor per feature: the K8s limit if we have one,
        # otherwise this pod's observed max (old behaviour, flagged).
        divisors = []
        feature_info = {}
        for idx, feat in enumerate(feature_columns):
            limit = limits.get(feat)
            if limit and limit > 0:
                divisor = float(limit)
                source = "k8s_limit"
            else:
                observed_max = float(values[:, idx].max())
                divisor = observed_max if observed_max > 0 else 1.0
                source = "observed_max"
                fallback_services.add(f"{svc}/{feat}")
            divisors.append(divisor)
            feature_info[feat] = {"divisor": divisor, "source": source}

        # Keep the FIRST info recorded per service (all incarnations of
        # the same service share limits, so they normalize identically).
        norm_info.setdefault(svc, feature_info)

        normalized = values / np.array(divisors, dtype=np.float64)

        for i in range(len(normalized) - WINDOW_SIZE):
            window = normalized[i: i + WINDOW_SIZE]
            target = normalized[i + WINDOW_SIZE]
            all_X.append(window)
            all_y.append(target)

    if skipped_pods:
        print(f"      Skipped {len(skipped_pods)} pod(s) with < {MIN_READINGS_PER_POD} readings:")
        for name, count in skipped_pods:
            print(f"        - {name}: only {count} readings")

    if fallback_services:
        print(f"      NOTE: no K8s limit found for {len(fallback_services)} service/metric "
              f"pair(s) — using observed-max scaling for these:")
        for item in sorted(fallback_services):
            print(f"        - {item}")

    X = np.array(all_X, dtype=np.float32)
    y = np.array(all_y, dtype=np.float32)

    print(f"      Built {len(X)} windows from {len(norm_info)} service(s) "
          f"(window size = {WINDOW_SIZE})")

    # Report the normalized range actually seen, so it's obvious whether
    # the data now spans a useful portion of [0,1] rather than hugging 0.
    if len(X) > 0:
        for idx, feat in enumerate(feature_columns):
            col = X[:, :, idx]
            print(f"      {feat}: normalized range {col.min():.3f} - {col.max():.3f} "
                  f"(mean {col.mean():.3f})")

    # Save the normalization info — inference MUST use the same divisors,
    # or the same raw value would map to a different normalized value
    # than the model learned, silently corrupting predictions.
    with open(SCALERS_FILE, "wb") as f:
        pickle.dump(norm_info, f)
    print(f"      Normalization info (K8s-limit-based) saved to {SCALERS_FILE}")

    X_tensor = torch.FloatTensor(X)
    y_tensor = torch.FloatTensor(y)

    return X_tensor, y_tensor, feature_columns, norm_info


# ─────────────────────────────────────────────
# STEP 2: DEFINE THE LSTM
# ─────────────────────────────────────────────

class MetricLSTM(nn.Module):
    """
    A simple LSTM forecaster.

    Given the last WINDOW_SIZE readings of a pod (already normalized
    against that pod's own baseline), it predicts what the NEXT
    reading should look like.

    If the pod's real next reading deviates far from the prediction,
    that's a sign something is about to go wrong — before a fixed
    threshold like CPU > 85% would have caught it.

    Architecture:
    Input(window_size, num_features) → LSTM → last hidden state → Linear → Output(num_features)
    """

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
        # x: (batch, window_size, num_features)
        lstm_out, _ = self.lstm(x)
        last_step = lstm_out[:, -1, :]      # final timestep's hidden state
        prediction = self.output_layer(last_step)
        return prediction


# ─────────────────────────────────────────────
# STEP 3: TRAIN THE MODEL
# ─────────────────────────────────────────────

def train_model(X_tensor, y_tensor, num_features):
    """
    Trains the LSTM to predict each pod's next reading from its
    recent window of readings.

    Same loop structure as train.py's train_model(), with a
    validation split added so we can tell if the model is actually
    learning to forecast, not just memorizing.
    """
    print(f"[4/5] Training LSTM for {EPOCHS} epochs...")

    model = MetricLSTM(num_features, HIDDEN_SIZE, NUM_LAYERS)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    dataset = TensorDataset(X_tensor, y_tensor)
    val_size = int(len(dataset) * VALIDATION_SPLIT)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    for epoch in range(EPOCHS):
        model.train()
        total_train_loss = 0

        for batch_input, batch_target in train_loader:
            output = model(batch_input)
            loss = criterion(output, batch_target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()

        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for batch_input, batch_target in val_loader:
                output = model(batch_input)
                loss = criterion(output, batch_target)
                total_val_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            avg_train_loss = total_train_loss / len(train_loader)
            avg_val_loss = total_val_loss / max(len(val_loader), 1)
            print(f"      Epoch {epoch+1}/{EPOCHS} - "
                  f"Train Loss: {avg_train_loss:.6f} - Val Loss: {avg_val_loss:.6f}")

    return model


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 50)
    print("MAPE-K Analyzer - Training LSTM (Predictive)")
    print("=" * 50)

    X_tensor, y_tensor, feature_columns, norm_info = load_and_prepare_data()

    if X_tensor is None:
        exit(1)

    if len(X_tensor) == 0:
        print("ERROR: No training windows were built.")
        print("Either the CSV has too few readings per pod, or WINDOW_SIZE")
        print("is too large for your data. Let the collector run longer,")
        print("or lower WINDOW_SIZE.")
        exit(1)

    num_features = X_tensor.shape[2]
    model = train_model(X_tensor, y_tensor, num_features)

    print("[5/5] Saving model...")
    torch.save({
        "model_state": model.state_dict(),
        "num_features": num_features,
        "feature_columns": feature_columns,
        "window_size": WINDOW_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        # Embedded so detector_lstm.py can compare against LIVE-queried
        # limits at inference time and warn if they've drifted, rather
        # than silently normalizing with mismatched divisors.
        "norm_info": norm_info,
    }, MODEL_FILE)

    print(f"\n✅ Model saved to {MODEL_FILE}")
    print(f"✅ Normalization info saved to {SCALERS_FILE}")
    print("You can now build detector_lstm.py to forecast live data!")
    print("=" * 50)