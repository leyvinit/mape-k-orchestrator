# analyze/detector.py
# This is the second part of the ANALYZE phase of MAPE-K.
#
# What this file does:
# 1. Loads the trained autoencoder model
# 2. Connects to the metric collector
# 3. Feeds live metrics into the model every 10 seconds
# 4. Calculates reconstruction error for each pod
# 5. If error is above threshold → fires an ALERT
#
# Think of this as the doctor who reads the nurse's
# notebook in real time and raises the alarm when
# something looks wrong.

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import pickle
import time
import os
from datetime import datetime

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

MODEL_FILE = "analyze/model.pth"
SCALER_FILE = "analyze/scaler.pkl"
METRICS_FILE = "monitor/metrics_log.csv"

# This is the key threshold:
# If reconstruction error > this number → anomaly detected
# We set it based on the training loss we saw (0.076)
# We use 3x the training loss as our threshold
ANOMALY_THRESHOLD = 0.15

# How often we check for anomalies (seconds)
CHECK_INTERVAL = 10

# ─────────────────────────────────────────────
# LOAD MODEL AND SCALER
# ─────────────────────────────────────────────

def load_model():
    """
    Loads the trained autoencoder and scaler from disk.
    These were saved by train.py.
    """
    if not os.path.exists(MODEL_FILE):
        print(f"ERROR: Model not found at {MODEL_FILE}")
        print("Please run train.py first!")
        return None, None, None

    if not os.path.exists(SCALER_FILE):
        print(f"ERROR: Scaler not found at {SCALER_FILE}")
        print("Please run train.py first!")
        return None, None, None

    # Load the checkpoint
    checkpoint = torch.load(MODEL_FILE, weights_only=False)
    input_size = checkpoint["input_size"]
    feature_columns = checkpoint["feature_columns"]

    # Recreate the model architecture
    # (must match exactly what we defined in train.py)
    class Autoencoder(nn.Module):
        def __init__(self, input_size):
            super(Autoencoder, self).__init__()
            self.encoder = nn.Sequential(
                nn.Linear(input_size, 8),
                nn.ReLU(),
                nn.Linear(8, 4),
                nn.ReLU(),
                nn.Linear(4, 2)
            )
            self.decoder = nn.Sequential(
                nn.Linear(2, 4),
                nn.ReLU(),
                nn.Linear(4, 8),
                nn.ReLU(),
                nn.Linear(8, input_size),
                nn.Sigmoid()
            )

        def forward(self, x):
            return self.decoder(self.encoder(x))

    # Load the trained weights into the model
    model = Autoencoder(input_size)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()  # Set to evaluation mode (not training mode)

    # Load the scaler
    with open(SCALER_FILE, "rb") as f:
        scaler = pickle.load(f)

    print(f"✅ Model loaded from {MODEL_FILE}")
    print(f"   Features: {feature_columns}")
    print(f"   Anomaly threshold: {ANOMALY_THRESHOLD}")

    return model, scaler, feature_columns


# ─────────────────────────────────────────────
# GET LATEST METRICS
# ─────────────────────────────────────────────

def get_latest_metrics(feature_columns):
    """
    Reads the most recent metrics from the CSV file.
    We take only the LAST timestamp's data — the most recent snapshot.

    Returns a DataFrame with one row per pod,
    columns = feature_columns (cpu, memory, errors, requests)
    """
    if not os.path.exists(METRICS_FILE):
        print(f"ERROR: {METRICS_FILE} not found!")
        return None

    # Load CSV
    df = pd.read_csv(METRICS_FILE)

    # Get the most recent timestamp only
    latest_timestamp = df["timestamp"].max()
    df_latest = df[df["timestamp"] == latest_timestamp]

    # Pivot to wide format (one row per pod)
    df_pivot = df_latest.pivot_table(
        index=["timestamp", "pod"],
        columns="metric",
        values="value",
        aggfunc="mean"
    ).reset_index()

    # Keep only the feature columns we trained on
    available = [c for c in feature_columns if c in df_pivot.columns]
    missing = [c for c in feature_columns if c not in df_pivot.columns]

    # Fill missing columns with 0
    for col in missing:
        df_pivot[col] = 0.0

    return df_pivot[["pod"] + feature_columns]


# ─────────────────────────────────────────────
# DETECT ANOMALIES
# ─────────────────────────────────────────────

def detect_anomalies(model, scaler, feature_columns, df_metrics):
    """
    Feeds the latest metrics through the autoencoder
    and calculates the reconstruction error for each pod.

    High error = anomaly detected.
    """
    results = []

    # Get the numeric values only
    X = df_metrics[feature_columns].fillna(0).values

    # Normalize using the same scaler from training
    X_scaled = scaler.transform(X)

    # Convert to tensor
    X_tensor = torch.FloatTensor(X_scaled)

    # Feed through model (no gradient calculation needed)
    with torch.no_grad():
        X_reconstructed = model(X_tensor)

    # Calculate reconstruction error for each pod
    # MSE = mean of (original - reconstructed)²
    errors = torch.mean(
        (X_tensor - X_reconstructed) ** 2,
        dim=1
    ).numpy()

    # Build results
    for i, pod in enumerate(df_metrics["pod"].values):
        error = float(errors[i])
        is_anomaly = error > ANOMALY_THRESHOLD

        results.append({
            "pod": pod,
            "reconstruction_error": round(error, 6),
            "is_anomaly": is_anomaly,
            "status": "⚠️  ANOMALY" if is_anomaly else "✅ Normal"
        })

    return results


# ─────────────────────────────────────────────
# PRINT RESULTS
# ─────────────────────────────────────────────

def print_results(results):
    """
    Prints a clean table of results for each pod.
    Highlights anomalies clearly.
    """
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Anomaly Detection Results:")
    print(f"{'Pod':<35} {'Error':>10} {'Status'}")
    print("-" * 60)

    anomalies = []
    for r in results:
        print(f"{r['pod']:<35} {r['reconstruction_error']:>10.6f}  {r['status']}")
        if r["is_anomaly"]:
            anomalies.append(r["pod"])

    print("-" * 60)

    if anomalies:
        print(f"\n🚨 ALERT: {len(anomalies)} anomalous pod(s) detected:")
        for pod in anomalies:
            print(f"   → {pod}")
    else:
        print("\n✅ All pods are operating normally.")


# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────

def run_detector():
    """
    Main loop — loads the model once, then checks
    for anomalies every CHECK_INTERVAL seconds forever.
    """
    print("=" * 60)
    print("MAPE-K Analyzer - Anomaly Detector Started")
    print(f"Threshold: {ANOMALY_THRESHOLD}")
    print(f"Check interval: {CHECK_INTERVAL} seconds")
    print("Press Ctrl+C to stop.")
    print("=" * 60)

    # Load model once at startup
    model, scaler, feature_columns = load_model()
    if model is None:
        return

    while True:
        try:
            # Get latest metrics from CSV
            df_metrics = get_latest_metrics(feature_columns)

            if df_metrics is not None and len(df_metrics) > 0:
                # Run anomaly detection
                results = detect_anomalies(
                    model, scaler, feature_columns, df_metrics
                )
                # Print results
                print_results(results)
            else:
                print("  [INFO] No metrics available yet.")

            time.sleep(CHECK_INTERVAL)

        except KeyboardInterrupt:
            print("\n[INFO] Detector stopped by user.")
            break


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    run_detector()