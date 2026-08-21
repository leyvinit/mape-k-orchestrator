# analyze/train_lstm.py
# This is the PREDICTIVE extension of the ANALYZE phase of MAPE-K.
#
# What this file does:
# 1. Reads the same metrics_log.csv that train.py (autoencoder) uses
# 2. Reshapes it the same way (pivot: rows = timestamp+pod, cols = metrics)
# 3. Normalizes EACH POD AGAINST ITS OWN BASELINE (not a shared scaler),
#    so the model learns "is this pod trending unusually FOR ITSELF"
# 4. Builds sliding windows of past readings -> next reading, per pod
# 5. Trains ONE shared LSTM on the pooled, per-pod-normalized windows
# 6. Saves the trained model + per-pod scalers to files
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
from sklearn.preprocessing import MinMaxScaler
import pickle
import os

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

# Where our collected metrics are (same file train.py reads)
METRICS_FILE = "monitor/metrics_log.csv"

# Where we save the trained model
MODEL_FILE = "analyze/lstm_model.pth"

# Where we save the per-pod scalers (one MinMaxScaler per pod, not one global)
SCALERS_FILE = "analyze/lstm_scalers.pkl"

# Same feature columns as train.py, so both models see the same metrics
FEATURE_COLUMNS = ["cpu_usage", "memory_usage", "http_errors", "http_requests"]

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
# STEP 1: LOAD AND PREPARE DATA
# ─────────────────────────────────────────────

def load_and_prepare_data():
    """
    Reads the CSV file and converts it into per-pod time series,
    each normalized against its OWN min/max range.

    Same pivot as train.py:
    Before:                        After:
    pod      | metric    | value   pod       | cpu  | memory | errors
    frontend | cpu_usage | 0.12    frontend  | 0.12 | 50MB   | 0.001
    frontend | memory    | 50MB    cartserv  | 0.08 | 40MB   | 0.000
    ...                            ...

    Then, unlike train.py (one global scaler), we normalize EACH
    pod separately, because a pod's own normal range is what matters
    for forecasting its next value — not how it compares to other pods.
    """
    print("[1/5] Loading data from CSV...")

    if not os.path.exists(METRICS_FILE):
        print(f"ERROR: {METRICS_FILE} not found!")
        print("Please run collector.py first to generate data.")
        return None, None, None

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

    # ─── Per-pod normalization + sliding windows ───
    print("[3/5] Normalizing per pod and building sliding windows...")

    all_X, all_y = [], []
    scalers = {}
    skipped_pods = []

    for pod_name, group in df_pivot.groupby("pod"):
        values = group[feature_columns].values

        if len(values) < MIN_READINGS_PER_POD:
            skipped_pods.append((pod_name, len(values)))
            continue

        scaler = MinMaxScaler()
        normalized = scaler.fit_transform(values)
        scalers[pod_name] = scaler

        for i in range(len(normalized) - WINDOW_SIZE):
            window = normalized[i: i + WINDOW_SIZE]
            target = normalized[i + WINDOW_SIZE]
            all_X.append(window)
            all_y.append(target)

    if skipped_pods:
        print(f"      Skipped {len(skipped_pods)} pod(s) with < {MIN_READINGS_PER_POD} readings:")
        for name, count in skipped_pods:
            print(f"        - {name}: only {count} readings")

    X = np.array(all_X, dtype=np.float32)
    y = np.array(all_y, dtype=np.float32)

    print(f"      Built {len(X)} windows from {len(scalers)} pods "
          f"(window size = {WINDOW_SIZE})")

    # Save the per-pod scalers — we need them later for live data
    with open(SCALERS_FILE, "wb") as f:
        pickle.dump(scalers, f)
    print(f"      Per-pod scalers saved to {SCALERS_FILE}")

    X_tensor = torch.FloatTensor(X)
    y_tensor = torch.FloatTensor(y)

    return X_tensor, y_tensor, feature_columns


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

    X_tensor, y_tensor, feature_columns = load_and_prepare_data()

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
        "num_layers": NUM_LAYERS
    }, MODEL_FILE)

    print(f"\n✅ Model saved to {MODEL_FILE}")
    print(f"✅ Per-pod scalers saved to {SCALERS_FILE}")
    print("You can now build detector_lstm.py to forecast live data!")
    print("=" * 50)