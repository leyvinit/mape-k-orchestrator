# analyze/train.py
# This is the first part of the ANALYZE phase of MAPE-K.
#
# What this file does:
# 1. Reads the metrics_log.csv that collector.py created
# 2. Prepares the data for training
# 3. Trains a PyTorch autoencoder to learn what "normal" looks like
# 4. Saves the trained model to a file (analyze/model.pth)
#
# After running this file once, the model is saved and ready.
# We never need to run this again unless we want to retrain.

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
import pickle
import os

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

# Where our collected metrics are
METRICS_FILE = "monitor/metrics_log.csv"

# Where we save the trained model
MODEL_FILE = "analyze/model.pth"

# Where we save the scaler (we need it later for live data)
SCALER_FILE = "analyze/scaler.pkl"

# Training settings
EPOCHS = 50          # How many times we train on the full dataset
LEARNING_RATE = 0.001
BATCH_SIZE = 32

# ─────────────────────────────────────────────
# STEP 1: LOAD AND PREPARE DATA
# ─────────────────────────────────────────────

def load_and_prepare_data():
    """
    Reads the CSV file and converts it into a format
    that PyTorch can train on.

    The CSV has one row per metric per pod per timestamp.
    We need to reshape it so each row represents ONE pod
    at ONE timestamp with ALL its metrics as columns.

    Before:                        After:
    pod      | metric    | value   pod       | cpu  | memory | errors
    frontend | cpu_usage | 0.12    frontend  | 0.12 | 50MB   | 0.001
    frontend | memory    | 50MB    cartserv  | 0.08 | 40MB   | 0.000
    ...                            ...
    """
    print("[1/4] Loading data from CSV...")

    # Check if file exists
    if not os.path.exists(METRICS_FILE):
        print(f"ERROR: {METRICS_FILE} not found!")
        print("Please run collector.py first to generate data.")
        return None, None

    # Load the CSV
    df = pd.read_csv(METRICS_FILE)
    print(f"      Loaded {len(df)} rows, {df['pod'].nunique()} pods")

    # Exclude loadgenerator — it's the traffic generator, not a target
    # microservice the orchestrator would ever try to heal. Including its
    # metrics would just add irrelevant noise to what "normal" looks like
    # for the actual services. (train_lstm.py already excludes it this
    # same way; train.py never did, likely just predating that decision.)
    before_count = df["pod"].nunique()
    df = df[~df["pod"].str.contains("loadgenerator", case=False)]
    after_count = df["pod"].nunique()
    if before_count != after_count:
        print(f"      Excluded loadgenerator pod(s): {before_count - after_count} removed "
              f"({after_count} pods remaining)")

    # Pivot: rows = (timestamp, pod), columns = metrics
    print("[2/4] Reshaping data...")
    df_pivot = df.pivot_table(
        index=["timestamp", "pod"],
        columns="metric",
        values="value",
        aggfunc="mean"
    ).reset_index()

    # Drop timestamp and pod columns — we only want numbers
    feature_columns = ["cpu_usage", "memory_usage", "http_errors", "http_requests"]

    # Keep only columns that exist
    feature_columns = [c for c in feature_columns if c in df_pivot.columns]
    X = df_pivot[feature_columns].fillna(0).values

    print(f"      Data shape: {X.shape} ({X.shape[0]} samples, {X.shape[1]} features)")

    # Normalize: scale all values to be between 0 and 1
    # This helps the neural network train faster and more stably
    print("[3/4] Normalizing data...")
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # Save the scaler — we need it later to normalize live data
    with open(SCALER_FILE, "wb") as f:
        pickle.dump(scaler, f)
    print(f"      Scaler saved to {SCALER_FILE}")

    # Convert to PyTorch tensor
    X_tensor = torch.FloatTensor(X_scaled)

    return X_tensor, feature_columns


# ─────────────────────────────────────────────
# STEP 2: DEFINE THE AUTOENCODER
# ─────────────────────────────────────────────

class Autoencoder(nn.Module):
    """
    A simple autoencoder neural network.

    It has two parts:
    - Encoder: compresses 4 numbers down to 2 numbers (finds patterns)
    - Decoder: tries to reconstruct the original 4 numbers from 2

    If the reconstruction is bad → the input was abnormal.

    Architecture:
    Input(4) → Encoder → Bottleneck(2) → Decoder → Output(4)
    """

    def __init__(self, input_size):
        super(Autoencoder, self).__init__()

        # Encoder: compress input down to a small bottleneck
        self.encoder = nn.Sequential(
            nn.Linear(input_size, 8),  # 4 → 8 neurons
            nn.ReLU(),                  # activation function
            nn.Linear(8, 4),           # 8 → 4 neurons
            nn.ReLU(),
            nn.Linear(4, 2)            # 4 → 2 neurons (bottleneck)
        )

        # Decoder: try to reconstruct the original input
        self.decoder = nn.Sequential(
            nn.Linear(2, 4),           # 2 → 4 neurons
            nn.ReLU(),
            nn.Linear(4, 8),           # 4 → 8 neurons
            nn.ReLU(),
            nn.Linear(8, input_size),  # 8 → back to original size
            nn.Sigmoid()               # output between 0 and 1
        )

    def forward(self, x):
        # Compress then reconstruct
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


# ─────────────────────────────────────────────
# STEP 3: TRAIN THE MODEL
# ─────────────────────────────────────────────

def train_model(X_tensor, input_size):
    """
    Trains the autoencoder on normal metric data.

    During training:
    - We feed normal metrics into the model
    - It tries to reconstruct them
    - We measure how wrong it was (loss)
    - We adjust the model weights to reduce the loss
    - We repeat this EPOCHS times
    """
    print(f"[4/4] Training autoencoder for {EPOCHS} epochs...")

    # Create the model
    model = Autoencoder(input_size)

    # Loss function: measures reconstruction error
    # MSE = Mean Squared Error = average of (predicted - actual)²
    criterion = nn.MSELoss()

    # Optimizer: adjusts model weights to reduce loss
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Create data loader for batching
    dataset = torch.utils.data.TensorDataset(X_tensor, X_tensor)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True
    )

    # Training loop
    for epoch in range(EPOCHS):
        total_loss = 0

        for batch_input, batch_target in loader:
            # Forward pass: feed data through model
            output = model(batch_input)

            # Calculate how wrong the reconstruction was
            loss = criterion(output, batch_target)

            # Backward pass: adjust weights to reduce loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # Print progress every 10 epochs
        if (epoch + 1) % 10 == 0:
            avg_loss = total_loss / len(loader)
            print(f"      Epoch {epoch+1}/{EPOCHS} - Loss: {avg_loss:.6f}")

    return model


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 50)
    print("MAPE-K Analyzer - Training Autoencoder")
    print("=" * 50)

    # Load and prepare data
    X_tensor, feature_columns = load_and_prepare_data()

    if X_tensor is None:
        exit(1)

    # Train the model
    input_size = X_tensor.shape[1]
    model = train_model(X_tensor, input_size)

    # Save the trained model
    torch.save({
        "model_state": model.state_dict(),
        "input_size": input_size,
        "feature_columns": feature_columns
    }, MODEL_FILE)

    print(f"\n✅ Model saved to {MODEL_FILE}")
    print("You can now run detector.py to detect anomalies!")
    print("=" * 50)