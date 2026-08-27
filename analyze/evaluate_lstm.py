# analyze/evaluate_lstm.py
# Sanity-checks train_lstm.py's results two ways:
#
# 1. Prints the actual `metric` values found in metrics_log.csv, so we can
#    confirm whether http_errors / http_requests were ever collected, or
#    whether cpu_usage + memory_usage is genuinely the full available
#    feature set (train_lstm.py silently drops any FEATURE_COLUMNS entry
#    that doesn't exist in the data, which is easy to miss).
#
# 2. Compares the trained LSTM against a "naive persistence" baseline —
#    literally predicting that the next reading equals the last reading
#    in the window. This is the standard sanity check for any forecasting
#    model: if the LSTM doesn't clearly beat naive persistence, it isn't
#    actually learning meaningful trend behavior yet, no matter how low
#    its raw loss number looks in isolation.
#
# Both comparisons use the EXACT SAME validation windows train_lstm.py
# scored itself on (same data pipeline, same WINDOW_SIZE, same
# RANDOM_SEED train/val split), so the comparison is apples-to-apples.
#
# USAGE:
#   python analyze/evaluate_lstm.py

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, random_split

# Reuse train_lstm.py's own data pipeline and model class directly,
# so this evaluation can never drift out of sync with how the model
# was actually trained.
from train_lstm import (
    load_and_prepare_data,
    MetricLSTM,
    METRICS_FILE,
    MODEL_FILE,
    HIDDEN_SIZE,
    NUM_LAYERS,
    VALIDATION_SPLIT,
)

# train_lstm.py's train_model() hardcodes torch.manual_seed(42) inline
# rather than exporting it as a named constant — defined locally here
# to match. If you ever change the seed in train_lstm.py, update it here
# too so this script keeps reproducing the same train/val split.
RANDOM_SEED = 42


def show_raw_metric_names():
    print("=" * 55)
    print("STEP A — Checking actual metric names in the CSV")
    print("=" * 55)
    df = pd.read_csv(METRICS_FILE)
    unique_metrics = sorted(df["metric"].unique())
    print(f"Metric names found in {METRICS_FILE}:")
    for m in unique_metrics:
        print(f"  - {m}")
    print()
    return unique_metrics


def evaluate_against_naive_baseline():
    print("=" * 55)
    print("STEP B — LSTM vs. Naive Persistence Baseline")
    print("=" * 55)

    print("Rebuilding the same windows train_lstm.py trained on...")
    X_tensor, y_tensor, feature_columns, norm_info = load_and_prepare_data()

    if X_tensor is None or len(X_tensor) == 0:
        print("ERROR: Could not rebuild training data. Run train_lstm.py first.")
        return

    print(f"Feature columns actually used: {feature_columns}\n")

    # Reproduce the EXACT SAME train/val split train_lstm.py used,
    # so we're scoring both the model and the baseline on the same
    # held-out windows it was validated on during training.
    torch.manual_seed(RANDOM_SEED)
    dataset = TensorDataset(X_tensor, y_tensor)
    val_size = int(len(dataset) * VALIDATION_SPLIT)
    train_size = len(dataset) - val_size
    _, val_ds = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(RANDOM_SEED),
    )

    val_X = torch.stack([val_ds[i][0] for i in range(len(val_ds))])
    val_y = torch.stack([val_ds[i][1] for i in range(len(val_ds))])
    print(f"Validation windows: {len(val_ds)}\n")

    criterion = nn.MSELoss()

    # ─── Naive persistence baseline ───
    # "Predict" that the next reading equals the pod's most recent
    # reading in the window (the last timestep). No learning involved —
    # this is the bar any real forecasting model needs to clear.
    naive_predictions = val_X[:, -1, :]  # last timestep of each window
    naive_mse = criterion(naive_predictions, val_y).item()

    # ─── Trained LSTM ───
    num_features = X_tensor.shape[2]
    model = MetricLSTM(num_features, HIDDEN_SIZE, NUM_LAYERS)
    checkpoint = torch.load(MODEL_FILE, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    with torch.no_grad():
        lstm_predictions = model(val_X)
        lstm_mse = criterion(lstm_predictions, val_y).item()

    # ─── Results ───
    print("-" * 55)
    print(f"{'Method':<30}{'MSE':>15}")
    print("-" * 55)
    print(f"{'Naive persistence (baseline)':<30}{naive_mse:>15.6f}")
    print(f"{'Trained LSTM':<30}{lstm_mse:>15.6f}")
    print("-" * 55)

    if lstm_mse < naive_mse:
        improvement = (1 - lstm_mse / naive_mse) * 100
        print(f"\n✅ LSTM beats naive persistence by {improvement:.1f}%")
        print("   The model is learning real trend/forecasting behavior,")
        print("   not just copying the last reading forward.")
    else:
        worse_by = (lstm_mse / naive_mse - 1) * 100
        print(f"\n⚠️  LSTM is {worse_by:.1f}% WORSE than naive persistence.")
        print("   This means the model isn't adding forecasting value yet.")
        print("   Possible causes: not enough training data/epochs, window")
        print("   size mismatched to how fast metrics actually change, or")
        print("   the signal is dominated by noise the LSTM can't learn from.")


if __name__ == "__main__":
    show_raw_metric_names()
    evaluate_against_naive_baseline()