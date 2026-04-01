"""
╔══════════════════════════════════════════════════════╗
║  ML Model Benchmark — Train & Test Time Measure     ║
║  Run: python benchmark_timer.py                     ║
╚══════════════════════════════════════════════════════╝
"""
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import warnings
warnings.filterwarnings("ignore")

print("=" * 60)
print("  ML MODEL BENCHMARK — TRAIN & TEST TIME")
print("=" * 60)

# ── CONFIG ──────────────────────────────────────────────────
ROWS      = 10_000   # change this to test with different sizes
FEATURES  = 20
RANDOM_STATE = 42

print(f"\n  Dataset: {ROWS:,} rows × {FEATURES} features")
print(f"  Target:  Regression (continuous values)\n")

# ── GENERATE SYNTHETIC DATA ─────────────────────────────────
print("  Generating dataset...", end=" ", flush=True)
np.random.seed(RANDOM_STATE)
X = np.random.randn(ROWS, FEATURES)
# realistic target: mix of features + noise
weights = np.random.randn(FEATURES)
y = X @ weights + np.random.randn(ROWS) * 0.5
print("Done!")

# ── SPLIT ───────────────────────────────────────────────────
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE)
sc = StandardScaler()
X_tr_sc = sc.fit_transform(X_tr)
X_te_sc  = sc.transform(X_te)

print(f"\n  Train set: {len(X_tr):,} rows")
print(f"  Test set:  {len(X_te):,} rows")
print()

# ── MODELS CONFIG ───────────────────────────────────────────
models = {
    "XGBoost": XGBRegressor(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        tree_method="hist", random_state=RANDOM_STATE,
        verbosity=0, n_jobs=-1
    ),
    "LightGBM": LGBMRegressor(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, min_child_samples=20,
        verbose=-1, random_state=RANDOM_STATE, n_jobs=-1
    ),
    "RandomForest": RandomForestRegressor(
        n_estimators=100, max_depth=10,
        random_state=RANDOM_STATE, n_jobs=-1
    ),
}

# ── PYTORCH LSTM ─────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import TensorDataset, DataLoader

    class LSTMNet(nn.Module):
        def __init__(self, n_in):
            super().__init__()
            self.fc1   = nn.Linear(n_in, 128)
            self.bn1   = nn.BatchNorm1d(128)
            self.drop  = nn.Dropout(0.3)
            self.fc2   = nn.Linear(128, 64)
            self.fc3   = nn.Linear(64, 1)
        def forward(self, x):
            x = self.drop(self.bn1(F.relu(self.fc1(x))))
            x = F.relu(self.fc2(x))
            return self.fc3(x).squeeze(-1)

    TORCH_OK = True
    print("  PyTorch: available ✅")
except ImportError:
    TORCH_OK = False
    print("  PyTorch: not installed ⚠️  (skipping LSTM)")

print()

# ── BENCHMARK FUNCTION ───────────────────────────────────────
results = {}
BAR_WIDTH = 50

print("─" * 60)
print(f"  {'MODEL':<16} {'TRAIN TIME':>12} {'TEST TIME':>12} {'RMSE':>10}")
print("─" * 60)

for name, model in models.items():
    # TRAIN
    t0 = time.perf_counter()
    model.fit(X_tr_sc, y_tr)
    train_time = time.perf_counter() - t0

    # TEST / PREDICT
    t0 = time.perf_counter()
    preds = model.predict(X_te_sc)
    test_time = time.perf_counter() - t0

    rmse = float(np.sqrt(mean_squared_error(y_te, preds)))

    results[name] = {
        "train_sec":  train_time,
        "test_ms":    test_time * 1000,
        "test_per_k": (test_time / len(X_te)) * 1000 * 1000,  # ms per 1000 rows
        "rmse":       rmse
    }

    # format
    t_str = f"{train_time:.3f}s" if train_time >= 1 else f"{train_time*1000:.1f}ms"
    p_str = f"{test_time*1000:.2f}ms"
    print(f"  {name:<16} {t_str:>12} {p_str:>12} {rmse:>10.4f}")

# PYTORCH LSTM benchmark
if TORCH_OK:
    name = "LSTM (PyTorch)"
    X_tr_t = torch.FloatTensor(X_tr_sc)
    y_tr_t = torch.FloatTensor(y_tr.astype(np.float32))
    X_te_t = torch.FloatTensor(X_te_sc)

    model_lstm = LSTMNet(n_in=FEATURES)
    opt  = torch.optim.Adam(model_lstm.parameters(), lr=0.001)
    lf   = nn.MSELoss()
    ds   = TensorDataset(X_tr_t, y_tr_t)
    dl   = DataLoader(ds, batch_size=256, shuffle=True)

    t0 = time.perf_counter()
    model_lstm.train()
    for epoch in range(30):          # 30 epochs for benchmark (full=60)
        for xb, yb in dl:
            opt.zero_grad()
            loss = lf(model_lstm(xb), yb)
            loss.backward()
            opt.step()
    train_time = time.perf_counter() - t0

    model_lstm.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        preds_t = model_lstm(X_te_t).numpy()
    test_time = time.perf_counter() - t0

    rmse = float(np.sqrt(mean_squared_error(y_te, preds_t)))
    results[name] = {
        "train_sec":  train_time,
        "test_ms":    test_time * 1000,
        "test_per_k": (test_time / len(X_te)) * 1000 * 1000,
        "rmse":       rmse
    }
    t_str = f"{train_time:.3f}s"
    p_str = f"{test_time*1000:.2f}ms"
    print(f"  {name:<16} {t_str:>12} {p_str:>12} {rmse:>10.4f}")

print("─" * 60)

# ── SUMMARY ─────────────────────────────────────────────────
print("\n  SUMMARY\n")

# Fastest train
fastest_train = min(results, key=lambda k: results[k]["train_sec"])
slowest_train = max(results, key=lambda k: results[k]["train_sec"])
fastest_pred  = min(results, key=lambda k: results[k]["test_ms"])
best_rmse     = min(results, key=lambda k: results[k]["rmse"])

print(f"  Fastest train  : {fastest_train} ({results[fastest_train]['train_sec']:.3f}s)")
print(f"  Slowest train  : {slowest_train} ({results[slowest_train]['train_sec']:.3f}s)")
print(f"  Fastest predict: {fastest_pred} ({results[fastest_pred]['test_ms']:.2f}ms)")
print(f"  Best accuracy  : {best_rmse} (RMSE={results[best_rmse]['rmse']:.4f})")

# Speed ratio
if "XGBoost" in results and "LightGBM" in results:
    ratio = results["XGBoost"]["train_sec"] / results["LightGBM"]["train_sec"]
    print(f"\n  LightGBM is {ratio:.1f}× faster than XGBoost in training")
if "RandomForest" in results and "LightGBM" in results:
    ratio2 = results["RandomForest"]["train_sec"] / results["LightGBM"]["train_sec"]
    print(f"  LightGBM is {ratio2:.1f}× faster than RandomForest")

# ── VISUAL BAR CHART IN TERMINAL ────────────────────────────
print("\n  TRAIN TIME — Visual Bar Chart\n")
max_train = max(v["train_sec"] for v in results.values())
for name, r in results.items():
    bar_len = int((r["train_sec"] / max_train) * 35)
    bar = "█" * bar_len
    t = r["train_sec"]
    t_str = f"{t:.3f}s" if t >= 0.1 else f"{t*1000:.1f}ms"
    print(f"  {name:<18} {bar:<35} {t_str}")

print("\n  PREDICT TIME — Visual Bar Chart\n")
max_pred = max(v["test_ms"] for v in results.values())
for name, r in results.items():
    bar_len = int((r["test_ms"] / max_pred) * 35)
    bar = "█" * bar_len
    print(f"  {name:<18} {bar:<35} {r['test_ms']:.2f}ms")

# ── TEST WITH DIFFERENT DATASET SIZES ───────────────────────
print("\n" + "=" * 60)
print("  SCALING TEST — How time grows with data size")
print("=" * 60)
print(f"\n  {'ROWS':<10} {'XGB':>10} {'LGB':>10} {'RF':>10}")
print("  " + "-" * 45)

for test_rows in [1000, 5000, 10000, 25000, 50000]:
    Xt = np.random.randn(test_rows, FEATURES)
    yt = Xt @ weights + np.random.randn(test_rows) * 0.5
    Xtr, Xte, ytr, yte = train_test_split(Xt, yt, test_size=0.2)
    sc2 = StandardScaler()
    Xtr_sc = sc2.fit_transform(Xtr)

    row_times = {}
    for mname, cls in [
        ("XGB", XGBRegressor(n_estimators=100, verbosity=0, tree_method="hist", n_jobs=-1)),
        ("LGB", LGBMRegressor(n_estimators=100, verbose=-1, n_jobs=-1)),
        ("RF",  RandomForestRegressor(n_estimators=50, n_jobs=-1)),
    ]:
        t0 = time.perf_counter()
        cls.fit(Xtr_sc, ytr)
        row_times[mname] = time.perf_counter() - t0

    def ft(s):
        return f"{s:.2f}s" if s>=0.1 else f"{s*1000:.0f}ms"

    print(f"  {test_rows:<10,} {ft(row_times['XGB']):>10} {ft(row_times['LGB']):>10} {ft(row_times['RF']):>10}")

print("\n" + "=" * 60)
print("  Benchmark complete!")
print("=" * 60 + "\n")
