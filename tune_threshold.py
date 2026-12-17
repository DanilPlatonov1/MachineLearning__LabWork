import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from mlproject.config import load_config, paths
from mlproject import data as data_mod

cfg = load_config()
p = paths(cfg)
splits = data_mod.load_splits(cfg, p)
model = joblib.load(Path(p["models"]) / "model.joblib")

# --- 1. Подбор порога на VAL ---
val = splits["val"]
X_val, y_val = data_mod.xy(val, cfg)
proba_val = model.predict_proba(X_val)[:, 1]

cost_fn, cost_fp = 10_000, 500
thresholds = np.linspace(0.01, 0.95, 95)
costs = [
    ((proba_val >= t) == 0)[y_val == 1].sum() * cost_fn +
    ((proba_val >= t) == 1)[y_val == 0].sum() * cost_fp
    for t in thresholds
]
best_idx = int(np.argmin(costs))
best_t = thresholds[best_idx]

print(f"=== VAL ===")
print(f"Строк: {len(y_val)}, мошенничеств: {y_val.sum()}")
print(f"Оптимальный порог: {best_t:.2f}")
print(f"Издержки: {costs[best_idx]:,.0f} руб.")
print(f"FN: {((proba_val >= best_t) == 0)[y_val == 1].sum()}")
print(f"FP: {((proba_val >= best_t) == 1)[y_val == 0].sum()}")

# --- 2. Издержки на TEST с этим порогом ---
test = splits["test"]
X_test, y_test = data_mod.xy(test, cfg)
proba_test = model.predict_proba(X_test)[:, 1]

pred_test = (proba_test >= best_t).astype(int)
fn_test = ((pred_test == 0) & (y_test == 1)).sum()
fp_test = ((pred_test == 1) & (y_test == 0)).sum()
cost_test = fn_test * cost_fn + fp_test * cost_fp

print(f"\n=== TEST ===")
print(f"Строк: {len(y_test)}, мошенничеств: {y_test.sum()}")
print(f"Порог: {best_t:.2f}")
print(f"FN: {fn_test}, FP: {fp_test}")
print(f"Издержки: {cost_test:,.0f} руб.")