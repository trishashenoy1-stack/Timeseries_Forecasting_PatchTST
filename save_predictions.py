"""Save OT forecasts for 5 fixed test windows, for every model and horizon, in
original units (degrees), so they can be plotted later.

Writes (only these two files; no CSV is touched):
  results/predictions.npz         arrays, see KEYS below
  results/predictions_index.json  window indices, rows and timestamps

No model weights were saved earlier, so models are refit here:
  naive, seasonal_naive_24  no fitting, just rules
  ridge                     refit, alpha picked on validation (as run_all.py)
  dlinear, dlinear_revin    retrained with the same seed/settings as run_dlinear.py
  arima_112                 refit once on train OT (as run_arima.py)
Each refit is checked against the scores already in results/*.csv.

KEYS in predictions.npz (all OT only, in degrees; 5 windows = 5 rows):
  window_index     (5,)    test-window index i (forecast starts at row VAL_END + i)
  history          (5, 336)  the 336 hours fed to the model
  true_H{H}        (5, H)    what really happened next
  {model}_H{H}     (5, H)    that model's forecast
"""
import csv
import json
import pathlib
import time

import numpy as np
import pandas as pd

from src.data import load_scaled, get_splits, TRAIN_END, VAL_END
from src.metrics import mse
from src.baselines import naive, seasonal_naive
from src.ridge import fit_ridge, predict_ridge
from src.dlinear import train_dlinear, predict
from src.arima import fit_arima, forecast_windows

L = 336
HORIZONS = (96, 192, 336, 720)
WINDOWS = np.array([0, 528, 1080, 1608, 2160])   # multiples of 24, all valid at H=720
ALPHAS = (0.1, 1, 10, 100, 1000, 10000)
ARIMA_ORDER, K = (1, 1, 2), 2
OUT = pathlib.Path("results")

assert all(w % 24 == 0 for w in WINDOWS)


def read_csv(path):
    with open(path, newline="") as f:
        return {(r["model"], int(r["H"])): r for r in csv.DictReader(f)}


def check(name, H, got, expected, tol):
    ok = abs(got - expected) <= tol
    print(f"  check {name:14s} H={H:<4d} mse_OT now={got:.4f} csv={expected:.4f} {'OK' if ok else 'MISMATCH'}")
    return ok


t_start = time.perf_counter()
data, cols, mean, std = load_scaled()
ot = data[:, -1].astype(float)
m_ot, s_ot = float(mean[-1]), float(std[-1])
to_deg = lambda z: z * s_ot + m_ot                 # undo the train-only scaling

old = {**read_csv("results/baselines.csv"), **read_csv("results/models.csv")}
old_arima = read_csv("results/arima.csv")
all_ok = True

t = time.perf_counter()
arima_res = fit_arima(ot[:TRAIN_END], ARIMA_ORDER, K, start=0)
print(f"arima_112 fit on train: {time.perf_counter() - t:.1f}s")

out = {"window_index": WINDOWS}
for H in HORIZONS:
    print(f"H={H}")
    splits, *_ = get_splits(L, H)
    Xt, Yt = splits["test"]
    Xs = Xt[WINDOWS]
    if "history" not in out:
        out["history"] = to_deg(Xs[:, :, -1])      # same for every H (same start rows)
    out[f"true_H{H}"] = to_deg(Yt[WINDOWS, :, -1])

    preds = {}
    preds["naive"] = naive(Xs, H)[:, :, -1]
    preds["seasonal_naive_24"] = seasonal_naive(Xs, H)[:, :, -1]

    # ridge: same alpha search as run_all.py; check full-test OT score vs baselines.csv
    Xv, Yv = splits["val"]
    best = None
    for a in ALPHAS:
        m = fit_ridge(splits["train"], a)
        v = mse(predict_ridge(m, Xv), Yv)
        if best is None or v < best[0]:
            best = (v, a, m)
    ridge = best[2]
    P = predict_ridge(ridge, Xt)
    all_ok &= check("ridge", H, mse(P[:, :, -1], Yt[:, :, -1]), float(old[("ridge", H)]["mse_OT"]), 0.0006)
    preds["ridge"] = P[WINDOWS, :, -1]

    # dlinear: retrain with run_dlinear.py's settings; check vs models.csv
    for revin in (False, True):
        name = "dlinear_revin" if revin else "dlinear"
        t = time.perf_counter()
        model, _ = train_dlinear(splits, L, H, revin=revin)
        P = predict(model, Xt)
        print(f"  {name} retrained in {time.perf_counter() - t:.1f}s")
        all_ok &= check(name, H, mse(P[:, :, -1], Yt[:, :, -1]), float(old[(name, H)]["mse_OT"]), 0.0006)
        preds[name] = P[WINDOWS, :, -1]

    # arima: check on the every-24th subset vs arima.csv, then keep our 5 windows
    sel = np.arange(0, len(Xt), 24)
    assert set(WINDOWS) <= set(sel)
    P = forecast_windows(arima_res, ot, VAL_END + sel, L, H, K)
    all_ok &= check("arima_112", H, mse(P, Yt[sel, :, -1]), float(old_arima[("arima_112", H)]["mse_OT"]), 0.00006)
    preds["arima_112"] = P[np.searchsorted(sel, WINDOWS)]

    for name, p in preds.items():
        out[f"{name}_H{H}"] = to_deg(p)

# sanity: history/true in degrees must equal the raw CSV values
raw = pd.read_csv("data/ETTh1.csv", parse_dates=["date"])
starts = VAL_END + WINDOWS
for j, s in enumerate(starts):
    assert np.allclose(out["history"][j], raw["OT"].values[s - L:s], atol=1e-3)
    assert np.allclose(out["true_H720"][j], raw["OT"].values[s:s + 720], atol=1e-3)

OUT.mkdir(exist_ok=True)
np.savez(OUT / "predictions.npz", **{k: np.asarray(v, dtype=np.float32) if k != "window_index" else v
                                    for k, v in out.items()})
index = {
    "description": "OT forecasts in original units for 5 fixed test windows. "
                   "Forecast for window i starts at row VAL_END + i; history = previous 336 rows.",
    "L": L, "horizons": list(HORIZONS), "VAL_END": VAL_END,
    "models": list(preds.keys()),
    "ot_train_mean": m_ot, "ot_train_std": s_ot,
    "windows": [{
        "window_index": int(w), "forecast_start_row": int(s),
        "history_start": str(raw["date"][s - L]), "forecast_start": str(raw["date"][s]),
        "forecast_end": {f"H{H}": str(raw["date"][s + H - 1]) for H in HORIZONS},
    } for w, s in zip(WINDOWS, starts)],
}
with open(OUT / "predictions_index.json", "w") as f:
    json.dump(index, f, indent=2)

print(f"\nall checks passed: {all_ok}")
print(f"saved {len(out)} arrays to results/predictions.npz; total {time.perf_counter() - t_start:.1f}s")
