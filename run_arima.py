"""ARIMA on OT only vs naive, seasonal naive and ridge, all scored on the SAME
subset of test windows (every 24th) and on OT only. Writes results/arima.csv
(overwritten each run).

Order choice (training data only, see session notes):
  d=1: OT level -> ADF p=0.025, KPSS p<=0.01 (disagree); differenced -> both stationary.
  AIC of ARIMA(p,1,q) + Fourier K=2 on train: (1,1,2) -13342.5 lowest,
  (2,1,1) -13341.4, (1,1,1) -13317.4. Main model = (1,1,2); (1,1,1) kept for comparison.
"""
import csv
import pathlib
import time

import numpy as np

from src.data import load_scaled, get_splits, TRAIN_END, VAL_END
from src.metrics import mse, mae
from src.baselines import naive, seasonal_naive
from src.ridge import fit_ridge, predict_ridge
from src.arima import fit_arima, forecast_windows

L = 336
HORIZONS = (96, 192, 336, 720)
STRIDE = 24
K = 2
ARIMA_MODELS = {"arima_112": (1, 1, 2), "arima_111": (1, 1, 1)}  # both with Fourier K=2
ALPHAS = (0.1, 1, 10, 100, 1000, 10000)
HEADER = ["model", "H", "mse_OT", "mae_OT", "n_windows"]

t_start = time.perf_counter()
data, cols, mean, std = load_scaled()
ot = data[:, -1].astype(float)

# fit each ARIMA once on training OT (rows 0..8639); same fit is used for every H
fits = {}
for name, order in ARIMA_MODELS.items():
    t = time.perf_counter()
    res = fit_arima(ot[:TRAIN_END], order, K, start=0)
    fits[name] = res
    params = dict(zip(res.param_names, np.round(res.params, 4)))
    print(f"{name} fit {time.perf_counter() - t:.1f}s converged={res.mle_retvals.get('converged')} {params}")


def score(name, H, P, Y):
    return [name, H, round(mse(P, Y), 4), round(mae(P, Y), 4), len(P)]


rows = []
for H in HORIZONS:
    splits, *_ = get_splits(L, H)
    Xt, Yt = splits["test"]
    sel = np.arange(0, len(Xt), STRIDE)  # every 24th test window
    starts = VAL_END + sel               # test window i starts at row VAL_END + i
    Xs, Ys = Xt[sel], Yt[sel, :, -1]     # inputs: all 7 cols; targets: OT only
    assert np.allclose(Ys[:, 0], ot[starts])  # sanity: window starts line up

    for name, res in fits.items():
        t = time.perf_counter()
        P = forecast_windows(res, ot, starts, L, H, K)
        rows.append(score(name, H, P, Ys))
        print(f"H={H} {name} forecast {time.perf_counter() - t:.1f}s")

    rows.append(score("naive", H, naive(Xs, H)[:, :, -1], Ys))
    rows.append(score("seasonal_naive_24", H, seasonal_naive(Xs, H)[:, :, -1], Ys))

    # ridge: alpha chosen on validation (all columns, full val set), as in run_all.py
    Xv, Yv = splits["val"]
    best = None
    for a in ALPHAS:
        m = fit_ridge(splits["train"], a)
        v = mse(predict_ridge(m, Xv), Yv)
        if best is None or v < best[0]:
            best = (v, a, m)
    _, a, m = best
    rows.append(score("ridge", H, predict_ridge(m, Xs)[:, :, -1], Ys))
    print(f"H={H} n_windows={len(sel)} ridge alpha={a}")

pathlib.Path("results").mkdir(exist_ok=True)
with open("results/arima.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(HEADER)
    w.writerows(rows)
for r in rows:
    print(*r)
print(f"total run time {time.perf_counter() - t_start:.1f}s")
