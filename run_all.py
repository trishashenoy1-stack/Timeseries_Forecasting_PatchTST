"""Regenerate results/baselines.csv from scratch: naive, seasonal naive and ridge
for every horizon. The CSV is overwritten (mode "w"), never appended to."""
import csv
import pathlib

from src.data import get_splits
from src.metrics import mse, mae
from src.baselines import naive, seasonal_naive
from src.ridge import fit_ridge, predict_ridge

L = 336
HORIZONS = (96, 192, 336, 720)
ALPHAS = (0.1, 1, 10, 100, 1000, 10000)
HEADER = ["model", "H", "mse_all", "mae_all", "mse_OT", "mae_OT"]


def score(name, H, P, Y):
    # all 7 columns, then OT only (OT is the last column)
    return [name, H, round(mse(P, Y), 3), round(mae(P, Y), 3),
            round(mse(P[:, :, -1], Y[:, :, -1]), 3), round(mae(P[:, :, -1], Y[:, :, -1]), 3)]


baseline_rows, ridge_rows = [], []
for H in HORIZONS:
    splits, cols, mean, std = get_splits(L, H)
    Xt, Yt = splits["test"]

    # simple baselines: no fitting, just rules applied to the test inputs
    for name, fn in (("naive", naive), ("seasonal_naive_24", seasonal_naive)):
        baseline_rows.append(score(name, H, fn(Xt, H), Yt))

    # ridge: choose alpha on validation, then score once on test
    Xv, Yv = splits["val"]
    best = None
    for a in ALPHAS:
        m = fit_ridge(splits["train"], a)
        v = mse(predict_ridge(m, Xv), Yv)
        if best is None or v < best[0]:
            best = (v, a, m)
    _, a, m = best
    ridge_rows.append(score("ridge", H, predict_ridge(m, Xt), Yt))
    print(f"H={H} ridge best alpha={a}")

rows = baseline_rows + ridge_rows  # same row order as before
pathlib.Path("results").mkdir(exist_ok=True)
with open("results/baselines.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(HEADER)
    w.writerows(rows)
for r in rows:
    print(*r)
