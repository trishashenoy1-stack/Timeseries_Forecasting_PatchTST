import csv
from src.data import get_splits
from src.metrics import mse, mae
from src.ridge import fit_ridge, predict_ridge

ALPHAS = (0.1, 1, 10, 100, 1000, 10000)
rows = []
for H in (96, 192, 336, 720):
    splits, cols, mean, std = get_splits(336, H)
    Xv, Yv = splits["val"]
    best = None
    for a in ALPHAS:
        m = fit_ridge(splits["train"], a)
        v = mse(predict_ridge(m, Xv), Yv)
        print(f"H={H} alpha={a} val_mse={v:.4f}")
        if best is None or v < best[0]:
            best = (v, a, m)
    _, a, m = best
    Xt, Yt = splits["test"]
    P = predict_ridge(m, Xt)
    rows.append(["ridge", H, round(mse(P, Yt), 3), round(mae(P, Yt), 3),
                 round(mse(P[:, :, -1], Yt[:, :, -1]), 3), round(mae(P[:, :, -1], Yt[:, :, -1]), 3)])
    print("TEST", rows[-1], "alpha", a)
with open("results/baselines.csv", "a", newline="") as f:
    csv.writer(f).writerows(rows)