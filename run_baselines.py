import csv, pathlib
from src.data import get_splits
from src.metrics import mse, mae
from src.baselines import naive, seasonal_naive

rows = []
for H in (96, 192, 336, 720):
    splits, cols, mean, std = get_splits(336, H)
    X, Y = splits["test"]
    for name, fn in (("naive", naive), ("seasonal_naive_24", seasonal_naive)):
        P = fn(X, H)
        rows.append([name, H, round(mse(P, Y), 3), round(mae(P, Y), 3),
                     round(mse(P[:, :, -1], Y[:, :, -1]), 3), round(mae(P[:, :, -1], Y[:, :, -1]), 3)])
pathlib.Path("results").mkdir(exist_ok=True)
with open("results/baselines.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "H", "mse_all", "mae_all", "mse_OT", "mae_OT"])
    w.writerows(rows)
for r in rows:
    print(*r)