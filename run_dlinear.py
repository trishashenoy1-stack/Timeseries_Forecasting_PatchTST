"""Train DLinear (RevIN off and on) for every horizon and write the test scores to
results/models.csv. Only this script's own rows (dlinear, dlinear_revin) are replaced;
any other rows already in models.csv are kept as they are."""
import csv
import pathlib
import time

from src.data import get_splits
from src.metrics import mse, mae
from src.dlinear import train_dlinear, predict

L = 336
HORIZONS = (96, 192, 336, 720)
HEADER = ["model", "H", "mse_all", "mae_all", "mse_OT", "mae_OT"]
OUT = pathlib.Path("results/models.csv")
MY_MODELS = {"dlinear", "dlinear_revin"}


def score(name, H, P, Y):
    # all 7 columns, then OT only (OT is the last column)
    return [name, H, round(mse(P, Y), 3), round(mae(P, Y), 3),
            round(mse(P[:, :, -1], Y[:, :, -1]), 3), round(mae(P[:, :, -1], Y[:, :, -1]), 3)]


new_rows, timings = [], []
for H in HORIZONS:
    splits, cols, mean, std = get_splits(L, H)
    Xt, Yt = splits["test"]
    for revin in (False, True):
        name = "dlinear_revin" if revin else "dlinear"
        t0 = time.perf_counter()
        model, info = train_dlinear(splits, L, H, revin=revin)
        secs = time.perf_counter() - t0
        new_rows.append(score(name, H, predict(model, Xt), Yt))
        timings.append((name, H, secs, info))
        print(f"{name:14s} H={H:<4d} {secs:6.1f}s  epochs={info['epochs_run']:2d} "
              f"best_epoch={info['best_epoch']:2d} val_mse={info['best_val_mse']:.4f}  test={new_rows[-1][2:]}")

# keep rows from other models, replace only ours
kept = []
if OUT.exists():
    with open(OUT, newline="") as f:
        kept = [r for r in list(csv.reader(f))[1:] if r and r[0] not in MY_MODELS]
OUT.parent.mkdir(exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(HEADER)
    w.writerows(kept + new_rows)

print(f"\nTotal training time: {sum(t[2] for t in timings):.1f}s")
