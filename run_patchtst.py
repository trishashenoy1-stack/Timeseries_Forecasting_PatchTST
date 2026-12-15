"""Train PatchTST/42 and write its test scores.

Usage:  python run_patchtst.py                 (H=96 only)
        python run_patchtst.py --horizons 96 192 336 720

For each horizon H:
  results/models.csv             row "patchtst",H (other rows are kept exactly as they are;
                                 an old patchtst row for the same H is replaced)
  checkpoints/patchtst_H{H}.pt   best-validation weights + settings (used by
                                 add_patchtst_predictions.py, so no retraining is needed)
  results/patchtst_stride24.csv  OT scores on the every-24th test windows ARIMA used
  results/patchtst_stride24.npz  those forecasts (OT, scaled), same layout as dlinear_stride24.npz
Test data is scored once, after training; nothing is selected with it.
"""
import argparse
import csv
import pathlib
import time

import numpy as np
import torch

from src.data import get_splits
from src.metrics import mse, mae
from src.baselines import naive
from src.patchtst import train_patchtst, predict

L = 336
NAME = "patchtst"
STRIDE = 24
# my choice, not the paper's (sized for CPU); P=16, S=8 are the paper's
CONFIG = dict(patch_len=16, stride=8, d_model=32, n_heads=4, d_ff=64, n_layers=2,
              dropout=0.2, head_dropout=0.0)
TRAIN = dict(seed=42, lr=1e-4, batch_size=32, max_epochs=30, patience=3)
RES, CKPT = pathlib.Path("results"), pathlib.Path("checkpoints")
HEADER = ["model", "H", "mse_all", "mae_all", "mse_OT", "mae_OT"]


def read_csv(path):
    with open(path, newline="") as f:
        return {(r["model"], int(r["H"])): r for r in csv.DictReader(f)}


def upsert_rows(path, header, new_rows):
    """Keep every existing row unchanged except rows with the same (model, H) as a new row."""
    keys = {(r[0], str(r[1])) for r in new_rows}
    kept = []
    if path.exists():
        with open(path, newline="") as f:
            kept = [r for r in list(csv.reader(f))[1:] if r and (r[0], r[1]) not in keys]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(kept + new_rows)


parser = argparse.ArgumentParser()
parser.add_argument("--horizons", type=int, nargs="+", default=[96])
args = parser.parse_args()

print(f"torch {torch.__version__}, cuda available: {torch.cuda.is_available()} -> running on CPU, "
      f"{torch.get_num_threads()} threads")
arima_csv = read_csv(RES / "arima.csv")
t_all = time.perf_counter()
model_rows, sub_rows, sub_arrays = [], [], {}

for H in args.horizons:
    splits, *_ = get_splits(L, H)
    Xt, Yt = splits["test"]
    print(f"\nH={H}: train {len(splits['train'][0])}, val {len(splits['val'][0])}, "
          f"test {len(Xt)} windows")

    t0 = time.perf_counter()
    model, info = train_patchtst(splits, L, H, **TRAIN, **CONFIG)
    secs = time.perf_counter() - t0
    n_params = sum(p.numel() for p in model.parameters())

    P = predict(model, Xt)                              # the one and only test pass
    row = [NAME, H, round(mse(P, Yt), 3), round(mae(P, Yt), 3),
           round(mse(P[:, :, -1], Yt[:, :, -1]), 3), round(mae(P[:, :, -1], Yt[:, :, -1]), 3)]
    model_rows.append(row)
    es = info["epoch_secs"]
    print(f"{NAME} H={H}: params={n_params:,} epochs_run={info['epochs_run']} "
          f"best_epoch={info['best_epoch']} best_val_mse={info['best_val_mse']:.4f}")
    print(f"  time per epoch: mean {np.mean(es):.1f}s (min {min(es):.1f}s, max {max(es):.1f}s); "
          f"total training {secs:.1f}s ({secs / 60:.1f} min)")
    print(f"  test: mse_all={row[2]} mae_all={row[3]} mse_OT={row[4]} mae_OT={row[5]}")

    CKPT.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "L": L, "H": H, "config": CONFIG,
                "train": TRAIN, "info": info, "test_row": row}, CKPT / f"{NAME}_H{H}.pt")

    # every-24th test windows, OT only, same windows as run_arima.py
    sel = np.arange(0, len(Xt), STRIDE)
    Ys, Ps = Yt[sel, :, -1], P[sel, :, -1]
    n_mse = mse(naive(Xt[sel], H)[:, :, -1], Ys)
    ok = abs(n_mse - float(arima_csv[("naive", H)]["mse_OT"])) <= 6e-5 and \
        len(sel) == int(arima_csv[("naive", H)]["n_windows"])
    if not ok:
        raise SystemExit(f"H={H}: every-24th windows do not match arima.csv; nothing written")
    sub_rows.append([NAME, H, round(mse(Ps, Ys), 4), round(mae(Ps, Ys), 4), len(sel)])
    sub_arrays[f"window_index_H{H}"] = sel
    sub_arrays[f"true_H{H}"] = Ys.astype(np.float32)
    sub_arrays[f"{NAME}_H{H}"] = Ps.astype(np.float32)
    print(f"  every-24th windows (n={len(sel)}, naive check OK): mse_OT={sub_rows[-1][2]} "
          f"mae_OT={sub_rows[-1][3]}")

upsert_rows(RES / "models.csv", HEADER, model_rows)
upsert_rows(RES / f"{NAME}_stride24.csv", ["model", "H", "mse_OT", "mae_OT", "n_windows"], sub_rows)
npz_path = RES / f"{NAME}_stride24.npz"
old = dict(np.load(npz_path)) if npz_path.exists() else {}  # keep other horizons from earlier runs
np.savez(npz_path, **{**old, **sub_arrays})
print(f"\nwrote {len(model_rows)} row(s) to results/models.csv and results/{NAME}_stride24.csv; "
      f"total time {time.perf_counter() - t_all:.1f}s")
