"""Score DLinear (RevIN off/on) on the SAME every-24th test windows ARIMA used, OT only,
so it can join the fair ARIMA comparison (Table 2 in make_report.py).

No DLinear weights were saved, so both models are retrained with run_dlinear.py's exact
settings (train_dlinear defaults, seed 42). The retrained full-test OT scores are checked
against results/models.csv before anything is written.

Writes only new files (existing result files are read, never changed):
  results/dlinear_stride24.csv   model,H,mse_OT,mae_OT,n_windows  (same columns as arima.csv)
  results/dlinear_stride24.npz   window_index_H{H}; {model}_H{H} forecasts and true_H{H},
                                 OT only, SCALED units, shape (n_windows, H)
"""
import csv
import pathlib
import time

import numpy as np

from src.data import get_splits
from src.metrics import mse, mae
from src.baselines import naive
from src.dlinear import train_dlinear, predict

L = 336
HORIZONS = (96, 192, 336, 720)
STRIDE = 24
RES = pathlib.Path("results")


def read_csv(path):
    with open(path, newline="") as f:
        return {(r["model"], int(r["H"])): r for r in csv.DictReader(f)}


models_csv, arima_csv = read_csv(RES / "models.csv"), read_csv(RES / "arima.csv")
rows, arrays, all_ok = [], {}, True
t_start = time.perf_counter()

for H in HORIZONS:
    splits, *_ = get_splits(L, H)
    Xt, Yt = splits["test"]
    sel = np.arange(0, len(Xt), STRIDE)          # identical to run_arima.py
    Ys = Yt[sel, :, -1]
    arrays[f"window_index_H{H}"] = sel
    arrays[f"true_H{H}"] = Ys

    # same windows as ARIMA? naive on these windows must reproduce arima.csv's naive row
    n_mse = mse(naive(Xt[sel], H)[:, :, -1], Ys)
    ok = abs(n_mse - float(arima_csv[("naive", H)]["mse_OT"])) <= 6e-5 and \
        len(sel) == int(arima_csv[("naive", H)]["n_windows"])
    all_ok &= ok
    print(f"H={H} n_windows={len(sel)} naive check vs arima.csv: {n_mse:.4f} {'OK' if ok else 'MISMATCH'}")

    for revin in (False, True):
        name = "dlinear_revin" if revin else "dlinear"
        t = time.perf_counter()
        model, info = train_dlinear(splits, L, H, revin=revin)
        P = predict(model, Xt)[:, :, -1]
        full = mse(P, Yt[:, :, -1])
        want = float(models_csv[(name, H)]["mse_OT"])
        ok = abs(full - want) <= 6e-4                # models.csv is rounded to 3 decimals
        all_ok &= ok
        print(f"  {name:14s} retrained {time.perf_counter() - t:5.1f}s best_epoch={info['best_epoch']:2d} "
              f"full-test mse_OT {full:.4f} vs models.csv {want:.3f} {'OK' if ok else 'MISMATCH'}")
        Ps = P[sel]
        arrays[f"{name}_H{H}"] = Ps
        rows.append([name, H, round(mse(Ps, Ys), 4), round(mae(Ps, Ys), 4), len(sel)])

if not all_ok:
    raise SystemExit("a check failed: nothing written")

with open(RES / "dlinear_stride24.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "H", "mse_OT", "mae_OT", "n_windows"])
    w.writerows(rows)
np.savez(RES / "dlinear_stride24.npz",
         **{k: (v if k.startswith("window_index") else v.astype(np.float32)) for k, v in arrays.items()})
for r in rows:
    print(*r)
print(f"all checks passed; total {time.perf_counter() - t_start:.1f}s")
