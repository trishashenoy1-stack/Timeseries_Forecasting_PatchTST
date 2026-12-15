"""Regenerate every result with one command.

Usage:  python run_all.py                  (everything; PatchTST training takes ~30+ min on CPU)
        python run_all.py --skip-patchtst  (everything except PatchTST training)

Steps, in this order (each later step reads what earlier steps wrote; stops at the first failure):
  1. naive, seasonal naive, ridge -> results/baselines.csv (overwritten, never appended to;
     done in this file, so run_baselines.py / run_ridge.py are not used)
  2. run_dlinear.py               -> dlinear rows in results/models.csv
  3. run_arima.py                 -> results/arima.csv
  4. save_dlinear_stride24.py     -> results/dlinear_stride24.csv/.npz
  5. run_patchtst.py (all H)      -> patchtst rows in models.csv, patchtst_stride24.*, checkpoints/
                                     (skipped with --skip-patchtst; earlier PatchTST results are kept)
  6. save_predictions.py          -> results/predictions.npz + index (rewritten WITHOUT patchtst)
  7. add_patchtst_predictions.py  -> adds patchtst back from checkpoints/ (no training).
                                     If there are no PatchTST checkpoints, the patchtst_H* arrays
                                     and index entry are instead read from the COMMITTED
                                     (git HEAD) predictions files and merged back unchanged.
  8. make_report.py               -> results/final_table.md, results/figures/
"""
import argparse
import csv
import io
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--skip-patchtst", action="store_true",
                    help="do not train PatchTST (~30+ min on CPU); keep its existing results")
args = parser.parse_args()
t_all = time.perf_counter()
print("== step 1: naive, seasonal naive, ridge -> results/baselines.csv", flush=True)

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


def run_step(n, script, *extra):
    print(f"\n== step {n}: python {script} {' '.join(extra)}".rstrip(), flush=True)
    t = time.perf_counter()
    subprocess.run([sys.executable, "-u", script, *extra], check=True)   # stop on failure
    print(f"== step {n} done in {time.perf_counter() - t:.1f}s", flush=True)


run_step(2, "run_dlinear.py")
run_step(3, "run_arima.py")
run_step(4, "save_dlinear_stride24.py")
if args.skip_patchtst:
    print("\n== step 5: PatchTST training skipped (--skip-patchtst); existing PatchTST results kept")
else:
    run_step(5, "run_patchtst.py", "--horizons", "96", "192", "336", "720")
PRED_NPZ, PRED_IDX = "results/predictions.npz", "results/predictions_index.json"


def committed_patchtst():
    """patchtst_H* arrays and the "patchtst" index entry from the COMMITTED (git HEAD)
    predictions files, plus its window_index. Returns ({}, None, False) if not committed."""
    def git_show(path):
        r = subprocess.run(["git", "show", f"HEAD:{path}"], capture_output=True)
        return r.stdout if r.returncode == 0 else None
    raw_npz, raw_idx = git_show(PRED_NPZ), git_show(PRED_IDX)
    if raw_npz is None or raw_idx is None:
        return {}, None, False
    with np.load(io.BytesIO(raw_npz)) as d:
        arrays = {k: d[k].copy() for k in d.files if k.startswith("patchtst_H")}
        window_index = d["window_index"].copy()
    return arrays, window_index, "patchtst" in json.loads(raw_idx)["models"]


def merge_patchtst_back(arrays, window_index, in_index):
    """Put the committed patchtst_H* arrays back into the predictions file step 6 just
    rewrote. Step 6's own arrays are copied unchanged; written via temp files and only
    moved into place after every array has been checked."""
    with np.load(PRED_NPZ) as d:
        fresh = {k: d[k].copy() for k in d.files}
    with open(PRED_IDX) as f:
        idx = json.load(f)
    if not np.array_equal(fresh["window_index"], window_index):
        raise SystemExit("committed patchtst forecasts use different windows: not merged")
    idx["models"] = idx["models"] + (["patchtst"] if in_index and "patchtst" not in idx["models"] else [])
    tmp_npz, tmp_idx = PRED_NPZ.replace(".npz", ".tmp.npz"), PRED_IDX.replace(".json", ".tmp.json")
    np.savez(tmp_npz, **{**fresh, **arrays})
    with open(tmp_idx, "w") as f:
        json.dump(idx, f, indent=2)
    with np.load(tmp_npz) as d:
        for k, v in {**fresh, **arrays}.items():
            if not (k in d.files and d[k].dtype == v.dtype and np.array_equal(d[k], v)):
                os.remove(tmp_npz), os.remove(tmp_idx)
                raise SystemExit(f"array {k} changed while merging: nothing written")
    os.replace(tmp_npz, PRED_NPZ)
    os.replace(tmp_idx, PRED_IDX)
    print(f"  kept {sorted(arrays)} from the committed predictions.npz "
          f"(all {len(fresh)} step-6 arrays unchanged); 'patchtst' in index: {'patchtst' in idx['models']}")


have_ckpts = any(pathlib.Path("checkpoints").glob("patchtst_H*.pt"))
if not have_ckpts:                                       # read BEFORE step 6 rewrites the file
    kept_arrays, kept_windows, kept_in_index = committed_patchtst()
run_step(6, "save_predictions.py")
if have_ckpts:
    run_step(7, "add_patchtst_predictions.py")
elif kept_arrays:
    print("\n== step 7: no checkpoints/patchtst_H*.pt; merging committed PatchTST forecasts back", flush=True)
    merge_patchtst_back(kept_arrays, kept_windows, kept_in_index)
else:
    print("\n== step 7: no checkpoints/patchtst_H*.pt and no committed PatchTST forecasts; "
          "PatchTST not in predictions.npz")
run_step(8, "make_report.py")
print(f"\nall steps done in {time.perf_counter() - t_all:.1f}s")
