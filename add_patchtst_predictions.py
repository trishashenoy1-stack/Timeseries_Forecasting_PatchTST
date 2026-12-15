"""Add PatchTST's OT forecasts for the 5 fixed test windows to results/predictions.npz
(keys patchtst_H{H}, degrees) and "patchtst" to results/predictions_index.json.

Usage:  python add_patchtst_predictions.py      (every checkpoints/patchtst_H*.pt found)

Forecasts come from the saved best-validation checkpoints (no retraining). Each checkpoint
is first checked against its row in results/models.csv.
Every array already in predictions.npz is copied unchanged; after writing, the file is
reloaded and each old array is compared (values, dtype, shape) with the original. The
index JSON may only gain "patchtst" in its "models" list; everything else must be equal.
The new files are written to temporary names and only replace the originals if all
checks pass.
"""
import csv
import json
import os
import pathlib

import numpy as np
import torch

from src.data import load_scaled, get_splits
from src.metrics import mse
from src.patchtst import PatchTST, predict

NAME = "patchtst"
RES, CKPT = pathlib.Path("results"), pathlib.Path("checkpoints")
NPZ, IDX = RES / "predictions.npz", RES / "predictions_index.json"

with open(RES / "models.csv", newline="") as f:
    models_csv = {(r["model"], int(r["H"])): r for r in csv.DictReader(f)}
_, _, mean, std = load_scaled()
m_ot, s_ot = float(mean[-1]), float(std[-1])

with np.load(NPZ) as d:
    old = {k: d[k].copy() for k in d.files}
with open(IDX) as f:
    old_idx = json.load(f)
windows = old["window_index"]
assert np.isclose(old_idx["ot_train_mean"], m_ot) and np.isclose(old_idx["ot_train_std"], s_ot)

new = {}
ckpts = sorted(CKPT.glob(f"{NAME}_H*.pt"), key=lambda p: int(p.stem.split("_H")[1]))
if not ckpts:
    raise SystemExit("no checkpoints/patchtst_H*.pt found: run run_patchtst.py first")
for path in ckpts:
    ck = torch.load(path, weights_only=True)
    L, H = ck["L"], ck["H"]
    model = PatchTST(L, H, **ck["config"])
    model.load_state_dict(ck["state_dict"])
    splits, *_ = get_splits(L, H)
    Xt, Yt = splits["test"]
    P = predict(model, Xt)
    got, want = mse(P[:, :, -1], Yt[:, :, -1]), float(models_csv[(NAME, H)]["mse_OT"])
    ok = abs(got - want) <= 6e-4                    # models.csv is rounded to 3 decimals
    print(f"{path.name}: full-test mse_OT {got:.4f} vs models.csv {want:.3f} {'OK' if ok else 'MISMATCH'}")
    if not ok:
        raise SystemExit("checkpoint does not match models.csv: nothing written")
    # same windows and same "true" values as the other models
    true_deg = Yt[windows, :, -1] * s_ot + m_ot
    assert np.allclose(true_deg, old[f"true_H{H}"], atol=1e-3), f"true_H{H} differs"
    new[f"{NAME}_H{H}"] = (P[windows, :, -1] * s_ot + m_ot).astype(np.float32)

idx = dict(old_idx)
idx["models"] = old_idx["models"] + ([NAME] if NAME not in old_idx["models"] else [])

# write to temporary files (np.savez adds .npz to a name without it)
tmp_npz, tmp_idx = RES / "predictions.tmp.npz", RES / "predictions_index.tmp.json"
np.savez(tmp_npz, **{**old, **new})
with open(tmp_idx, "w") as f:
    json.dump(idx, f, indent=2)

# verify before replacing anything
with np.load(tmp_npz) as d:
    back = {k: d[k] for k in d.files}
    for k, v in old.items():
        if k in new:                                # an earlier patchtst key being refreshed
            continue
        same = (k in back and back[k].dtype == v.dtype and back[k].shape == v.shape
                and np.array_equal(back[k], v))
        if not same:
            os.remove(tmp_npz), os.remove(tmp_idx)
            raise SystemExit(f"existing array {k} changed: nothing written")
    for k, v in new.items():
        assert np.array_equal(back[k], v)
    added = sorted(set(back) - set(old))
with open(tmp_idx) as f:
    back_idx = json.load(f)
assert {k: v for k, v in back_idx.items() if k != "models"} == \
       {k: v for k, v in old_idx.items() if k != "models"}
assert back_idx["models"][:len(old_idx["models"])] == old_idx["models"]

os.replace(tmp_npz, NPZ)
os.replace(tmp_idx, IDX)
print(f"all {len([k for k in old if k not in new])} existing non-patchtst arrays identical (values, dtype, shape); "
      f"new/updated keys: {sorted(new)} (newly added: {added})")
print(f"models in index: {idx['models']}")
