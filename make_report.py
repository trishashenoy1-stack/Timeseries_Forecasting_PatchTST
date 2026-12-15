"""Build the final report from saved results only (nothing is trained or refit here).

Reads:  results/baselines.csv, results/models.csv, results/arima.csv,
        results/*_stride24.csv (any present), results/predictions.npz
Writes: results/final_table.md
        results/figures/mse_all_by_horizon.png
        results/figures/mse_ot_by_horizon.png
        results/figures/windows_H{96,192,336,720}.png
Existing result files are only read, never written.
"""
import csv
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES = pathlib.Path("results")
FIG = RES / "figures"
HORIZONS = (96, 192, 336, 720)

# One fixed colour per model (it follows the model in every figure), plus a marker and
# line style so models can be told apart without colour.
STYLE = {
    "naive":             dict(color="#257de0", marker="o", ls="-"),
    "seasonal_naive_24": dict(color="#f47230", marker="s", ls="--"),
    "ridge":             dict(color="#00b894", marker="^", ls="-"),
    "dlinear":           dict(color="#f2a600", marker="D", ls="--"),
    "dlinear_revin":     dict(color="#ee7fac", marker="v", ls="-"),
    "arima_112":         dict(color="#008a17", marker="P", ls="-."),
    "arima_111":         dict(color="#6a4ce2", marker="X", ls=":"),
}
MODEL_ORDER = list(STYLE)
INK, MUTED, GRID = "#1a1a1a", "#8a8a8a", "#e6e6e6"


def read_rows(path):
    if not path.exists():
        print(f"skip {path}: not found")
        return []
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("model")]


def order(models):
    return sorted(models, key=lambda m: MODEL_ORDER.index(m) if m in MODEL_ORDER else 99)


def md_table(rows, metrics, extra=(), digits=3):
    """rows: list of dicts with model, H, metrics. Bold the lowest value per metric within each H."""
    head = ["H", "model", *metrics, *extra]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for H in HORIZONS:
        group = [r for r in rows if int(r["H"]) == H]
        if not group:
            continue
        best = {m: min(float(r[m]) for r in group) for m in metrics}
        for r in sorted(group, key=lambda r: MODEL_ORDER.index(r["model"]) if r["model"] in MODEL_ORDER else 99):
            cells = [str(H), r["model"]]
            for m in metrics:
                v = f"{float(r[m]):.{digits}f}"
                cells.append(f"**{v}**" if float(r[m]) == best[m] else v)
            cells += [r[e] for e in extra]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- tables
full = read_rows(RES / "baselines.csv") + read_rows(RES / "models.csv")
# every-24th windows: arima.csv (ARIMA + naive/seasonal/ridge) plus every
# results/*_stride24.csv (e.g. DLinear, PatchTST), scored on the same windows
sub = read_rows(RES / "arima.csv") + [r for p in sorted(RES.glob("*_stride24.csv")) for r in read_rows(p)]
full_models = order({r["model"] for r in full})
sub_models = order({r["model"] for r in sub})
not_in_sub = [m for m in full_models if m not in sub_models]

md = ["# Final results: ETTh1, input L=336",
      "",
      "All errors are on **scaled** data (train mean/std). Lower is better. "
      "**Bold** = best value in that column *for that horizon* (ties are all bold).",
      "",
      "## Table 1: full test set, all models with all-column scores",
      "",
      "Every test window (2,785 windows at H=96 down to 2,161 at H=720). "
      "`*_all` = averaged over all 7 columns; `*_OT` = oil temperature only.",
      "",
      md_table(full, ["mse_all", "mae_all", "mse_OT", "mae_OT"]),
      "",
      "Not in this table: " + (", ".join(m for m in sub_models if m not in full_models) or "none") +
      ". ARIMA was run on OT only and on every 24th test window, so it has no all-column "
      "scores and its OT scores come from a different set of windows. It is compared fairly in Table 2.",
      "",
      "## Table 2: OT only, on the same every-24th test windows ARIMA used",
      "",
      "Every model here was scored on exactly the same windows (n_windows column), so this is the "
      "fair comparison with ARIMA. These numbers are **not** comparable with Table 1: "
      "they use fewer windows.",
      "",
      md_table(sub, ["mse_OT", "mae_OT"], extra=["n_windows"], digits=4),
      ""]
if not_in_sub:
    md += ["**Cannot be included in Table 2: " + ", ".join(not_in_sub) + ".** "
           "Only their full-test averages (Table 1) and forecasts for 5 fixed windows "
           "(results/predictions.npz) were saved, not their forecasts for each every-24th window, "
           "so their score on those windows cannot be computed from saved results. "
           "Adding them would mean saving those forecasts (retraining DLinear takes about 2 minutes).",
           ""]
md += ["## Figures (results/figures/)",
       "",
       "- `mse_all_by_horizon.png`: MSE over all 7 columns vs horizon (Table 1 models).",
       "- `mse_ot_by_horizon.png`: OT-only MSE vs horizon; left = full test set (Table 1), "
       "right = every-24th windows (Table 2, all models that could be scored there, including ARIMA).",
       "- `windows_H{96,192,336,720}.png`: the 5 fixed test windows, in degrees: "
       "336-hour history, the truth, and each model's forecast.",
       ""]
(RES / "final_table.md").write_text("\n".join(md), encoding="utf-8")


# ---------------------------------------------------------------- figures
def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def mse_lines(ax, rows, metric, models):
    for m in models:
        pts = sorted((int(r["H"]), float(r[metric])) for r in rows if r["model"] == m)
        if not pts:
            continue
        x, y = zip(*pts)
        st = STYLE.get(m, dict(color=MUTED, marker="o", ls="-"))
        ax.plot(x, y, color=st["color"], ls=st["ls"], marker=st["marker"], ms=7, lw=2,
                markeredgecolor="white", markeredgewidth=1.5, label=m)
    ax.set_xticks(HORIZONS)
    ax.set_xlabel("forecast horizon H (hours)", color=INK)
    style_axes(ax)


FIG.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(7, 4.5))
mse_lines(ax, full, "mse_all", full_models)
ax.set_ylabel("MSE, all 7 columns (scaled)", color=INK)
ax.set_title("Full test set: MSE over all columns", color=INK, loc="left")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "mse_all_by_horizon.png", dpi=150)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
mse_lines(axes[0], full, "mse_OT", full_models)
axes[0].set_title("Full test set (no ARIMA)", color=INK, loc="left")
axes[0].set_ylabel("MSE, OT only (scaled)", color=INK)
mse_lines(axes[1], sub, "mse_OT", sub_models)
axes[1].set_title("Every-24th test windows (same windows for all, incl. ARIMA)", color=INK, loc="left")
handles = {}
for a in axes:
    for h, l in zip(*a.get_legend_handles_labels()):
        handles[l] = h
labels = order(handles)
fig.legend([handles[l] for l in labels], labels, loc="upper center", ncol=len(labels),
           frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(FIG / "mse_ot_by_horizon.png", dpi=150)
plt.close(fig)

# 5 fixed windows, one figure per horizon
npz_path, idx_path = RES / "predictions.npz", RES / "predictions_index.json"
window_figs = []
if npz_path.exists() and idx_path.exists():
    d = np.load(npz_path)
    info = json.loads(idx_path.read_text())
    hist = d["history"]
    L = hist.shape[1]
    for H in HORIZONS:
        models = [m for m in order(info["models"]) if f"{m}_H{H}" in d.files]
        fig, axes = plt.subplots(len(hist), 1, figsize=(12, 2.6 * len(hist)), sharex=True)
        for j, ax in enumerate(axes):
            ax.plot(np.arange(-L, 0), hist[j], color=MUTED, lw=1.5, label="history (input)")
            fut = np.arange(0, H)
            ax.plot(fut, d[f"true_H{H}"][j], color=INK, lw=2, label="truth")
            for m in models:
                st = STYLE.get(m, dict(color=MUTED, ls="-"))
                ax.plot(fut, d[f"{m}_H{H}"][j], color=st["color"], ls=st["ls"], lw=1.6, label=m)
            ax.axvline(0, color=MUTED, lw=1, ls=":")
            w = info["windows"][j]
            ax.set_title(f"window {w['window_index']}: forecast from {w['forecast_start'][:16]}",
                         color=INK, loc="left", fontsize=10)
            ax.set_ylabel("OT (°C)", color=INK)
            style_axes(ax)
        axes[-1].set_xlabel("hours relative to forecast start (0 = first forecast hour)", color=INK)
        h, l = axes[0].get_legend_handles_labels()
        fig.suptitle(f"Oil temperature, 5 fixed test windows, H={H}", color=INK, y=0.997, x=0.01,
                     ha="left", fontsize=12)
        fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.978), ncol=len(l),
                   frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.955))
        out = FIG / f"windows_H{H}.png"
        fig.savefig(out, dpi=120)
        plt.close(fig)
        window_figs.append(out)
else:
    print("skip window figures: results/predictions.npz or predictions_index.json missing")

print("wrote", RES / "final_table.md")
for p in sorted(FIG.glob("*.png")):
    print("wrote", p)
if not_in_sub:
    print("not in every-24th table (no per-window forecasts saved):", ", ".join(not_in_sub))
