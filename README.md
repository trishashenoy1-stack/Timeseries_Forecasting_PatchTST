# Do transformers beat simple models? ETTh1 forecasting

**Short answer:** Mostly no. A PatchTST I trained reproduces the published numbers to within about 0.01 MSE, but at horizons up to 336 a plain Ridge regression matches or slightly beats it. At 720 hours, PatchTST (0.456) beats Ridge (0.470) and ties DLinear with RevIN (0.457), and the gain comes from handling a level shift that RevIN, a one-line normalization, also handles. One seed, one dataset.

I compared seven forecasters on ETTh1 (hourly electricity-transformer data), from "repeat the last value" up to PatchTST, with every model scored the same way.

## Setup
- Data: ETTh1, 17,420 hourly rows (2016-07 to 2018-06), 7 columns, target OT.
- Split by rows: train 0-8640, val 8640-11520, test 11520-14400.
- Scaling: mean/std from the training rows only. Look-back L=336; horizons 96/192/336/720.
- Metrics: MSE and MAE on scaled data, over all 7 columns and over OT alone.
- Hyperparameters were chosen on the validation set only, never on test.

## Models
| Model | What it does |
|---|---|
| Naive | Repeats the last value |
| Seasonal naive | Repeats the last 24 hours |
| Ridge | One linear map from the 336-step window to the forecast, shared across columns |
| ARIMA(1,1,2) + Fourier | OT only; daily cycle as Fourier terms; fit once on train |
| DLinear | Moving-average trend and remainder, each through its own linear layer |
| DLinear + RevIN | DLinear with per-window normalization, undone on the output |
| PatchTST/42 | Transformer over 16-step patches, channel-independent |

## Stack
- Python 3.14, pandas, NumPy, matplotlib
- scikit-learn (Ridge), statsmodels (ARIMA, STL/MSTL, ADF/KPSS)
- PyTorch 2.15.0, CPU only (DLinear, RevIN, PatchTST)
- Streamlit (results viewer)
- Git/GitHub; code written with help from Claude Code

## What's in the repo
| Path | Contents |
|---|---|
| `src/` | Data loading and windows, metrics, and the models (baselines, Ridge, ARIMA, DLinear, PatchTST) |
| `run_*.py` | One script per model family; `run_all.py` runs the lot |
| `save_predictions.py`, `make_report.py` | Fixed forecast windows for plotting; final tables and figures |
| `results/` | `models.csv`, `baselines.csv`, `arima.csv`, equal-window files, `final_table.md`, `figures/` |
| `app.py` | Streamlit results viewer (reads only the files in `results/`) |
| `docs/` | EDA walkthrough (PDF) |

## What the EDA showed
- The load columns have a strong daily cycle; OT has a slow yearly drift plus a small daily cycle.
- OT's test-period mean sits about 1.34 training standard deviations below its training mean (distribution shift).
- On 2017-10-31, OT is exactly 7.95 for at least 24 hours (from 00:00), probably a sensor hold or a filled gap. It falls inside the test period, so every model is scored against it, and no model can anticipate a flat stretch.
- Full walkthrough: `docs/ETTh1_EDA_walkthrough.pdf`.

## Results
Full tables are in `results/final_table.md`; plots are in `results/figures/`.

Test MSE, all 7 columns, scaled:

| Model | 96 | 192 | 336 | 720 |
|---|---|---|---|---|
| Naive | 1.294 | 1.325 | 1.330 | 1.335 |
| Seasonal naive | 0.512 | 0.581 | 0.650 | 0.655 |
| Ridge | 0.370 | 0.404 | 0.433 | 0.470 |
| DLinear | 0.389 | 0.423 | 0.451 | 0.514 |
| DLinear + RevIN | 0.381 | 0.416 | 0.453 | 0.457 |
| PatchTST/42 | 0.372 | 0.409 | 0.443 | 0.456 |
| Paper DLinear | 0.375 | 0.405 | 0.439 | 0.472 |
| Paper PatchTST/42 | 0.375 | 0.414 | 0.431 | 0.449 |

Test MSE, OT only, scaled (the column with the distribution shift):

| Model | 96 | 192 | 336 | 720 |
|---|---|---|---|---|
| Naive | 0.069 | 0.092 | 0.113 | 0.129 |
| Ridge | 0.064 | 0.092 | 0.136 | 0.299 |
| DLinear | 0.103 | 0.108 | 0.174 | 0.417 |
| DLinear + RevIN | 0.053 | 0.067 | 0.077 | 0.096 |
| PatchTST/42 | 0.052 | 0.068 | 0.082 | 0.099 |

What this says:
- A plain Ridge matches the published DLinear on all columns (0.370 vs 0.375 MSE at H=96).
- On OT, RevIN is what makes DLinear work: MSE at H=720 falls from 0.417 to 0.096.
- PatchTST/42 reproduces the paper's numbers (within 0.012 MSE at every horizon), is about level with Ridge up to H=336, and is ahead of Ridge only at H=720. It is level with DLinear+RevIN at every horizon.
- On equal windows (every 24th test window, OT only), DLinear+RevIN and PatchTST are slightly better than ARIMA(1,1,2), but not conclusively.
- Differences of about 0.01 MSE are ties: one seed, no significance test.

## Limitations
- One seed per model.
- ARIMA is OT-only and scored on every 24th test window (91-117 heavily overlapping windows), so its numbers are not comparable with the full-test tables.
- PatchTST was trained on CPU. Architecture settings that differ from the paper's ETTh1 configuration (3 layers, 4 heads, D=16, F=128, dropout 0.2) are my choice, not the paper's: 2 encoder layers, model dimension 32, feed-forward size 64. Heads (4), dropout (0.2) and GELU match the paper. The training setup is also my own: learning rate 1e-4, batch size 32, up to 30 epochs with patience 3, and no learnable scale in the instance normalization. At H=336 and H=720 the best validation epoch was the first, so those scores partly reflect early stopping. I did not tune any of these on the test set.
- RevIN here has no learnable affine parameters, unlike the paper's version.
- A tuned PatchTST might do better; I did not run a hyperparameter search.

## How to run
Tested on Windows with PowerShell.

```powershell
git clone https://github.com/trishashenoy1-stack/Timeseries_Forecasting_PatchTST.git
cd Timeseries_Forecasting_PatchTST
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download `ETTh1.csv` from the [ETDataset repository](https://github.com/zhouhaoyi/ETDataset) and put it at `data/ETTh1.csv`.

| What you want | Command |
|---|---|
| See the results app (no training needed) | `streamlit run app.py` |
| Regenerate everything except PatchTST | `python run_all.py --skip-patchtst` |
| Regenerate everything, including PatchTST (about 30 min on CPU) | `python run_all.py` |
| Rebuild the tables and figures from saved results | `python make_report.py` |

The app only reads the committed files in `results/`, so it works without retraining.

## References
- Zeng, Chen, Zhang, Xu. *Are Transformers Effective for Time Series Forecasting?* AAAI 2023 (DLinear).
- Kim et al. *Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift.* ICLR 2022.
- Nie, Nguyen, Sinthong, Kalagnanam. *A Time Series is Worth 64 Words.* ICLR 2023 (PatchTST).
- Zhou et al. *Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting.* AAAI 2021.