# Project: ETTh1 forecasting (do transformers beat simple models?)

## Setup
- Data: data/ETTh1.csv (gitignored), 17,420 hourly rows, 7 columns, target OT
- Split by rows: train 0-8640, val 8640-11520, test 11520-14400 (do not change)
- Scaler: mean/std fit on TRAIN ONLY (src/data.py). Never fit on val/test.
- Windows: input L=336, horizons H in {96,192,336,720}; targets stay inside their own split
- Metrics: MSE and MAE on SCALED data, all 7 columns plus OT-only
- Results: all go to results/baselines.csv with columns model,H,mse_all,mae_all,mse_OT,mae_OT

## Done
EDA notebook, src/data.py, metrics.py, baselines.py (naive, seasonal naive), ridge.py,
run_baselines.py, run_ridge.py. Baseline table verified: naive H=96 MSE 1.294,
seasonal naive 0.512, ridge 0.370.

## Rules
- Plan first, then write code. One task per session.
- Explain every new file in plain language with a small numeric example.
- Do not edit data.py's split or scaling without telling me first.
- Commit only when I say so.
- I am a first-year student learning this, so explain terms before using them.