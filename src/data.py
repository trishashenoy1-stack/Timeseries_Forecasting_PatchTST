import numpy as np
import pandas as pd

TRAIN_END = 12 * 30 * 24            # 8640
VAL_END = TRAIN_END + 4 * 30 * 24   # 11520
TEST_END = TRAIN_END + 8 * 30 * 24  # 14400


def load_scaled(path="data/ETTh1.csv"):
    df = pd.read_csv(path, parse_dates=["date"], index_col="date")
    values = df.to_numpy(dtype=np.float32)
    train = values[:TRAIN_END]
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    scaled = (values - mean) / std
    return scaled, list(df.columns), mean, std


def make_windows(data, start, end, L, H):
    X, Y = [], []
    for t in range(max(start, L), end - H + 1):
        X.append(data[t - L:t])
        Y.append(data[t:t + H])
    return np.stack(X), np.stack(Y)


def get_splits(L=336, H=96, path="data/ETTh1.csv"):
    data, cols, mean, std = load_scaled(path)
    return {
        "train": make_windows(data, 0, TRAIN_END, L, H),
        "val": make_windows(data, TRAIN_END, VAL_END, L, H),
        "test": make_windows(data, VAL_END, TEST_END, L, H),
    }, cols, mean, std