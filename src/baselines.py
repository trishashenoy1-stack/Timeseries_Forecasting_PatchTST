import numpy as np


def naive(X, H):
    # repeat the last observed value H times
    return np.repeat(X[:, -1:, :], H, axis=1)


def seasonal_naive(X, H, period=24):
    # repeat the last `period` hours until H steps are filled
    last = X[:, -period:, :]
    reps = int(np.ceil(H / period))
    return np.tile(last, (1, reps, 1))[:, :H, :]