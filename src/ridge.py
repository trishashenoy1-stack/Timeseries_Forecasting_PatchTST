import numpy as np
from sklearn.linear_model import Ridge


def to_channel_rows(X, Y):
    # (N, L, C) -> (N*C, L): every channel of every window becomes one row
    N, L, C = X.shape
    Xr = X.transpose(0, 2, 1).reshape(N * C, L)
    Yr = Y.transpose(0, 2, 1).reshape(N * C, -1)
    return Xr, Yr


def from_channel_rows(P, N, C):
    H = P.shape[1]
    return P.reshape(N, C, H).transpose(0, 2, 1)


def fit_ridge(train, alpha):
    Xr, Yr = to_channel_rows(*train)
    return Ridge(alpha=alpha).fit(Xr, Yr)


def predict_ridge(model, X):
    N, L, C = X.shape
    Xr = X.transpose(0, 2, 1).reshape(N * C, L)
    return from_channel_rows(model.predict(Xr), N, C)