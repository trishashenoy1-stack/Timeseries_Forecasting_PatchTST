"""ARIMA on the OT column only, with Fourier terms for the daily (24-hour) cycle.

Fit once on the training rows, then reuse the fitted parameters on each test
window's own 336-hour history (no refitting per window).
"""
import numpy as np
from statsmodels.tsa.arima.model import ARIMA

PERIOD = 24  # hours in one daily cycle


def fourier(idx, K, period=PERIOD):
    # sin/cos waves with period 24h, 12h, ... (K pairs). idx = absolute row numbers,
    # so the waves line up with the real hour of day in every window.
    idx = np.asarray(idx, dtype=float)
    cols = []
    for k in range(1, K + 1):
        angle = 2 * np.pi * k * idx / period
        cols += [np.sin(angle), np.cos(angle)]
    return np.column_stack(cols)


def fit_arima(y_train, order, K, start=0):
    # y_train: 1-D OT values; start: absolute row number of y_train[0]
    idx = np.arange(start, start + len(y_train))
    return ARIMA(y_train, exog=fourier(idx, K), order=order).fit()


def forecast_windows(res, y, starts, L, H, K):
    # For each forecast start s: history = y[s-L:s], forecast rows s .. s+H-1.
    preds = np.empty((len(starts), H))
    for i, s in enumerate(starts):
        hist_idx = np.arange(s - L, s)
        fut_idx = np.arange(s, s + H)
        r = res.apply(y[s - L:s], exog=fourier(hist_idx, K), refit=False)
        preds[i] = r.forecast(H, exog=fourier(fut_idx, K))
    return preds
