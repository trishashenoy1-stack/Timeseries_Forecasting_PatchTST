import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.metrics import mse


class MovingAvg(nn.Module):
    # smooth each channel with a centred moving average; ends padded by repeating the edge value
    def __init__(self, kernel=25):
        super().__init__()
        self.kernel = kernel
        self.pad = (kernel - 1) // 2

    def forward(self, x):                       # x: (B, C, L)
        x = F.pad(x, (self.pad, self.pad), mode="replicate")
        return F.avg_pool1d(x, self.kernel, stride=1)   # back to (B, C, L)


class DLinear(nn.Module):
    def __init__(self, L, H, kernel=25, revin=False, eps=1e-5):
        super().__init__()
        self.revin = revin
        self.eps = eps
        self.moving_avg = MovingAvg(kernel)
        self.linear_trend = nn.Linear(L, H)     # shared across the 7 channels
        self.linear_remainder = nn.Linear(L, H)

    def forward(self, x):                       # x: (B, L, C)
        if self.revin:
            mean = x.mean(dim=1, keepdim=True)  # (B, 1, C): one mean per window per channel
            std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps)
            x = (x - mean) / std
        x = x.transpose(1, 2)                   # (B, C, L)
        trend = self.moving_avg(x)
        remainder = x - trend
        y = self.linear_trend(trend) + self.linear_remainder(remainder)   # (B, C, H)
        y = y.transpose(1, 2)                   # (B, H, C)
        if self.revin:
            y = y * std + mean
        return y


def predict(model, X, batch_size=1024):
    # X: numpy (N, L, C) -> numpy (N, H, C)
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            out.append(model(torch.from_numpy(X[i:i + batch_size])).numpy())
    return np.concatenate(out)


def train_dlinear(splits, L, H, revin=False, seed=42, lr=1e-3, batch_size=32,
                  max_epochs=20, patience=3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = DLinear(L, H, revin=revin)
    Xtr, Ytr = splits["train"]
    Xv, Yv = splits["val"]
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr)),
                        batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    best_val, best_state, best_epoch, bad = float("inf"), None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = F.mse_loss(model(xb), yb)
            loss.backward()
            opt.step()
        val = mse(predict(model, Xv), Yv)
        if val < best_val:
            best_val, best_state, best_epoch, bad = val, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)           # go back to the best-validation checkpoint
    return model, {"epochs_run": epoch, "best_epoch": best_epoch, "best_val_mse": best_val}
