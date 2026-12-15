"""PatchTST/42 (supervised forecasting only), following Section 3.1 of the paper.

Sizes (n_layers=2, n_heads=4, d_model=32, d_ff=64, dropout=0.2, lr=1e-4, batch 32,
max 30 epochs) are MY CHOICE for CPU training, not the paper's.
Paper settings fixed by the task: L=336, patch_len P=16, stride S=8 -> 42 patches.
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.metrics import mse


class BatchNormTokens(nn.Module):
    # BatchNorm1d wants (batch, features, length); tokens come as (batch, length, features)
    def __init__(self, d_model):
        super().__init__()
        self.bn = nn.BatchNorm1d(d_model)

    def forward(self, z):                               # z: (B*C, N, D)
        return self.bn(z.transpose(1, 2)).transpose(1, 2)


class EncoderLayer(nn.Module):
    # vanilla Transformer encoder layer, BatchNorm instead of LayerNorm, residual connections
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = BatchNormTokens(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(d_ff, d_model))
        self.norm2 = BatchNormTokens(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, z):                               # z: (B*C, N, D)
        a, _ = self.attn(z, z, z, need_weights=False)   # each patch attends to all 42 patches
        z = self.norm1(z + self.drop(a))                # residual + BatchNorm
        z = self.norm2(z + self.drop(self.ff(z)))       # feed-forward + residual + BatchNorm
        return z


class PatchTST(nn.Module):
    def __init__(self, L=336, H=96, patch_len=16, stride=8, d_model=32, n_heads=4, d_ff=64,
                 n_layers=2, dropout=0.2, head_dropout=0.0, eps=1e-5):
        super().__init__()
        self.patch_len, self.stride, self.eps = patch_len, stride, eps
        self.n_patches = (L - patch_len) // stride + 2                 # 42 for L=336
        self.pad = nn.ReplicationPad1d((0, stride))                    # repeat last value S times
        self.embed = nn.Linear(patch_len, d_model)                     # W_p: patch -> D
        self.pos = nn.Parameter(torch.empty(self.n_patches, d_model).uniform_(-0.02, 0.02))  # W_pos
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout)
                                     for _ in range(n_layers)])
        self.head = nn.Sequential(nn.Flatten(start_dim=-2), nn.Dropout(head_dropout),
                                  nn.Linear(self.n_patches * d_model, H))

    def forward(self, x):                               # x: (B, L, C)
        B, L, C = x.shape
        # instance normalization: each window, each channel, its own mean/std
        mean = x.mean(dim=1, keepdim=True)              # (B, 1, C)
        std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps)
        x = (x - mean) / std
        x = x.transpose(1, 2)                           # (B, C, L)
        x = self.pad(x)                                 # (B, C, L+S)
        x = x.unfold(-1, self.patch_len, self.stride)   # (B, C, N, P)
        x = x.reshape(B * C, self.n_patches, self.patch_len)   # channel-independence
        z = self.drop(self.embed(x) + self.pos)         # (B*C, N, D)
        for layer in self.layers:
            z = layer(z)
        z = z.reshape(B, C, self.n_patches, -1)         # (B, C, N, D)
        y = self.head(z)                                # flatten -> (B, C, N*D) -> (B, C, H)
        y = y.transpose(1, 2)                           # (B, H, C)
        return y * std + mean                           # undo instance normalization


def predict(model, X, batch_size=256):
    # X: numpy (N, L, C) -> numpy (N, H, C)
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            out.append(model(torch.from_numpy(X[i:i + batch_size])).numpy())
    return np.concatenate(out)


def train_patchtst(splits, L, H, seed=42, lr=1e-4, batch_size=32, max_epochs=30, patience=3,
                   verbose=True, **model_kwargs):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = PatchTST(L, H, **model_kwargs)
    Xtr, Ytr = splits["train"]
    Xv, Yv = splits["val"]
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr)),
                        batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    best_val, best_state, best_epoch, bad, epoch_secs = float("inf"), None, 0, 0, []
    for epoch in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total, n = 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = F.mse_loss(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
            n += len(xb)
        val = mse(predict(model, Xv), Yv)               # validation only, never test
        epoch_secs.append(time.perf_counter() - t0)
        improved = val < best_val
        if improved:
            best_val, best_state, best_epoch, bad = val, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
        if verbose:
            print(f"  epoch {epoch:2d}  train_mse={total / n:.4f}  val_mse={val:.4f}"
                  f"{'  *best' if improved else ''}  {epoch_secs[-1]:.1f}s", flush=True)
        if bad >= patience:
            break
    model.load_state_dict(best_state)                   # back to the best-validation checkpoint
    return model, {"epochs_run": epoch, "best_epoch": best_epoch, "best_val_mse": best_val,
                   "epoch_secs": epoch_secs}
