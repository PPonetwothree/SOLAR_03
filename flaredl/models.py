"""Neural forecasters. Input (batch, T, F) normalised features, output one logit."""
from __future__ import annotations

import torch
import torch.nn as nn


class LSTMForecaster(nn.Module):
    """Reads the 12 h history step by step; the final hidden state summarises how
    the region has been evolving (flux emergence, shear build-up)."""

    def __init__(self, n_features: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.inp = nn.Linear(n_features, hidden)
        self.lstm = nn.LSTM(hidden, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.LayerNorm(hidden + n_features), nn.Dropout(dropout),
                                  nn.Linear(hidden + n_features, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):
        h, _ = self.lstm(torch.relu(self.inp(x)))
        return self.head(torch.cat([h[:, -1], x[:, -1]], 1)).squeeze(1)


class CNN1DForecaster(nn.Module):
    """Dilated temporal convolutions (a small TCN). Sees trends at 12 min to ~8 h scales."""

    def __init__(self, n_features: int, width: int = 64, dropout: float = 0.2):
        super().__init__()
        layers, c = [], n_features
        for d in (1, 2, 4, 8):
            layers += [nn.Conv1d(c, width, 3, padding=d, dilation=d), nn.BatchNorm1d(width), nn.GELU()]
            c = width
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * width + n_features, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):
        h = self.conv(x.transpose(1, 2))                      # (B, W, T)
        z = torch.cat([h.mean(2), h[:, :, -1], x[:, -1]], 1)  # global + "now" summary
        return self.head(z).squeeze(1)


class MLPForecaster(nn.Module):
    """Last time step only: the neural analogue of the classical snapshot baseline."""

    def __init__(self, n_features: int, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x[:, -1]).squeeze(1)


MODELS = {"lstm": LSTMForecaster, "cnn1d": CNN1DForecaster, "mlp": MLPForecaster}


def build_model(name: str, n_features: int) -> nn.Module:
    return MODELS[name](n_features)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
