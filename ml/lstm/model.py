"""PyTorch Conv1D + BiLSTM + Temporal Attention model for turbofan RUL regression."""

from __future__ import annotations

import torch
import torch.nn as nn


class RUL_LSTM(nn.Module):
    """Optional Conv1D denoiser + (Bi)LSTM + Temporal Attention pooling outputting scalar RUL."""

    def __init__(
        self,
        n_features: int = 14,
        hidden_size: int = 48,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
        use_conv: bool = True,
        pooling: str = 'legacy',
        age: bool = False,
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.use_conv = use_conv
        self.pooling = pooling
        self.age = age

        if use_conv:
            self.conv = nn.Sequential(
                nn.Conv1d(n_features, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv1d(32, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5),
            )
            lstm_in = 32
        else:
            self.conv = None
            lstm_in = n_features

        out_dim = hidden_size * (2 if bidirectional else 1)

        self.lstm = nn.LSTM(
            input_size=lstm_in,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.norm = nn.LayerNorm(out_dim)
        self.attn = nn.Sequential(
            nn.Linear(out_dim, out_dim // 2),
            nn.Tanh(),
            nn.Linear(out_dim // 2, 1),
        )
        self.head = nn.Sequential(
            nn.Linear(out_dim * (2 if pooling == 'legacy' else 1) + int(age), 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor, age=None) -> torch.Tensor:
        if self.conv is not None:
            x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, (hidden, _) = self.lstm(x)                            # (batch, W, out_dim)
        out = self.norm(out)
        weights = torch.softmax(self.attn(out), dim=1)   # (batch, W, 1)
        context = torch.sum(weights * out, dim=1)        # (batch, out_dim)
        last_hidden = out[:, -1, :]                      # (batch, out_dim)
        combined = torch.cat([context, last_hidden], dim=-1)
        if self.pooling == "terminal":
            final = torch.cat([hidden[-2], hidden[-1]], dim=1) if self.bidirectional else hidden[-1]
            combined = self.norm(final)
        elif self.pooling == "attention":
            combined = context
        if self.age:
            combined = torch.cat([combined, age[:, None]], dim=1)
        return self.head(combined).squeeze(-1)
