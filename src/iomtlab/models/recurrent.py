"""LSTMNet: a recurrent network on the raw window, for Lab 4 Part 3.

    input (B, C, T)  ->  permute to (B, T, C), as nn.LSTM wants with batch_first
    LSTM(C, hidden, layers)     one step per sample, the same weights at every step
    last step  h[T-1]           (B, hidden): the state after the whole window
    Linear(hidden, K)           the logits

With hidden = 64 and one layer: 18 757 parameters and 896 320 MACs per window
(4 * (6 * 64 + 64 * 64) * 50 + 64 * 5), the LSTM of block 2.1b, «CNN, RNN, TCN:
what a decision costs». The MACs count the four gates at every step
(models.cost.module_macs); the 5 * hidden sigmoid/tanh per step are not MACs.
"""
from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["LSTMNet"]


class LSTMNet(nn.Module):
    """LSTM over the samples of the window, classifier on the last state. Input (B, C, T)."""

    def __init__(self, in_channels: int | None = None, num_classes: int | None = None,
                 hidden: int = 32, layers: int = 1):
        super().__init__()
        from iomtlab.spec import active      # canali e classi del dataset attivo
        S = active()
        in_channels = in_channels or S.n_channels
        num_classes = num_classes or S.n_classes
        self.hidden, self.layers = hidden, layers
        self.lstm = nn.LSTM(in_channels, hidden, num_layers=layers, batch_first=True)
        self.out = nn.Linear(hidden, num_classes)

    def config(self) -> dict:
        """The constructor arguments that change the architecture."""
        return {"hidden": self.hidden, "layers": self.layers}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq, _ = self.lstm(x.permute(0, 2, 1))   # (B, T, C) in, (B, T, hidden) out: one state per step
        return self.out(seq[:, -1])              # the state after the last sample decides
