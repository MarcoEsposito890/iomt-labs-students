"""MyLSTM: a recurrent network for 1 s windows, for Lab 4 Part 3 (the notebook asks you to write its forward).

LSTM over the 50 samples (one step per sample, the same weights at every step) → the state after the
last sample → output layer (5 logits). With hidden = 32: 5 285 parameters, 243 360 MACs per window.
"""
import torch.nn as nn


class MyLSTM(nn.Module):
    def __init__(self, hidden=32, channels=6, classes=5):
        super().__init__()
        self.lstm = nn.LSTM(channels, hidden, batch_first=True)   # a state of `hidden` values
        self.out = nn.Linear(hidden, classes)                     # the last state → 5 logits

    def forward(self, x):                      # x: (B, 6, 50)
        x = x.permute(0, 2, 1)                 # (B, 50, 6): time first, as batch_first=True wants
        seq, _ = self.lstm(x)                  # (B, 50, hidden): one state per sample
        return self.out(seq[:, -1])            # (B, 5): the state after the last sample decides
