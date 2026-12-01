"""MyCNNLSTM: convolution and recurrence together (a small DeepConvLSTM), for Lab 4 Part 4.

two convolutions without pooling: one feature vector per sample → LSTM over the 50 vectors →
the last state → output layer. With the defaults: 8 357 parameters, 395 360 MACs per window.
"""
import torch.nn as nn


class MyCNNLSTM(nn.Module):
    def __init__(self, filters=16, kernel=5, hidden=32, channels=6, classes=5):
        super().__init__()
        self.features = nn.Sequential(                                                   # length stays 50
            nn.Conv1d(channels, filters, kernel, padding="same"), nn.ReLU(),
            nn.Conv1d(filters, filters, kernel, padding="same"), nn.ReLU())
        self.lstm = nn.LSTM(filters, hidden, batch_first=True)
        self.out = nn.Linear(hidden, classes)

    def forward(self, x):                      # x: (B, 6, 50)
        z = self.features(x).permute(0, 2, 1)  # (B, 50, filters): one feature vector per sample
        seq, _ = self.lstm(z)                  # (B, 50, hidden)
        return self.out(seq[:, -1])            # (B, 5)
