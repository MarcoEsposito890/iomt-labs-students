"""MyCNN: a small CNN for 1 s windows (6 channels × 50 samples), for Lab 4 Part 2.

feature extractor: three blocks convolution → ReLU → max-pool (the length halves at each block)
classifier:        flatten → dense → ReLU → output (5 logits)

With the defaults: 14 581 parameters (57 KiB in float32), 155 744 MACs per window: it fits the node of Part 5.
To experiment, change one argument (run(..., model=MyCNN, kernel=9)) or copy the class and change a line.
"""
import torch.nn as nn


class MyCNN(nn.Module):
    def __init__(self, width=(16, 32, 32), kernel=5, hidden=32, channels=6, classes=5, T=50):
        super().__init__()
        c1, c2, c3 = width
        self.features = nn.Sequential(                                                     # the feature extractor
            nn.Conv1d(channels, c1, kernel, padding="same"), nn.ReLU(), nn.MaxPool1d(2),   # (B, c1, 25)
            nn.Conv1d(c1, c2, kernel, padding="same"), nn.ReLU(), nn.MaxPool1d(2),         # (B, c2, 12)
            nn.Conv1d(c2, c3, kernel, padding="same"), nn.ReLU(), nn.MaxPool1d(2))         # (B, c3, 6)
        self.classifier = nn.Sequential(                                                   # the classifier
            nn.Flatten(),                                                                  # (B, c3 · 6)
            nn.Linear(c3 * (T // 8), hidden), nn.ReLU(),                                   # (B, hidden)
            nn.Linear(hidden, classes))                                                    # (B, 5): logits

    def forward(self, x):                      # x: (B, 6, 50)
        return self.classifier(self.features(x))
