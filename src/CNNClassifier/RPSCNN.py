

import torch
import torch.nn as nn


class RPSCNN(nn.Module):

    def __init__(self, dropout_rate: float = 0.4):
        super().__init__()

        self.conv_block1 = nn.Sequential(
            nn.Conv2d(3,  32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),                        # 64→32
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv2d(64,  128, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),                        # 32→16
        )

        self.pool_flatten = nn.Sequential(
            nn.MaxPool2d(2),                        # 16→8
            nn.Flatten(),                           # 256*8*8 = 16384
        )

        self.classifier = nn.Sequential(
            nn.Linear(256 * 8 * 8, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.pool_flatten(x)
        return self.classifier(x)
