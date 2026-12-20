# Implements EEGNet.

import torch
import torch.nn as nn

from .utils import Conv2dWithNorm, LinearWithNorm


__all__ = ["EEGNet"]


class EEGNet(nn.Module):

    def __init__(
        self,
        nCh: int,
        nTime: int,
        nCls: int,
        F1: int = 8,
        C1: int = 63,
        D: int = 2,
        F2: int = 16,
        C2: int = 15,
        P1: int = 8,
        P2: int = 16,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()

        self.filter = nn.Sequential(
            nn.Conv2d(1, F1, (1, C1), padding=(0, C1 // 2), bias=False),
            nn.BatchNorm2d(F1),
        )

        self.depthwise_conv = nn.Sequential(
            Conv2dWithNorm(F1, D * F1, (nCh, 1), groups=F1, bias=False, max_norm=1),
            nn.BatchNorm2d(D * F1),
            nn.ELU(),
            nn.AvgPool2d((1, P1)),
            nn.Dropout(dropout),
        )

        self.separable_conv = nn.Sequential(
            nn.Conv2d(
                D * F1, D * F1, (1, C2), padding=(0, C2 // 2), groups=D * F1, bias=False
            ),
            nn.Conv2d(D * F1, F2, 1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, P2)),
            nn.Dropout(dropout),
        )

        self.flatten = nn.Flatten()
        self.fc = nn.Sequential(


            nn.Linear(self.get_size(nCh, nTime), nCls, bias=True),
            nn.LogSoftmax(dim=1),
        )

    def get_size(self, nCh, nTime):
        x = torch.randn(1, 1, nCh, nTime)
        out = self.filter(x)
        out = self.depthwise_conv(out)
        out = self.separable_conv(out)
        return self.flatten(out).size(1)

    def forward(self, x):
        out = self.filter(x)
        out = self.depthwise_conv(out)
        out = self.separable_conv(out)
        out = self.flatten(out)
        return self.fc(out)
