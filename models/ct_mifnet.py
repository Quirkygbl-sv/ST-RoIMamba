# Implements CT-MIFNet.

import math

import numpy as np
from scipy.linalg import eigh
import torch
from torch import nn
from torch.nn import functional as F


def spatial_filters(x, y, classes):
    channels = x.shape[2]
    if channels < 4 or not np.array_equal(np.unique(y), np.arange(classes)):
        raise ValueError("invalid CSP channels or missing class")
    sums = np.zeros((classes, channels, channels))
    counts = np.bincount(y)
    for i in range(0, len(y), 64):
        z = x[i:i+64, 0].astype(np.float64)
        cov = z @ z.transpose(0, 2, 1)
        cov /= np.maximum(cov.trace(axis1=1, axis2=2)[:, None, None], 1e-15)
        labels = y[i:i+64]
        for k in range(classes):
            sums[k] += cov[labels == k].sum(0)
    rows = []
    for k in range(classes):
        pos = sums[k]/counts[k]
        neg = (sums.sum(0)-sums[k])/(len(y)-counts[k])
        _, w = eigh(pos, pos+neg+np.eye(channels)*1e-6)
        w = w[:, :-5:-1].T

        rows.extend(w*np.sign(w[np.arange(4), np.abs(w).argmax(1)])[:, None])
    return torch.from_numpy(np.array(rows, dtype=np.float32))


class Embedding(nn.Module):
    def __init__(self, channels, samples):
        super().__init__()
        self.scales = nn.ModuleList([
            nn.Sequential(nn.Conv2d(1, 4, (1, round(samples/4 * duration)), padding="same"),
                          nn.BatchNorm2d(4), nn.LeakyReLU(.3), nn.Dropout(.3))
            for duration in (.64, .32, .16, .08)
        ])
        self.project = nn.Sequential(
            nn.Conv2d(16, 64, (channels, 1), padding="same"),
            nn.BatchNorm2d(64), nn.LeakyReLU(.5),
            nn.Conv2d(64, 128, (channels, 4), stride=(channels, 4)),
            nn.BatchNorm2d(128), nn.LeakyReLU(.3), nn.Conv2d(128, 128, 1))
        angles = torch.arange(samples//4)[:, None] * 10000.**(-torch.arange(64)/64.)
        self.register_buffer("position", torch.stack([angles.sin(), angles.cos()], -1).flatten(1))
        self.drop = nn.Dropout(.3)

    def forward(self, x):
        x = self.project(torch.cat([op(x) for op in self.scales], dim=1))
        return self.drop(x.flatten(2).transpose(1, 2) + self.position)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(128, 96)
        self.mix = nn.Linear(32, 128)
        self.norm = nn.Sequential(nn.Dropout(.3), nn.LayerNorm(128))
        self.ff = nn.Sequential(nn.Linear(128, 512), nn.ReLU(), nn.Dropout(.3), nn.Linear(512, 128))

    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, 4, 8).permute(2, 0, 3, 1, 4)
        result = F.scaled_dot_product_attention(q, k, v, dropout_p=.3 if self.training else 0.,
                                                scale=1/math.sqrt(128))
        z = self.norm(x + self.mix(result.transpose(1, 2).reshape(b, n, 32)))
        return x + self.norm(z + self.ff(z))


class Fusion(nn.Module):
    def __init__(self, tokens):
        super().__init__()
        self.token = nn.Linear(2*tokens, tokens)
        self.feature = nn.Linear(256, 128)
        self.q = nn.Linear(128, 128)
        self.k = nn.Linear(128, 128)
        self.v = nn.Linear(128, 128)
        self.out = nn.Linear(128, 128)
        self.drop = nn.Dropout(.3)
        self.norm = nn.LayerNorm(128)

    def forward(self, f, t):
        b, n, _ = t.shape
        a = self.token(torch.cat((f, t), 1).transpose(1, 2)).transpose(1, 2)
        z = self.feature(torch.cat((f, t), 2))

        def heads(x):
            return x.reshape(b, n, 4, 32).transpose(1, 2)

        q = F.normalize(heads(self.q(z)), dim=-1)
        k = F.normalize(heads(self.k(a)), dim=-1)
        weight = (q.transpose(-1, -2) @ k) / math.sqrt(32)
        result = heads(self.v(a)) @ self.drop(weight.softmax(-1)).transpose(-1, -2)
        out = self.out(result.transpose(1, 2).reshape(b, n, 128))
        return z + self.norm(self.drop(z + out))


class CTMIFNet(nn.Module):
    def __init__(self, channels, samples, classes):
        super().__init__()
        self.classes = classes
        self.register_buffer("csp", torch.zeros(4*classes, channels))
        self.temporal = Embedding(4*classes, samples)
        self.spectral = Embedding(4*classes, samples)
        self.normalize = nn.LayerNorm(samples)
        self.shared = nn.Sequential(*(Encoder() for _ in range(3)))
        self.fusion = Fusion(samples//4)
        self.head = nn.Sequential(
            nn.Conv2d(1, 16, (15, 16), stride=(15, 16), bias=False), nn.ReLU(),
            nn.Dropout(.3), nn.Flatten(), nn.Linear((samples//4//15)*128, 256),
            nn.ELU(), nn.Dropout(.5), nn.Linear(256, 32), nn.ELU(), nn.Dropout(.3),
            nn.Linear(32, classes), nn.LogSoftmax(1))

    @torch.no_grad()
    def constrain(self):
        for layer in (self.temporal.project[0], self.temporal.project[3],
                      self.spectral.project[0], self.spectral.project[3], self.head[4]):
            layer.weight.renorm_(2, 0, 2.)

    def forward(self, x):
        x = self.csp @ x
        freq = torch.fft.fft(x, dim=-1).abs()
        t = self.shared(self.temporal(x))
        f = self.shared(self.spectral(self.normalize(freq)))
        return self.head(self.fusion(f, t).unsqueeze(1))
