# Decodes regional time series with slice-aware Mamba and hyperbolic contrastive learning.

import math

import torch
from torch import nn
from torch.nn import functional as F


class SliceFeatureEmbedding(nn.Module):
    def __init__(self, regions, samples, width, slices):
        super().__init__()
        self.length = math.ceil(samples / slices)
        self.padding = self.length * slices - samples
        self.spatial = nn.Conv1d(regions, width, 1, bias=False)
        self.temporal = nn.Conv1d(width, width, self.length, stride=self.length, groups=width, bias=False)

    def forward(self, x):
        x = F.pad(self.spatial(x), (0, self.padding))
        return self.temporal(x).transpose(1, 2)


def reference_mamba(block, tokens):
    signal, gate = block.in_proj(tokens).chunk(2, dim=-1)
    signal = block.conv1d(signal.transpose(1, 2))[..., :tokens.size(1)]
    signal = F.silu(signal.transpose(1, 2))
    delta, b, c = torch.split(block.x_proj(signal),
                              [block.dt_rank, block.d_state, block.d_state], dim=-1)
    delta = F.softplus(block.dt_proj(delta))
    a = -block.A_log.exp()
    state = signal.new_zeros(len(tokens), block.d_inner, block.d_state)
    outputs = []
    for i in range(tokens.size(1)):
        dt = delta[:, i, :, None]
        u = signal[:, i]
        state = (dt * a).exp() * state + dt * u.unsqueeze(-1) * b[:, i, None, :]
        outputs.append((state * c[:, i, None, :]).sum(-1) + block.D * u)
    return block.out_proj(torch.stack(outputs, 1) * F.silu(gate))


class SliceAwareScanning(nn.Module):
    def __init__(self, cfg, layer):
        super().__init__()
        from mamba_ssm import Mamba
        self.norm = nn.LayerNorm(cfg["width"])
        self.mamba = Mamba(d_model=cfg["width"], d_state=cfg["state"],
                           d_conv=cfg["d_conv"], expand=cfg["expand"])
        generator = torch.Generator().manual_seed(cfg["seed"] + layer)
        self.register_buffer("permutation", torch.randperm(cfg["slices"], generator=generator))

    def forward(self, tokens):
        order = torch.randperm(tokens.size(1), device=tokens.device) if self.training else self.permutation
        scans = torch.cat([tokens, tokens.flip(1), tokens[:, order]], dim=0)
        normalized = self.norm(scans)
        update = self.mamba(normalized) if scans.is_cuda else reference_mamba(self.mamba, normalized)
        direct, reverse, shuffled = (scans + update).chunk(3)
        return direct + reverse.flip(1) + shuffled[:, torch.argsort(order)]


class MIDGHCLSource(nn.Module):
    def __init__(self, regions, cfg):
        super().__init__()
        self.shape = (len(cfg["bands"]), regions, cfg["hz"] * 4)
        self.embedding = SliceFeatureEmbedding(regions, self.shape[-1], cfg["width"], cfg["slices"])
        self.scans = nn.Sequential(*(SliceAwareScanning(cfg, i) for i in range(cfg["blocks"])))
        self.norm = nn.LayerNorm(cfg["width"])
        self.projector = nn.Sequential(nn.Linear(cfg["width"], cfg["projection"]), nn.ELU())
        self.classifier = nn.Linear(cfg["projection"], cfg["classes"])

    def features(self, x):
        if x.shape[1:] != self.shape:
            raise ValueError(f"Expected batch x {self.shape}, got {tuple(x.shape)}")
        tokens = self.scans(self.embedding(x.flatten(0, 1)))
        v = self.norm(tokens.unflatten(0, (len(x), x.size(1))).mean((1, 2)))
        z = self.projector(v)
        return self.classifier(z), v, z

    def forward(self, x):
        return self.features(x)[0].log_softmax(dim=-1)


def domain_alignment(z, subjects, limit):
    unique = torch.unique(subjects)
    if len(unique) < 2:
        raise ValueError("CORAL requires multiple training subjects")
    if len(unique) > limit:
        unique = unique[torch.randperm(len(unique), device=z.device)[:limit]]
    mask = (unique[:, None] == subjects[None, :]).to(z.dtype)
    count = mask.sum(1)
    if (count < 2).any():
        raise ValueError("CORAL requires two trials per represented subject")
    centered = z[None] - ((mask @ z) / count[:, None])[:, None]
    centered = centered * mask.unsqueeze(-1)
    cov = centered.transpose(1, 2).bmm(centered) / (count - 1)[:, None, None]
    return cov.var(dim=0, unbiased=True).mean() / 2


def hyperbolic_contrast(v, labels, curvature, temperature):
    radius = v.norm(dim=1, keepdim=True).clamp_min(1e-8)
    points = v * (torch.tanh(math.sqrt(curvature) * radius) / (2 * radius))
    boundary = (1 - curvature * points.square().sum(1)).clamp_min(1e-7)
    separation = torch.cdist(points, points, compute_mode="donot_use_mm_for_euclid_dist")
    ratio = separation * (curvature / torch.outer(boundary, boundary)).sqrt()
    logits = -2 * torch.asinh(ratio) / (math.sqrt(curvature) * temperature)
    same = labels[:, None].eq(labels)
    positives = same.clone().fill_diagonal_(False)
    log_probs = logits.masked_fill(~same, -torch.inf).log_softmax(1)
    sums = log_probs.masked_fill(~positives, 0).sum(1)
    return -(sums / positives.sum(1).clamp_min(1)).sum()


def objective(model, x, y, subjects, cfg):
    logits, v, z = model.features(x)
    ce = F.cross_entropy(logits, y)
    da = domain_alignment(z, subjects, cfg["max_domains"]) if cfg["alignment"] else ce.new_zeros(())
    hcl = hyperbolic_contrast(v, y, cfg["curvature"], cfg["temperature"])
    loss = ce + cfg["alignment"] * da + cfg["contrast"] * hcl
    return loss, logits, torch.stack((ce, da, hcl)).detach()
