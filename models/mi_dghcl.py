# Implements MI-DGHCL.

import math

import torch
from torch import nn
import torch.nn.functional as F


class SliceScan(nn.Module):
    def __init__(self, width, state, slices, seed):
        super().__init__()
        from mamba_ssm import Mamba
        self.norm = nn.LayerNorm(width)
        self.ssm = Mamba(d_model=width, d_state=state, d_conv=4, expand=2)

        self.register_buffer("eval_order", torch.randperm(
            slices, generator=torch.Generator().manual_seed(seed)))

    def forward(self, x):
        order = (torch.randperm(x.size(1), device=x.device) if self.training
                 else self.eval_order)
        stacked = torch.cat((x, x.flip(1), x.index_select(1, order)), dim=0)
        z = self.norm(stacked)
        if z.is_cuda:
            y = self.ssm(z)
        else:
            from models.st_roimamba import reference_scan
            y = reference_scan(self.ssm, z)
        forward, backward, shuffled = (stacked+y).chunk(3, dim=0)
        return forward + backward.flip(1) + shuffled.index_select(1, order.argsort())


class MIDGHCL(nn.Module):
    def __init__(self, channels, hz, classes, slices, width=32, state=16, projection=16,
                 seed=42):
        super().__init__()
        self.channels, self.samples = channels, hz*4
        if not 1 < slices <= self.samples:
            raise ValueError("invalid number of slices")
        k = math.ceil(self.samples / slices)
        self.pad = slices*k - self.samples
        self.embed = nn.Sequential(
            nn.Conv1d(channels, width, 1, bias=False),
            nn.Conv1d(width, width, k, stride=k, groups=width))
        self.blocks = nn.Sequential(*(SliceScan(width, state, slices, seed+i)
                                      for i in range(2)))
        self.norm = nn.LayerNorm(width)
        self.project = nn.Sequential(nn.Linear(width, projection), nn.ELU())
        self.head = nn.Linear(projection, classes)

    def encode(self, x):
        if x.ndim == 3:
            x = x.unsqueeze(1)
        if x.ndim != 4 or x.shape[2:] != (self.channels, self.samples):
            raise ValueError("expected B x [bands x] electrodes x 4 seconds")
        tokens = self.embed(F.pad(x.flatten(0, 1), (0, self.pad))).transpose(1, 2)
        pooled = self.blocks(tokens).mean(1).reshape(len(x), x.size(1), -1).mean(1)
        return self.norm(pooled)

    def forward(self, x):
        return self.head(self.project(self.encode(x)))


def covariance_alignment(z, domains):
    ids = domains.unique()
    if len(ids) > 20:
        ids = ids[torch.randperm(len(ids), device=z.device)[:20]]
    if len(ids) < 2:
        raise ValueError("expected multiple training subjects")
    covs = []
    for group in ids:
        part = z[domains == group]
        if len(part) < 2:
            raise ValueError("need two or more samples per subject")
        centered = part - part.mean(0)
        covs.append(centered.T @ centered / (len(part)-1))
    cov = torch.stack(covs)

    return (cov - cov.mean(0)).square().mean() * len(covs)/(2*(len(covs)-1))


def poincare_distance(v, curvature):
    if curvature <= 0:
        raise ValueError("curvature must be positive")
    root = math.sqrt(curvature)
    r = v.norm(dim=1, keepdim=True).clamp_min(1e-7)

    u = v * ((root*r).tanh().clamp_max(1-1e-5) / r)
    margin = (1 - u.square().sum(1)).clamp_min(1e-6)
    delta = (u[:, None] - u[None, :]).norm(dim=-1)
    return (2/root) * torch.asinh(delta / (margin[:, None]*margin[None, :]).sqrt())


def hyperbolic_contrast(v, labels, temperature, curvature, denominator="paper"):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    same = labels[:, None] == labels[None, :]
    other = ~torch.eye(len(labels), device=v.device, dtype=torch.bool)
    positives = same & other
    keep = positives.any(1)
    if not keep.any():
        return v.sum()*0
    if denominator not in ("paper", "supcon"):
        raise ValueError("unknown contrastive denominator")
    mask = same if denominator == "paper" else other
    logits = -poincare_distance(v, curvature) / temperature
    logp = F.log_softmax(logits[keep].masked_fill(~mask[keep], -torch.inf), dim=1)
    pos = positives[keep]
    return -(logp.masked_fill(~pos, 0).sum(1) / pos.sum(1)).sum()


def objective(model, x, y, domains, cfg):

    v = model.encode(x)
    z = model.project(v)
    logits = model.head(z)
    ce = F.cross_entropy(logits, y)
    align = contrast = ce.new_zeros(())
    if cfg["protocol"] == "LOSO":
        align = covariance_alignment(z, domains)
        contrast = hyperbolic_contrast(v, y, cfg["temperature"], cfg["curvature"],
                                        cfg["hcl_denominator"])
    loss = ce + cfg["alignment"]*align + cfg["contrast"]*contrast
    return loss, logits, torch.stack((ce, align, contrast)).detach()
