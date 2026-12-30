# Implements ST-RoIMamba for EEG and regional signals.

import torch
from torch import nn
import torch.nn.functional as F


def reference_scan(layer, seq):
    from mamba_ssm.ops.selective_scan_interface import selective_scan_ref

    x, gate = layer.in_proj(seq).transpose(1, 2).chunk(2, dim=1)
    x = layer.act(layer.conv1d(x)[..., :seq.size(1)])
    params = layer.x_proj(x.transpose(1, 2))
    dt, b, c = params.split([layer.dt_rank, layer.d_state, layer.d_state], -1)
    dt = F.linear(dt, layer.dt_proj.weight).transpose(1, 2)
    out = selective_scan_ref(x, dt, -layer.A_log.float().exp(), b.transpose(1, 2),
                             c.transpose(1, 2), layer.D.float(), z=gate,
                             delta_bias=layer.dt_proj.bias.float(), delta_softplus=True)
    return layer.out_proj(out.transpose(1, 2))


def cross_covariance(mixed, win, hop):
    b, d, t = mixed.shape
    assert d == 48 and t >= win
    x = mixed.unfold(-1, win, hop).permute(0, 2, 1, 3)
    x = F.normalize(x-x.mean(-1, keepdim=True), dim=-1, eps=1e-6)
    a, b1, c = x.chunk(3, dim=2)
    return torch.cat([(u @ v.transpose(-2, -1)).flatten(2)
                      for u, v in ((a, b1), (a, c), (b1, c))], dim=2)


class STRoIMamba(nn.Module):

    def __init__(self, regions, classes, *, hz=250, xyz_m=None):
        super().__init__()
        from mamba_ssm import Mamba

        if regions < 1 or classes < 2 or hz < 25:
            raise ValueError("invalid node count, class count or sample rate")
        self.regions = regions
        self.win, self.hop = round(.5*hz), round(.1*hz)
        self.register_buffer("locations", self._layout(xyz_m, regions) if xyz_m is not None else None)
        d = 48
        self.filters = nn.ModuleList(nn.Conv1d(1, 16, round(t*hz), padding="same", bias=False)
                                     for t in (.32, .16, .08))
        self.project = nn.Linear(96, d)
        self.drop = nn.Dropout(.1)
        self.state = Mamba(d_model=d, d_state=32, expand=2, d_conv=4)
        self.norm = nn.LayerNorm(d)
        self.pos = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, d))
        self.space = nn.MultiheadAttention(d, 4, dropout=.1, batch_first=True)
        self.snorm = nn.LayerNorm(d)
        self.s_score = nn.Linear(d, 1, bias=False)
        self.t_score = nn.Linear(d, 1, bias=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 64), nn.GELU(), nn.Dropout(.3),
                                  nn.Linear(64, classes))

        with torch.no_grad():
            for layer in self.filters:
                length = layer.kernel_size[0]
                t = (torch.arange(length)-(length-1)/2)/hz
                f = torch.linspace(6, 36, 16)[:, None]
                w = torch.hann_window(length, periodic=False)*torch.cos(2*torch.pi*f*t)
                layer.weight.copy_(F.normalize(w-w.mean(1, keepdim=True))[:, None]*.6)
        self.strength = nn.Parameter(torch.tensor(.85))
        self.stats = nn.BatchNorm1d(96)
        self.gate = nn.Linear(d, d, bias=False)
        axis = torch.linspace(-1., 1., 5)
        self.register_buffer("centers", torch.cartesian_prod(axis, axis, axis))
        self.spatial_fir = nn.Linear(len(self.centers), d, bias=False)
        self.power_bn = nn.BatchNorm1d(d)
        self.power_proj = nn.Linear(d, d, bias=False)
        self.cov = nn.Linear(3*16*16, d, bias=False)
        nn.init.zeros_(self.cov.weight)

    @staticmethod
    def _layout(xyz_m, n):
        if xyz_m is None:
            raise ValueError("provide head coordinates in signal row order")
        xyz = torch.as_tensor(xyz_m, dtype=torch.float32)
        if (xyz.shape != (n, 3) or not torch.isfinite(xyz).all() or
                xyz.abs().max() > .3 or len(torch.unique(xyz, dim=0)) != n):
            raise ValueError("expected distinct finite N x 3 head coordinates in metres")
        return xyz/.1

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):

        state_dict.pop(prefix+"pe", None)
        xyz = state_dict.get(prefix+"locations")
        if xyz is not None and self.locations is not None:
            torch.testing.assert_close(xyz.cpu(), self.locations.cpu(), rtol=1e-5, atol=1e-6,
                                       msg="checkpoint and input node layouts differ")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _features(self, x, xyz):
        b, _, n, t = x.shape
        w = x[:, 0]
        if n > 1:
            dist = (xyz[:, None]-xyz[None, :]).square().sum(-1)
            mask = torch.eye(n, dtype=torch.bool, device=x.device)
            adj = (-dist/.18).masked_fill(mask, -torch.inf).softmax(-1)
            w = w-self.strength*(adj @ w)
        waves = torch.cat([f(w.reshape(b*n, 1, t)) for f in self.filters], 1)

        def avg(z):
            return F.avg_pool1d(z, self.win, self.hop)


        dist = (xyz[:, None]-self.centers[None]).square().sum(-1)
        coeff = F.normalize(self.spatial_fir(torch.exp(-dist/(2*.3**2))), dim=0)
        mixed = torch.einsum("bndt,nd->bdt", waves.reshape(b, n, -1, t), coeff)
        power = (avg(mixed.square())-avg(mixed).square()).clamp_min(1e-8).log()
        power = self.power_proj(self.power_bn(power).transpose(1, 2))
        var = (avg(waves.square())-avg(waves).square()).clamp_min(1e-8).log()
        dual = torch.cat([avg(F.gelu(waves)), var], 1)
        z = self.project(self.stats(dual).transpose(1, 2))
        return z, power, self.cov(cross_covariance(mixed, self.win, self.hop))

    def extract_features(self, x, xyz_m=None):
        if x.ndim != 4 or x.size(1) != 1 or x.size(2) < 1 or x.size(3) < self.win:
            raise ValueError("expected (batch, 1, nodes, samples) covering at least one window")
        b, _, n, _ = x.shape
        xyz = self.locations
        if xyz_m is not None:
            xyz = self._layout(xyz_m, n).to(x.device)
        if xyz is None or len(xyz) != n:
            raise ValueError("missing or mismatched node coordinates")
        p = self.pos(xyz)
        z, power, cov = self._features(x, xyz)
        seq = self.norm(z)
        delta = self.state(seq) if seq.is_cuda else reference_scan(self.state, seq)
        z = (z+self.drop(delta)).view(b, n, z.shape[1], -1).transpose(1, 2)

        weights = self.t_score(z.mean(2)).softmax(1)
        z = (weights.unsqueeze(2)*z).sum(1)
        v = self.snorm(z)
        q = v+p
        z = z+self.drop(self.space(q, q, v, need_weights=False)[0])
        z = z*(1+self.gate(p).tanh())
        z = (z*self.s_score(z).softmax(1)).sum(1)
        if self.training:
            power = power+.15*torch.randn_like(power[:, :1, :])
            z = F.dropout(z, p=.15, training=True)
        return z+(weights*(power+cov)).sum(1)

    def forward(self, x, xyz_m=None):
        return self.head(self.extract_features(x, xyz_m)).log_softmax(-1)
