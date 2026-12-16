"""Frozen continuous 1D/2D CNN + one contextual Transformer architecture."""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .objective import Spectrum, ema_coefficient, normalize, supported_losses


class DeterministicFrequencyPool(torch.autograd.Function):
    """Stock adaptive-pool forward, deterministic overlap accumulation backward.

    Width is preserved (250/125/63). The four frequency bins overlap, so the CUDA
    builtin backward uses atomic additions. Explicitly summing four padded
    contributions preserves the same derivative without unordered atomics.
    """

    @staticmethod
    def forward(ctx, x):
        ctx.shape = x.shape
        return F.adaptive_avg_pool2d(x, (4, x.shape[-1]))

    @staticmethod
    def backward(ctx, g):
        b, c, h, w = ctx.shape
        parts = []
        for i in range(4):
            lo = (i * h) // 4
            hi = ((i + 1) * h + 3) // 4
            part = g[:, :, i : i + 1, :].expand(b, c, hi - lo, w) / (hi - lo)
            parts.append(F.pad(part, (0, 0, lo, h - hi)))
        return torch.stack(parts, 0).sum(0)


_UPSAMPLE_ADJOINT_CACHE = {}


class DeterministicLinearUpsample1d(torch.autograd.Function):
    """Stock linear interpolate forward, deterministic finite-gather backward.

    Matches F.interpolate(mode='linear', align_corners=False) forward exactly
    while replacing CUDA upsample_linear1d_backward's unordered atomicAdd with
    a fixed-order gather/sum over each input coordinate's output support.
    """

    @staticmethod
    def forward(ctx, x, length):
        ctx.lin = x.shape[-1]
        ctx.lout = int(length)
        return F.interpolate(x, size=ctx.lout, mode="linear", align_corners=False)

    @staticmethod
    def backward(ctx, g):
        lin, lout = ctx.lin, ctx.lout
        key = (lin, lout, g.device, g.dtype)
        if key not in _UPSAMPLE_ADJOINT_CACHE:
            scale = lin / lout
            r = ((torch.arange(lout, dtype=torch.float64) + 0.5) * scale - 0.5).clamp(
                min=0.0
            )
            i0 = r.floor().long()
            w1 = r - i0.to(torch.float64)
            over = i0 >= (lin - 1)
            i0 = i0.clamp(max=lin - 1)
            i1 = (i0 + 1).clamp(max=lin - 1)
            w1 = torch.where(over, torch.zeros_like(w1), w1)
            w0 = 1.0 - w1
            terms_o = [[] for _ in range(lin)]
            terms_w = [[] for _ in range(lin)]
            for o in range(lout):
                j0, j1 = int(i0[o]), int(i1[o])
                terms_o[j0].append(o)
                terms_w[j0].append(float(w0[o]))
                terms_o[j1].append(o)
                terms_w[j1].append(float(w1[o]))
            kmax = max(len(t) for t in terms_o)
            idx = torch.zeros((kmax, lin), dtype=torch.long)
            coeff = torch.zeros((kmax, lin), dtype=g.dtype)
            for j in range(lin):
                for k, (oo, ww) in enumerate(zip(terms_o[j], terms_w[j])):
                    idx[k, j] = oo
                    coeff[k, j] = ww
            _UPSAMPLE_ADJOINT_CACHE[key] = (idx.to(g.device), coeff.to(g.device))
        idx, coeff = _UPSAMPLE_ADJOINT_CACHE[key]
        return (g[:, :, idx] * coeff).sum(dim=2), None


def initialize(m):
    if isinstance(m, (nn.Conv1d, nn.Conv2d)):
        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.GroupNorm, nn.LayerNorm)):
        if m.weight is not None:
            nn.init.ones_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.MultiheadAttention):
        nn.init.xavier_uniform_(m.in_proj_weight)
        nn.init.zeros_(m.in_proj_bias)


class Residual(nn.Module):
    def __init__(self, dim, cin, cout, k, stride):
        super().__init__()
        conv = nn.Conv1d if dim == 1 else nn.Conv2d
        pad = k // 2 if dim == 1 else tuple(x // 2 for x in k)
        self.main = nn.Sequential(
            conv(cin, cout, k, stride=stride, padding=pad, bias=False),
            nn.GroupNorm(8, cout),
            nn.GELU(),
            conv(cout, cout, k, padding=pad, bias=False),
            nn.GroupNorm(8, cout),
        )
        same_stride = stride == 1 if dim == 1 else all(s == 1 for s in stride)
        self.skip = (
            nn.Identity()
            if cin == cout and same_stride
            else conv(cin, cout, 1, stride=stride, bias=False)
        )

    def forward(self, x):
        return F.gelu(self.main(x) + self.skip(x))


class Encoder(nn.Module):
    def __init__(self, mu=None, std=None, hop=10, time_only=False, freq_only=False):
        super().__init__()
        self.hop = hop
        self.time_only = time_only
        self.freq_only = freq_only
        if hop not in (10, 20, 40):
            raise ValueError("Unsupported physical hop")
        if time_only and freq_only:
            raise ValueError("Cannot enable both time_only and freq_only")
        if not time_only:
            self.spectrum = Spectrum(mu, std, hop)
        if not freq_only:
            self.time = nn.Sequential(
                nn.Conv1d(3, 32, 7, padding=3, bias=False),
                nn.GroupNorm(8, 32),
                nn.GELU(),
                Residual(1, 32, 32, 5, 2),
                Residual(1, 32, 64, 5, 5),
                Residual(1, 64, 128, 5, hop // 10),
            )
        if not time_only:
            self.frequency = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1, bias=False),
                nn.GroupNorm(8, 16),
                nn.GELU(),
                Residual(2, 16, 32, (3, 3), (2, 1)),
                Residual(2, 32, 64, (3, 3), (2, 1)),
            )
        fusion_dim = 128 if time_only else 256 if freq_only else 384
        self.fusion = nn.Sequential(nn.Linear(fusion_dim, 128), nn.LayerNorm(128))
        layer = nn.TransformerEncoderLayer(
            128,
            4,
            512,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.context = nn.TransformerEncoder(
            layer, 3, norm=nn.LayerNorm(128), enable_nested_tensor=False
        )
        pos = torch.arange(250)[:: hop // 10][:, None]
        rate = torch.exp(torch.arange(0, 128, 2) * (-math.log(10000) / 128))
        pe = torch.zeros(len(pos), 128)
        pe[:, 0::2] = torch.sin(pos * rate)
        pe[:, 1::2] = torch.cos(pos * rate)
        self.register_buffer("position", pe)
        self.apply(
            initialize
        )  # Reinitialize independently after Transformer layer cloning.

    def encode_local(self, normalized_wave, physical, visible):
        if self.freq_only:
            f = self.frequency(self.spectrum(normalized_wave, physical, visible))
            values = DeterministicFrequencyPool.apply(f).flatten(1, 2)
        else:
            value = normalized_wave.masked_fill(~(physical & visible), 0)
            t = self.time(torch.stack([value, physical.float(), visible.float()], 1))
            if self.time_only:
                values = t
            else:
                f = self.frequency(self.spectrum(normalized_wave, physical, visible))
                f = DeterministicFrequencyPool.apply(f).flatten(1, 2)
                values = torch.cat([t, f], 1)
        return self.fusion(values.transpose(1, 2))

    def contextualize(self, local_seq):
        return self.context(local_seq + self.position[None])

    def forward(self, x, p, v):
        return self.contextualize(self.encode_local(x, p, v))


class WaveDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList()
        for cin, cout, k in [(128, 128, 3), (128, 64, 5), (64, 32, 5), (32, 16, 5)]:
            self.layers.append(
                nn.Sequential(
                    nn.Conv1d(cin, cout, k, padding=k // 2, bias=False),
                    nn.GroupNorm(8, cout),
                    nn.GELU(),
                )
            )
        self.out = nn.Conv1d(16, 1, 3, padding=1)
        self.apply(initialize)

    def forward(self, z):
        x = z.transpose(1, 2)
        for layer, length in zip(self.layers, [z.shape[1], 500, 1250, 2500]):
            if x.shape[-1] != length:
                x = DeterministicLinearUpsample1d.apply(x, length)
            x = layer(x)
        return self.out(x)[:, 0]


class SSLModel(nn.Module):
    def __init__(
        self,
        mu=None,
        std=None,
        hop=10,
        time_only=False,
        freq_only=False,
        latent=True,
        wave=True,
        wave_weight=0.1,
    ):
        super().__init__()
        self.hop = hop
        self.latent = latent
        self.wave = wave
        self.wave_weight = float(wave_weight)
        self.time_only = bool(time_only)
        self.freq_only = bool(freq_only)
        if not (latent or wave):
            raise ValueError("Empty SSL objective")
        self.student = Encoder(mu, std, hop, time_only=time_only, freq_only=freq_only)
        if latent:
            self.predictor = nn.Sequential(
                nn.LayerNorm(128), nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 128)
            )
            self.predictor.apply(initialize)
        if wave:
            self.decoder = WaveDecoder()
        if latent:
            self.teacher = copy.deepcopy(self.student).requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        if self.latent:
            self.teacher.eval()
        return self

    def forward(self, wave, physical, hidden):
        visible = physical & ~hidden
        clean, _, _ = normalize(wave, physical, visible)
        z = self.student(clean, physical, visible)
        pred = self.predictor(z) if self.latent else None
        wp = self.decoder(z) if self.wave else None
        raw_target = None
        target = None
        if self.latent:
            with torch.no_grad():
                raw_target = self.teacher(clean, physical, physical)
                with torch.autocast(device_type=wave.device.type, enabled=False):
                    target = F.layer_norm(raw_target.float(), (128,), eps=1e-5)
        loss, parts = supported_losses(
            pred,
            target,
            wp,
            clean,
            hidden,
            physical,
            self.hop,
            wave_weight=self.wave_weight,
        )
        return loss, parts, z, raw_target, wp

    @torch.no_grad()
    def update_teacher(self, successful_step):
        if not self.latent:
            return None
        m = ema_coefficient(successful_step)
        for tp, sp in zip(self.teacher.parameters(), self.student.parameters()):
            tp.mul_(m).add_(sp, alpha=1 - m)
        for tb, sb in zip(self.teacher.buffers(), self.student.buffers()):
            tb.copy_(sb)
        return m


def four_bins(z, offset, hop=10):
    centers = torch.arange(z.shape[1], device=z.device) * hop
    output = []
    empty = []
    for a, b in [(-75, -25), (-25, 25), (25, 75), (75, 125)]:
        support = (centers[None] >= offset[:, None] + a) & (
            centers[None] < offset[:, None] + b
        )
        count = support.sum(1)
        output.append((z * support[:, :, None]).sum(1) / count.clamp_min(1)[:, None])
        empty.append(count == 0)
    return torch.cat(output, 1), torch.stack(empty, 1)
