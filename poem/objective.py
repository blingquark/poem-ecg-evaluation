"""Once-only visible normalization, shared support masking, exactly two SSL terms."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def masks(batch, rng):
    blocks = np.zeros((batch, 20), dtype=np.bool_)
    pending = np.arange(batch)
    attempts = np.zeros(batch, dtype=np.int64)
    while len(pending):
        # Independent uniform 10-subsets, rejection only on longest hidden run.
        draw = np.argsort(rng.random((len(pending), 20)), axis=1)[:, :10]
        b = np.zeros((len(pending), 20), bool)
        np.put_along_axis(b, draw, True, axis=1)
        bad = (b[:, :-2] & b[:, 1:-1] & b[:, 2:]).any(1)
        blocks[pending[~bad]] = b[~bad]
        attempts[pending] += 1
        if attempts.max() > 100000:
            raise RuntimeError("Mask rejection exceeded bound")
        pending = pending[bad]
    return torch.from_numpy(np.repeat(blocks, 125, axis=1))


def normalize(wave, physical, visible):
    with torch.autocast(device_type=wave.device.type, enabled=False):
        x = wave.float()
        support = physical.bool() & visible.bool()
        if not bool(support.any(1).all()):
            raise RuntimeError("No visible physical support")
        val = x.masked_fill(~support, float("nan"))
        center = torch.nanquantile(val, 0.5, dim=1, keepdim=True)
        scale = torch.nanquantile(
            (x - center).abs().masked_fill(~support, float("nan")),
            0.95,
            dim=1,
            keepdim=True,
        ).clamp_min(1e-4)
        clean = ((x - center) / scale).clamp(-20, 20).masked_fill(~physical.bool(), 0)
    return clean, center, scale


class Spectrum(nn.Module):
    def __init__(self, mu=None, std=None, hop=10):
        super().__init__()
        self.hop = hop
        self.length = (2500 + hop - 1) // hop
        self.register_buffer("window", torch.hann_window(64, periodic=True))
        self.register_buffer(
            "mu",
            torch.zeros(33) if mu is None else torch.as_tensor(mu, dtype=torch.float32),
        )
        self.register_buffer(
            "std",
            torch.ones(33)
            if std is None
            else torch.as_tensor(std, dtype=torch.float32),
        )

    def raw(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return (
                torch.stft(
                    x.float(),
                    64,
                    hop_length=self.hop,
                    win_length=64,
                    window=self.window,
                    center=True,
                    pad_mode="constant",
                    normalized=True,
                    onesided=True,
                    return_complex=True,
                )
                .abs()
                .log1p()[:, :, : self.length]
            )

    def support(self, physical, visible):
        with torch.autocast(device_type=physical.device.type, enabled=False):
            p = F.pad(physical.float(), (32, 32)).unfold(-1, 64, self.hop)[
                :, : self.length
            ]
            v = F.pad((physical.bool() & visible.bool()).float(), (32, 32)).unfold(
                -1, 64, self.hop
            )[:, : self.length]
            w = self.window.square()
            active = self.window != 0
            pf = (p * w).sum(-1) / w.sum()
            vf = (v * w).sum(-1) / w.sum()
            safe = (v[..., active] == 1).all(-1)
        return safe, pf, vf

    def forward(self, x, physical, visible):
        logamp = self.raw(x)
        safe, pf, vf = self.support(physical, visible)
        z = ((logamp - self.mu[None, :, None]) / self.std[None, :, None]).masked_fill(
            ~safe[:, None, :], 0
        )
        return torch.stack(
            [z, pf[:, None, :].expand(-1, 33, -1), vf[:, None, :].expand(-1, 33, -1)], 1
        )


def supported_losses(
    pred, target, wave_pred, clean, hidden, physical, hop=10, wave_weight=0.1
):
    with torch.autocast(device_type=clean.device.type, enabled=False):
        parts = {}
        total = clean.new_zeros(())
        if pred is not None:
            ls = (hidden & physical)[:, ::hop]
            ld = ls.sum(1) * 128
            if not bool((ld > 0).all()):
                raise RuntimeError("Empty latent support")
            latent = (
                F.smooth_l1_loss(pred.float(), target.float(), beta=1, reduction="none")
                * ls[:, :, None]
            ).sum((1, 2)) / ld
            parts.update(latent=latent.mean(), latent_denominator=ld)
            total = total + latent.mean()
        if wave_pred is not None:
            ws = hidden & physical
            wd = ws.sum(1)
            if not bool((wd > 0).all()):
                raise RuntimeError("Empty wave support")
            wave = (
                F.smooth_l1_loss(
                    wave_pred.float(), clean.float(), beta=0.1, reduction="none"
                )
                * ws
            ).sum(1) / wd
            parts.update(wave=wave.mean(), wave_denominator=wd)
            total = total + float(wave_weight) * wave.mean()
    return total, parts


def ema_coefficient(step):
    if not 0 <= step <= 320000:
        raise ValueError("EMA step outside fixed horizon")
    return 0.996 + (0.9999 - 0.996) * step / 320000
