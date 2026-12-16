"""Wang2020 audited CNN4RR focal adaptation; PyTorch, NSV, fixed LAST50.

MIT upstream commit 45663e94276572212d47ec567920aa528602e919.
BN running variance and native Torch Adam differ from Keras 2.3.1 numerically.
"""

import math

import numpy as np
import torch
from torch import nn


class Wang(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv1d(1, 16, 11, stride=3), nn.Conv1d(16, 32, 5), nn.Conv1d(32, 64, 3)]
        )
        self.bns = nn.ModuleList(
            [nn.BatchNorm1d(d, eps=0.001, momentum=0.01) for d in (16, 32, 64)]
        )
        self.hidden = nn.Linear(324, 64)
        self.output = nn.Linear(64, 3)
        for m in list(self.convs) + [self.hidden]:
            fan = nn.init._calculate_correct_fan(m.weight, "fan_in")
            sd = math.sqrt(2 / fan) / 0.87962566103423978
            nn.init.trunc_normal_(m.weight, mean=0, std=sd, a=-2 * sd, b=2 * sd)
            nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, wave, rr):
        if wave.ndim == 2:
            wave = wave[:, None, :]
        for c, b in zip(self.convs, self.bns):
            wave = nn.functional.max_pool1d(torch.relu(b(c(wave))), 3, 2)
        wave = wave.transpose(1, 2).reshape(len(wave), 320)
        return self.output(torch.relu(self.hidden(torch.cat((wave, rr), 1))))


def loss(model, z, y):
    p = z.softmax(1).gather(1, y[:, None]).squeeze(1).clamp(1e-7, 1 - 1e-7)
    focal = (-(1 - p).square() * p.log()).mean()
    penalty = sum(
        m.weight.square().sum() + m.bias.square().sum()
        for m in list(model.convs) + [model.hidden]
    )
    return focal + 0.001 * penalty


def optimizer(model):
    return torch.optim.Adam(
        model.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-7, weight_decay=0
    )


def lr(epoch):
    """Epoch is one-based, 1 through 50 inclusive."""
    if not 1 <= epoch <= 50:
        raise ValueError("EPOCH_MUST_BE_1_TO_50")
    return 0.001 * 10 ** (-(epoch // 10))


def rr_features(axis, fs):
    t = np.asarray(axis, np.float64) / fs
    delta = np.diff(t)
    n = len(t)
    if np.any(delta <= 0):
        raise ValueError("R_AXIS_NOT_STRICTLY_INCREASING")
    mean = float(delta.mean()) if len(delta) else 1.0
    fallback = float(np.median(delta)) if len(delta) else 1.0
    pre = np.r_[fallback, delta][:n]
    post = np.r_[delta, fallback][:n]
    cs = np.r_[0, np.cumsum(delta)]
    i = np.arange(n)
    start = np.maximum(i - 10, 0)
    local = np.divide(
        cs[i] - cs[start], i - start, out=np.full(n, fallback), where=i > start
    )
    return np.stack(
        (
            pre - mean,
            post - mean,
            np.divide(pre, post, out=np.ones_like(pre), where=post > 0),
            local - mean,
        ),
        1,
    )


def batches(indices, batch):
    out = [indices[i : i + batch] for i in range(0, len(indices), batch)]
    if len(out) > 1 and len(out[-1]) == 1:
        out[-1] = np.r_[out[-2][-1:], out[-1]]
        out[-2] = out[-2][:-1]
    if not out or len(out[0]) < 2:
        raise ValueError("BN_TRAIN_SUPPORT_LT2")
    return out
