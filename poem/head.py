"""Fixed paper arms. No model search or historical runtime imports."""

import hashlib
import math

import torch
from torch import nn

from .encoder import DeterministicFrequencyPool, initialize

PEAK = [0.00004096, 0.0000512, 0.000064, 0.00008, 0.0001, 0.0003]


class MorphPool(nn.Module):
    def forward(self, x):
        return DeterministicFrequencyPool.apply(x.unsqueeze(-1)).squeeze(-1)


def make_head(dim, seed, dataset=None, fit=None, concat=False):
    head = nn.ModuleDict()
    head["bottleneck"] = nn.Sequential(
        nn.LayerNorm(dim, elementwise_affine=False),
        nn.Linear(dim, 16),
        nn.LayerNorm(16),
        nn.GELU(),
        nn.Dropout(0.5),
    )
    head["morphcnn"] = nn.Sequential(
        nn.Conv1d(5, 8, 7, 2, 3, bias=False),
        nn.GroupNorm(4, 8),
        nn.GELU(),
        nn.Conv1d(8, 16, 5, 2, 2, bias=False),
        nn.GroupNorm(4, 16),
        nn.GELU(),
        MorphPool(),
        nn.Flatten(),
        nn.Linear(64, 16),
        nn.GELU(),
    )
    head["morph_out"] = nn.Sequential(
        nn.Linear(44, 32), nn.GELU(), nn.Dropout(0.1), nn.Linear(32, 3)
    )
    head["rhythm"] = nn.Sequential(
        nn.Linear(39, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU()
    )
    head["rhythm_out"] = nn.Linear(32, 3)
    if concat:
        head["concat_out"] = nn.Sequential(
            nn.Linear(76, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 3)
        )
    for name, module in head.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.GroupNorm, nn.LayerNorm)):
            label = (
                f"{seed}|{name}"
                if dataset is None
                else f"{dataset}|{fit}|{seed}|{name}"
            )
            ss = int.from_bytes(
                hashlib.sha256(label.encode()).digest()[:8], "little"
            ) % (2**63 - 1)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(ss)
                initialize(module)
    return head


def classify(head, c, rr, morph, mfeat, concat=False):
    hm = torch.cat([head["bottleneck"](c), head["morphcnn"](morph), mfeat], 1)
    hr = head["rhythm"](rr)
    zm = head["morph_out"](hm).float()
    zr = head["rhythm_out"](hr).float()
    z = head["concat_out"](torch.cat([hm, hr], 1)).float() if concat else zm + zr
    return z, zm, zr, torch.cat([hm, hr], 1).float()


def loss(outputs, y, aux=0.3):
    z, zm, zr, _ = outputs
    main = nn.functional.cross_entropy(z, y)
    a = nn.functional.cross_entropy(zm, y)
    b = nn.functional.cross_entropy(zr, y)
    return main + aux * (a + b), dict(
        main=float(main.detach()),
        morph_aux=float(a.detach()),
        rhythm_aux=float(b.detach()),
    )


class FrozenHead(nn.Module):
    def __init__(self, dim, seed, dataset=None, fit=None):
        super().__init__()
        self.head = make_head(dim, seed, dataset, fit)
        self.arm = "FROZEN_HEAD"
        self.seed = seed

    def mode(self, step, training=True):
        self.train(training)

    def forward(self, c, rr, morph, mfeat):
        return classify(self.head, c, rr, morph, mfeat)

    def loss(self, outputs, y):
        return loss(outputs, y)


def rates(step, frozen=False):
    if not 1 <= step <= 6000:
        raise ValueError(step)
    if frozen:
        factor = (
            min(1, step / 100)
            if step <= 900
            else 0.01 + 0.99 * (1 + math.cos(math.pi * (step - 900) / 5100)) / 2
        )
        return [3e-4 * factor]
    if step <= 600:
        return [0.0] * 5 + [PEAK[-1] * min(1, step / 100)]
    u = step - 600
    d = (
        1.0
        if u <= 300
        else 0.01 + 0.99 * (1 + math.cos(math.pi * (u - 300) / 5100)) / 2
    )
    return [p * (u / 300 if u <= 300 else d) for p in PEAK[:5]] + [PEAK[-1] * d]


def encgroup(name):
    for prefixes, g in [
        (("time.", "frequency."), 0),
        (("fusion.",), 1),
        (("context.layers.0.",), 2),
        (("context.layers.1.",), 3),
        (("context.layers.2.", "context.norm."), 4),
    ]:
        if name.startswith(prefixes):
            return g
    raise ValueError(name)


def optimizer(model):
    groups = {}
    frozen = isinstance(model, FrozenHead)
    for name, p in model.named_parameters():
        gi = 0 if frozen else encgroup(name[8:]) if name.startswith("encoder.") else 5
        wd = 0.0 if p.ndim < 2 or name.endswith("bias") else 1e-4
        groups.setdefault((gi, wd), []).append(p)
    peaks = [0.0003] if frozen else PEAK
    return torch.optim.AdamW(
        [
            dict(params=ps, lr=peaks[g], group_index=g, weight_decay=wd)
            for (g, wd), ps in sorted(groups.items())
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
        foreach=False,
    )


def schedule(opt, step, model):
    lr = rates(step, isinstance(model, FrozenHead))
    for group in opt.param_groups:
        group["lr"] = lr[group.get("group_index", 0)]
    return lr
