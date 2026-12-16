"""Supervised source training, controls and target adaptation."""

import hashlib
import math

import numpy as np
import torch
from torch import nn

from . import blind, head, sampler
from .encoder import Encoder, four_bins, initialize
from .pretrain import load, save


def seedkey(*parts):
    return int.from_bytes(
        hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little"
    ) % (2**63 - 1)


class POEM(nn.Module):
    def __init__(self, seed, arm, variant="Full", namespace=None):
        super().__init__()
        self.variant = variant
        if variant != "Head-only":
            self.encoder = Encoder(
                time_only=arm == "TIME_ONLY_40", freq_only=arm == "FREQ_ONLY_40"
            )
        self.head = head.make_head(512, seed, concat=variant == "Concat")
        if variant == "Head-only":
            del self.head["bottleneck"]
            self.head["morph_out"][0] = nn.Linear(28, 32)
        if variant == "No-reference":
            self.head["morphcnn"][0] = nn.Conv1d(3, 8, 7, 2, 3, bias=False)
            self.head["morph_out"][0] = nn.Linear(32, 32)
        if variant == "Morph-only":
            del self.head["rhythm"], self.head["rhythm_out"]
        if variant == "Rhythm-only":
            del (
                self.encoder,
                self.head["morphcnn"],
                self.head["morph_out"],
                self.head["bottleneck"],
            )
        for name, module in self.head.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv1d, nn.GroupNorm, nn.LayerNorm)):
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(
                        seedkey(seed, name)
                        if namespace is None
                        else seedkey("initialization", namespace, seed, name)
                    )
                    initialize(module)

    def forward(self, x, p, off, rr, morph, mfeat):
        zero = x.new_zeros((len(x), 3))
        if self.variant == "Rhythm-only":
            zr = self.head.rhythm_out(self.head.rhythm(rr)).float()
            return zr, zero, zr
        parts = []
        if hasattr(self, "encoder"):
            c, _ = four_bins(self.encoder(x, p, p), off)
            parts.append(self.head.bottleneck(c))
        no_ref = self.variant == "No-reference"
        parts.append(self.head.morphcnn(morph[:, :3] if no_ref else morph))
        if not no_ref:
            parts.append(mfeat)
        hm = torch.cat(parts, 1)
        zm = self.head.morph_out(hm).float()
        if self.variant == "Morph-only":
            return zm, zm, zero
        hr = self.head.rhythm(rr)
        zr = self.head.rhythm_out(hr).float()
        if self.variant == "Concat":
            return self.head.concat_out(torch.cat([hm, hr], 1)).float(), zm, zr
        return zm + zr, zm, zr


def restore(state, device):
    m = POEM(state["seed"], state["arm"], state["variant"])
    m.load_state_dict(state["model"])
    return m.to(device).eval()


def source_tape(n, seed, steps):
    rng = np.random.default_rng(seed)
    rows = np.concatenate(
        [rng.permutation(n) for _ in range(math.ceil(steps * 128 / n))]
    )[: steps * 128].reshape(steps, 128)
    return dict(
        rows=rows,
        seeds=np.random.default_rng(seed + 731019).integers(
            0, 2**63 - 1, size=rows.shape, dtype=np.int64
        ),
    )


def fit(
    data,
    rows,
    state,
    device,
    save_steps,
    cell=None,
    lam=0.0,
    freeze=False,
    budget=False,
    scratch=False,
    freeze_rr=False,
):
    """Yield CPU snapshots at requested updates. Only training rows are indexed."""
    seed = state["seed"]
    model = restore(state, device)
    source = cell is None
    if source:
        if not np.array_equal(rows, data.rows):
            raise ValueError("Source training requires the FIT cache")
        tape = source_tape(len(rows), seed, max(save_steps))
        stream = seedkey(seed, "rhythm_out")
    else:
        db = data.db
        y, g = data.a["y"][rows], data.a["group"][rows]
        if budget:
            tape = blind.tape(db, cell, seed, rows, y, g)
        else:
            tape = sampler.make_tape(db, cell, seed, rows, y, g)
        if db == "MITBIH":
            stream = seedkey("dropout", "MITBIH_EX201|" + cell, seed)
        elif scratch:
            stream = seedkey("dropout", db + "|" + cell + "|OUTER", seed)
        elif db == "INCART" and "inner_fold=" in cell:
            stream = seedkey(
                "v9-track-b-source-anchored-v6", "dropout", db + "|" + cell, seed
            )
        else:
            stream = seedkey(sampler.NAMESPACE, "dropout", db + "|" + cell, seed)
    torch.manual_seed(stream)
    anchor = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = head.optimizer(model)
    for step in range(1, max(save_steps) + 1):
        model.train()
        if hasattr(model, "encoder"):
            active = scratch or (not freeze and step > 600)
            model.encoder.train(active).requires_grad_(active)
        if freeze_rr:
            for layer in (model.head.rhythm, model.head.rhythm_out):
                layer.eval().requires_grad_(False)
        lr = head.rates(step)
        if not (source or scratch):
            factor = (
                step / 100
                if step <= 100
                else 1.0
                if step <= 900
                else 0.01 + 0.99 * (1 + math.cos(math.pi * (step - 900) / 5100)) / 2
            )
            enc = (
                0.0
                if freeze or step <= 600
                else (step - 600) / 300
                if step <= 900
                else factor
            )
            lr = [peak * enc for peak in [4.096e-6, 5.12e-6, 6.4e-6, 8e-6, 1e-5]] + [
                1e-4 * factor
            ]
        for g in opt.param_groups:
            g["lr"] = lr[g["group_index"]]
        opt.zero_grad(set_to_none=True)
        idx = tape["rows"][step - 1]
        batch = data.batch(idx, state["stats"], tape["seeds"][step - 1])
        y = torch.from_numpy(data.a["y"][idx]).to(device)
        for start in range(0, 128, 32):
            sl = slice(start, start + 32)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                z, m, r = model(*(a[sl].to(device) for a in batch))
            ce = nn.functional.cross_entropy
            loss = ce(z, y[sl])
            if model.variant not in ("Concat", "Morph-only", "Rhythm-only", "No-aux"):
                loss = loss + 0.3 * (ce(m, y[sl]) + ce(r, y[sl]))
            if not torch.isfinite(loss):
                raise FloatingPointError("Classification loss")
            (loss * 0.25).backward()
        if lam:
            reg = sum(
                (p - anchor[n]).square().sum() for n, p in model.named_parameters()
            )
            (0.5 * lam * reg).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 500 == 0:
            print(data.db, cell, seed, step, flush=True)
        if step in save_steps:
            yield dict(
                state,
                step=step,
                model={
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                },
            )


def source(data, student, out, seed, variant, device, steps=6000):
    donor = load(student)
    if data.db != "SOURCE" or steps not in range(1, 6001):
        raise ValueError("Invalid source training")
    torch.manual_seed(seed)
    m = POEM(seed, donor["arm"], variant)
    if hasattr(m, "encoder"):
        m.encoder.load_state_dict(donor["encoder"])
    st = dict(
        arm=donor["arm"],
        pretrained_steps=donor["step"],
        seed=seed,
        variant=variant,
        model=m.state_dict(),
        stats=data.stats(data.rows),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    save(next(fit(data, data.rows, st, device, [steps])), out)


def interpolate(source, target, alpha):
    if alpha == 1:
        return target
    if not 0 <= alpha <= 1:
        raise ValueError(alpha)
    params = {}
    for k, v in source["model"].items():
        b = target["model"][k]
        if k.startswith(("encoder.spectrum.", "encoder.position")):
            if not torch.equal(v, b):
                raise ValueError("Changed encoder buffer")
            params[k] = v
        else:
            params[k] = (1 - alpha) * v + alpha * b
    return dict(target, model=params, alpha=alpha)


@torch.inference_mode()
def predict(data, rows, state, device, bs=32):
    m = restore(state, device)
    result = []
    for i in range(0, len(rows), bs):
        b = data.batch(rows[i : i + bs], state["stats"])
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            z = m(*(x.to(device) for x in b))[0]
        result.append(z.cpu().numpy())
    return np.concatenate(result)
