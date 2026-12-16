"""Masked student/EMA pretraining with a fixed ten-epoch schedule."""

import copy
import json
import math

import numpy as np
import torch

from .encoder import SSLModel
from .objective import masks
from .windows import CONFIG, EpochTape

SPEC = json.loads((CONFIG / "ssl.json").read_text())


def save(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def init(stats, arm):
    args = SPEC["arms"][arm].copy()
    seed = args.pop("ssl_seed", 13011)
    tape = args.pop("data_seed", 31011)
    mask = args.pop("mask_seed", 41011)
    torch.manual_seed(seed)
    ref = SSLModel(stats["mu"], stats["std"])
    with torch.random.fork_rng(devices=[]):
        model = SSLModel(**args)
    weights = ref.student.state_dict()
    if args.get("time_only"):
        weights["fusion.0.weight"] = weights["fusion.0.weight"][:, :128]
    if args.get("freq_only"):
        weights["fusion.0.weight"] = weights["fusion.0.weight"][:, 128:]
    model.student.load_state_dict({k: weights[k] for k in model.student.state_dict()})
    if model.latent:
        model.predictor.load_state_dict(ref.predictor.state_dict())
        model.teacher = copy.deepcopy(model.student).requires_grad_(False).eval()
    if model.wave:
        model.decoder.load_state_dict(ref.decoder.state_dict())
    return model, seed, tape, mask


def rate(step):
    c = SPEC["ssl"]
    if step <= c["warmup"]:
        return c["lr"] * step / c["warmup"]
    u = (step - c["warmup"]) / (c["steps"] - c["warmup"])
    return c["final_lr"] + 0.5 * (c["lr"] - c["final_lr"]) * (1 + math.cos(math.pi * u))


def pretrain(cache, out, arm, device, steps=160000, resume=False):
    if not 1 <= steps <= 160000:
        raise ValueError("Use steps 1..160000")
    out.mkdir(parents=True, exist_ok=resume)
    wave = np.load(cache / "wave.npy", mmap_mode="r")
    stats = dict(np.load(cache / "stats.npz"))
    patients, windows = int(stats["patients"]), int(stats["windows"])
    if len(wave) != patients * windows or len(wave) % 128:
        raise ValueError("Invalid SSL cache")
    model, seed, tape_seed, mask_seed = init(stats, arm)
    tape = EpochTape(tape_seed, patients, windows)
    rng = np.random.default_rng(mask_seed)
    model.to(device).train()
    decay, no = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (no if p.ndim < 2 or n.endswith("bias") else decay).append(p)
    opt = torch.optim.AdamW(
        [dict(params=decay, weight_decay=0.01), dict(params=no, weight_decay=0.0)],
        lr=0.0003,
        betas=(0.9, 0.95),
    )
    start = 0
    identity = (
        arm,
        patients,
        windows,
        device,
        stats["mu"].tolist(),
        stats["std"].tolist(),
    )
    torch.manual_seed(seed)
    if resume:
        state = load(out / "last.pt")
        if state["identity"] != identity or state["step"] > steps:
            raise ValueError("Resume mismatch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
        rng.bit_generator.state = state["mask_rng"]
        torch.set_rng_state(state["cpu"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["gpu"])
    else:
        save(
            dict(arm=arm, encoder=model.student.state_dict(), step=0),
            out / "initial.pt",
        )
    for step in range(start + 1, steps + 1):
        for g in opt.param_groups:
            g["lr"] = rate(step)
        x = torch.from_numpy(wave[tape.batch(step - 1)])
        hidden = masks(128, rng)
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for k in range(0, 128, 32):
            b = x[k : k + 32].to(device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = model(
                    b,
                    torch.ones_like(b, dtype=torch.bool),
                    hidden[k : k + 32].to(device),
                )[0]
            if not torch.isfinite(loss):
                raise FloatingPointError("SSL loss")
            (loss * 0.25).backward()
            total += float(loss.detach()) * 0.25
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        model.update_teacher(step)
        if step % 2000 == 0 or step == steps:
            save(
                dict(
                    identity=identity,
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    step=step,
                    mask_rng=rng.bit_generator.state,
                    cpu=torch.get_rng_state(),
                    gpu=torch.cuda.get_rng_state() if device == "cuda" else None,
                ),
                out / "last.pt",
            )
            save(
                dict(arm=arm, encoder=model.student.state_dict(), step=step),
                out / "student.pt",
            )
            print(arm, step, total, flush=True)
