"""Train a matched readout on frozen E05 or user-provided external embeddings."""

import argparse

import numpy as np
import torch

from . import data, head, sampler, study, train
from .encoder import four_bins

DIMS = dict(E05=512, ECGFOUNDER=4096, HEARTLANG=768, STMEM=768)


@torch.inference_mode()
def embed(ds, rows, student, device):
    enc = train.Encoder()
    enc.load_state_dict(train.load(student)["encoder"])
    enc.to(device).eval()
    result = np.zeros((len(ds.rows), 512), "f")
    for i in range(0, len(rows), 32):
        b = rows[i : i + 32]
        x, p, off = [torch.from_numpy(ds.a[k][b]).to(device) for k in ("x", "p", "off")]
        x = data.normalize(x, p, p)[0]
        result[b] = four_bins(enc(x, p, p), off)[0].cpu().numpy()
    return result


def run(ds, features, name, seed, out, device, steps=6000):
    if ds.db not in study.LOCKED:
        raise ValueError("Unsupported target")
    if features.shape != (len(ds.rows), DIMS[name]) or not np.isfinite(features).all():
        raise ValueError("Embedding support")
    out.mkdir(parents=True, exist_ok=False)
    blocks = []
    for fold in data.protocol(ds.db)["folds"]:
        tr, te, _ = study.split(ds, fold)
        stats = ds.stats(tr)
        mit = ds.db == "MITBIH"
        label = "EX201" if mit else fold
        tape = sampler.make_tape(
            ds.db, "OUTER" if mit else fold, seed, tr, ds.a["y"][tr], ds.a["group"][tr]
        )
        model = head.FrozenHead(DIMS[name], seed, ds.db, label).to(device)
        st = name == "STMEM"
        torch.manual_seed(
            train.seedkey(
                "v9-external-baselines-aligned-20261028",
                "frozen",
                f"FROZEN_{ds.db}_{label}_STMEM_POE_S{seed}",
            )
            if st
            else seed
        )
        opt = head.optimizer(model)
        micro = 128 if st else 32

        def forward(b, aug=None):
            inputs = [
                torch.from_numpy(np.array(features[b], dtype="f")),
                *ds.batch(b, stats, aug)[3:],
            ]
            with torch.autocast(
                device, dtype=torch.bfloat16, enabled=device == "cuda" and not st
            ):
                return model(*(v.to(device) for v in inputs))

        for step in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            head.schedule(opt, step, model)
            for i in range(0, 128, micro):
                b = tape["rows"][step - 1, i : i + micro]
                z = forward(b, tape["seeds"][step - 1, i : i + micro])
                y = torch.from_numpy(ds.a["y"][b]).to(device)
                (head.loss(z, y)[0] * (micro / 128)).backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
        model.eval()
        train.save(
            dict(model=model.state_dict(), stats=stats, name=name, seed=seed),
            out / (fold + ".pt"),
        )
        with torch.inference_mode():
            blocks.append(
                (
                    te,
                    np.concatenate(
                        [
                            forward(te[j : j + 32])[0].cpu().numpy()
                            for j in range(0, len(te), 32)
                        ]
                    ),
                )
            )
    rows, z = [np.concatenate(k) for k in zip(*blocks)]
    order = np.argsort(rows)
    study.report(ds, rows[order], z[order], out)


if __name__ == "__main__":
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("name", choices=DIMS)
    p.add_argument(
        "input", type=Path, help="E05 student.pt or row-aligned .npy features"
    )
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, choices=[61, 62, 63], default=61)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    a = p.parse_args()
    ds = data.Data(a.cache)
    x = (
        embed(ds, ds.rows, a.input, a.device)
        if a.name == "E05"
        else np.load(a.input, mmap_mode="r")
    )
    run(ds, x, a.name, a.seed, a.out, a.device)
