"""Model selection is restricted to validation groups inside each training fold."""

import csv
import json

import numpy as np
import torch

from . import blind, metrics, selection, stream
from .data import protocol
from .objective import Spectrum, normalize
from .train import POEM, fit, interpolate, load, predict, save

# (steps, lambda, alpha) from the locked inner selections
LOCKED = {
    "MITBIH": [(3000, 0.01, 1)],
    "INCART": [(3000, 0.01, 1), (6000, 0.001, 0.75), (3000, 0, 1), (3000, 0, 1)],
    "SVDB": [
        (6000, 0.001, 0.75),
        (3000, 0.01, 0.75),
        (6000, 0, 1),
        (3000, 0, 1),
        (1200, 0.01, 0.5),
    ],
}


def split(data, fold):
    spec = protocol(data.db)["folds"][fold]
    groups = data.a["group"]
    test = np.flatnonzero(np.isin(groups, spec["test"]))
    val = [np.flatnonzero(np.isin(groups, g)) for g in spec["validation"]]
    train = np.sort(np.concatenate(val))
    if not np.array_equal(np.sort(np.r_[train, test]), data.rows):
        raise ValueError("Invalid partitions")
    return train, test, val


def select(data, fold, source, device):
    if source["seed"] != 61:
        raise ValueError("Inner selection uses seed 61")
    mit = data.db == "MITBIH"
    unit = data.db + "_" + fold
    train, _, val = split(data, fold)

    def evaluate(family, lam, steps, alphas):
        predictions = {(s, a): [] for s in steps for a in alphas}
        for i, va in enumerate(val):
            tr = np.setdiff1d(train, va)
            cell = "INNER" + str(i) if mit else f"{fold}|inner_fold={i}"
            for target in fit(
                data, tr, source, device, steps, cell, lam, family == "H"
            ):
                for a in alphas:
                    z = predict(data, va, interpolate(source, target, a), device)
                    predictions[target["step"], a].append(z)
        ix = np.concatenate(val)
        for (s, a), blocks in predictions.items():
            cfg = {"step": s}
            if lam:
                cfg["lam"] = lam
            if a != 1:
                cfg["alpha"] = a
            yield dict(
                unit=unit,
                family="WISE" if a != 1 else family,
                config=cfg,
                metrics=metrics.score(
                    data.a["y"][ix], np.concatenate(blocks), data.a["group"][ix]
                ),
            )

    if mit:
        cs = [
            c
            for lam in (0, 0.001, 0.01)
            for c in evaluate(
                "L2" if lam else "F", lam, [3000], [0.25, 0.5, 0.75, 1] if lam else [1]
            )
        ]
        chosen = mit_choice(cs)
    else:
        cs = [
            c
            for fam, lam in [("H", 0), ("F", 0), ("L2", 0.001), ("L2", 0.01)]
            for c in evaluate(fam, lam, selection.STEPS, [1])
        ]
        cfg = selection.base_representatives(unit, cs)["L2"]["config"]
        wise = list(evaluate("L2", cfg["lam"], [cfg["step"]], selection.ALPHAS))
        chosen = selection.select_local(unit, cs, wise)["selected"]
        cs += wise
    return dict(selected=chosen, candidates=cs)


def request(data, tr, rep):
    c = dict(np.load(data.path / "candidates.npz"))
    keys = set()
    for g in np.unique(data.a["group"][tr]):
        b = np.flatnonzero(c["group"] == g)
        order = blind.ranked(rep, data.db, g, c["record"][b], c["r"][b], c["ai"][b])
        keys.update((c["record"][i], c["ai"][i]) for i in b[order[: len(b) // 10]])
    rec, ai = data.a["record"], data.a["ai"]
    rows = np.array([i for i in tr if (rec[i], ai[i]) in keys], dtype=np.int64)
    print("Requested", len(keys), "retained", len(rows))
    return rows


def scratch(data, tr, root, seed, cell):
    if root is None:
        raise ValueError("Scratch requires --raw for training-record spectra")
    spec = Spectrum()
    total = np.zeros(33)
    squares = np.zeros(33)
    frames = 0
    for u in np.unique(data.a["record"][tr]):
        w, p = stream.signal250(data.db, stream.native(data.db, u, root))
        n = len(w) // 2500
        for i in range(0, n, 32):
            sl = slice(i * 2500, min(i + 32, n) * 2500)
            x = torch.from_numpy(w[sl].reshape(-1, 2500))
            q = torch.from_numpy(p[sl].reshape(-1, 2500))
            ok = q.any(1)
            if not ok.any():
                continue
            q = q[ok]
            a = (
                spec.raw(normalize(x[ok], q, q)[0])
                .numpy()
                .transpose(0, 2, 1)[spec.support(q, q)[0].numpy()]
                .astype(float)
            )
            total += a.sum(0)
            squares += (a * a).sum(0)
            frames += len(a)
    ns = "MITBIH_EX201|OUTER" if data.db == "MITBIH" else f"{data.db}|{cell}|OUTER"
    torch.manual_seed(13011)
    model = POEM(seed, "scratch", namespace=ns)
    mu = total / frames
    model.encoder.spectrum.mu.copy_(torch.tensor(mu))
    model.encoder.spectrum.std.copy_(
        torch.tensor(np.sqrt(np.maximum(0, squares / frames - mu**2)).clip(0.05))
    )
    return dict(
        seed=seed,
        variant="Full",
        arm="scratch",
        stats=data.stats(tr),
        model=model.state_dict(),
    )


def report(data, rows, z, out):
    y = data.a["y"][rows]
    g = data.a["group"][rows]
    result = metrics.score(y, z, g)
    result["accuracy"] = float(np.mean(z.argmax(1) == y))
    np.savez(
        out / "predictions.npz",
        rows=rows,
        z=z,
        y=y,
        group=g,
        record=data.a["record"][rows],
        r=data.a["r"][rows],
    )
    with (out / "predictions.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "true_label", "score_N", "score_S", "score_V"])
        w.writerows(
            (group, "NSV"[k], *prob)
            for group, k, prob in zip(g, y, metrics.probabilities(z))
        )
    (out / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result)


def evaluate(
    data, checkpoint, out, device, mode, seed, choices=None, raw=None, rep=7101
):
    db = data.db
    source = None if mode == "scratch" else load(checkpoint)
    if source is not None and source["seed"] != seed:
        raise ValueError("Seed mismatch")
    if mode in ("freeze-rr", "swap-rr") and (
        db != "MITBIH" or source["variant"] != "Full"
    ):
        raise ValueError("RR controls require the MITBIH Full model")
    if db == "EDB" and mode != "direct":
        raise ValueError("EDB is direct only")
    if db == "SOURCE":
        raise ValueError("Cannot score FIT as a test set")
    out.mkdir(parents=True, exist_ok=False)
    blocks = []
    folds = protocol(db)["folds"] or {"all": {}}
    for i, fold in enumerate(folds):
        if db == "EDB":
            te = data.rows
        else:
            tr, te, _ = split(data, fold)
        if mode == "direct":
            model = source
        else:
            cell = "OUTER" if db == "MITBIH" else fold
            freeze = False
            if mode == "selected":
                if choices is None:
                    raise ValueError("Supply --choices from select")
                c = json.loads((choices / (fold + ".json")).read_text())["selected"]
                if c["unit"] != db + "_" + fold:
                    raise ValueError("Wrong selection")
                cfg = c["config"]
                step, lam, alpha = cfg["step"], cfg.get("lam", 0), cfg.get("alpha", 1)
                freeze = c["family"] == "H"
            elif mode == "locked":
                step, lam, alpha = LOCKED[db][i]
            elif mode == "scratch":
                source = scratch(data, tr, raw, seed, cell)
                step, lam, alpha = 6000, 0, 1
            else:
                step, lam, alpha = 3000, 0.01, 1
                if mode == "budget":
                    tr = request(data, tr, rep)
            target = next(
                fit(
                    data,
                    tr,
                    source,
                    device,
                    [step],
                    cell,
                    lam,
                    freeze,
                    mode == "budget",
                    mode == "scratch",
                    mode == "freeze-rr",
                )
            )
            if mode == "swap-rr":
                # The frozen rhythm stream equals the source branch at inference.
                for k in target["model"]:
                    if k.startswith(("head.rhythm.", "head.rhythm_out.")):
                        target["model"][k] = source["model"][k]
            model = interpolate(source, target, alpha)
            save(model, out / (fold + ".pt"))
        blocks.append((te, predict(data, te, model, device)))
    rows, z = [np.concatenate(x) for x in zip(*blocks)]
    order = np.argsort(rows)
    if len(rows) != len(np.unique(rows)):
        raise ValueError("Overlapping test predictions")
    report(data, rows[order], z[order], out)


def mit_choice(cs):
    top = max(map(selection.score, cs))
    return min(
        (c for c in cs if selection.score(c) >= top - 0.002),
        key=lambda c: (
            selection.FAMILIES.index(c["family"]),
            c["config"].get("alpha", 1),
            c["config"].get("lam", 0),
        ),
    )
