"""Build row-aligned arrays from locally obtained WFDB files."""

import hashlib
import json
from collections import defaultdict

import numpy as np
import torch
import wfdb

from . import features, pool, stream
from .objective import normalize
from .windows import CONFIG, flags, patients, records

COUNTS = {
    "MITBIH": 97954,
    "INCART": 175642,
    "SVDB": 184480,
    "EDB": 790195,
    "SOURCE": 160000,
}


def protocol(db):
    return json.loads((CONFIG / (db + ".json")).read_text())


def axis(base, db):
    ann = wfdb.rdann(str(base), "atr")
    symbols = np.asarray(ann.symbol)
    letters = pool.BEATS | ({"n"} if db in ("EDB", "INCART") else set())
    ai = np.flatnonzero(np.isin(symbols, list(letters)))
    t = ann.sample[ai].astype("int64")
    sy = symbols[ai]
    if db == "SOURCE":
        t, first, counts = np.unique(t, return_index=True, return_counts=True)
        collapsed = sy[first].copy()
        for j in np.flatnonzero(counts > 1):
            if len(set(sy[first[j] : first[j] + counts[j]])) > 1:
                collapsed[j] = "Q"
        sy = collapsed
        ai = ai[first]
    if not np.all(np.diff(t) > 0):
        raise ValueError(f"Duplicate beats in {base.name}")
    return t, sy, ai


def labels(db, sy):
    letters = ["NLRej" if db in ("EDB", "INCART") else "NLRBej", "AaJS", "VE"]
    if db == "SOURCE":
        letters = list("NSV")
    return np.select([np.isin(sy, list(x)) for x in letters], [0, 1, 2], -1)


def source_selection(root, out):
    ps = patients()
    fit = set(np.random.default_rng(61).permutation(ps)[800:])
    paths = []
    parts = []
    sizes = []
    for pid, patient in enumerate(ps):
        if patient not in fit:
            continue
        for base in pool.order_records(records(root, patient), patient):
            t, sy, ai = axis(base, "SOURCE")
            length = wfdb.rdheader(str(base)).sig_len
            rec = dict(pid=pid, index=len(paths), length=length, key=base.stem)
            parts.append(pool.candidate_array(rec, pool.annotate(t, sy, ai)))
            sizes.append(
                np.sum(np.isin(sy, list("NSV")) & (t >= 1250) & (t + 1250 <= length))
            )
            paths.append(base)
    a = np.concatenate(parts)
    del parts
    selected = pool.select(a, lambda idx: axis(paths[idx], "SOURCE")[0], flags("hard"))
    key = "".join(
        f"{paths[i].stem}|{r}|{k}\n"
        for i, r, k in zip(selected["rec"], selected["r"], selected["label"])
    )
    if (
        hashlib.sha256(key.encode()).hexdigest()
        != "8954230e18468424ca8ee232143be5b9e8ecb58094eb835a6eee1388e5043ceb"
    ):
        raise ValueError(
            "Source cohort, ordering or filtered coordinates differ from the frozen pool"
        )
    rng = np.random.default_rng(pool.seedkey("natural_RR_uniform"))
    q = rng.multivariate_hypergeometric(np.array(sizes), 50000)
    rr = []
    for base, num in zip(paths, q):
        if num:
            t, sy, _ = axis(base, "SOURCE")
            length = wfdb.rdheader(str(base)).sig_len
            idx = np.flatnonzero(
                np.isin(sy, list("NSV")) & (t >= 1250) & (t + 1250 <= length)
            )
            rr.append(
                features.rr_features(
                    t, t[rng.choice(idx, size=int(num), replace=False)], 250
                )[:2]
            )
    x, v = (np.concatenate(z) for z in zip(*rr))
    np.savez(out / "natural.npz", **features.fit_stats(x, v, np.arange(len(x))))
    chosen = defaultdict(list)
    for i, r in zip(selected["rec"], selected["r"]):
        chosen[paths[i]].append(r)
    return [(base, base.parent.name, t) for base, t in chosen.items()]


def arrays(out, n):
    fields = dict(
        x=("f", 2500),
        p=("?", 2500),
        tpl=("f", 250),
        rx=("d", 26),
        rv=("?", 26),
        rc=("d", 4),
        mx=("d", 6),
        mv=("?", 6),
        count=("i4",),
        off=("i8",),
        y=("i8",),
        group=("U16",),
        record=("U20",),
        r=("i8",),
        ai=("i8",),
    )
    return {
        k: np.lib.format.open_memmap(
            out / (k + ".npy"), mode="w+", dtype=typ, shape=(n, *shape)
        )
        for k, (typ, *shape) in fields.items()
    }


def write_rows(dst, start, z, base, group, y, ai):
    end = start + len(z.ix)
    sl = slice(start, end)
    for k in ("tpl", "rx", "rv", "rc", "mx", "mv", "count", "off"):
        dst[k][sl] = getattr(z, k)
    dst["y"][sl] = y[z.ix]
    dst["group"][sl] = group
    dst["record"][sl] = base.name
    dst["r"][sl] = z.a["r_native"][z.ix]
    dst["ai"][sl] = ai[z.ix]
    for i in range(0, len(z.ix), 512):
        j = z.start[i : i + 512, None] + np.arange(2500)
        dst["x"][start + i : start + i + len(j)] = z.w[j]
        dst["p"][start + i : start + i + len(j)] = z.p[j]
    return end


def prepare(db, root, out, items=None, n=None):
    out.mkdir(parents=True, exist_ok=False)
    if items is None:
        items = (
            source_selection(root, out)
            if db == "SOURCE"
            else [(root / r, g, None) for r, g in protocol(db)["records"].items()]
        )
    n = n or COUNTS[db]
    dst = arrays(out, n)
    start = 0
    candidates = []
    for j, (base, g, selected) in enumerate(items):
        t, sy, ai = axis(base, db)
        x = stream.native(db, base.name, base.parent)
        w, p = (
            (np.nan_to_num(x), np.isfinite(x))
            if db in ("SOURCE", "EDB")
            else stream.signal250(db, x)
        )
        y = labels(db, sy)
        keep = y >= 0 if selected is None else np.isin(t, selected)
        z = stream.Stream(db, t, w, p, keep)
        if db not in ("SOURCE", "EDB"):
            ok = z.a["ok"] & (t >= 0) & (t < len(x))
            candidates.extend(
                (g, base.name, int(r), int(a)) for r, a in zip(t[ok], ai[ok])
            )
        start = write_rows(dst, start, z, base, g, y, ai)
        if j % 100 == 0:
            print(db, j, start, flush=True)
    if start != n or dst["y"].min() < 0:
        raise ValueError(f"Expected {n} targets, found {start}")
    for v in dst.values():
        v.flush()
    if candidates:
        np.savez(
            out / "candidates.npz",
            **{
                k: np.asarray(v)
                for k, v in zip(("group", "record", "r", "ai"), zip(*candidates))
            },
        )
    (out / "complete").write_text(db)


class Data:
    def __init__(self, path):
        self.path = path
        self.db = (path / "complete").read_text()
        self.a = {f.stem: np.load(f, mmap_mode="r") for f in path.glob("*.npy")}
        self.rows = np.arange(len(self.a["y"]))

    def stats(self, rows):
        a = self.a
        rr = (
            dict(np.load(self.path / "natural.npz"))
            if self.db == "SOURCE"
            else features.fit_stats(a["rx"], a["rv"], rows)
        )
        m = features.fit_stats(a["mx"], a["mv"], rows)
        return {
            prefix + k: torch.as_tensor(v)
            for prefix, st in [("r", rr), ("m", m)]
            for k, v in st.items()
        }

    def batch(self, rows, stats, seeds=None):
        a = self.a
        x = a["x"][rows]
        p = a["p"][rows]
        q = torch.from_numpy(p)
        x = normalize(torch.from_numpy(x), q, q)[0].numpy()
        gain = np.ones(len(rows), "f")
        if seeds is not None:
            for i, s in enumerate(seeds):
                gen = np.random.default_rng(int(s))
                g = gen.uniform(0.9, 1.1)
                gain[i] = g
                x[i] = x[i] * g + gen.normal(0, 0.01, 2500).astype("f")
                x[i, ~p[i]] = 0
        off = a["off"][rows]
        ix = off[:, None] + np.arange(-100, 150)
        cl = ix.clip(0, 2499)
        mk = (ix >= 0) & (ix < 2500) & np.take_along_axis(p, cl, 1)
        raw = np.where(mk, np.take_along_axis(x, cl, 1), 0)
        diff = np.zeros_like(raw)
        diff[:, 1:] = np.where(mk[:, 1:] & mk[:, :-1], np.diff(raw, axis=1), 0)
        val = mk & (a["count"][rows, None] >= 5)
        res = np.where(val, (raw - gain[:, None] * a["tpl"][rows]).clip(-20, 20), 0)
        morph = np.stack([raw, diff, mk, res, val], 1).astype("f")

        def block(k, cols):
            st = {name: stats[k + name].numpy() for name in ("mu", "std")}
            v = a[k + "v"][rows]
            return [features.transform(a[k + "x"][rows], v, st)[:, cols], v[:, cols]]

        rr = np.concatenate(
            block("r", [2, 3] + list(range(10, 26))) + [a["rc"][rows, 1:]], 1
        ).astype("f")
        m = np.concatenate(block("m", slice(None)), 1).astype("f")
        return tuple(torch.from_numpy(v) for v in (x, p, off, rr, morph, m))
