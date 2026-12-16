"""Class-blind sampling and post-reveal batch formation. No dataset imports."""

import hashlib

import numpy as np

REPEATS = (7101, 7102, 7103)


def ranked(rep, d, group, record, r, ai):
    assert rep in REPEATS and len(record) == len(r) == len(ai)
    keys = [
        hashlib.sha256(f"{rep}|{d}|{group}|{u}|{t}|{j}".encode()).digest()
        for u, t, j in zip(record, r, ai)
    ]
    assert len(set(keys)) == len(keys)
    return np.asarray(sorted(range(len(keys)), key=keys.__getitem__), int)


def seedkey(*parts):
    return int.from_bytes(
        hashlib.sha256("|".join(map(str, parts)).encode("utf8")).digest()[:8], "little"
    ) % (2**63 - 1)


def tape(d, f, s, rows, y, g, updates=3000):
    assert s in [61, 62, 63]
    rows = np.asarray(rows, np.int64)
    assert len(rows) == len(np.unique(rows)) == len(y) == len(g) > 0
    assert np.isin(y, [0, 1, 2]).all()
    groups = np.unique(g)
    members = [rows[g == u] for u in groups]

    def rng(k):
        stream = (
            seedkey("v9-revision-20261210-mitbih-ex201", "MITBIH_EX201", "OUTER", s, k)
            if d == "MITBIH"
            else seedkey("v9-track-b-unified-m2-3db-20261027", d, f, s, k)
        )
        return np.random.Generator(np.random.PCG64(stream))

    natural, shuffle, aug = map(rng, ["natural", "batch_order", "augmentation"])
    counts = np.bincount(y, minlength=3)
    slots = np.array([24, 8, 16]) * (counts > 0)
    num = 128 - slots.sum()
    decks = []
    for k, n in enumerate(slots):
        if not n:
            continue
        x = rows[y == k]
        stream = rng("deck_" + "NSV"[k])
        decks.append(
            np.concatenate(
                [
                    stream.permutation(x)
                    for _ in range((n * updates + len(x) - 1) // len(x))
                ]
            )[: n * updates].reshape(updates, n)
        )
    result = np.empty((updates, 128), np.int64)
    codes = np.repeat(np.arange(4, dtype=np.int8), np.r_[num, slots])
    kind = np.empty_like(result, dtype=np.int8)
    for i in range(updates):
        idx = natural.integers(0, len(groups), num)
        b = np.array([members[j][natural.integers(0, len(members[j]))] for j in idx])
        order = shuffle.permutation(128)
        result[i] = np.concatenate([b, *[v[i] for v in decks]])[order]
        kind[i] = codes[order]
    assert np.isin(result, rows).all()
    for k in range(3):
        assert (
            np.isin(result[kind == k + 1], rows[y == k]).all()
            and ((kind == k + 1).sum(1) == slots[k]).all()
        )
    return dict(
        rows=result,
        seeds=aug.integers(0, 2**63 - 1, size=result.shape, dtype=np.int64),
        slot_kind=kind,
    )


def tests():
    r = np.arange(110)
    u = np.array(["I01", "I02"] * 55)
    j = r * 200
    g = np.array(["P"] * len(r))
    y = np.where(r % 9, 0, 2)
    sel = ranked(7101, "INCART", "P", u, j, r)
    rev = ranked(7101, "INCART", "P", u[::-1], j[::-1], r[::-1])
    assert np.array_equal(sel, r[::-1][rev])
    a = tape("INCART", "F0", 61, r, y, g, 10)
    assert (
        not (a["slot_kind"] == 2).any() and ((a["slot_kind"] == 0).sum(1) == 88).all()
    )
    y[:] = 0
    a = tape("MITBIH", "EX201", 61, r, y, g, 10)
    assert ((a["slot_kind"] == 0).sum(1) == 104).all()
    print("PASS no-S fallback, only-N fallback, order invariance")


if __name__ == "__main__":
    tests()
