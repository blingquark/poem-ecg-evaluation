"""Peak generators and exact order-preserving matching. No label inputs."""

import hashlib

import numpy as np

FS = {"MITBIH": 360, "INCART": 257, "SVDB": 128}
CONDITIONS = (
    "reference",
    "XQRS",
    "jitter10",
    "jitter20",
    "jitter40",
    "remove1",
    "remove5",
    "insert1",
    "insert5",
)


def key(d, u, family):
    return int.from_bytes(
        hashlib.sha256(f"20261214|{d}|{u}|{family}".encode()).digest()[:8],
        "little",
    )


def grid(d, x):
    x = np.asarray(x, np.int64)
    return (
        np.rint(x * 25 / 36).astype("int64")
        if d == "MITBIH"
        else (x * 125 + 32) // 64
        if d == "SVDB"
        else (x * 500 + 257) // 514
    )


def perturb(d, u, r, length):
    fs = FS[d]
    r = np.asarray(r, np.int64)
    n = len(r)
    assert (np.diff(r) > 0).all()
    bad = r[(r < 0) | (r >= length)].tolist()
    assert not bad or bad == {
        ("INCART", "I04"): [-11],
        ("INCART", "I72"): [-12],
        ("INCART", "I74"): [-14],
        ("INCART", "I35"): [-15],
        ("INCART", "I44"): [-10],
        ("INCART", "I17"): [-17],
        ("INCART", "I57"): [-8],
        ("SVDB", "860"): [230400],
    }.get((d, u))
    z = {"reference": r}
    audit = {}
    rng = lambda family: np.random.Generator(np.random.PCG64(key(d, u, family)))
    base = rng("jitter").uniform(-1, 1, n)
    audit["jitter_base"] = base
    for ms in [10, 20, 40]:
        shift = np.rint(base * fs * ms / 1000).astype("int64")
        p = (r + shift).clip(0, length - 1)
        tag = f"jitter{ms}"
        z[tag] = np.unique(p)
        audit[tag + "_shift"] = shift
        audit[tag + "_clipped"] = p
        audit[tag + "_merged"] = len(p) - len(z[tag])
        audit[tag + "_bounds"] = int((p != r + shift).sum())
    small = (n + 50) // 100
    large = (n * 5 + 50) // 100
    chosen = rng("delete").permutation(n)[:large]
    margin = fs * 150 // 1000
    forbidden = np.zeros(length, bool)
    for v in r:
        forbidden[max(0, v - margin) : v + margin + 1] = True
    extra = []
    if large:
        for v in rng("insert").permutation(np.flatnonzero(~forbidden)):
            if not forbidden[v]:
                extra.append(v)
                forbidden[max(0, v - margin) : v + margin + 1] = True
            if len(extra) == large:
                break
    assert len(extra) == large
    for percent, k in [(1, small), (5, large)]:
        rem = chosen[:k]
        add = np.asarray(extra[:k], np.int64)
        z[f"remove{percent}"] = np.delete(r, rem)
        z[f"insert{percent}"] = np.sort(np.r_[r, add])
        audit[f"remove{percent}_indices"] = rem
        audit[f"insert{percent}_samples"] = add
    return z, audit


def match(ref, det, fs, ms):
    # Fenwick tree of best increasing chains. Batch all edges for one reference.
    # Equal count and error: lexicographically earliest (reference, detection) chain.
    r = np.asarray(ref, np.int64)
    p = np.asarray(det, np.int64)
    tol = ms * fs // 1000
    assert np.all(np.diff(r) >= 0) and np.all(np.diff(p) >= 0)
    lo = np.searchsorted(p, r - tol)
    hi = np.searchsorted(p, r + tol, side="right")
    n = len(p)
    tree = [0] * (n + 1)
    states = [(0, 0, -1, -1, 0)]

    def decode(a):
        path = []
        while a:
            cnt, cost, i, j, a = states[a]
            path.append((i, j))
        return path[::-1]

    def best(a, b):
        if a == b:
            return a
        if states[a][:2] != states[b][:2]:
            return a if states[a][:2] > states[b][:2] else b
        return a if decode(a) < decode(b) else b

    def query(pos):
        ans = 0
        while pos:
            ans = best(ans, tree[pos])
            pos -= pos & -pos
        return ans

    for i, (l, h) in enumerate(zip(lo, hi)):
        for j in range(int(h) - 1, int(l) - 1, -1):
            k = query(j)
            cnt, cost = states[k][:2]
            a = len(states)
            states.append((cnt + 1, cost - abs(int(r[i]) - int(p[j])), i, j, k))
            pos = j + 1
            while pos <= n:
                tree[pos] = best(tree[pos], a)
                pos += pos & -pos
    pairs = np.asarray(decode(query(n)), int).reshape(-1, 2)
    return pairs, dict(
        edges=int(np.sum(hi - lo)),
        ref_multiple=int((hi - lo > 1).sum()),
        det_multiple=int(
            (
                (
                    np.searchsorted(r, p + tol, side="right")
                    - np.searchsorted(r, p - tol)
                )
                > 1
            ).sum()
        ),
    )


def test():
    from itertools import combinations

    rng = np.random.default_rng(42)

    def brute(a, b):
        for k in reversed(range(min(len(a), len(b)) + 1)):
            scores = []
            for i in combinations(range(len(a)), k):
                for j in combinations(range(len(b)), k):
                    pairs = list(zip(i, j))
                    err = [abs(a[x] - b[y]) for x, y in pairs]
                    if all(e <= 15 for e in err):
                        scores.append((sum(err), pairs))
            if scores:
                return min(scores)[1]

    for _ in range(500):
        a, b = [np.sort(rng.integers(0, 100, rng.integers(0, 7))) for _ in range(2)]
        assert match(a, b, 100, 150)[0].tolist() == [list(z) for z in brute(a, b)]
    assert match([10, 23], [0, 11], 100, 150)[0].tolist() == [[0, 0], [1, 1]]
    assert (
        match([30], [15, 45], 100, 150)[0].tolist() == [[0, 0]]
        and len(match([30], [15, 45], 100, 100)[0]) == 0
    )
    assert match([5, 25, 45], [5, 45], 100, 150)[0].tolist() == [[0, 0], [2, 1]]
    for d, fs in FS.items():
        r = np.arange(100) * fs
        z, meta = perturb(d, "a", r, fs * 100)
        assert (
            np.array_equal(z["reference"], r)
            and len(z["insert5"]) == 105
            and np.isin(z["insert1"], z["insert5"]).all()
            and np.isin(z["remove5"], z["remove1"]).all()
            and np.min(np.diff(z["insert5"])) > fs * 0.15
        )
        assert len(match(r, r, fs, 150)[0]) == 100
    print(
        "PASS 500 exhaustive fixtures + conflict, boundary, miss, tie, zero shift, nested perturbations"
    )


if __name__ == "__main__":
    test()
