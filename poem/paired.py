"""Paired cluster bootstrap for the revised comparisons, in percentage points."""

import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score as ap


def div(x, y):
    return np.divide(x, y, out=np.full_like(x, np.nan, dtype=float), where=y != 0)


def calc(cm, w):
    c = (w @ cm.reshape(len(cm), 9)).reshape(-1, 3, 3)
    p = c.sum(1)
    t = c.sum(2)
    a = c.diagonal(axis1=1, axis2=2)
    f = div(200 * a, p + t)
    s = cm[:, 1].sum(1)
    r = cm[:, :, 1].sum(1)
    ok = s > 0
    return dict(
        S_F1=f[:, 1],
        S_precision=div(100 * a[:, 1], p[:, 1]),
        S_recall=div(100 * a[:, 1], t[:, 1]),
        V_F1=f[:, 2],
        N_F1=f[:, 0],
        macro_F1=f.mean(1),
        accuracy=div(100 * a.sum(1), t.sum(1)),
        group_S_F1=div(w[:, ok] @ (200 * cm[ok, 1, 1] / (s + r)[ok]), w[:, ok].sum(1)),
        noS_FP_1k=div(
            w[:, ~ok] @ (1000 * r[~ok] / cm[~ok].sum((1, 2))), w[:, ~ok].sum(1)
        ),
    )


def weighted_ap(y, g, score, w):
    # Only thresholds containing positives contribute to the step integral. Preserve ties.
    ix = np.argsort(-score, kind="stable")
    q = score[ix]
    pos = y[ix] == 1
    gi = g[ix]
    ng = w.shape[1]
    ends = np.flatnonzero(np.r_[q[:-1] != q[1:], True])
    k = np.searchsorted(ends, np.flatnonzero(pos))
    u, ii = np.unique(k, return_inverse=True)
    delta = (
        np.bincount(ii * ng + gi[pos], minlength=len(u) * ng)
        .reshape(-1, ng)
        .astype(float)
    )
    total = np.empty_like(delta)
    for j in range(ng):
        total[:, j] = np.cumsum(gi == j)[ends[u]]
    cum = delta.cumsum(0)
    res = []
    for a in range(0, len(w), 256):
        b = w[a : a + 256]
        tp = b @ cum.T
        allc = b @ total.T
        prec = np.divide(tp, allc, out=np.zeros_like(tp), where=allc > 0)
        res.append(div(100 * ((b @ delta.T) * prec).sum(1), tp[:, -1]))
    out = np.concatenate(res)
    for j in [0, len(w) - 1]:
        assert abs(out[j] - 100 * ap(y == 1, score, sample_weight=w[j, g])) < 1e-10
    return out


def compare(db, left, right, table=3):
    """Inputs are paired lists of predictions.npz files in seed order."""
    if not left or len(left) != len(right):
        raise ValueError("Expected matched seed pairs")
    base = dict(np.load(left[0]))
    y = base["y"]
    groups, g = np.unique(base["group"], return_inverse=True)
    n = len(groups)
    rng = np.random.default_rng(2026121301 + ["MITBIH", "INCART", "SVDB"].index(db))
    draws = rng.integers(0, n, (20000, n))
    w = (
        np.bincount(
            (draws + np.arange(20000)[:, None] * n).ravel(), minlength=n * 20000
        )
        .reshape(20000, n)
        .astype(float)
    )

    def run(path):
        with np.load(path) as a:
            for k in ("y", "record", "r", "group"):
                if not np.array_equal(a[k], base[k]):
                    raise ValueError("Unpaired rows")
            z = a["z"]
        cm = np.bincount(9 * g + 3 * y + z.argmax(1), minlength=n * 9).reshape(n, 3, 3)
        result = calc(cm, np.vstack((np.ones(n), w)))
        prob = softmax(z, axis=1)[:, 1]
        result["S_AP"] = np.r_[
            100 * ap(y == 1, prob),
            weighted_ap(y, g, prob, w[:2000] if table == 3 else w),
        ]
        return result

    pairs = [(run(a), run(b)) for a, b in zip(left, right)]
    for k in pairs[0][0]:
        delta = np.mean([a[k] - b[k] for a, b in pairs], axis=0)
        print(
            k,
            delta[0],
            np.nanpercentile(delta[1:], [2.5, 97.5]),
            np.isfinite(delta[1:]).sum(),
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=compare.__doc__)
    parser.add_argument("db", choices=["MITBIH", "INCART", "SVDB"])
    parser.add_argument("--left", nargs="+", required=True)
    parser.add_argument("--right", nargs="+", required=True)
    parser.add_argument("--table", type=int, choices=[3, 4], default=3)
    compare(**vars(parser.parse_args()))
