"""Label-blind RR/template/morphology pure functions, copied from frozen sources."""

import numpy as np


def fit_stats(x, valid, rows):
    x = np.asarray(x, np.float64)
    valid = np.asarray(valid, bool)
    rows = np.asarray(rows, np.int64)
    if x.shape != valid.shape or len(np.unique(rows)) != len(rows) or len(rows) == 0:
        raise ValueError("STATS_TRAIN_ROWS")
    if np.any(rows < 0) or np.any(rows >= len(x)):
        raise ValueError("STATS_ROW_RANGE")
    a = x[rows]
    v = valid[rows]
    count = v.sum(0)
    mu = np.zeros(x.shape[1])
    std = np.ones(x.shape[1])
    nz = count > 0
    if not np.isfinite(a[v]).all():
        raise ValueError("STATS_NONFINITE_VALID")
    mu[nz] = np.where(v, a, 0).sum(0)[nz] / count[nz]
    var = np.where(v, (a - mu) ** 2, 0).sum(0)
    std[nz] = np.sqrt(np.maximum(var[nz] / count[nz], 0)).clip(0.05)
    return dict(mu=mu, std=std, count=count)


def transform(x, valid, stats):
    return np.where(
        valid, ((np.asarray(x) - stats["mu"]) / stats["std"]).clip(-8, 8), 0
    ).astype(np.float32)


def rr_features(times, targets, native_fs):
    """No labels accepted by this interface. d[j] is the interval ending at t[j].
    times/targets are native annotation sample coordinates; intervals are real
    seconds = native samples / native_fs."""
    assert native_fs > 0
    times = np.asarray(times, np.int64)
    assert np.all(np.diff(times) > 0)
    targets = np.asarray(targets, np.int64)
    ix = np.searchsorted(times, targets)
    assert np.all(ix < len(times)) and np.array_equal(times[ix], targets)
    d = np.r_[np.nan, np.diff(times) / float(native_fs)]
    n = len(times)
    x = np.zeros((len(ix), 26), np.float64)
    valid = np.zeros_like(x, dtype=bool)
    coverage = np.zeros((len(ix), 4), np.float64)

    def ratio(a, b):
        return (
            np.log(a / b)
            if np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0
            else np.nan
        )

    for row, i in enumerate(ix):
        pre = d[i]
        post = d[i + 1] if i + 1 < n else np.nan
        prev = d[i - 1] if i >= 2 else np.nan
        values = [ratio(pre, 1), ratio(post, 1), ratio(pre, post), ratio(pre, prev)]
        for j, k in enumerate((20, 80, 400)):
            h = d[max(1, i - k) : i]
            coverage[row, j] = len(h) / k
            mean = h.mean() if len(h) else np.nan
            med = np.median(h) if len(h) else np.nan
            cv = h.std(ddof=0) / mean if len(h) >= 2 else np.nan
            q = (
                ratio(*np.quantile(h, [0.75, 0.25], method="linear"))
                if len(h) >= 2
                else np.nan
            )
            values.extend(
                [
                    ratio(pre, mean),
                    ratio(post, mean),
                    ratio(pre, med),
                    ratio(post, med),
                    cv,
                    q,
                ]
            )
        center = d[max(1, i - 29) : min(n - 1, i + 30) + 1]
        coverage[row, 3] = len(center) / 60
        cm = center.mean() if len(center) else np.nan
        entropy = np.nan
        if len(center) >= 10:
            z = center / np.median(center)
            first = z[:-1]
            second = z[1:]
            b = np.abs(first[:, None] - first[None, :]) <= 0.05
            a = b & (np.abs(second[:, None] - second[None, :]) <= 0.05)
            B = int(np.triu(b, 1).sum())
            A = int(np.triu(a, 1).sum())
            assert A <= B
            if B > 0:
                entropy = -np.log((A + 0.5) / (B + 0.5))
        values.extend(
            [
                center.std(ddof=0) / cm if len(center) >= 2 else np.nan,
                ratio(pre, cm),
                ratio(post, cm),
                entropy,
            ]
        )
        v = np.asarray(values)
        assert len(v) == 26
        valid[row] = np.isfinite(v)
        x[row] = np.where(valid[row], v, 0)
    return x, valid, coverage


def correlation(a, b):
    a = a - a.mean()
    b = b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / den) if den > 1e-12 else np.nan


def morphology(raw, template, physical, count):
    v = np.full(6, np.nan, np.float64)
    if count < 5:
        return np.zeros(6), np.zeros(6, bool)
    for j, (l, r) in enumerate([(80, 130), (0, 250), (25, 75)]):
        if physical[l:r].all():
            v[j] = correlation(raw[l:r], template[l:r])
    if physical.all():
        a = raw.astype(float) - np.median(raw)
        b = template.astype(float) - np.median(template)

        def width(x):
            s = (x * x).sum()
            d = (x**4).sum()
            return s * s / d if d > 1e-20 else np.nan

        for j, (aa, bb) in enumerate(
            [
                (np.ptp(a), np.ptp(b)),
                (width(a), width(b)),
                (np.abs(a).sum(), np.abs(b).sum()),
            ],
            3,
        ):
            if np.isfinite(aa) and np.isfinite(bb) and aa > 1e-12 and bb > 1e-12:
                v[j] = np.log(aa / bb)
    ok = np.isfinite(v)
    return np.where(ok, v, 0), ok


def template30(crops, refs, target):
    # Caller supplies physically complete crops only. No label-bearing argument.
    right = np.searchsorted(refs, int(target) - 250, side="right")
    chosen = refs[max(0, right - 30) : right]
    if len(chosen) < 5:
        return np.zeros(250), len(chosen), -1
    assert chosen[-1] + 150 <= target - 100
    return (
        np.median(np.stack([crops(int(t)) for t in chosen]).astype(np.float64), 0),
        len(chosen),
        int(chosen[-1]) + 150,
    )
