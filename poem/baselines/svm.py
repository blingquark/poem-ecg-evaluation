"""Independent mathematical implementation of fixed MG2019 adaptation.

Source definitions: official commit 1b94b7c94cbe58d1915c91f61167671f64a2c8cf;
the adaptation uses 300 s global RR history.
"""

import numpy as np
from scipy.signal import medfilt
from scipy.special import expit
from scipy.stats import kurtosis, skew
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

GROUPS = (("RR8", 8), ("W23", 23), ("HOS10", 10), ("MORPH4", 4))


def baseline(x):
    x = np.asarray(x, np.float64)
    return x - medfilt(medfilt(x, 49), 149)


def physical_grid(x, r, length=180):
    positions = float(r) + 250 * (np.arange(length) - 90) / 360
    return np.interp(positions, np.arange(len(x)), x, left=0, right=0)


def rr_columns(axis, fs):
    t = np.asarray(axis, np.float64) / fs
    n = len(t)
    if n < 2:
        return np.ones((n, 4)), np.ones((n, 4))
    if np.any(np.diff(t) <= 0):
        raise ValueError("R_AXIS_NOT_STRICTLY_INCREASING")
    delta = np.diff(t)
    pre = np.r_[delta[0], delta]
    post = np.r_[delta, delta[-1]]
    cs = np.r_[0, np.cumsum(pre)]
    i = np.arange(n)
    start = np.maximum(i - 9, 0)
    local = (cs[i + 1] - cs[start]) / (i - start + 1)
    left = np.searchsorted(t, t - 300, side="right")
    num = i - left
    glob = np.divide(cs[i] - cs[left], num, out=pre.copy(), where=num > 0)
    raw = np.stack((pre, post, local, glob), 1)
    means = raw.mean(0)
    return raw, np.divide(raw, means, out=np.ones_like(raw), where=means > 0)


def wavelet(x):
    a = np.asarray(x, np.float64)
    for _ in range(3):
        if a.shape[-1] % 2:
            a = np.concatenate((a, a[..., -1:]), axis=-1)
        a = (a[..., ::2] + a[..., 1::2]) / np.sqrt(2)
    return a


def hos(x):
    segments = np.stack([x[15 + 30 * i : 45 + 30 * i] for i in range(5)])
    # Exactly constant segments have undefined higher moments; fixed zero fallback.
    out = np.zeros(10)
    valid = np.ptp(segments, axis=1) > 0
    out[:5][valid] = skew(segments[valid], axis=1, bias=True)
    out[5:][valid] = kurtosis(segments[valid], axis=1, fisher=False, bias=True)
    return np.nan_to_num(out, nan=0, posinf=0, neginf=0)


def morphology(x):
    indices = np.array(
        [
            np.argmax(x[:40]),
            75 + np.argmin(x[75:85]),
            95 + np.argmin(x[95:105]),
            150 + np.argmax(x[150:180]),
        ]
    )
    values = x[indices]
    xd = float(np.ptp(indices))
    ymin = min(float(values.min()), float(x[90]))
    yd = max(float(values.max()), float(x[90])) - ymin
    xx = (indices - indices.min()) / xd if xd else np.zeros(4)
    rx = (90 - indices.min()) / xd if xd else 0.0
    yy = (values - ymin) / yd if yd else np.zeros(4)
    ry = (x[90] - ymin) / yd if yd else 0.0
    return np.sqrt((xx - rx) ** 2 + (yy - ry) ** 2)


def features(beat, rr):
    return np.r_[rr, wavelet(beat), hos(beat), morphology(beat)]


def source_subset(y, keys):
    rng = np.random.Generator(np.random.PCG64(20261023))
    out = []
    for k, n in enumerate((12500, 3750, 3750)):
        rows = np.flatnonzero(np.asarray(y) == k)
        rows = np.asarray(sorted(rows, key=lambda i: keys[i]), np.int64)
        if len(rows) < n:
            raise RuntimeError("SVM_SOURCE_SUPPORT")
        out.extend(rng.choice(rows, n, replace=False))
    return np.asarray(out, np.int64)


def fit(x, y):
    if x.shape[1] != 45 or not np.isfinite(x).all():
        raise ValueError("SVM_FEATURES")
    counts = np.bincount(y, minlength=3)
    if np.any(counts == 0):
        raise ValueError("SVM_TRAIN_MISSING_CLASS")
    weights = {i: len(y) / int(counts[i]) for i in range(3)}
    result = []
    start = 0
    for name, d in GROUPS:
        scaler = StandardScaler().fit(x[:, start : start + d])
        z = scaler.transform(x[:, start : start + d])
        model = SVC(
            C=0.001,
            kernel="rbf",
            gamma=1 / d,
            class_weight=weights,
            probability=False,
            decision_function_shape="ovo",
            tol=0.001,
            shrinking=True,
            cache_size=200,
            max_iter=-1,
        )
        model.fit(z, y)
        if not np.array_equal(model.classes_, [0, 1, 2]):
            raise RuntimeError("SVM_CLASS_ORDER")
        result.append(
            dict(name=name, scaler=scaler, model=model, start=start, end=start + d)
        )
        start += d
    return result


def support(margin):
    if margin.ndim != 2 or margin.shape[1] != 3:
        raise ValueError("OVO_MARGIN_SHAPE")
    s = np.zeros((len(margin), 3))
    p = 0
    for i in range(3):
        for j in range(i + 1, 3):
            s[:, i] += expit(margin[:, p])
            s[:, j] += expit(-margin[:, p])
            p += 1
    return s


def decision(x, state):
    z = np.zeros((len(x), 3))
    for g in state:
        a = g["scaler"].transform(x[:, g["start"] : g["end"]])
        m = g["model"].decision_function(a)
        z += np.log(np.maximum(support(m), np.finfo(np.float64).tiny))
    return z
