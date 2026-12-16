"""de Chazal 2004 configuration III / FS3, single-lead NSV adaptation.

Source mapping and explicit adaptations are frozen in the protocol manifest.
No label is accepted by any signal or feature extraction function.
"""

from functools import lru_cache

import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import brentq
from scipy.signal import freqz, remez

MORPH_SECONDS = np.r_[np.linspace(-0.05, 0.10, 10), np.linspace(0.15, 0.50, 8)]


@lru_cache(maxsize=4)
def fir_coefficients(fs=250):
    # The paper gives 12 taps, equiripple and -3dB at 35Hz, but not band edges.
    # Fix transition width 20Hz, equal weights, unity DC; solve its centre using
    # only this frequency specification, never outcome data.
    def design(mid):
        h = remez(12, [0, mid - 10, mid + 10, fs / 2], [1, 0], weight=[1, 1], fs=fs)
        return h / h.sum()

    def error(mid):
        h = design(mid)
        return abs(freqz(h, worN=np.asarray([35.0]), fs=fs)[1][0]) - 2**-0.5

    return design(brentq(error, 25.01, 49.99, xtol=1e-12))


def filter_window(wave, physical, fs=250):
    x = np.asarray(wave, np.float64)
    p = np.asarray(physical, bool)
    if x.ndim != 1 or x.shape != p.shape or not np.isfinite(x[p]).all():
        raise ValueError("LDA_WAVE")
    if not p.any():
        return np.zeros_like(x)
    # Missing raw samples are interpolated for filtering only; morphology at a
    # missing sample remains missing and is imputed by TRAIN feature means.
    x = np.interp(np.arange(len(x)), np.flatnonzero(p), x[p])
    widths = [int(round(fs * t)) | 1 for t in (0.2, 0.6)]
    baseline = median_filter(
        median_filter(x, size=widths[0], mode="nearest"), size=widths[1], mode="nearest"
    )
    h = fir_coefficients(fs)
    # Half-sample symmetric FIR is evaluated on its correct 5.5-sample centre.
    full = np.convolve(np.pad(x - baseline, (12, 12), mode="edge"), h, mode="full")
    return np.interp(np.arange(len(x)) + 12 + 5.5, np.arange(len(full)), full)


def rr_features(axis, targets, fs):
    t = np.asarray(axis, np.int64)
    r = np.asarray(targets, np.int64)
    if len(t) < 2 or np.any(np.diff(t) <= 0) or fs <= 0:
        raise ValueError("LDA_R_AXIS")
    ix = np.searchsorted(t, r)
    if np.any(ix >= len(t)) or not np.array_equal(t[ix], r):
        raise ValueError("LDA_TARGET_NOT_ON_AXIS")
    d = np.diff(t) / float(fs)
    mean = float(d.mean())
    out = np.zeros((len(r), 4))
    for row, i in enumerate(ix):
        # Five preceding and five following intervals. Truncate at record ends.
        local = d[max(0, i - 5) : min(len(d), i + 5)]
        out[row] = [
            d[i - 1] if i else mean,
            d[i] if i < len(d) else mean,
            mean,
            local.mean(),
        ]
    return out


def morphology(wave, physical, offset, fs=250):
    p = np.asarray(physical, bool)
    f = filter_window(wave, p, fs)
    positions = float(offset) + MORPH_SECONDS * fs
    lo = np.floor(positions).astype(int)
    hi = np.ceil(positions).astype(int)
    valid = (lo >= 0) & (hi < len(p))
    valid &= p[lo.clip(0, len(p) - 1)] & p[hi.clip(0, len(p) - 1)]
    return np.where(valid, np.interp(positions, np.arange(len(f)), f), np.nan)


def fit(x, y):
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.int64)
    if x.ndim != 2 or x.shape[1] != 22 or y.shape != (len(x),) or set(y) != {0, 1, 2}:
        raise ValueError("LDA_FIT_SUPPORT")
    # Numerical conditioning only: TRAIN imputation and affine scaling do not
    # add predictors or use heldout data. No feature clipping or fitted shrinkage.
    valid = np.isfinite(x)
    count = valid.sum(0)
    if np.any(count == 0):
        raise ValueError("LDA_NO_TRAIN_FEATURE_SUPPORT")
    center = np.where(valid, x, 0).sum(0) / count
    z = np.where(valid, x, center)
    scale = z.std(0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    z = (z - center) / scale
    support = np.bincount(y, minlength=3)
    weights = np.minimum(1.0, 400.0 / support)
    means = np.stack([z[y == k].mean(0) for k in range(3)])
    cov = sum(
        weights[k] * ((z[y == k] - means[k]).T @ (z[y == k] - means[k]))
        for k in range(3)
    ) / np.dot(weights, support)
    inv = np.linalg.pinv(cov, rcond=1e-10, hermitian=True)
    coef = means @ inv
    intercept = -0.5 * np.einsum("ij,ij->i", coef, means) + np.log(np.ones(3) / 3)
    return dict(
        center=center,
        scale=scale,
        coef=coef,
        intercept=intercept,
        covariance=cov,
        class_means=means,
        class_support=support,
        class_likelihood_weights=weights,
        singular_values=np.linalg.svd(cov, compute_uv=False),
        priors=np.ones(3) / 3,
    )


def decision(x, state):
    x = np.asarray(x, np.float64)
    x = np.where(np.isfinite(x), x, state["center"])
    return ((x - state["center"]) / state["scale"]) @ state["coef"].T + state[
        "intercept"
    ]
