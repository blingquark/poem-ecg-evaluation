import numpy as np

ZAHID_LEFT, ZAHID_RIGHT = 90, 140  # j = 0..229 -> offsets -90..+139 (230 points)
XRES_LEFT, XRES_RIGHT = 312, 313  # 625 points, R at index 312
MEDIAN_MARGIN = 98  # 49/149 cascade radius
SOURCE_OFFSET = 1250  # SourceWave.window covers r-1250..r+1250


def _grid_r(r, left, right, fs=250.0):
    return float(r) + fs * (np.arange(left + right) - left) / 360.0


def _detrend(x, valid):
    from scipy.signal import medfilt

    b = x - medfilt(medfilt(x, 49), 149)
    b[~valid] = 0
    return b


def zahid_window(x, valid, r):
    """Shared detrend sampled on the 230-point 360 Hz-equivalent grid.

    The 49/149 cascade is local (radius 98); sampling positions are >=98 inside the
    read window, so an equivalent whole-array detrend yields identical values.
    """
    lo = int(np.floor(r - ZAHID_LEFT * 250 / 360))
    hi = int(np.ceil(r + (ZAHID_RIGHT - 1) * 250 / 360)) + 1
    start = max(0, lo - MEDIAN_MARGIN)
    end = min(len(x), hi + MEDIAN_MARGIN + 1)
    seg = x[start:end]
    segv = valid[start:end]
    if len(seg) == 0:
        ok = np.zeros(ZAHID_LEFT + ZAHID_RIGHT, bool)
        return np.zeros(ZAHID_LEFT + ZAHID_RIGHT, np.float64), ok, 1.0
    if segv.any():
        base = _detrend(seg.copy(), segv.copy())
    else:
        base = np.zeros(len(seg))
    pos = _grid_r(r, ZAHID_LEFT, ZAHID_RIGHT) - start
    out = np.interp(pos, np.arange(len(base)), base, left=0.0, right=0.0)
    inside = (pos >= 0) & (pos <= len(base) - 1)
    idx = np.clip(np.rint(pos).astype(np.int64), 0, max(len(base) - 1, 0))
    ok = inside & segv[idx] if len(base) else np.zeros(len(pos), bool)
    out[~ok] = 0.0
    scale = max(float(np.abs(out).max()), 1e-8)
    out = out / scale
    out[~ok] = 0.0
    return out, ok, scale


def xres_window(x, valid, offset):
    """625-point 250 Hz window centred at R (index 312), population z-score."""
    pos = np.arange(offset - XRES_LEFT, offset + XRES_RIGHT)
    inside = (pos >= 0) & (pos < len(x))
    out = np.zeros(len(pos), np.float64)
    ok = np.zeros(len(pos), bool)
    out[inside] = x[pos[inside]]
    if valid is not None:
        ok[inside] = valid[pos[inside]]
    else:
        ok[inside] = True
    out[~ok] = 0.0
    if ok.sum():
        v = out[ok]
        sd = float(v.std())
        if sd < 1e-8:
            sd = 1.0
        out = (out - float(v.mean())) / sd
    out[~ok] = 0.0
    return out, ok


# ------------------------------------------------------------------ CWT
def ricker_kernels(freqs=(10, 20, 30, 40, 50, 60, 70, 80, 90), fs=360.0, width=230):
    """Discrete Mexican-hat CWT kernels, float64 generation, float32 storage."""
    import math

    c = 2.0 / (math.sqrt(3) * math.pi**0.25)
    out = []
    for f in freqs:
        a = 0.25 * fs / f
        half = int(math.ceil(8 * a))
        k = np.arange(-half, half + 1, dtype=np.float64)
        u = k / a
        psi = c * (1 - u * u) * np.exp(-u * u / 2) / math.sqrt(a)
        out.append(psi)
    return out


def cwt_numpy(series, kernels):
    """Reference: full linear convolution, keep the centred 230 samples, zero padded."""
    y = np.asarray(series, np.float64)
    rows = []
    for psi in kernels:
        full = np.convolve(y, psi, mode="full")
        c = len(psi) // 2
        rows.append(full[c : c + len(y)])
    return np.stack(rows)


def cwt_torch(weight, length=230):
    """Single grouped Conv1d with common zero padded kernel; exact same operator."""
    import torch

    k = weight.shape[-1]
    if k % 2 == 0:
        raise ValueError("CWT_KERNEL_EVEN")
    x = torch.zeros((1, 1, length + k - 1), dtype=torch.float32)
    return torch.nn.functional.conv1d(x, weight, padding=0)


def cwt_kernel_hash():
    import hashlib

    return hashlib.sha256(cwt_matrix(ricker_kernels()).tobytes()).hexdigest()


def cwt_matrix(kernels):
    """Pad all kernels to a common odd length, centred; returns Conv1d weight."""
    kmax = max(len(k) for k in kernels)
    if kmax % 2 == 0:
        kmax += 1
    w = np.zeros((len(kernels), 1, kmax), np.float32)
    for i, k in enumerate(kernels):
        lo = (kmax - len(k)) // 2
        w[i, 0, lo : lo + len(k)] = k.astype(np.float32)
    return w
