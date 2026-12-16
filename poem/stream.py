"""Native signal conversion and label-blind features."""

import traceback

import numpy as np

from . import features as feat
from .peaks import FS, grid

FS = dict(FS, EDB=250, SOURCE=250)
import wfdb
from scipy.signal import firwin, resample_poly, upfirdn
from wfdb.processing import xqrs_detect


def native(d, u, folder):
    root = str(folder / u)
    h = wfdb.rdheader(root)
    assert h.fs == FS[d]
    j = (
        h.sig_name.index("MLII")
        if d == "MITBIH"
        else h.sig_name.index("I")
        if d == "INCART"
        else 0
    )
    factor = {"mV": 1.0, "uV": 0.001, "µV": 0.001, "μV": 0.001, "V": 1000.0}[h.units[j]]
    return (
        wfdb.rdrecord(root, channels=[j], physical=True, return_res=64).p_signal[:, 0]
        * factor
    )


def signal250(d, x):
    valid = np.isfinite(x)
    up, down = {"MITBIH": (25, 36), "INCART": (250, 257), "SVDB": (125, 64)}[d]
    y = resample_poly(
        np.where(valid, x, 0), up, down, window=("kaiser", 5.0), padtype="constant"
    )
    p = np.isfinite(y)
    if d == "INCART":
        support = np.r_[
            np.zeros(257),
            (firwin(5141, 1 / 257, window=("kaiser", 5.0)) != 0).astype(float),
        ]
        p &= (
            upfirdn(support, (~valid).astype(float), up=250, down=257)[11 : 11 + len(y)]
            == 0
        )
    elif d == "SVDB":
        for i in np.flatnonzero(~valid):
            p[
                max(0, (int(i) - 11) * 125 // 64) : min(
                    len(y), ((int(i) + 12) * 125 + 63) // 64
                )
            ] = False
    else:
        assert valid.all()
    y[~p] = 0
    return y.astype("f"), p


def detect(d, x):
    assert wfdb.__version__ == "4.3.1"
    error = ""
    try:
        peaks = np.asarray(
            xqrs_detect(sig=x, fs=FS[d], learn=True, verbose=False), np.int64
        )
        assert np.all(np.diff(peaks) > 0) and np.all((peaks >= 0) & (peaks < len(x)))
    except Exception:
        peaks = np.empty(0, np.int64)
        error = traceback.format_exc()
    return peaks, error


def geometry(d, r, w, p):
    t = grid(d, r) if d in ("MITBIH", "SVDB", "INCART") else r
    start = (t - 1250).clip(0, max(len(w) - 2500, 0))
    off = t - start
    ok = (t >= 0) & (t < len(w)) & (len(w) >= 2500)
    cs = np.r_[0, np.cumsum(p)]
    count = cs[(start + 2500).clip(max=len(w))] - cs[start]
    ok &= count == 2500 if d == "SVDB" else count > 0
    return dict(r_native=r, r250=t, window_start=start, offset=off, ok=ok)


class Stream:
    def __init__(self, d, r, w, p, keep):
        assert np.all(np.diff(r) > 0)
        self.w = w
        self.p = p
        self.a = a = geometry(d, r, w, p)
        self.ix = b = np.flatnonzero(a["ok"] & keep)
        t = a["r250"]
        cs = np.r_[0, np.cumsum(~p)]
        eligible = np.unique(t[(t >= 100) & (t + 150 <= len(w))])
        eligible = eligible[cs[eligible + 150] == cs[eligible - 100]]
        self.rx, self.rv, self.rc = feat.rr_features(r, r[b], FS[d])
        self.tpl = np.zeros((len(b), 250), "f")
        self.count = np.zeros(len(b), np.int64)
        self.end = np.full(len(b), -1, np.int64)
        self.mx = np.zeros((len(b), 6))
        self.mv = np.zeros_like(self.mx, bool)
        self.off = a["offset"][b]
        self.start = a["window_start"][b]
        patch = np.arange(-100, 150)
        for l, i in enumerate(b):
            j = self.start[l]
            off = self.off[l]
            z = w[j : j + 2500].astype(float)
            v = p[j : j + 2500]
            tpl, n, end = feat.template30(
                lambda k: w[k - 100 : k + 150], eligible, t[i]
            )
            self.count[l] = n
            self.end[l] = end
            if n < 5:
                continue
            x = off + patch
            mask = (x >= 0) & (x < 2500) & v[x.clip(0, 2499)]
            raw = np.where(mask, z[x.clip(0, 2499)], 0)
            self.mx[l], self.mv[l] = feat.morphology(raw, tpl, mask, n)
            center = np.quantile(z[v], 0.5)
            scale = max(np.quantile(np.abs(z[v] - center), 0.95), 1e-4)
            self.tpl[l] = np.where(mask, ((tpl - center) / scale).clip(-20, 20), 0)
