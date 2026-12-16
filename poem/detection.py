"""Rebuild all classifier inputs on each peak stream before matching."""

import json
from collections import Counter

import numpy as np

from . import accounting, data, peaks, stream, train


def classify(db, t, w, p, state, device):
    pred = np.full(len(t), -1, dtype=int)
    if not len(t):
        return pred
    z = stream.Stream(db, t, w, p, np.ones(len(t), bool))
    if not len(z.ix):
        return pred
    ds = object.__new__(data.Data)
    j = z.start[:, None] + np.arange(2500)
    ds.a = {
        k: getattr(z, k) for k in ("off", "count", "tpl", "rx", "rv", "rc", "mx", "mv")
    }
    ds.a.update(x=w[j], p=p[j])
    pred[z.ix] = train.predict(ds, np.arange(len(j)), state, device, 64).argmax(1)
    return pred


def evaluate(db, root, models, out, condition, device):
    cfg = data.protocol(db)
    sums = {ms: Counter() for ms in [150, 100]}
    errors = []
    for fold, split in cfg["folds"].items():
        state = train.load(models / (fold + ".pt"))
        for rec, g in cfg["records"].items():
            if g not in split["test"]:
                continue
            t, sy, _ = data.axis(root / rec, db)
            x = stream.native(db, rec, root)
            w, p = stream.signal250(db, x)
            baseline = classify(db, t, w, p, state, device)
            y = data.labels(db, sy)
            y[baseline < 0] = -1
            category = np.select(
                [
                    y >= 0,
                    sy == "F",
                    np.isin(sy, ["/", "f"]),
                    sy == "Q",
                    data.labels(db, sy) >= 0,
                ],
                ["NSV", "F", "paced", "unknown", "geometry"],
                default="other",
            )
            if condition == "XQRS":
                det, err = stream.detect(db, x)
                if err:
                    errors.append(rec)
            else:
                det = peaks.perturb(db, rec, t, len(x))[0][condition]
            pred = (
                baseline
                if condition == "reference"
                else classify(db, det, w, p, state, device)
            )
            for ms in sums:
                pairs, _ = peaks.match(t, det, stream.FS[db], ms)
                counts = accounting.account(y, category, pred, baseline, pairs)[0]
                sums[ms].update(counts)
    result = dict(db=db, condition=condition, detector_errors=errors)
    for ms, c in sums.items():
        result[str(ms)] = dict(
            counts=dict(c),
            percent={
                k: float(v) if np.isfinite(v) else None
                for k, v in accounting.derive(c).items()
            },
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False, default=int))
    print("End-to-end S-F1 (%)", result["150"]["percent"]["S_F1"])
