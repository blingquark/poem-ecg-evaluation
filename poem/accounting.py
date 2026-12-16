"""Count detection failures separately from substitutions and out-of-scope calls."""

import numpy as np

from .peaks import match

OUTSIDE = ["F", "paced", "unknown", "geometry", "other"]


def account(y, groups, det, reference, pairs):
    # y is NSV 0..2 or -1. det and reference are -1 at unclassified events.
    y = np.asarray(y)
    det = np.asarray(det)
    groups = np.asarray(groups)
    reference = np.asarray(reference)
    i, j = pairs.T
    assert len(y) == len(reference) == len(groups)
    n = len(y)
    m = len(det)
    assert (np.diff(i) > 0).all() and (np.diff(j) > 0).all()
    used = np.zeros(n, bool)
    used[i] = True
    extra = np.ones(m, bool)
    extra[j] = False
    aligned = np.full(n, -1, int)
    aligned[i] = det[j]
    valid = y >= 0
    covered = valid & used & (aligned >= 0)
    assert (reference[valid] >= 0).all() and set(groups[~valid]) <= set(OUTSIDE)
    count = dict(
        truth=n,
        detected=m,
        matched=len(i),
        missed=n - len(i),
        extra=m - len(j),
        unclassified=int((det < 0).sum()),
        extra_unclassified=int(((det < 0) & extra).sum()),
        nsv=int(valid.sum()),
        nsv_matched=int((valid & used).sum()),
        nsv_classified=int(covered.sum()),
    )
    for kind in OUTSIDE:
        mask = (groups == kind) & ~valid
        count[kind + "_total"] = int(mask.sum())
        count[kind + "_matched"] = int((mask & used).sum())
        count[kind + "_unclassified"] = int((mask & used & (aligned < 0)).sum())
    for k, name in enumerate("NSV"):
        true = y == k
        call = aligned == k
        tp = int((true & call).sum())
        fn = int((true & ~call).sum())
        fp = int((valid & ~true & call).sum())
        other = int((~valid & call).sum())
        ex = int((extra & (det == k)).sum())
        assert (det == k).sum() == tp + fp + other + ex
        part = dict(
            support=int(true.sum()),
            TP=tp,
            FN=fn,
            FP=fp + ex + other,
            FP_NSV=fp,
            FP_outside=other,
            FP_extra=ex,
            miss=int((true & ~used).sum()),
            failed=int((true & used & (aligned < 0)).sum()),
            wrong=int((true & covered & ~call).sum()),
        )
        assert part["miss"] + part["failed"] + part["wrong"] == fn
        for kind in OUTSIDE:
            part["FP_" + kind] = int((~valid & call & (groups == kind)).sum())
        for q, c in enumerate("NSV"):
            part["to_" + c] = int((true & (aligned == q)).sum())
        for scope, output, mask in [
            ("common_ref", reference, covered),
            ("common_det", aligned, covered),
            ("baseline", reference, valid),
        ]:
            part[scope + "_TP"] = int((true & mask & (output == k)).sum())
            part[scope + "_FN"] = int((true & mask & (output != k)).sum())
            part[scope + "_FP"] = int((~true & mask & (output == k)).sum())
        count.update({name + "_" + key: val for key, val in part.items()})
    assert (
        n == sum(count[k + "_total"] for k in OUTSIDE) + count["nsv"]
        and m
        == sum(count[c + "_TP"] + count[c + "_FP"] for c in "NSV")
        + count["unclassified"]
    )
    return count, aligned, extra, covered


def derive(q):
    def ratio(x, y, k=100):
        return np.divide(
            k * np.asarray(x, dtype=float),
            y,
            out=np.full_like(np.asarray(x, dtype=float), np.nan),
            where=np.asarray(y) != 0,
        )

    out = dict(
        det_sensitivity=ratio(q["matched"], q["truth"]),
        det_PPV=ratio(q["matched"], q["detected"]),
        det_F1=ratio(2 * q["matched"], q["truth"] + q["detected"]),
        coverage=ratio(q["nsv_classified"], q["nsv"]),
    )
    for k in "NSV":
        for mode in ["", "baseline_", "common_ref_", "common_det_", "exclude_outside_"]:
            stem = k + "_" + mode
            src = k + "_" + ("" if mode == "exclude_outside_" else mode)
            tp = q[src + "TP"]
            fp = q[src + "FP"]
            fn = q[src + "FN"]
            if mode == "exclude_outside_":
                fp = fp - q[k + "_FP_outside"]
            out[stem + "F1"] = ratio(2 * tp, 2 * tp + fp + fn)
            out[stem + "recall"] = ratio(tp, tp + fn)
            out[stem + "precision"] = ratio(tp, tp + fp)
        out[k + "_diff"] = out[k + "_F1"] - out[k + "_baseline_F1"]
        out[k + "_common_diff"] = out[k + "_common_det_F1"] - out[k + "_common_ref_F1"]
    out["macro_F1"] = sum(out[k + "_F1"] for k in "NSV") / 3
    out["accuracy_nsv"] = ratio(sum(q[k + "_TP"] for k in "NSV"), q["nsv"])
    return out


def tests():
    r = np.arange(9) * 100
    d = np.array([0, 101, 200, 298, 500, 602, 700, 800, 925])
    y = np.array([0, 1, 2, 1, 1, -1, -1, -1, -1])
    outside = ["NSV"] * 5 + ["F", "paced", "unknown", "geometry"]
    pred = [1, 1, 2, -1, 1, 1, 0, 2, 1]
    baseline = np.maximum(y, 0)
    pairs, _ = match(r, d, 100, 150)
    a = account(y, outside, pred, baseline, pairs)[0]
    assert [
        a[k]
        for k in [
            "matched",
            "missed",
            "extra",
            "unclassified",
            "S_TP",
            "S_FN",
            "S_FP",
            "S_miss",
            "S_failed",
            "S_FP_outside",
            "S_FP_extra",
            "S_FP_NSV",
        ]
    ] == [8, 1, 1, 1, 1, 2, 4, 1, 1, 2, 1, 1]
    q = derive(a)
    assert (
        q["S_F1"] == 25
        and q["S_baseline_F1"] == 100
        and np.isclose(q["S_exclude_outside_F1"], 100 / 3)
    )
    zero = account(y, outside, baseline, baseline, match(r, r, 100, 150)[0])[0]
    assert derive(zero)["S_diff"] == 0
    none = account(y, outside, [], baseline, match(r, [], 100, 150)[0])[0]
    assert derive(none)["S_F1"] == 0 and np.isnan(derive(none)["det_PPV"])
    print(
        "PASS missed, shifted, matched F, paced, unknown, boundary, failed, extra, empty detector + zero shift"
    )


if __name__ == "__main__":
    tests()
