"""Pooled OOF metrics and preregistered guards, before tie handling."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def probabilities(z):
    a = np.asarray(z, np.float64)
    a = a - a.max(1, keepdims=True)
    p = np.exp(a)
    return p / p.sum(1, keepdims=True)


def confusion(y, pred):
    return np.bincount(3 * np.asarray(y, dtype=np.int64) + pred, minlength=9).reshape(
        3, 3
    )


def f1s(cm):
    den = cm.sum(0) + cm.sum(1)
    return np.divide(2 * np.diag(cm), den, out=np.zeros(3), where=den > 0)


def binary_ranking(y, s):
    y = np.asarray(y, bool)
    if not y.any() or y.all():
        return None, None
    return float(average_precision_score(y, s)), float(roc_auc_score(y, s))


def score(y, z, groups, return_groups=False):
    y = np.asarray(y, np.int64)
    groups = np.asarray(groups)
    p = probabilities(z)
    pred = np.argmax(z, 1)
    cm = confusion(y, pred)
    f = f1s(cm)
    gm = []
    s_f = []
    nos = []
    for g in np.unique(groups):
        mask = groups == g
        yy = y[mask]
        cc = confusion(yy, pred[mask])
        ff = f1s(cc)
        ap, auc = binary_ranking(yy == 1, p[mask, 1])
        n = int(mask.sum())
        ts = int((yy == 1).sum())
        fp = int(cc[:, 1].sum() - cc[1, 1])
        if ts:
            s_f.append(ff[1])
        else:
            nos.append(1000 * fp / n)
        gm.append(
            dict(
                group=str(g),
                targets=n,
                true_S=ts,
                S_F1=float(ff[1]),
                S_AP=ap,
                S_AUROC=auc,
                V_F1=float(ff[2]),
                macro_F1=float(ff.mean()),
                FP_S=fp,
                TP_S=int(cc[1, 1]),
                FN_S=int(cc[1].sum() - cc[1, 1]),
                confusion=cc.tolist(),
            )
        )
    ap, auc = binary_ranking(y == 1, p[:, 1])
    ge = float(np.mean(s_f)) if s_f else None
    result = dict(
        targets=len(y),
        S_F1=float(f[1]),
        S_AP=ap,
        S_AUROC=auc,
        S_F1_group_equal=ge,
        noS_FP_per_1000=float(np.mean(nos)) if nos else None,
        noS_groups=len(nos),
        trueS_groups=len(s_f),
        V_F1=float(f[2]),
        macro_F1=float(f.mean()),
        NLL=float(-np.log(p[np.arange(len(y)), y].clip(1e-300)).mean()),
        Brier=float(((p - np.eye(3)[y]) ** 2).sum(1).mean()),
        confusion=cm.tolist(),
    )
    result["J"] = None if ap is None or ge is None else 0.5 * (ap + ge)
    return (result, gm) if return_groups else result
