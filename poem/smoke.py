"""Small synthetic WFDB round trip on CPU. No study data required."""

import numpy as np
import torch
import wfdb

from . import data, pretrain, study, train, windows


def smoke(root):
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    ps = ["p00000", "p00001"]
    items = []
    for i, p in enumerate(ps):
        folder = root / "p00" / p
        folder.mkdir(parents=True)
        rec = p + "_s00"
        x = np.random.default_rng(i).normal(0, 0.02, 170000)
        t = np.arange(1500, len(x) - 1500, 250)
        x[t] = 1
        wfdb.wrsamp(
            rec,
            250,
            ["mV"],
            ["I"],
            p_signal=x[:, None],
            fmt=["16"],
            write_dir=str(folder),
        )
        wfdb.wrann(
            rec,
            "atr",
            sample=t,
            symbol=list(np.resize(list("NSVN"), len(t))),
            write_dir=str(folder),
        )
        items.append((folder / rec, p, t[:18].tolist()))
    windows.prepare_ssl(root, root / "windows", ps, 64)
    pretrain.pretrain(root / "windows", root / "ssl", "JOINT_40_REFERENCE", "cpu", 1)
    data.prepare("SOURCE", root, root / "fit", items[:1], 18)
    fit = data.Data(root / "fit")
    a = fit.a
    np.savez(
        fit.path / "natural.npz", **data.features.fit_stats(a["rx"], a["rv"], fit.rows)
    )
    path = root / "source.pt"
    train.source(fit, root / "ssl/student.pt", path, 61, "Full", "cpu", 1)
    src = train.load(path)
    assert sum(p.numel() for p in train.restore(src, "cpu").parameters()) == 908094
    data.prepare("SOURCE", root, root / "heldout", items[1:], 18)
    test = data.Data(root / "heldout")
    # Exercise target sampling with an independent synthetic group held out.
    state = next(train.fit(fit, fit.rows, src, "cpu", [1], "F0", 0.01))
    train.save(state, root / "adapt.pt")
    logits = train.predict(test, test.rows, train.load(root / "adapt.pt"), "cpu")
    assert logits.shape == (18, 3) and np.isfinite(logits).all()
    study.report(test, test.rows, logits, root)
