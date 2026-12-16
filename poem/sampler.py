"""Fixed B sampler. Pure synthetic checks may run before the all-A gate."""

import hashlib

import numpy as np

NAMESPACE = "v9-track-b-unified-m2-3db-20261027"


def seedkey(dataset, fit, seed, stream):
    text = f"{NAMESPACE}|{dataset}|{fit}|{seed}|{stream}"
    if dataset == "INCART":
        text = f"v9-track-b-source-anchored-v6|{dataset}|{fit}|{seed}|{stream}"
    if dataset == "MITBIH":
        text = f"v9-revision-20261210-mitbih-ex201|MITBIH_EX201|{fit}|{seed}|{stream}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little") % (
        2**63 - 1
    )


def expected_probabilities(y, groups):
    y = np.asarray(y)
    groups = np.asarray(groups)
    if len(y) != len(groups) or not all(np.any(y == k) for k in range(3)):
        raise ValueError("TRAIN_NSV_SUPPORT")
    _, ix, count = np.unique(groups, return_inverse=True, return_counts=True)
    q = (80 / 128) / (len(count) * count[ix])
    for k, slots in enumerate((24, 8, 16)):
        q = q + (slots / 128) * (y == k) / np.sum(y == k)
    return q


def make_tape(dataset, fit, seed, train_rows, train_y, train_groups, updates=6000):
    if seed not in (61, 62, 63):
        raise ValueError("SEED")
    rows = np.asarray(train_rows, np.int64)
    y = np.asarray(train_y)
    groups = np.asarray(train_groups)
    if not (len(rows) == len(y) == len(groups)) or len(np.unique(rows)) != len(rows):
        raise ValueError("TRAIN_PROJECTION")
    if len(rows) == 0 or not all(np.any(y == k) for k in range(3)):
        raise ValueError("TRAIN_NSV_SUPPORT")
    rng = {
        stream: np.random.Generator(
            np.random.PCG64(seedkey(dataset, fit, seed, stream))
        )
        for stream in (
            "natural",
            "deck_N",
            "deck_S",
            "deck_V",
            "batch_order",
            "augmentation",
        )
    }
    unique = np.unique(groups)
    members = [rows[groups == g] for g in unique]
    result = np.empty((updates, 128), np.int64)
    kinds = np.empty((updates, 128), np.int8)
    decks = []
    for k, stream, slots in zip(range(3), ("deck_N", "deck_S", "deck_V"), (24, 8, 16)):
        candidates = rows[y == k]
        needed = updates * slots
        parts = []
        total = 0
        while total < needed:
            a = rng[stream].permutation(candidates)
            parts.append(a)
            total += len(a)
        decks.append(np.concatenate(parts)[:needed].reshape(updates, slots))
    for s in range(updates):
        g = rng["natural"].integers(0, len(unique), 80)
        natural = np.array(
            [members[i][rng["natural"].integers(0, len(members[i]))] for i in g]
        )
        combined = np.concatenate([natural] + [a[s] for a in decks])
        kind = np.r_[
            np.zeros(80, np.int8),
            np.ones(24, np.int8),
            np.full(8, 2, np.int8),
            np.full(16, 3, np.int8),
        ]
        permutation = rng["batch_order"].permutation(128)
        result[s] = combined[permutation]
        kinds[s] = kind[permutation]
    augmentation = rng["augmentation"].integers(
        0, 2**63 - 1, size=result.shape, dtype=np.int64
    )
    return dict(rows=result, seeds=augmentation, slot_kind=kinds)
