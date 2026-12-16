import hashlib
from collections import Counter, defaultdict, deque

import numpy as np


def seedkey(*args):
    return int.from_bytes(
        hashlib.sha256("|".join(map(str, (61,) + args)).encode()).digest()[:8], "little"
    ) % (2**63 - 1)


LABELS = {"N": 0, "S": 1, "V": 2}
BEATS = set("NLRBAaJSVEFej/fQr")
DT = np.dtype(
    [
        ("pid", "i2"),
        ("rec", "i4"),
        ("r", "i8"),
        ("annotation_index", "i8"),
        ("label", "i1"),
        ("event", "i4"),
        ("event_length", "i4"),
        ("position", "i4"),
        ("stratum", "i1"),
        ("censored", "?"),
        ("near", "?"),
        ("priority", "i1"),
        ("density10", "f4"),
        ("persistent", "?"),
        ("deep20", "?"),
        ("deep50", "?"),
    ]
)
QUOTAS = {0: 15000, 1: 7500, 2: 3500, 3: 2500, 4: 1000, 5: 500}


def spread(a, n):
    a = np.asarray(a, dtype=np.int64)
    return (
        a if len(a) <= n else a[np.rint(np.linspace(0, len(a) - 1, n)).astype(np.int64)]
    )


def events(sy, label):
    mask = sy == label
    return zip(
        np.flatnonzero(mask & ~np.r_[False, mask[:-1]]),
        np.flatnonzero(mask & ~np.r_[mask[1:], False]) + 1,
    )


def stratum(L, censored=False):
    return (
        6
        if censored
        else (
            0
            if L == 1
            else 1
            if L <= 4
            else 2
            if L <= 9
            else 3
            if L <= 19
            else 4
            if L <= 49
            else 5
        )
    )


def prioritized_positions(a, b, valid, limit=5):
    q = (
        [0.5, 0.25, 0.75, 0, 1]
        if limit == 5
        else [0.5, 0.25, 0.75, 0.125, 0.875, 0, 1, 0.375, 0.625, 0.5]
    )
    available = np.flatnonzero(valid[a:b]) + a
    out = []
    for x in q:
        if len(out) >= min(limit, len(available)):
            break
        target = a + round(x * (b - a - 1))
        left = available[~np.isin(available, out)]
        if len(left):
            out.append(int(left[np.lexsort((left, np.abs(left - target)))[0]]))
    return out


def annotate(t, sy, ai):
    n = len(t)
    ev = np.full(n, -1, np.int32)
    ln = np.zeros(n, np.int32)
    pos = np.full(n, -1, np.int32)
    cs = np.zeros(n, bool)
    st = np.full(n, -1, np.int8)
    near = np.zeros(n, bool)
    for label in ("S", "V"):
        for a, b in events(sy, label):
            ev[a:b] = a
            ln[a:b] = b - a
            pos[a:b] = np.arange(b - a)
            cs[a:b] = a == 0 or b == n
            st[a:b] = stratum(b - a, a == 0 or b == n) if label == "S" else -1
            near[max(0, a - 3) : a] = True
            near[b : min(n, b + 3)] = True
    prefix = np.r_[0, np.cumsum(sy == "S")]
    lo = np.searchsorted(t, t - 1250)
    hi = np.searchsorted(t, t + 1250)
    density = (prefix[hi] - prefix[lo]) / np.maximum(1, hi - lo)
    depth = np.minimum(pos, ln - 1 - pos)
    persistent = (
        (sy == "S")
        & ~cs
        & (ln >= 5)
        & (depth >= np.where(ln >= 7, 3, 1))
        & (density >= 0.5)
    )
    deep20 = (sy == "S") & ~cs & (ln >= 20) & (depth >= 5)
    deep50 = (sy == "S") & ~cs & (ln >= 50) & (depth >= 5)
    z = dict(
        t=t,
        symbol=sy,
        annotation_index=ai,
        event=ev,
        event_length=ln,
        position=pos,
        stratum=st,
        censored=cs,
        near=near,
        density10=density.astype(np.float32),
        persistent=persistent,
        deep20=deep20,
        deep50=deep50,
    )
    return z


def candidate_array(r, z, challenge=False, nat=None):
    t = z["t"]
    sy = z["symbol"]
    valid = (t >= 1250) & (t + 1250 <= r["length"]) & np.isin(sy, list(LABELS))
    selected = []
    ns = np.flatnonzero(valid & (sy == "N"))
    for near, n in [(False, 96), (True, 64)]:
        selected.extend((int(i), 0) for i in spread(ns[z["near"][ns] == near], n))
    for label in ("S", "V"):
        for a, b in events(sy, label):
            for priority, i in enumerate(
                prioritized_positions(a, b, valid, 10 if challenge else 5)
            ):
                selected.append((i, priority))
    out = np.empty(len(selected), DT)
    for j, (i, priority) in enumerate(selected):
        out[j] = (
            r["pid"],
            r["index"],
            t[i],
            z["annotation_index"][i],
            LABELS[sy[i]],
            z["event"][i],
            z["event_length"][i],
            z["position"][i],
            z["stratum"][i],
            z["censored"][i],
            z["near"][i],
            priority,
            z["density10"][i],
            z["persistent"][i],
            z["deep20"][i],
            z["deep50"][i],
        )
    return out


def patient_queues(a, seed="pool"):
    groups = {}
    order = np.argsort(a["pid"], kind="stable")
    sorted_a = a[order]
    bounds = np.r_[0, np.flatnonzero(np.diff(sorted_a["pid"])) + 1, len(sorted_a)]
    for left, right in zip(bounds[:-1], bounds[1:]):
        if right == left:
            continue
        sub = sorted_a[left:right]
        pid = int(sub["pid"][0])
        eg = defaultdict(list)
        for row in sub:
            eg[
                (
                    int(row["rec"]),
                    int(row["event"])
                    if row["label"] in (1, 2)
                    else int(row["r"]) // 15000,
                )
            ].append(row)
        keys = sorted(eg)
        np.random.default_rng(seedkey(seed, int(pid))).shuffle(keys)
        # Priority is retained within events; never replace with time ordering.
        queues = [
            deque(sorted(eg[k], key=lambda r: (int(r["priority"]), int(r["r"]))))
            for k in keys
        ]
        rows = []
        while queues:
            nxt = []
            for q in queues:
                rows.append(q.popleft())
                if q:
                    nxt.append(q)
            queues = nxt
        groups[int(pid)] = deque(rows)
    return groups


def take(
    a, n, pcap, eventcap, used=None, patient_count=None, event_count=None, seed="pool"
):
    used = set() if used is None else used
    patient_count = Counter() if patient_count is None else patient_count
    event_count = Counter() if event_count is None else event_count
    qs = patient_queues(a, seed)
    patients = sorted(qs)
    np.random.default_rng(seedkey(seed)).shuffle(patients)
    out = []
    while len(out) < n:
        changed = False
        for p in patients:
            while qs[p] and patient_count[p] < pcap:
                r = qs[p].popleft()
                key = (int(r["rec"]), int(r["r"]))
                e = (int(r["rec"]), int(r["event"]))
                if key in used or (r["label"] in (1, 2) and event_count[e] >= eventcap):
                    continue
                used.add(key)
                patient_count[p] += 1
                if r["label"] in (1, 2):
                    event_count[e] += 1
                out.append(r)
                changed = True
                break
            if len(out) == n:
                break
        if not changed:
            break
    return np.asarray(out, dtype=DT)


def select_S(a):
    used = set()
    pc = Counter()
    ec = Counter()
    parts = []
    ledger = []
    for k in (5, 4, 3, 2, 1, 0):
        got = take(a[a["stratum"] == k], QUOTAS[k], 64, 5, used, pc, ec, "S_" + str(k))
        parts.append(got)
        ledger.append(
            dict(
                stratum=k,
                target=QUOTAS[k],
                initial_actual=len(got),
                initial_deficit=max(0, QUOTAS[k] - len(got)),
            )
        )
    n = sum(map(len, parts))
    for k in (5, 4, 3, 2, 1, 0, 6):
        got = take(
            a[a["stratum"] == k], 30000 - n, 64, 5, used, pc, ec, "S_refill_" + str(k)
        )
        parts.append(got)
        n += len(got)
        for row in ledger:
            if row["stratum"] == k:
                row["refill_actual"] = len(got)
    return np.concatenate(parts), ledger


def select(a, axis_for, hard_mask):
    """Replay the frozen mining decision by candidate position, without logits."""
    s, _ = select_S(a[a["label"] == 1])
    v = take(a[a["label"] == 2], 60000, 128, 5, seed="HARD_V_CANDIDATES")
    if len(v) != 60000 or hard_mask.sum() != 10000:
        raise ValueError("Unexpected hard-V support")
    hard = v[hard_mask]
    used = set(zip(hard["rec"], hard["r"]))
    pc = Counter(hard["pid"])
    ec = Counter(zip(hard["rec"], hard["event"]))
    natural = take(v, 20000, 64, 5, used, pc, ec, "NATURAL_V_AFTER_HARD")
    v = np.concatenate([hard, natural])
    marks = defaultdict(set)
    for row in np.concatenate([s, v]):
        marks[row["rec"]].add((int(row["event"]), int(row["event_length"])))
    near = set()
    for idx, events_here in marks.items():
        t = axis_for(idx)
        for e, length in events_here:
            near.update((idx, r) for r in t[max(0, e - 3) : e])
            near.update((idx, r) for r in t[e + length : e + length + 3])
    n = a[a["label"] == 0].copy()
    n["near"] = [(u, r) in near for u, r in zip(n["rec"], n["r"])]
    state = (set(), Counter(), Counter())
    parts = [
        take(n[~n["near"]], 80000, 128, 5, *state, "N_NATURAL"),
        take(n[n["near"]], 20000, 128, 5, *state, "N_NEAR"),
    ]
    deficit = 100000 - sum(map(len, parts))
    if deficit:
        parts.append(take(n, deficit, 128, 5, *state, "N_REFILL"))
    pool = np.concatenate(parts + [s, v])
    if np.bincount(pool["label"]).tolist() != [100000, 30000, 30000]:
        raise ValueError("Source class support differs")
    return pool[np.lexsort((pool["r"], pool["rec"], pool["pid"]))]


def order_records(records, patient):
    rng = np.random.default_rng(seedkey("record_order", patient))
    n = len(records)
    first = [int(rng.choice(h)) for h in np.array_split(np.arange(n), 2) if len(h)]
    remaining = [i for i in rng.permutation(n) if i not in first]
    while remaining and len(first) < 4:
        i = max(remaining, key=lambda j: min(abs(j - k) for k in first))
        first.append(i)
        remaining.remove(i)
    return [records[i] for i in first]
