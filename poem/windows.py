import hashlib
from pathlib import Path

import numpy as np
import torch
import wfdb

from .objective import Spectrum, normalize


def key(seed, purpose, patient="", record="", index=""):
    return int.from_bytes(
        hashlib.sha256(
            f"{seed}|{purpose}|{patient}|{record}|{index}".encode()
        ).digest()[:8],
        "big",
    )


def quota(capacity, total, ties):
    capacity = np.asarray(capacity, np.int64)
    if (capacity < 1).any() or capacity.sum() < total or len(capacity) > total:
        raise RuntimeError("Insufficient patient capacity")
    q = np.ones(len(capacity), np.int64)
    remain = total - len(capacity)
    spare = capacity - 1
    if remain:
        share = remain * spare / spare.sum()
        floor = np.floor(share).astype(np.int64)
        q += floor
        order = sorted(range(len(q)), key=lambda i: (-(share[i] - floor[i]), ties[i]))
        for i in order[: int(total - q.sum())]:
            q[i] += 1
    assert q.sum() == total and np.all(q <= capacity)
    return q


def prepare_patient(
    reader, patient, role="TRAIN", windows=512, seed=31011, purpose="ssl"
):
    good = []
    rejects = []
    for rec in reader.index[patient]:
        try:
            h = reader.header(patient, rec, role)
            phase = int(
                np.random.default_rng(
                    key(seed, purpose + "phase", patient, h["key"])
                ).integers(0, min(2499, h["length"] - 2500) + 1)
            )
            h["phase"] = phase
            h["capacity"] = (h["length"] - 2500 - phase) // 2500 + 1
            good.append(h)
        except ValueError as e:
            rejects.append(dict(record=rec.stem, reason=str(e), stage="header"))
    if not good:
        raise RuntimeError(f"No eligible records for {patient}")
    if windows < len(good):
        # Small CAL monitor: use hash-selected records, not labels or R.
        good = sorted(
            good, key=lambda h: key(seed, purpose + "record", patient, h["key"])
        )[:windows]
    qs = quota(
        [h["capacity"] for h in good],
        windows,
        [key(seed, purpose + "quota", patient, h["key"]) for h in good],
    )
    selected = {h["key"]: [] for h in good}
    used = {h["key"]: set() for h in good}
    candidates = {}
    maps = {}
    adc = []
    records = []
    starts = []
    gains = []
    baselines = []
    quotas = []

    def accept(h, slot):
        start = h["phase"] + 2500 * int(slot)
        digital = np.array(maps[h["key"]][start : start + 2500], copy=True)
        why = None
        if len(digital) != 2500:
            why = "incomplete_crop"
        elif (digital == -32768).any():
            why = "ADC_invalid_sentinel"
        elif digital.min() == digital.max():
            why = "entire_window_constant"
        elif not np.isfinite(
            (digital.astype(np.float32) - h["baseline"]) / h["gain"]
        ).all():
            why = "nonfinite_converted_wave"
        if why:
            rejects.append(
                dict(record=h["key"], start=start, reason=why, stage="window")
            )
            return False
        adc.append(digital)
        records.append(h["key"])
        starts.append(start)
        gains.append(h["gain"])
        baselines.append(h["baseline"])
        selected[h["key"]].append(start)
        return True

    for h, q in zip(good, qs):
        name = h["key"]
        maps[name] = reader.wave(patient, h, role)
        # Replacement candidates explicitly hash ordered; no label/quality scores.
        slots = sorted(
            range(h["capacity"]),
            key=lambda s: key(seed, purpose + "replacement", patient, name, s),
        )
        candidates[name] = iter(slots)
        edges = np.linspace(0, h["capacity"], int(q) + 1, dtype=np.int64)
        rng = np.random.default_rng(key(seed, purpose + "bins", patient, name))
        primary = [int(rng.integers(edges[j], edges[j + 1])) for j in range(int(q))]
        used[name].update(
            primary
        )  # Reserve future bins before any replacement can consume them.
        for slot in primary:
            if not accept(h, slot):
                for alt in candidates[name]:
                    if alt not in used[name]:
                        used[name].add(alt)
                        if accept(h, alt):
                            break
        quotas.append(
            dict(
                record=name,
                initial_quota=int(q),
                capacity=h["capacity"],
                phase=h["phase"],
                gain=h["gain"],
                baseline=h["baseline"],
            )
        )
    if len(adc) < windows:
        for h in sorted(
            good, key=lambda h: key(seed, purpose + "redistribution", patient, h["key"])
        ):
            for slot in candidates[h["key"]]:
                if len(adc) == windows:
                    break
                if slot not in used[h["key"]]:
                    used[h["key"]].add(slot)
                    accept(h, slot)
            if len(adc) == windows:
                break
    if len(adc) != windows:
        raise RuntimeError(
            f"{patient}: cannot fulfill {windows} independent windows ({len(adc)})"
        )
    for h in good:
        s = sorted(selected[h["key"]])
        assert not s or all(b - a >= 2500 for a, b in zip(s, s[1:]))
    return dict(
        adc=np.stack(adc),
        record=np.asarray(records, dtype="U16"),
        start=np.asarray(starts, np.int64),
        gain=np.asarray(gains, np.float32),
        baseline=np.asarray(baselines, np.float32),
        audit=dict(
            patient=patient,
            role=role,
            windows=windows,
            record_quotas=quotas,
            rejections=rejects,
            final_record_counts={r: len(s) for r, s in selected.items()},
            unique=True,
            nonoverlap=True,
        ),
    )


class EpochTape:
    def __init__(self, seed=31011, patients=8000, windows=512):
        self.seed = seed
        self.patients = patients
        self.windows = windows
        self.epoch = None

    def build(self, epoch):
        rng = np.random.default_rng(key(self.seed, "epoch-tape", index=epoch))
        p = self.patients
        w = self.windows
        coords = np.argsort(rng.random((p, w)), axis=1)
        tape = np.empty((w, p), np.int64)
        for cycle in range(w):
            perm = rng.permutation(p)
            tape[cycle] = perm * w + coords[perm, cycle]
        self.tape = tape.reshape(-1)
        self.epoch = epoch

    def batch(self, step):
        updates = self.patients * self.windows // 128
        epoch = step // updates
        if self.epoch != epoch:
            self.build(epoch)
        off = (step % updates) * 128
        return self.tape[off : off + 128]

    def cursor(self, step):
        n = step * 128
        per = self.patients * self.windows
        return dict(
            epoch=n // per,
            cycle=(n % per) // self.patients,
            offset=(n % per) % self.patients,
            successful_updates=step,
            seed=self.seed,
        )


CONFIG = Path(__file__).parent / "config"


def flags(name):
    return np.unpackbits(
        np.frombuffer(bytes.fromhex((CONFIG / (name + ".hex")).read_text()), dtype="u1")
    ).astype(bool)


def patients():
    return [f"p{k:05}" for k in np.flatnonzero(flags("train"))]


def records(root, patient):
    folder = root / patient[:3] / patient
    result = sorted(folder.glob(patient + "_s*.hea"))
    if not result:
        raise FileNotFoundError(folder)
    return [p.with_suffix("") for p in result]


class Reader:
    def __init__(self, root, patient):
        self.index = {patient: records(root, patient)}

    def header(self, patient, rec, role):
        h = wfdb.rdheader(str(rec))
        if h.fs != 250 or h.n_sig != 1 or h.sig_len < 2500 or h.adc_gain[0] <= 0:
            raise ValueError("Header")
        if h.fmt != ["16"] or h.samps_per_frame != [1] or h.skew[0] not in (None, 0):
            raise RuntimeError("Expected WFDB 16")
        return dict(
            key=rec.stem,
            file=rec.parent / h.file_name[0],
            length=h.sig_len,
            gain=h.adc_gain[0],
            baseline=h.baseline[0],
            offset=int(h.byte_offset[0] or 0),
        )

    def wave(self, patient, record, role):
        return np.fromfile(
            record["file"], dtype="<i2", count=record["length"], offset=record["offset"]
        )


def fit_spectrum(wave, ps, windows):
    chosen = sorted(range(len(ps)), key=lambda i: key(31011, "stats-patient", ps[i]))[
        :4096
    ]
    ids = np.array(
        [i * windows + key(31011, "stats-window", ps[i]) % windows for i in chosen]
    )
    spectrum = Spectrum()
    total = np.zeros(33)
    square = np.zeros(33)
    frames = 0
    for off in range(0, len(ids), 32):
        x = torch.from_numpy(wave[ids[off : off + 32]])
        p = torch.ones_like(x, dtype=torch.bool)
        log = spectrum.raw(normalize(x, p, p)[0]).numpy()
        safe = spectrum.support(p, p)[0].numpy()
        values = log.transpose(0, 2, 1)[safe].astype(np.float64)
        total += values.sum(0)
        square += (values**2).sum(0)
        frames += len(values)
    mu = total / frames
    std = np.sqrt(np.maximum(square / frames - mu**2, 0)).clip(0.05)
    return dict(mu=mu.astype("f"), std=std.astype("f"))


def prepare_ssl(root, out, ps=None, windows=512):
    ps = patients() if ps is None else ps
    out.mkdir(parents=True, exist_ok=False)
    wave = np.lib.format.open_memmap(
        out / "wave.npy", mode="w+", dtype="f", shape=(len(ps) * windows, 2500)
    )
    for i, patient in enumerate(ps):
        a = prepare_patient(Reader(root, patient), patient, windows=windows)
        wave[i * windows : (i + 1) * windows] = (
            a["adc"].astype("f") - a["baseline"][:, None]
        ) / a["gain"][:, None]
        if i % 100 == 0:
            print(i, len(ps), flush=True)
    wave.flush()
    np.savez(
        out / "stats.npz",
        patients=len(ps),
        windows=windows,
        **fit_spectrum(wave, ps, windows),
    )
