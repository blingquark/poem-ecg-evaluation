"""Dataset-local nested selector. No outer scoring labels or file I/O."""

import numpy as np

FAMILIES = ("H", "F", "L2", "WISE")
STEPS = (1200, 3000, 6000)
LAMBDAS = (0.001, 0.01)
ALPHAS = (0.25, 0.5, 0.75)


def validate_dependencies(candidate, unit, train_rows, train_groups):
    if candidate["unit"] != unit:
        raise ValueError("FOREIGN_UNIT")
    rows, groups = set(map(int, train_rows)), set(map(str, train_groups))
    deps = candidate.get("dependencies", [])
    by_fold = {}
    for d in deps:
        if (
            not set(map(int, d["rows"])) <= rows
            or not set(map(str, d["groups"])) <= groups
        ):
            raise ValueError("NONLOCAL_DEPENDENCY")
        by_fold.setdefault(d["fold"], {})[d["kind"]] = d
    if not by_fold:
        raise ValueError("DEPENDENCY_CLOSURE")
    for f, ds in by_fold.items():
        if not {"train", "validation", "stats_fit"} <= ds.keys():
            raise ValueError("DEPENDENCY_CLOSURE")
        tr, va, st = (ds[k] for k in ("train", "validation", "stats_fit"))
        if set(tr["rows"]) & set(va["rows"]) or set(map(str, tr["groups"])) & set(
            map(str, va["groups"])
        ):
            raise ValueError("INNER_TRAIN_VALIDATION_OVERLAP")
        if not set(st["rows"]) <= set(tr["rows"]) or not set(
            map(str, st["groups"])
        ) <= set(map(str, tr["groups"])):
            raise ValueError("STATS_OUTSIDE_TRAIN")


def validate_oof(rows, labels, groups, expected_rows, expected_labels, expected_groups):
    rows, er = np.asarray(rows), np.asarray(expected_rows)
    if len(np.unique(rows)) != len(rows) or not np.array_equal(
        np.sort(rows), np.sort(er)
    ):
        raise ValueError("OOF_EXACT_COVER")
    a, b = np.argsort(rows), np.argsort(er)
    if not np.array_equal(np.asarray(labels)[a], np.asarray(expected_labels)[b]):
        raise ValueError("OOF_CANONICAL_LABELS")
    if not np.array_equal(
        np.asarray(groups).astype(str)[a], np.asarray(expected_groups).astype(str)[b]
    ):
        raise ValueError("OOF_CANONICAL_GROUPS")


def score(c):
    a, b = c["metrics"]["S_AP"], c["metrics"]["S_F1_group_equal"]
    if a is None or b is None or not np.isfinite([a, b]).all():
        raise ValueError("UNDEFINED_SELECTION_SCORE")
    return 0.5 * float(a) + 0.5 * float(b)


def key(c):
    cfg = c["config"]
    return (
        int(cfg["step"]),
        sum(k in cfg for k in ("lam", "alpha")),
        FAMILIES.index(c["family"]),
        float(cfg.get("lam", 0)),
        float(cfg.get("alpha", 0)),
    )


def best(cs):
    top = max(map(score, cs))
    return min((c for c in cs if score(c) >= top - 0.002), key=key)


def base_representatives(unit, candidates):
    if any(c["unit"] != unit for c in candidates):
        raise ValueError("FOREIGN_UNIT")
    if any(c["family"] not in ("H", "F", "L2") for c in candidates):
        raise ValueError("UNREGISTERED_FAMILY")
    wanted = {
        "H": {(s,) for s in STEPS},
        "F": {(s,) for s in STEPS},
        "L2": {(s, l) for l in LAMBDAS for s in STEPS},
    }
    result = {}
    for family, configs in wanted.items():
        cs = [c for c in candidates if c["family"] == family]
        actual = [
            (c["config"]["step"], c["config"]["lam"])
            if family == "L2"
            else (c["config"]["step"],)
            for c in cs
        ]
        if set(actual) != configs or len(actual) != len(configs):
            raise ValueError("INCOMPLETE_GRID:" + family)
        if any(c["unit"] != unit for c in cs):
            raise ValueError("FOREIGN_UNIT")
        result[family] = best(cs)
    return result


def select_local(unit, candidates, wise_candidates):
    reps = base_representatives(unit, candidates)
    endpoint = reps["L2"]["config"]
    if len(wise_candidates) != 3 or {
        c["config"]["alpha"] for c in wise_candidates
    } != set(ALPHAS):
        raise ValueError("INCOMPLETE_GRID:WISE")
    for c in wise_candidates:
        if c["unit"] != unit or c["family"] != "WISE":
            raise ValueError("FOREIGN_UNIT")
        if any(c["config"][k] != endpoint[k] for k in ("step", "lam")):
            raise ValueError("WISE_ENDPOINT")
    reps["WISE"] = best(wise_candidates)
    # The original M2 tolerance and lexicographic rules are unchanged; only the
    # statistical unit supplying J changes from pooled three-db to this unit.
    return dict(
        unit=unit,
        representatives=reps,
        selected=best(list(reps.values())),
        metric="0.5*S_AP+0.5*S_F1_group_equal",
        tie_tolerance=0.002,
        estimand="retrospective dataset-local per-outer-fold selection procedure",
    )
