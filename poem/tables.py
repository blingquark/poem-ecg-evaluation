"""Rebuild main and supplementary S-F1 summaries from aggregate per-run exports."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1] / "results"
DB = ("MITBIH", "INCART", "SVDB")
SUPPORT = dict(zip(DB, [49317, 175642, 184480]))


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def summaries(table, metric="S_F1"):
    result = defaultdict(list)
    for r in read(table):
        if r.get("mode") == "ex202":
            continue
        db = r.get("db", r.get("dataset"))
        arm = r["arm"]
        if table == "controls":
            arm = r["mode"] + " " + arm
            if int(r["n"]) != SUPPORT[db]:
                raise ValueError("Support")
            tp, fp, fn = (int(r["S_" + k]) for k in ["TP", "FP", "FN"])
            if abs(200 * tp / (2 * tp + fp + fn) - float(r["S_F1"])) > 1e-9:
                raise ValueError("Confusion mismatch")
        value = float(r[metric]) * (100 if table == "ssl" else 1)
        result[arm, db].append(value)
    return result


def main():
    for table in ["table3", "table4", "controls", "ssl", "budget"]:
        rows = summaries(table)
        print("\n" + table + " · pooled S-F1 (%)")
        dbs = DB + ("EDB",) if table == "ssl" else DB
        print("Method".ljust(23), *(db.rjust(15) for db in dbs))
        for arm in dict.fromkeys(k for k, d in rows):

            def cell(values):
                if not values:
                    return "—"
                if len(values) == 1:
                    return f"{values[0]:.2f}"
                return f"{mean(values):.2f} ± {stdev(values):.2f}"

            print(arm.ljust(23), *(cell(rows[arm, db]).rjust(15) for db in dbs))
    selected = summaries("table3")
    direct = summaries("ssl")
    for db, s0, s1 in zip(DB, [50.33, 40.87, 62.46], [44.06, 60.51, 64.23]):
        for values, expected in [
            (direct["JOINT_40_SEED1_E05", db], s0),
            (selected["POEM_Adapt", db], s1),
        ]:
            if len(values) != 3 or round(mean(values), 2) != expected:
                raise ValueError((db, values))
    for metric in ("S_F1", "macro_F1", "accuracy"):
        rows = summaries("table3", metric)
        print(
            "POEM adapted, equal database weight",
            metric,
            round(mean(mean(rows["POEM_Adapt", d]) for d in DB), 2),
        )
    for row in read("peaks"):
        if row["condition"] == "XQRS" and row["ms"] == "150":
            print(row["db"], "XQRS S-F1", round(float(row["S_F1"]), 2))


if __name__ == "__main__":
    main()
