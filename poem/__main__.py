"""Run from repository root with python -m poem."""

import argparse
import json
from pathlib import Path

import torch

from . import data, pretrain, study, train, windows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="cmd", required=True)

    def command(name, fields=""):
        q = actions.add_parser(name)
        q.add_argument("out", type=Path, help="Fresh output path")
        for key in fields.split():
            if key == "device":
                q.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
            elif key == "seed":
                q.add_argument("--seed", type=int, choices=[61, 62, 63], default=61)
            else:
                q.add_argument("--" + key, type=Path, required=True)
        return q

    command("smoke")
    command("windows", "raw")
    q = command("pretrain", "cache device")
    q.add_argument("--arm", choices=pretrain.SPEC["arms"], default="JOINT_40_REFERENCE")
    q.add_argument("--resume", action="store_true")
    q = command("prepare", "raw")
    q.add_argument("--db", choices=data.COUNTS, required=True)
    q = command("source", "cache student seed device")
    q.add_argument(
        "--variant",
        choices=[
            "Full",
            "No-aux",
            "Concat",
            "Head-only",
            "No-reference",
            "Rhythm-only",
            "Morph-only",
        ],
        default="Full",
    )
    command("select", "cache source device")
    q = command("evaluate", "cache seed device")
    q.add_argument(
        "--mode",
        choices=[
            "direct",
            "locked",
            "selected",
            "fixed",
            "budget",
            "scratch",
            "freeze-rr",
            "swap-rr",
        ],
        required=True,
    )
    q.add_argument("--source", type=Path)
    q.add_argument("--choices", type=Path)
    q.add_argument("--raw", type=Path)
    q.add_argument("--rep", type=int, choices=[7101, 7102, 7103], default=7101)
    q = command("peaks", "raw models device")
    q.add_argument("--db", choices=study.LOCKED, required=True)
    q.add_argument(
        "--condition",
        choices=[
            "reference",
            "XQRS",
            "jitter10",
            "jitter20",
            "jitter40",
            "remove1",
            "remove5",
            "insert1",
            "insert5",
        ],
        default="XQRS",
    )
    a = p.parse_args()
    if a.out.exists() and not getattr(a, "resume", False):
        p.error("Output exists. Use a new path.")
    if getattr(a, "device", "cpu") == "cuda" and not torch.cuda.is_bf16_supported():
        p.error("CUDA BF16 required")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.cmd == "smoke":
        from .smoke import smoke

        smoke(a.out)
    elif a.cmd == "windows":
        windows.prepare_ssl(a.raw, a.out)
    elif a.cmd == "pretrain":
        pretrain.pretrain(a.cache, a.out, a.arm, a.device, resume=a.resume)
    elif a.cmd == "prepare":
        data.prepare(a.db, a.raw, a.out)
    elif a.cmd == "source":
        train.source(data.Data(a.cache), a.student, a.out, a.seed, a.variant, a.device)
    elif a.cmd == "select":
        ds = data.Data(a.cache)
        if ds.db not in study.LOCKED:
            p.error("Use a target database with folds")
        a.out.mkdir(parents=True)
        for fold in data.protocol(ds.db)["folds"]:
            result = study.select(ds, fold, train.load(a.source), a.device)
            (a.out / (fold + ".json")).write_text(
                json.dumps(result, indent=2, allow_nan=False)
            )
    elif a.cmd == "evaluate":
        if a.mode != "scratch" and not a.source:
            p.error("Supply --source")
        study.evaluate(
            data.Data(a.cache),
            a.source,
            a.out,
            a.device,
            a.mode,
            a.seed,
            a.choices,
            a.raw,
            a.rep,
        )
    elif a.cmd == "peaks":
        from .detection import evaluate

        evaluate(a.db, a.raw, a.models, a.out, a.condition, a.device)


if __name__ == "__main__":
    main()
