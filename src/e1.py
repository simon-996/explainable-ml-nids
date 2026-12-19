"""Validation-only E1 pilot. Run from the project root with python -m src.e1."""
import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, recall_score

from .cic2017 import load_archive
from .flows import FEATURES, demo, matrices, partitions, prepare, read_csv

ISO = "%Y-%m-%d %H:%M:%S"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def revision():
    try:
        def git(*args):
            return subprocess.check_output(["git", *args], text=True,
                                           stderr=subprocess.DEVNULL).strip()
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def detectors():
    params = dict(n_estimators=100, random_state=17, n_jobs=1)
    models = {"RandomForest": RandomForestClassifier(**params),
              "LightGBM": LGBMClassifier(**params, verbosity=-1, deterministic=True,
                                         force_col_wise=True)}
    return params, models


def run(paths, out, fmt=ISO):
    start = perf_counter()
    if out.exists():
        raise FileExistsError(out)
    paths = sorted(paths)
    audit = []
    if len(paths) == 1 and paths[0].suffix.lower() == ".zip":
        raw, audit = load_archive(paths[0])
        fmt = "CICIDS2017 daytime clock, July 3-7"
    else:
        raw = pd.concat([read_csv(p) for p in paths], ignore_index=True) if paths else demo()
    rows = prepare(raw, fmt)
    total = len(raw)
    del raw
    train, val, test = partitions(rows)
    x, z = matrices(rows, train, val)
    target = rows.Label.str.upper().ne("BENIGN").astype(int)
    membership = pd.DataFrame({"row": rows.index, "label": rows.Label,
                               "partition": np.select([train, val], ["train", "validation"],
                                                      default="test")})
    out.mkdir(parents=True, exist_ok=False)
    split = out / "membership.csv"
    membership.to_csv(split, index=False, lineterminator="\n")
    params, models = detectors()
    report = dict(source="CICIDS2017" if audit else ("local-csv" if paths else "synthetic"),
                  archive_members=audit, **revision(),
                  inputs=[dict(file=p.name, sha256=digest(p)) for p in paths],
                  created_utc=datetime.now(timezone.utc).isoformat(), system=platform.system(),
                  python=platform.python_version(), features=FEATURES, timestamp_format=fmt,
                  packages={p: version(p) for p in ["lightgbm", "numpy", "pandas", "scikit-learn", "scipy"]},
                  nonempty_rows=total, removed_duplicates=total-len(rows),
                  split_sha256=digest(split), counts=pd.crosstab(membership.label, membership.partition).to_dict(),
                  parameters=params, threshold=0.5, validation={})
    for name, model in models.items():
        model.fit(x, target[train])
        model.predict_proba(z.iloc[:1])
        timings = []
        for _ in range(5):
            before = perf_counter()
            scores = model.predict_proba(z)[:, 1]
            timings.append(perf_counter() - before)
        pred = scores >= .5
        truth = target[val]
        tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
        report["validation"][name] = dict(f1=float(f1_score(truth, pred)),
            recall=float(recall_score(truth, pred)), fpr=float(fp / (fp + tn)),
            confusion_tn_fp_fn_tp=[int(v) for v in (tn, fp, fn, tp)],
            median_batch_us_per_flow=float(np.median(timings) * 1e6 / len(z)))
    report["elapsed_seconds"] = perf_counter() - start
    (out / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--cic2017", type=Path, help="Verified GeneratedLabelledFlows.zip")
    source.add_argument("--input", type=Path, help="Directory of labelled CSV files")
    parser.add_argument("--time-format", help="Explicit strptime format for local data")
    args = parser.parse_args()
    paths = []
    if args.cic2017:
        if args.cic2017.suffix.lower() != ".zip":
            parser.error("Expected a .zip archive")
        paths = [args.cic2017]
    if args.input:
        paths = sorted(p for p in args.input.rglob("*") if p.is_file() and p.suffix.lower() == ".csv")
        if not paths or not args.time_format:
            parser.error("Provide CSV files and --time-format. No synthetic fallback.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = Path("results") / ("demo" if args.demo else "pilot") / stamp
    report = run(paths, out, args.time_format or ISO)
    print(report["source"], "validation only", report["counts"], out / "manifest.json")


if __name__ == "__main__":
    main()
