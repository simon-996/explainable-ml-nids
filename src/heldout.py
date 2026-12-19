"""Prepare a frozen E1 evaluation or consume its local scoring attempt."""
import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from . import flows, unsw
from .e1 import detectors, digest, revision
from .protocol import CONFIG, development, protocol

ROOT = CONFIG.parents[1]
OUT = ROOT / "results/heldout-v1"
ARCHIVE = ROOT / "data/raw/cic2017/GeneratedLabelledFlows.zip"
UNSW = ROOT / "data/raw/unsw-nb15"
TEST = "UNSW_NB15_testing-set.csv"
COUNTS = {"cic": [1960533, 448235, 421772], "unsw": [146672, 28669, 82332]}
REVIEW = CONFIG.with_name("review-v1.json")
REVIEW_HASH = "6025ee544598c2ea6cd69591a83b855e3cb80508c463b474113ae77c7954db62"


def settings():
    cfg = protocol()
    view = json.loads(REVIEW.read_text(encoding="utf-8"))
    if digest(REVIEW) != REVIEW_HASH or digest(CONFIG) != view["e1_sha256"]:
        raise ValueError("Frozen detector or review settings changed")
    return cfg, view


def metrics(labels, scores, normal, families):
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    if (labels.ndim != 1 or labels.shape != scores.shape or not len(labels)
            or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any()
            or normal in families or not set(labels) <= {normal, *families}):
        raise ValueError("Invalid families or probabilities")
    attack = labels != normal
    predicted = scores >= .5
    tn, fp, fn, tp = map(int, np.bincount(2*attack + predicted, minlength=4))

    def ratio(a, b):
        return a/b if b else None

    groups = {}
    for family in sorted(families):
        mask = labels == family
        n = int(mask.sum())
        misses = int((mask & ~predicted).sum())
        groups[family] = dict(n=n, misses=misses, recall=ratio(n-misses, n), small=n < 30)
    return dict(confusion_tn_fp_fn_tp=[tn, fp, fn, tp], normal=tn+fp, attack=fn+tp,
                f1=ratio(2*tp, 2*tp+fp+fn), recall=ratio(tp, tp+fn),
                fpr=ratio(fp, tn+fp), normal_small=tn+fp < 30, families=groups)


def evaluate(models, z, labels, normal, families):
    if not z.index.equals(labels.index):
        raise ValueError("Misaligned test labels")
    results = {}
    for name, model in models.items():
        model.predict_proba(z.iloc[:1])
        timings = []
        reference = None
        for _ in range(5):
            start = perf_counter()
            scores = model.predict_proba(z)[:, 1]
            timings.append(perf_counter()-start)
            if reference is not None and not np.array_equal(scores, reference):
                raise ValueError("Batch probabilities changed")
            reference = scores
        results[name] = dict(**metrics(labels, reference, normal, families),
                             batch_seconds=timings,
                             median_batch_us_per_flow=float(np.median(timings)*1e6/len(z)))
    rf, gb = (results[name]["confusion_tn_fp_fn_tp"] for name in ("RandomForest", "LightGBM"))
    return dict(models=results, lightgbm_minus_rf={"fp": gb[1]-rf[1], "fn": gb[2]-rf[2]})


def read_unsw(name):
    return pd.read_csv(UNSW/name, usecols=["id", "attack_cat", "label", *unsw.FEATURES])


def inputs(cfg):
    for name, expected in cfg["unsw"]["sha256"].items():
        if digest(UNSW/name) != expected:
            raise ValueError(f"SHA-256 mismatch for {name}")
    frame = read_unsw(unsw.TRAIN)
    x, groups, fit, val = unsw.split(frame)
    data = unsw.assignments(frame, groups, val).to_csv(index=False, lineterminator="\n")
    if hashlib.sha256(data.encode()).hexdigest() != cfg["unsw"]["split_sha256"]:
        raise ValueError("Unexpected UNSW membership")
    if [len(fit), len(val)] != COUNTS["unsw"][:2]:
        raise ValueError("Unexpected UNSW fit or validation size")
    # development checks the archive and the full three-way membership digest.
    rows, train, valid = development(ARCHIVE, cfg)
    test = ~(train | valid)
    if (train & valid).any() or [int(m.sum()) for m in (train, valid, test)] != COUNTS["cic"]:
        raise ValueError("Unexpected CIC membership counts")
    return (rows, train, test), (x.iloc[fit], frame.label.iloc[fit], set(frame.attack_cat))


def fit_models(x, y):
    models = detectors()[1]
    for model in models.values():
        model.fit(x, y)
    return models


def score(cic, other, view):
    rows, train, test = cic
    x, z = flows.matrices(rows, train, test)
    models = fit_models(x, rows.Label[train].ne("BENIGN").astype(int))
    trees = json.dumps(models["LightGBM"].booster_.dump_model()["tree_info"], sort_keys=True)
    fingerprint = hashlib.sha256(trees.encode()).hexdigest()
    if fingerprint != view["trees_sha256"]:
        raise ValueError("CIC detector tree fingerprint changed")
    fit_x, fit_y, families = other
    other_models = fit_models(fit_x, fit_y)
    reserved = read_unsw(TEST)
    if len(reserved) != COUNTS["unsw"][2] or not set(reserved.attack_cat) <= families:
        raise ValueError("Unexpected UNSW test size or family")
    other_z = unsw.predictors(reserved)
    return dict(cic_trees_sha256=fingerprint,
                cic=evaluate(models, z, rows.Label[test], "BENIGN", set(rows.Label)-{"BENIGN"}),
                unsw=evaluate(other_models, other_z, reserved.attack_cat, "Normal", families-{"Normal"}))


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return digest(path)


def peak_bytes():
    if sys.platform not in ("darwin", "linux"):
        return None
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak*1024


def plan():
    rev = revision()
    if Path.cwd().resolve() != ROOT or not rev["commit"] or rev["dirty"] is not False:
        raise ValueError("Run from a clean, versioned repository root")
    if sys.version_info[:2] != (3, 13):
        raise ValueError("Use Python 3.13")
    cfg, view = settings()
    return dict(**rev, e1=cfg, review=view, e1_sha256=digest(CONFIG), review_sha256=digest(REVIEW),
                protocol_sha256=digest(ROOT/"docs/heldout.md"),
                selection_sha256=digest(ROOT/"docs/stability.md"),
                expected_fit_validation_test=COUNTS, python=platform.python_version(),
                system=platform.system(), machine=platform.machine(), version=1)


def run(key=None):
    start = perf_counter()
    freeze = OUT/"freeze.json"
    attempt = OUT/"attempt"
    if attempt.exists() or (key is None and freeze.exists()):
        raise FileExistsError("Existing evaluation state. Preserve it and check the research log.")
    spec = plan()
    if key is not None:
        if digest(freeze) != key or json.loads(freeze.read_text(encoding="utf-8"))["plan"] != spec:
            raise ValueError("Freeze digest or evaluation plan changed")
    cic, other = inputs(spec["e1"])
    if plan() != spec:
        raise ValueError("Revision or protocol changed during preparation")
    if key is None:
        OUT.mkdir(parents=True, exist_ok=True)
        return save(freeze, dict(plan=spec, prepared_utc=now(), scored=False,
                                 unsw_test_access="digest only", elapsed_seconds=perf_counter()-start,
                                 peak_process_bytes=peak_bytes()))

    # Exclusive creation also rejects concurrent calls. Never clear a failed attempt.
    attempt.mkdir()
    started = now()
    save(attempt/"started.json", dict(freeze_sha256=key, started_utc=started))
    results = score(cic, other, spec["review"])
    if plan() != spec or digest(freeze) != key:
        raise ValueError("Evaluation state changed during scoring")
    report = dict(**results, commit=spec["commit"], freeze_sha256=key, started_utc=started,
                  completed_utc=now(), elapsed_seconds=perf_counter()-start,
                  peak_process_bytes=peak_bytes())
    sha = save(attempt/"report.json", report)
    save(attempt/"complete.json", dict(report_sha256=sha, freeze_sha256=key))
    return sha


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true", help="check membership without scoring")
    mode.add_argument("--score-once", metavar="FREEZE_SHA256", help="consume the local attempt")
    args = parser.parse_args()
    checksum = run(args.score_once)
    print(OUT/("freeze.json" if args.prepare else "attempt/report.json"), checksum)
