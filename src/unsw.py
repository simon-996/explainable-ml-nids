"""Independent UNSW-NB15 validation pilot on the predefined training file."""
import argparse
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupShuffleSplit

from .e1 import detectors, digest, revision

TRAIN_ROWS = 175341
TRAIN = "UNSW_NB15_training-set.csv"
# Byte fingerprints of the replicated copies, not checksums issued by UNSW.
FILES = {
    TRAIN: "bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa",
    "UNSW_NB15_testing-set.csv": "734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559",
}
FEATURES = ["dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "smean", "dmean"]
SPLIT = dict(n_splits=1, test_size=0.2, random_state=17)


def predictors(frame):
    if frame.id.isna().any() or not frame.id.is_unique:
        raise ValueError("Missing or duplicate record ID")
    if (set(frame.label) != {0, 1} or frame.attack_cat.isna().any()
            or not frame.attack_cat.eq("Normal").equals(frame.label.eq(0))):
        raise ValueError("Invalid binary target or inconsistent attack family")
    x = frame[FEATURES].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Expected finite predictors in this release")
    return x


def split(frame):
    x = predictors(frame)
    groups = x.groupby(FEATURES, sort=True).ngroup().to_numpy()
    fit, val = next(GroupShuffleSplit(**SPLIT).split(x, groups=groups))
    if any(frame.label.iloc[idx].nunique() != 2 for idx in (fit, val)):
        raise ValueError("Both partitions require positives and negatives")
    return x, groups, fit, val


def assignments(frame, groups, val):
    membership = pd.DataFrame({"id": frame.id, "group": groups, "partition": "fit"})
    membership.loc[val, "partition"] = "validation"
    return membership


def evaluate(model, x, y, fit, val):
    z = x.iloc[val]
    model.fit(x.iloc[fit], y.iloc[fit])
    model.predict_proba(z.iloc[:1])
    times = []
    for _ in range(5):
        before = perf_counter()
        scores = model.predict_proba(z)[:, 1]
        times.append(perf_counter() - before)
    tn, fp, fn, tp = map(int, confusion_matrix(y.iloc[val], scores >= 0.5, labels=[0, 1]).ravel())
    return dict(confusion_tn_fp_fn_tp=[tn, fp, fn, tp], f1=2*tp/(2*tp+fp+fn),
                recall=tp/(tp+fn), fpr=fp/(fp+tn), precision=tp/(tp+fp) if tp+fp else None,
                median_batch_us_per_flow=float(np.median(times)*1e6/len(val)))


def run(root, out):
    if out.exists():
        raise FileExistsError(out)
    for name, checksum in FILES.items():
        if digest(root / name) != checksum:
            raise ValueError(f"{name}: SHA-256 mismatch, check release, roles and line endings")
    frame = pd.read_csv(root / TRAIN, usecols=["id", "attack_cat", "label", *FEATURES])
    if len(frame) != TRAIN_ROWS:
        raise ValueError("Unexpected training row count")
    x, groups, fit, val = split(frame)
    membership = assignments(frame, groups, val)
    out.mkdir(parents=True, exist_ok=False)
    path = out / "membership.csv"
    membership.to_csv(path, index=False, lineterminator="\n")
    params, models = detectors()
    report = dict(source="UNSW-NB15", inputs_sha256=FILES, **revision(),
                  created_utc=datetime.now(timezone.utc).isoformat(), system=platform.system(),
                  python=platform.python_version(), features=FEATURES, split_sha256=digest(path),
                  packages={p: version(p) for p in ["lightgbm", "numpy", "pandas", "scikit-learn", "scipy"]},
                  split={"method": "GroupShuffleSplit", **SPLIT}, parameters=params, threshold=0.5,
                  counts=membership.partition.value_counts().to_dict(),
                  groups=membership.groupby("partition").group.nunique().to_dict(),
                  mixed_groups=int(frame.label.groupby(groups).nunique().gt(1).sum()),
                  families=pd.crosstab(frame.attack_cat, membership.partition).to_dict(),
                  validation={name: evaluate(model, x, frame.label, fit, val)
                              for name, model in models.items()})
    (out / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    out = Path("results/unsw") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report = run(args.directory, out)
    print(report["source"], "validation only", report["counts"], out / "manifest.json")


if __name__ == "__main__":
    main()
