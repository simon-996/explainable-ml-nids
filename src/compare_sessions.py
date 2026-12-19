"""Compare E1 training sets on a shared validation subset. Never score test rows."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve

from .cic2017 import load_archive
from .e1 import detectors, digest, revision
from .flows import matrices, partitions, prepare
from .sessions import KEYS, isolate, session_ids


def metrics(truth, scores):
    scores = np.asarray(scores)
    tn, fp, fn, tp = map(int, confusion_matrix(truth, scores >= .5, labels=[0, 1]).ravel())
    fpr, tpr, thresholds = roc_curve(truth, scores, drop_intermediate=False)
    at_budget = {}
    for budget in (.01, .02):
        eligible = np.flatnonzero((fpr <= budget) & np.isfinite(thresholds))
        if not len(eligible):
            at_budget[str(budget)] = None
            continue
        i = eligible[np.argmax(tpr[eligible])]
        at_budget[str(budget)] = dict(threshold=float(thresholds[i]), recall=float(tpr[i]),
                                     fpr=float(fpr[i]))
    return dict(confusion=[tn, fp, fn, tp], f1=2*tp/(2*tp+fp+fn), recall=tp/(tp+fn),
                fpr=fp/(fp+tn), exploratory_budgets=at_budget)


def fit(rows, train, val, shared):
    if (train & val).any() or (shared & ~val).any():
        raise ValueError("Invalid validation masks")
    x, z = matrices(rows, train, val)
    y = rows.Label.str.upper().ne("BENIGN").astype(int)
    keep = shared[val].to_numpy()
    if any(y[m].nunique() != 2 for m in (train, val, shared)):
        raise ValueError("Both classes required")
    results = {}
    for name, model in detectors()[1].items():
        model.fit(x, y[train])
        scores = model.predict_proba(z)[:, 1]
        results[name] = dict(full=metrics(y[val], scores), common=metrics(y[shared], scores[keep]))
    return results


def gap_audit(keys, masks, seconds):
    """Count group reuse at several resolutions, without training or scoring."""
    summaries = {}
    for gap in seconds:
        ids = session_ids(keys, gap)
        train, val, _ = isolate(ids, masks)
        summaries[str(gap)] = dict(
            groups=int(ids.nunique()),
            validation_with_train_group=int(ids[masks[1]].isin(ids[masks[0]]).sum()),
            excluded_train=int(masks[0].sum()-train.sum()),
            excluded_validation=int(masks[1].sum()-val.sum()))
    return summaries


def run(archive, out, gap, audit_only=False):
    started = perf_counter()
    provenance = revision()
    raw, _ = load_archive(archive, extra_columns=KEYS)
    rows = prepare(raw, None)
    if audit_only:
        summary = gap_audit(raw.loc[rows.index], partitions(rows), (60, 300, 900))
        print(json.dumps(summary, indent=2))
        return
    groups = session_ids(raw.loc[rows.index], gap)
    del raw
    base = partitions(rows)
    filtered = isolate(groups, base)
    train, val, test = filtered
    active = pd.concat([groups[m].drop_duplicates() for m in filtered])
    if active.duplicated().any() or not test.equals(base[2]):
        raise ValueError("Session overlap or changed test set")
    out.mkdir(parents=True, exist_ok=False)
    report = dict(**provenance, archive_sha256=digest(archive), gap_seconds=gap,
                  groups=int(groups.nunique()), parameters=detectors()[0], threshold=.5,
                  validation_with_train_group=int(groups[base[1]].isin(groups[base[0]]).sum()),
                  remaining_shared_groups=int(active.duplicated().sum()), splits={})
    names = ["train", "validation", "test"]
    for key, masks in [("baseline", base), ("isolated", filtered)]:
        membership = pd.DataFrame({"row": rows.index, "label": rows.Label,
                                   "partition": np.select(masks, names, default="excluded")})
        path = out / (key + ".csv")
        membership.to_csv(path, index=False, lineterminator="\n")
        report["splits"][key] = dict(sha256=digest(path),
            counts=pd.crosstab(membership.label, membership.partition).to_dict())
    print(out, "removed from train and validation", int(base[0].sum()-train.sum()),
          int(base[1].sum()-val.sum()), flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        baseline = pool.submit(fit, rows, base[0], base[1], val)
        isolated = pool.submit(fit, rows, train, val, val)
        report["baseline"] = baseline.result()
        report["isolated"] = isolated.result()
    report["elapsed_seconds"] = perf_counter() - started
    (out / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                          encoding="utf-8")
    print(out / "comparison.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gap-seconds", type=int, default=300)
    mode.add_argument("--audit-only", action="store_true",
                      help="Count session overlap at 60, 300 and 900 seconds without fitting")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run(args.archive, Path("results") / "sessions" / stamp, args.gap_seconds, args.audit_only)
