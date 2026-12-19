"""Read-only release diagnostics. No fitting, label replacement or test scoring."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cic2017 import SHA256, load_archive
from .e1 import revision
from .flows import FEATURES, partitions, prepare
from .sessions import KEYS, isolate, session_ids


def duration_checks(rows):
    duration = rows["Flow Duration"]
    rates = rows["Flow Packets/s"]
    valid = duration.gt(0) & np.isfinite(rates)
    packets = rows["Total Fwd Packets"] + rows["Total Backward Packets"]
    expected = packets[valid] * 1e6 / duration[valid]
    close = np.isclose(rates[valid], expected, rtol=1e-5, atol=1e-8)
    return dict(negative=int(duration.lt(0).sum()), zero=int(duration.eq(0).sum()),
                comparable=int(valid.sum()), rate_consistent=int(close.sum()))


def conflict_counts(keys, labels):
    """Count ambiguous groups and all affected rows at two label resolutions."""
    def count(values):
        mixed = values.groupby(keys, sort=False).transform("nunique").gt(1)
        return int(keys[mixed].nunique()), int(mixed.sum())
    groups, rows = count(labels)
    binary_groups, binary_rows = count(labels.ne("BENIGN"))
    return dict(mixed_keys=groups, mixed_rows=rows, binary_mixed_keys=binary_groups,
                binary_mixed_rows=binary_rows)


def report(path):
    result = dict(**revision(), archive_sha256=SHA256)
    raw, files = load_archive(path, extra_columns=KEYS, audit_labels=True)
    rows = prepare(raw, None)
    result["files"] = files
    result["nonempty"] = len(raw)
    result["duplicate_rows"] = len(raw) - len(rows)
    result["duration"] = duration_checks(rows)
    result["negative_by_label"] = rows.Label[rows["Flow Duration"] < 0].value_counts().to_dict()
    result["negative_by_file"] = {}
    start = 0
    for member in files:
        end = start + member["rows"] - member["empty"]
        result["negative_by_file"][member["file"]] = int(
            rows.loc[start:end-1, "Flow Duration"].lt(0).sum())
        start = end
    result["record_label_conflicts"] = conflict_counts(
        raw.loc[rows.index, "_without_label"], rows.Label)
    # Projected features can coincide across unrelated events.
    feature_ids = rows.groupby(FEATURES, dropna=False, sort=False).ngroup()
    result["feature_ambiguity"] = conflict_counts(feature_ids, rows.Label)
    masks = partitions(rows)
    result["validation_feature_reuse"] = int(
        feature_ids[masks[1]].isin(feature_ids[masks[0]]).sum())
    keys = raw.loc[rows.index, KEYS + ["Timestamp", "Flow Duration"]]
    del raw, feature_ids
    result["resolution"] = dict(second=int(keys.Timestamp.dt.day.eq(3).sum()),
                                minute=int(keys.Timestamp.dt.day.ne(3).sum()))
    result["comparisons"] = {}
    for gap in (60, 300, 900):
        for mode in ("start", "end"):
            groups = session_ids(keys, gap, use_duration=(mode == "end"))
            kept = isolate(groups, masks)
            active = pd.concat([groups[m].drop_duplicates() for m in kept])
            if active.duplicated().any() or not kept[2].equals(masks[2]):
                raise ValueError("Split isolation failed")
            counts = {k: rows.Label[m].value_counts().to_dict()
                      for k, m in zip(("train", "validation", "test"), kept)}
            mixed = conflict_counts(groups, rows.Label)
            result["comparisons"][f"{mode}_{gap}"] = dict(
                groups=int(groups.nunique()), mixed=mixed, counts=counts,
                validation_with_train=int(groups[masks[1]].isin(groups[masks[0]]).sum()),
                excluded_train=int(masks[0].sum()-kept[0].sum()),
                excluded_validation=int(masks[1].sum()-kept[1].sum()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, help="New local JSON file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    stats = report(args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(stats, stream, indent=2, allow_nan=False)
    print(args.output)
