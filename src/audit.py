"""Check the CICIDS2017 split without scoring the test set or printing identifiers."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from .cic2017 import SHA256, capture_time
from .e1 import digest


def summarize(rows):
    if rows.isna().any().any() or not rows.index.is_unique:
        raise ValueError("Missing or duplicate membership keys")
    for label, group in rows.groupby("label"):
        times = group.groupby("partition").t.agg(["min", "max"])
        if (set(times.index) != {"train", "validation", "test"}
                or times.loc["train", "max"] >= times.loc["validation", "min"]
                or times.loc["validation", "max"] >= times.loc["test", "min"]):
            raise ValueError(f"Time order violated in {label}")
    train = rows.loc[rows.partition.eq("train"), "key"]
    val = rows.loc[rows.partition.eq("validation"), "key"]
    return dict(classes_checked=int(rows.label.nunique()), validation_rows=len(val),
                reused_validation_rows=int(val.isin(train).sum()),
                partition_counts=rows.partition.value_counts().to_dict())


def audit(path, run_dir):
    membership = run_dir / "membership.csv"
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if (digest(path) != SHA256 or manifest["inputs"][0]["sha256"] != SHA256
            or digest(membership) != manifest["split_sha256"]):
        raise ValueError("Archive or membership does not match run")
    rows = pd.read_csv(membership, index_col="row")
    frames = []
    with ZipFile(path) as archive:
        for name in sorted(n for n in archive.namelist() if n.endswith(".csv")):
            day = name.split("/")[-1].split("-")[0]
            with archive.open(name) as source:
                data = pd.read_csv(source, usecols=[0, 6], encoding="cp1252", dtype="string").dropna(how="all")
            data.columns = ["key", "t"]
            data["t"] = capture_time(data.t, day)
            frames.append(data)
    raw = pd.concat(frames, ignore_index=True)
    if len(raw) != manifest["nonempty_rows"] or len(rows) != len(raw) - manifest["removed_duplicates"]:
        raise ValueError("Source and membership counts differ")
    return summarize(rows.join(raw))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.archive, args.run_dir), indent=2))
