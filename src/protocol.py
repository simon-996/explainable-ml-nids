"""Check E1 settings and refit after treating negative durations as missing."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from . import cic2017, flows, unsw
from .compare_sessions import metrics
from .e1 import detectors, digest, revision

CONFIG = Path(__file__).resolve().parents[1] / "configs/e1-v1.json"


def protocol():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    cic, other = cfg["cic"], cfg["unsw"]
    if (cfg["score_test"] or cfg["threshold"] != 0.5 or cic["gap_seconds"] != 60
            or cfg["models"] != {k: v.get_params() for k, v in detectors()[1].items()}
            or any(version(k) != v for k, v in cfg["packages"].items())
            or cic["features"] != flows.FEATURES or cic["sha256"] != cic2017.SHA256
            or other["features"] != unsw.FEATURES or other["sha256"] != unsw.FILES
            or other["group_shuffle"] != unsw.SPLIT):
        raise ValueError("E1 configuration drift")
    return cfg


def checked_split(rows, expected):
    train, val, test = flows.partitions(rows)
    membership = pd.DataFrame({"row": rows.index, "label": rows.Label,
                               "partition": np.select([train, val], ["train", "validation"],
                                                      default="test")})
    data = membership.to_csv(index=False, lineterminator="\n").encode()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Unexpected CICIDS2017 membership")
    return train, val


def development(archive, cfg):
    raw, _ = cic2017.load_archive(archive)
    rows = flows.prepare(raw, None)
    del raw
    train, val = checked_split(rows, cfg["cic"]["split_sha256"])
    return rows, train, val


def duration_sensitivity(rows, train, val):
    if (train & val).any():
        raise ValueError("Overlapping masks")
    duration = rows["Flow Duration"]
    negative = duration.lt(0)
    changed = rows.assign(**{"Flow Duration": duration.mask(negative)})
    counts = {"train": int((negative & train).sum()), "validation": int((negative & val).sum())}
    return *flows.matrices(changed, train, val), counts


def run(archive, out):
    start = perf_counter()
    cfg = protocol()
    report = dict(**revision(), config_sha256=digest(CONFIG), split_sha256=cfg["cic"]["split_sha256"],
                  created_utc=datetime.now(timezone.utc).isoformat(), validation={})
    out.mkdir(parents=True, exist_ok=False)
    rows, train, val = development(archive, cfg)
    x, z, report["negative"] = duration_sensitivity(rows, train, val)
    y = rows.Label.str.upper().ne("BENIGN").astype(int)
    for name, model in detectors()[1].items():
        model.fit(x, y[train])
        scores = model.predict_proba(z)[:, 1]
        report["validation"][name] = metrics(y[val], scores)
    report["elapsed_seconds"] = perf_counter() - start
    (out / "duration.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(out / "duration.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run(parser.parse_args().archive, Path("results/duration") / stamp)
