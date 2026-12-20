"""Compare two completed E1 validation runs with a private aggregate reference."""
import argparse
import hashlib
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from .e1 import digest, revision

CONFIG = Path(__file__).resolve().parents[1] / "configs/e1-v1.json"
SOURCES = {"cic": "CICIDS2017", "unsw": "UNSW-NB15"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    """Keep booleans distinct from integers when checking settings."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def total(counts):
    require(all(type(v) is int and v >= 0 for v in counts.values()), "Invalid family count")
    return sum(counts.values())


def matrix(metrics, normal, size, name):
    cells = metrics["confusion_tn_fp_fn_tp"]
    require(len(cells) == 4 and all(type(x) is int and x >= 0 for x in cells),
            f"{name}: invalid confusion counts")
    tn, fp, fn, tp = cells
    require(0 < normal < size and tn + fp == normal and sum(cells) == size,
            f"{name}: incorrect class totals")
    expected = dict(f1=2*tp/(2*tp+fp+fn), recall=tp/(tp+fn), fpr=fp/(tn+fp))
    for key, value in expected.items():
        actual = metrics[key]
        require(type(actual) in (float, int) and math.isclose(actual, value, rel_tol=0, abs_tol=1e-12),
                f"{name}: inconsistent {key}")
    return cells


def dataset(folder, key, cfg):
    spec = cfg[key]
    data = (folder / "manifest.json").read_bytes()
    run = json.loads(data)
    require(run["source"] == SOURCES[key], f"{key}: unexpected source")
    require(run["dirty"] is False and re.fullmatch("[0-9a-f]{40}", run["commit"] or ""),
            f"{key}: missing or dirty revision")
    require(run["system"] in {"Darwin", "Linux", "Windows"}
            and re.fullmatch(r"3\.13\.\d+", run["python"])
            and run["packages"] == cfg["packages"], f"{key}: unexpected environment")
    created = datetime.fromisoformat(run["created_utc"])
    require(created.tzinfo is not None, f"{key}: missing time zone")
    params = dict(n_estimators=100, n_jobs=1, random_state=17)
    require(run["features"] == spec["features"] and run["threshold"] == cfg["threshold"]
            and canonical(run["parameters"]) == canonical(params)
            and run["validation"].keys() == cfg["models"].keys(),
            f"{key}: unexpected detector settings")
    if key == "cic":
        inputs = run["inputs"]
        require(len(inputs) == 1 and inputs[0]["sha256"] == spec["sha256"], "cic: wrong input")
        counts = run["counts"]
        rows = dict(fit=total(counts["train"]), validation=total(counts["validation"]))
        normal = counts["validation"]["BENIGN"]
    else:
        require(run["inputs_sha256"] == spec["sha256"], "unsw: wrong file roles or inputs")
        require(canonical(run["split"]) == canonical(dict(method="GroupShuffleSplit", **spec["group_shuffle"])),
                "unsw: unexpected group split")
        counts = run["families"]
        rows = {part: total(counts[part]) for part in ("fit", "validation")}
        require(canonical(run["counts"]) == canonical(rows), "unsw: inconsistent family counts")
        normal = counts["validation"]["Normal"]
    require(rows["fit"] > 0, f"{key}: empty fitting partition")
    require(digest(folder / "membership.csv") == run["split_sha256"] == spec["split_sha256"],
            f"{key}: membership fingerprint mismatch")
    confusion = {model: matrix(metrics, normal, rows["validation"], f"{key}.{model}")
                 for model, metrics in run["validation"].items()}
    return dict(commit=run["commit"], created_utc=created.astimezone(timezone.utc).isoformat(),
                system=run["system"], python=run["python"], rows=rows, confusion=confusion,
                manifest_sha256=hashlib.sha256(data).hexdigest(), split_sha256=spec["split_sha256"])


def snapshot(cic, unsw, cfg):
    require(cfg["score_test"] is False and cfg["version"] == 1 and cfg["threshold"] == 0.5,
            "Expected validation configuration v1")
    return dict(schema="e1-validation-v1", config_sha256=hashlib.sha256(canonical(cfg)).hexdigest(),
                datasets={k: dataset(p, k, cfg) for k, p in (("cic", cic), ("unsw", unsw))})


def differences(reference, candidate):
    require(reference["schema"] == candidate["schema"]
            and reference["config_sha256"] == candidate["config_sha256"],
            "Reference format or configuration mismatch")
    changed = []
    for key in SOURCES:
        a, b = reference["datasets"][key], candidate["datasets"][key]
        require(a["manifest_sha256"] != b["manifest_sha256"] and a["created_utc"] != b["created_utc"],
                f"{key}: reused run")
        require(a["split_sha256"] == b["split_sha256"] and a["rows"] == b["rows"],
                f"{key}: membership or partition sizes differ")
        for model, values in b["confusion"].items():
            if a["confusion"][model] != values:
                changed.append(f"{key}.{model}")
    return changed


def write_new(path, obj):
    text = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def load_reference(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, "Reference digest mismatch")
    return json.loads(data)


def main(argv=None, out=Path("results/replication"), rev=None, cfg=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cic", type=Path, help="Completed CICIDS2017 validation directory")
    parser.add_argument("unsw", type=Path, help="Completed UNSW-NB15 validation directory")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--export", action="store_true", help="Create an aggregate reference")
    action.add_argument("--compare", type=Path, help="Use a previously exported reference")
    parser.add_argument("--sha256", help="Archived reference digest, required with --compare")
    args = parser.parse_args(argv)
    if (args.compare is None) != (args.sha256 is None):
        parser.error("Use --compare and --sha256 together")
    rev = revision() if rev is None else rev
    require(rev["dirty"] is False and rev["commit"], "Run from a clean checkout")
    cfg = json.loads(CONFIG.read_bytes()) if cfg is None else cfg
    report = snapshot(args.cic, args.unsw, cfg)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if args.compare:
        require(all(d["commit"] == rev["commit"] for d in report["datasets"].values()),
                "Repeat both validation runs on the current clean revision")
        changed = differences(load_reference(args.compare, args.sha256), report)
        report = dict(schema="e1-comparison-v1", reference_sha256=args.sha256,
                      candidate=report, differences=changed)
        print("Changed validation matrices:", ", ".join(changed) if changed else "none")
    report["verifier_commit"] = rev["commit"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / (stamp + ("-reference.json" if args.export else "-comparison.json"))
    write_new(path, report)
    print(path, digest(path))
    return int(bool(report.get("differences")))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        sys.exit(f"Validation check failed: {exc}")
