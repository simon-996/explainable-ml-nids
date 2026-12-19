"""Collect paired, validation-only E2 explanations under two seed schedules."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .e1 import detectors, digest, revision
from .explain import OUTCOMES, SAMPLES, SEED, explain
from .flows import FEATURES, matrices
from .protocol import CONFIG, development, protocol

SEEDS = tuple(range(17, 27))
FINGERPRINTS = {
    "panel": "1e21a92c26e67efd1dea7aac08e9c5d24e8d287054686c68a231310769195d7a",
    "background": "de85a851c97aba85a53fa7737ae6cbbd04300950e525f7d840b6371fadbf244c",
    "review_pool": "1d0ad0e4f77d027718ddfb9bb81159c4280dba4be2542caa77010293a2251584",
}


def schedule():
    yield from ((SEED, i) for i in SEEDS)
    yield from ((i, SEED) for i in SEEDS if i != SEED)


def read_panel(folder):
    ids = {}
    for key, expected in FINGERPRINTS.items():
        path = folder / (key + ".csv")
        if digest(path) != expected:
            raise ValueError(f"Unexpected {key} fingerprint")
        ids[key] = pd.read_csv(path).row.tolist()
    anchor = json.loads((folder / "explanations.json").read_text(encoding="utf-8"))
    if (anchor["config_sha256"] != digest(CONFIG) or anchor["features"] != FEATURES
            or anchor["seed"] != SEED or anchor["lime_samples"] != SAMPLES
            or any(anchor[k + "_sha256"] != v for k, v in FINGERPRINTS.items())
            or [r["row"] for r in anchor["records"]] != ids["panel"]
            or any(version(k) != v for k, v in anchor["packages"].items())):
        raise ValueError("Incompatible fixed-seed run")
    return ids, anchor


def check_rows(ids, fit, val):
    if (any(len(set(v)) != len(v) for v in ids.values())
            or not fit.is_unique or not val.is_unique or not fit.intersection(val).empty
            or not pd.Index(ids["background"]).isin(fit).all()
            or not pd.Index(ids["panel"] + ids["review_pool"]).isin(val).all()
            or set(ids["panel"]).intersection(ids["review_pool"])):
        raise ValueError("Invalid split membership or review overlap")


def save(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, indent=2), encoding="utf-8")


def run(archive, folder, out):
    start = perf_counter()
    cfg = protocol()
    ids, anchor = read_panel(folder)
    report = dict(**revision(), created_utc=datetime.now(timezone.utc).isoformat(),
                  split_sha256=cfg["cic"]["split_sha256"], config_sha256=digest(CONFIG),
                  fingerprints=FINGERPRINTS, packages=anchor["packages"], features=FEATURES,
                  detector=cfg["explanation_model"], lime_samples=SAMPLES, runs={})
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    rows, train, val = development(archive, cfg)
    x, z = matrices(rows, train, val)
    check_rows(ids, x.index, z.index)
    bg, cases = x.loc[ids["background"]], z.loc[ids["panel"]]
    y = rows.Label.str.upper().ne("BENIGN").astype(int)
    del z, rows
    previous = None
    for model_seed, explainer_seed in schedule():
        if model_seed != previous:
            model = detectors()[1][report["detector"]].set_params(random_state=model_seed)
            model.fit(x, y[train])
            trees = model.booster_.dump_model()["tree_info"]
            fingerprint = hashlib.sha256(json.dumps(trees, sort_keys=True).encode()).hexdigest()
            previous = model_seed
        records, init = explain(model, bg, cases, seed=explainer_seed)
        for rec, ref in zip(records, anchor["records"], strict=True):
            rec["outcome"] = OUTCOMES[2*y.at[rec["row"]] + int(rec["score"] >= .5)]
            rec["stratum"] = ref["outcome"]
            if rec["row"] != ref["row"] or rec["lime_intervals"] != ref["lime_intervals"]:
                raise ValueError("Case order or LIME interval drift")
            if model_seed == SEED:
                if rec["outcome"] != ref["outcome"]:
                    raise ValueError("Changed baseline prediction")
                fields = ["score", "shap", "shap_base"]
                if explainer_seed == SEED:
                    fields += ["lime", "lime_prediction", "lime_r2"]
                for field in fields:
                    np.testing.assert_allclose(rec[field], ref[field], rtol=0, atol=1e-10)
        name = f"model-{model_seed}-explainer-{explainer_seed}.json"
        save(out / name, dict(model_seed=model_seed, explainer_seed=explainer_seed,
                              trees_sha256=fingerprint, initialization=init, records=records))
        report["runs"][name] = digest(out / name)
        print(name, round(perf_counter()-start, 1), flush=True)
    report["elapsed_seconds"] = perf_counter()-start
    save(out / "manifest.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("anchor", type=Path)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run(args.archive, args.anchor, Path("results/repeats") / stamp)
