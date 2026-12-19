"""Summarize fixed-case E2 repeats, with stratified case-level intervals."""
import argparse
import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np

from ..e1 import digest, revision
from ..explain import OUTCOMES, SEED, TOL
from ..flows import FEATURES
from ..protocol import CONFIG
from ..repeats import FINGERPRINTS, SEEDS, save, schedule

METRICS = ("jaccard", "order", "sign")


def rank(values, k=5):
    return sorted(range(len(values)), key=lambda i: -abs(values[i]))[:k]


def agreement(a, b, wa=None, wb=None):
    common, union = set(a) & set(b), set(a) | set(b)
    j = len(common)/len(union) if union else None
    rho = sign = None
    n = len(common)
    if n > 1:
        left = [i for i in a if i in common]
        right = [i for i in b if i in common]
        d2 = sum((i-right.index(v))**2 for i, v in enumerate(left))
        rho = 1 - 6*d2/(n*(n*n-1))
    if wa is not None:
        signs = [wa[i]*wb[i] > 0 for i in common if wa[i] and wb[i]]
        if signs:
            sign = float(np.mean(signs))
    return j, rho, sign


def load_runs(folder):
    manifest = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    if (manifest["config_sha256"] != digest(CONFIG) or manifest["features"] != FEATURES
            or manifest["fingerprints"] != FINGERPRINTS or len(manifest["runs"]) != len(list(schedule()))):
        raise ValueError("Unexpected E2 configuration or incomplete schedule")
    runs = {}
    reference = None
    for m, e in schedule():
        name = f"model-{m}-explainer-{e}.json"
        path = folder/name
        if digest(path) != manifest["runs"].get(name):
            raise ValueError(f"Unexpected repeat digest for {name}")
        run = json.loads(path.read_text(encoding="utf-8"))
        if (m, e) != (run["model_seed"], run["explainer_seed"]):
            raise ValueError("Incorrect seed pair")
        rows = run["records"]
        keys = [(r["row"], r["stratum"]) for r in rows]
        if reference is None:
            reference = keys
            if (len(set(i for i, _ in keys)) != 32 or len(keys) != 32
                    or any(sum(k == s for _, k in keys) != 8 for s in OUTCOMES)):
                raise ValueError("Expected eight distinct cases per outcome")
        if keys != reference:
            raise ValueError("Unpaired cases")
        for r in rows:
            if (any(len(r[k]) != len(FEATURES) or not np.isfinite(r[k]).all() for k in ("shap", "lime"))
                    or not np.isclose(r["shap_base"] + sum(r["shap"]), r["score"], atol=TOL, rtol=0)
                    or not np.isclose(r["lime_intercept"] + sum(r["lime"]), r["lime_prediction"],
                                      atol=1e-8, rtol=0)):
                raise ValueError("Invalid explanation")
        runs[m, e] = run
    return runs


def summarize_case(rows):
    scores = np.array([r["score"] for r in rows])
    pred = np.array([r["lime_prediction"] for r in rows])
    decision = scores >= .5
    result = dict(row=rows[0]["row"], stratum=rows[0]["stratum"],
                  changed=int(sum(decision != decision[0])), score_range=float(np.ptp(scores)),
                  lime_disagrees=int(sum((pred >= .5) != decision)),
                  lime_outside=int(sum((pred < 0) | (pred > 1))),
                  lime_gap=float(np.mean(abs(scores-pred))),
                  lime_r2=float(np.mean([r["lime_r2"] for r in rows])),
                  shap_error=max(abs(r["shap_base"]+sum(r["shap"])-r["score"]) for r in rows))
    for method in ("shap", "lime"):
        vectors = [r[method] for r in rows]
        pairs = [agreement(rank(a), rank(b), a, b) for a, b in combinations(vectors, 2)]
        result[method] = stats = {}
        for k, values in zip(METRICS, zip(*pairs), strict=True):
            valid = [v for v in values if v is not None]
            stats[k] = float(np.mean(valid)) if valid else None
            stats["undefined_"+k] = len(values)-len(valid)
    return result


def bootstrap(cases, metric):
    rng = np.random.default_rng(SEED)
    idx = []
    for outcome in OUTCOMES:
        group = [i for i, c in enumerate(cases) if c["stratum"] == outcome]
        idx.append(rng.choice(group, (2000, len(group))))
    draw = np.concatenate(idx, axis=1)
    a, b = (np.array([c[k][metric] for c in cases], dtype=float) for k in ("shap", "lime"))
    results = {}
    for k, vector in (("shap", a), ("lime", b), ("shap_minus_lime", a-b)):
        if np.isnan(vector).all():
            results[k] = None
            continue
        sampled = vector[draw]
        n = np.isfinite(sampled).sum(axis=1)
        means = np.nansum(sampled, axis=1)[n > 0]/n[n > 0]
        results[k] = [float(np.nanmean(vector)), *np.quantile(means, [.025, .975]).tolist()]
    return results


def aggregate(cases):
    out = dict(cases=len(cases), flips=sum(c["changed"] for c in cases),
               cases_with_flip=sum(c["changed"] > 0 for c in cases),
               max_score_range=max(c["score_range"] for c in cases),
               max_shap_error=max(c["shap_error"] for c in cases),
               disagreements=sum(c["lime_disagrees"] for c in cases),
               outside=sum(c["lime_outside"] for c in cases),
               mean_gap=float(np.mean([c["lime_gap"] for c in cases])),
               mean_r2=float(np.mean([c["lime_r2"] for c in cases])))
    for method in ("shap", "lime"):
        out[method] = {}
        for k in METRICS:
            valid = [c[method][k] for c in cases if c[method][k] is not None]
            out[method][k] = float(np.mean(valid)) if valid else None
            out[method]["undefined_"+k] = sum(c[method]["undefined_"+k] for c in cases)
    return out


def summarize(runs):
    result = {}
    for name, pairs in (("fixed", [(SEED, i) for i in SEEDS]), ("refit", [(i, SEED) for i in SEEDS])):
        reps = [runs[p] for p in pairs]
        cases = [summarize_case(rows) for rows in zip(*(r["records"] for r in reps), strict=True)]
        records = [row for r in reps for row in r["records"]]
        result[name] = dict(unique_tree_hashes=len({r["trees_sha256"] for r in reps}),
                            overall=aggregate(cases), cases=cases,
                            intervals={k: bootstrap(cases, k) for k in METRICS},
                            median_ms={k: float(np.median([r[k] for r in records]))
                                       for k in ("shap_ms", "lime_ms", "lime_init_ms")},
                            strata={o: aggregate([r for r in cases if r["stratum"] == o])
                                    for o in OUTCOMES})
    return result


def output(folder, task, result):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = Path("results")/task/stamp
    out.mkdir(parents=True, exist_ok=False)
    save(out/"report.json", dict(**revision(), manifest_sha256=digest(folder/"manifest.json"),
                                 created_utc=stamp, **result))
    print(out/"report.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    output(folder, "stability", summarize(load_runs(folder)))
