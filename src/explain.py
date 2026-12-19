"""Fixed-model explanation checks on a CICIDS2017 validation panel."""
import argparse
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .e1 import detectors, digest, revision
from .flows import FEATURES, matrices
from .protocol import CONFIG, development, protocol

SEED = 17
PER_OUTCOME = 8
BACKGROUND = 100
SAMPLES = 1000
TOL = 1e-5
OUTCOMES = ("TN", "FP", "FN", "TP")


def panel(z, truth, scores):
    """Reserve validation vectors for later review before stratified sampling."""
    if not z.index.is_unique or not z.index.equals(truth.index) or len(scores) != len(z):
        raise ValueError("Misaligned validation inputs")
    if set(truth) != {0, 1} or not np.isfinite(scores).all():
        raise ValueError("Invalid targets or scores")
    # Canonicalize signed zero so numerically identical inputs stay together.
    keys = pd.util.hash_pandas_object(z.mask(z.eq(0), 0.), index=False)
    reserved = keys.mod(5).eq(0)
    outcome = 2 * truth + (np.asarray(scores) >= .5).astype(int)
    rng = np.random.default_rng(SEED)
    selected, counts, used = [], {}, set()
    for i, name in enumerate(OUTCOMES):
        candidates = keys[~reserved & outcome.eq(i)]
        counts[name] = len(candidates)
        for idx in rng.permutation(candidates.index):
            key = keys.at[idx]
            if key in used:
                continue
            used.add(key)
            selected.append(int(idx))
            if len(selected) == (i + 1) * PER_OUTCOME:
                break
        else:
            raise ValueError(f"Insufficient distinct validation cases for {name}")
    return selected, z.index[reserved].tolist(), counts


def weights(pairs, size):
    if sorted(i for i, _ in pairs) != list(range(size)):
        raise ValueError("Missing or duplicated feature indices")
    values = [float(w) for _, w in sorted(pairs)]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite explanation")
    return values


def explain(model, bg, cases, seed=SEED):
    import shap
    from lime.lime_tabular import LimeTabularExplainer

    if (list(model.classes_) != [0, 1] or list(bg) != FEATURES or list(cases) != FEATURES
            or not bg.index.intersection(cases.index).empty):
        raise ValueError("Expected disjoint background, ordered features and attack class 1")
    def predict(array):
        return model.predict_proba(pd.DataFrame(array, columns=FEATURES))

    class StrictBackground(shap.maskers.Independent):
        def invariants(self, x):
            # Near-equal values can lie on opposite sides of a tree split.
            return self.data == x

    start = perf_counter()
    exact = shap.ExactExplainer(lambda a: predict(a)[:, 1], StrictBackground(bg))
    init = dict(method="ExactExplainer", coalitions=2**len(FEATURES),
                exact_seconds=perf_counter() - start)
    base = float(model.predict_proba(bg)[:, 1].mean())
    start = perf_counter()
    exact(cases.iloc[:1])
    init["warmup_seconds"] = perf_counter() - start
    # Diagnostic only. Never use these values for feature ranking.
    tree = shap.TreeExplainer(model, data=bg, feature_perturbation="interventional",
                              model_output="probability")
    reconstructed = np.asarray(tree.shap_values(cases)).sum(axis=1) + tree.expected_value
    residuals = np.abs(reconstructed - model.predict_proba(cases)[:, 1])
    init["tree_diagnostic"] = dict(max_abs_error=float(residuals.max()),
                                   failed=int((residuals > TOL).sum()))

    records = []
    for idx, score in zip(cases.index, model.predict_proba(cases)[:, 1]):
        row = cases.loc[[idx]]
        start = perf_counter()
        attribution = exact(row)
        values = attribution.values
        exact_ms = (perf_counter() - start) * 1000
        if not np.isclose(attribution.base_values.item(), base, atol=TOL, rtol=0):
            raise ValueError("SHAP reference differs from background mean")
        if values.shape != (1, len(FEATURES)) or not np.isclose(
                base + values.sum(), score, atol=TOL, rtol=0):
            raise ValueError(f"SHAP attack probability check failed for row {idx}")
        # Recreate the seeded sampler so changing case order cannot change the neighborhood.
        start = perf_counter()
        lime = LimeTabularExplainer(bg.to_numpy(), feature_names=FEATURES, mode="classification",
                                    class_names=["normal", "attack"], discretizer="quartile",
                                    discretize_continuous=True, feature_selection="none",
                                    random_state=seed)
        init_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        local = lime.explain_instance(row.to_numpy()[0], predict, labels=(1,),
                                      num_features=len(FEATURES), num_samples=SAMPLES)
        lime_ms = (perf_counter() - start) * 1000
        w = weights(local.local_exp[1], len(FEATURES))
        pred = float(local.local_pred.item())
        intercept = float(local.intercept[1])
        # All binary interval indicators for the original row equal one.
        if (not np.isclose(pred, intercept + sum(w), rtol=0, atol=1e-8)
                or not np.isclose(local.predict_proba[1], score, atol=1e-8, rtol=0)):
            raise ValueError("LIME class or local reconstruction mismatch")
        records.append(dict(row=int(idx), score=float(score), shap_base=base,
                            shap=values[0].tolist(), shap_ms=exact_ms, lime=w,
                            lime_intercept=intercept, lime_prediction=pred, lime_r2=float(local.score),
                            lime_ms=lime_ms, lime_init_ms=init_ms,
                            lime_intervals=local.domain_mapper.discretized_feature_names))
    return records, init


def run(archive, out):
    start = perf_counter()
    cfg = protocol()
    report = dict(**revision(), created_utc=datetime.now(timezone.utc).isoformat(),
                  config_sha256=digest(CONFIG), split_sha256=cfg["cic"]["split_sha256"],
                  detector=cfg["explanation_model"], features=FEATURES, seed=SEED,
                  lime_samples=SAMPLES, shap_tolerance=TOL, per_outcome=PER_OUTCOME,
                  packages={p: version(p) for p in ["shap", "lime", "numba", "llvmlite", "scikit-image"]})
    out.mkdir(parents=True, exist_ok=False)
    rows, train, val = development(archive, cfg)
    x, z = matrices(rows, train, val)
    target = rows.Label.str.upper().ne("BENIGN").astype(int)
    model = detectors()[1][report["detector"]].fit(x, target[train])
    scores = model.predict_proba(z)[:, 1]
    ids, reserve, counts = panel(z, target[val], scores)
    bg = x.sample(n=BACKGROUND, random_state=SEED)
    report.update(available=counts, reserved_rows=len(reserve), background_rows=len(bg))
    for name, keys in [("background", bg.index), ("panel", ids), ("review_pool", reserve)]:
        path = out / (name + ".csv")
        pd.DataFrame({"row": keys}).to_csv(path, index=False, lineterminator="\n")
        report[name + "_sha256"] = digest(path)
    records, init = explain(model, bg, z.loc[ids])
    for record in records:
        record["outcome"] = OUTCOMES[2 * target.at[record["row"]] + int(record["score"] >= .5)]
    report.update(initialization=init, records=records, elapsed_seconds=perf_counter()-start)
    (out / "explanations.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(out / "explanations.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run(parser.parse_args().archive, Path("results/explain") / stamp)
