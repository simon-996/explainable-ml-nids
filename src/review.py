"""Build a self-contained offline preview. Never export labels or row identifiers."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from .e1 import detectors, digest, revision
from .flows import FEATURES, matrices
from .protocol import CONFIG, development, protocol
from .repeats import SEEDS, SEED, save
from .stability.displays import GROUPS, display, compare
from .stability.summary import load_runs, rank

DASH = CONFIG.parents[1]/"dashboard"
LOCK = CONFIG.with_name("review-v1.json")


def freeze(cfg=None):
    cfg = json.loads(LOCK.read_text()) if cfg is None else cfg
    if (cfg["version"] != 1 or cfg["detector"] != "LightGBM" or cfg["model_seed"] != SEED
            or cfg["threshold"] != .5 or cfg["e1_sha256"] != digest(CONFIG)
            or cfg["ranking_seeds"] != list(SEEDS) or cfg["groups"] != list(map(list, GROUPS))
            or [cfg[f"condition_{k}"] for k in "abc"] != ["prediction", "standard", "groups-0"]
            or cfg["collect_responses"]):
        raise ValueError("Review protocol drift")
    return cfg


def pack_case(fields, score, base, panel):
    if (len(fields) != 8 or panel.shape != (10, 8) or not np.isfinite(panel).all()
            or not np.isfinite(fields).all() or not 0 <= score <= 1
            or not np.isclose(base+panel[0].sum(), score, atol=1e-5, rtol=0)):
        raise ValueError("Invalid case or score reconstruction")
    groups = display(panel[0], panel, True, 0)["components"]
    return dict(fields=list(map(float, fields)), score=float(score), base=float(base),
                weights=panel[0].tolist(), top=rank(panel[0]), groups=groups)


def synthetic():
    """Six artificial flows, with exhaustive SHAP over a synthetic reference."""
    rng = np.random.default_rng(71)
    n = 1306
    seconds = np.round(rng.uniform(.08, 4, n), 6)
    fwd, back = rng.integers(2, 90, (2, n))
    size, reply = rng.integers(50, 1200, (2, n))
    a, b = size*fwd, reply*back
    x = pd.DataFrame(np.column_stack([np.rint(seconds*1e6), fwd, back, a, b,
                                      (a+b)/seconds, (fwd+back)/seconds, size]), columns=FEATURES)
    y = (fwd-back+size/18-seconds*16+rng.normal(0, 34, n) > 0).astype(int)
    bg = x.iloc[:32].to_numpy()
    test = x.iloc[-6:].to_numpy()
    masks = (np.arange(256)[:, None] & (1 << np.arange(8))) > 0
    hybrids = np.where(masks[None, :, None, :], test[:, None, None, :], bg)
    flat = pd.DataFrame(hybrids.reshape(-1, 8), columns=FEATURES)
    coefficients = np.zeros((256, 8))
    for k in range(256):
        for i in range(8):
            if not k & (1 << i):
                weight = 1/(8*comb(7, k.bit_count()))
                coefficients[k, i] -= weight
                coefficients[k+(1 << i), i] += weight
    contributions = []
    for seed in SEEDS:
        model = detectors()[1]["LightGBM"].set_params(random_state=seed, subsample_for_bin=600)
        model.fit(x.iloc[:-6], y[:-6])
        means = model.predict_proba(flat)[:, 1].reshape(6, 256, -1).mean(axis=2)
        if seed == SEED:
            scores, base = means[:, -1], means[:, 0]
        contributions.append(means @ coefficients)
    panel = np.stack(contributions)
    return dict(synthetic=True, cases=[pack_case(row, scores[i], base[i], panel[:, i])
                                       for i, row in enumerate(test)])


def validation(archive, folder):
    cfg = freeze()
    runs = load_runs(folder)
    if (runs[SEED, SEED]["trees_sha256"] != cfg["trees_sha256"]
            or compare(runs)["provisional"] != cfg["condition_c"]):
        raise ValueError("Detector or display differs from the frozen candidate")
    rows, train, val = development(archive, protocol())
    x, z = matrices(rows, train, val)
    target = rows.Label.str.upper().ne("BENIGN").astype(int)
    model = detectors()[1][cfg["detector"]].fit(x, target[train])
    trees = json.dumps(model.booster_.dump_model()["tree_info"], sort_keys=True).encode()
    if hashlib.sha256(trees).hexdigest() != cfg["trees_sha256"]:
        raise ValueError("Refitted tree contents differ from the frozen model")
    refits = [runs[s, SEED]["records"] for s in SEEDS]
    ids = [r["row"] for r in refits[0]]
    fields = z.loc[ids]
    scores = model.predict_proba(fields)[:, 1]
    cases = []
    for i, records in enumerate(zip(*refits, strict=True)):
        r = records[0]
        if abs(r["score"]-scores[i]) > 1e-10:
            raise ValueError("Detector score changed")
        cases.append(pack_case(fields.iloc[i], scores[i], r["shap_base"],
                               np.asarray([v["shap"] for v in records])))
    np.random.default_rng(17).shuffle(cases)
    return dict(synthetic=False, cases=cases)


def encode(payload):
    return "const REVIEW = " + json.dumps(payload, allow_nan=False, separators=(",", ":")) + ";\n"


def bundle(payload):
    html = (DASH/"index.html").read_text(encoding="utf-8")
    html = html.replace('<link rel="stylesheet" href="review.css">',
                        "<style>"+(DASH/"review.css").read_text(encoding="utf-8")+"</style>")
    for name, code in [("demo.js", encode(payload)), ("review.js", (DASH/"review.js").read_text(encoding="utf-8"))]:
        html = html.replace(f'<script src="{name}"></script>', "<script>"+code+"</script>")
    return html


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--validation", nargs=2, type=Path, metavar=("ARCHIVE", "REPEATS"))
    args = parser.parse_args()
    freeze()
    provenance = revision()
    data = synthetic() if args.demo else validation(*args.validation)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = Path("results/review")/stamp
    out.mkdir(parents=True, exist_ok=False)
    path = out/"index.html"
    path.write_text(bundle(data), encoding="utf-8", newline="\n")
    save(out/"manifest.json", dict(**provenance, synthetic=args.demo, created_utc=stamp,
                                   cases=len(data["cases"]), config_sha256=digest(LOCK),
                                   html_sha256=digest(path)))
    print(path)
