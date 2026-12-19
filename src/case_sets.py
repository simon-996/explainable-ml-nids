"""Prepare matched review cases locally. No recruitment, scoring of test rows or responses."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

from .e1 import detectors, digest, revision
from .explain import OUTCOMES, explain
from .flows import FEATURES, matrices
from .protocol import development, protocol
from .repeats import SEED, SEEDS, check_rows, read_panel, save
from .review import LOCK, freeze, pack_case

# Each column balances both display and case set. Slots are unassigned.
SQUARE = (("A1", "B3", "C2"), ("B2", "C1", "A3"), ("C3", "A2", "B1"))
TARGETS = {"TN": (.45, .30, .20, .14), "FP": (.60, .75, .92),
           "TP": (.62, .77, .90, .98), "FN": (.24,)}
CALIPER = .05


def eligible(z, x, pool, panel):
    if set(pool).intersection(panel) or len(set(pool)) != len(pool):
        raise ValueError("Invalid review pool")
    def fingerprints(frame):
        return pd.util.hash_pandas_object(frame.astype(float).replace(-0., 0.), index=False)
    selected = z.loc[pool]
    keys = fingerprints(selected)
    ok = (~keys.duplicated(keep=False) & ~keys.isin(fingerprints(x))
          & ~keys.isin(fingerprints(z.loc[panel])) & selected.ge(0).all(axis=1))
    return selected.loc[ok]


def match(data):
    """Select adjacent, same-family triples without replacement, before attribution."""
    if not data.index.is_unique or not data.score.between(0, 1).all():
        raise ValueError("Invalid candidates")
    outcome = np.array(OUTCOMES)[(2*data.truth + data.score.ge(.5).astype(int)).to_numpy()]
    result = []
    for kind, targets in TARGETS.items():
        candidates = data.loc[outcome == kind]
        if kind == "TN":
            candidates = candidates[candidates.score >= .10]
        for target in targets:
            best = None
            for family, rows in candidates.groupby("family"):
                if len(rows) < 3:
                    continue
                scores = rows.score.sort_values(kind="stable")
                triples = np.lib.stride_tricks.sliding_window_view(scores.to_numpy(), 3)
                span = np.ptp(triples, axis=1)
                costs = np.abs(triples-target).mean(axis=1) + span
                costs[span > CALIPER] = np.inf
                i = int(costs.argmin())
                if np.isfinite(costs[i]) and (best is None or costs[i] < best[0]):
                    best = costs[i], family, scores.index[i:i+3].tolist()
            if best is None:
                raise ValueError(f"No eligible {kind} triple. Do not reuse cases.")
            _, family, ids = best
            result.append(ids)
            candidates = (candidates[candidates.family != family] if kind == "TP"
                          else candidates.drop(ids))
    return result


def allocate(triples, scores):
    sets = [[], [], []]
    totals = np.zeros(3)
    for triple in triples:
        choice = min(permutations(triple), key=lambda p: np.ptp(totals+scores.loc[list(p)].to_numpy()))
        totals += scores.loc[list(choice)].to_numpy()
        for group, idx in zip(sets, choice):
            group.append(idx)
    return sets


def rotations(groups):
    if len(groups) != 3 or any(len(g) != 12 for g in groups) or len(set(sum(groups, []))) != 36:
        raise ValueError("Expected three disjoint sets of twelve")
    rng = np.random.default_rng(SEED)
    return [[dict(condition=mode, set=int(number), codes=rng.permutation(groups[int(number)-1]).tolist())
             for mode, number in SQUARE[i % 3]] for i in range(15)]


def run(archive, anchor, out):
    cfg = freeze()
    ids, reference = read_panel(anchor)
    report = dict(**revision(), lock_sha256=digest(LOCK), seeds=list(SEEDS), targets=TARGETS,
                  caliper=CALIPER, packages=reference["packages"], tree_hashes=[])
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    rows, train, val = development(archive, protocol())
    x, z = matrices(rows, train, val)
    check_rows(ids, x.index, z.index)
    bg = x.loc[ids["background"]]
    y = rows.Label.str.upper().ne("BENIGN").astype(int)
    contributions = []
    for seed in SEEDS:
        model = detectors()[1][cfg["detector"]].set_params(random_state=seed).fit(x, y[train])
        trees = json.dumps(model.booster_.dump_model()["tree_info"], sort_keys=True).encode()
        report["tree_hashes"].append(hashlib.sha256(trees).hexdigest())
        if seed == SEED:
            if report["tree_hashes"][0] != cfg["trees_sha256"]:
                raise ValueError("Frozen detector mismatch")
            pool = eligible(z, x, ids["review_pool"], ids["panel"])
            good = rows.loc[pool.index, FEATURES].notna().all(axis=1) & pool["Flow Duration"].gt(0)
            pool = pool.loc[good]
            data = pd.DataFrame(dict(family=rows.Label.loc[pool.index], truth=y.loc[pool.index],
                                     score=model.predict_proba(pool)[:, 1]))
            triples = match(data)
            sets = allocate(triples, data.score)
            fields = z.loc[sum(sets, [])]
            report["eligible"] = len(data)
            report["max_span"] = max(float(np.ptp(data.score.loc[t])) for t in triples)
            report["set_means"] = [float(data.score.loc[g].mean()) for g in sets]
            print(out, report["eligible"], report["max_span"], report["set_means"], flush=True)
        records, _ = explain(model, bg, fields, seed=SEED)
        if seed == SEED:
            base = records[0]["shap_base"]
            np.testing.assert_allclose([r["score"] for r in records], data.score.loc[fields.index],
                                       rtol=0, atol=1e-10)
        contributions.append([r["shap"] for r in records])
        print("Completed fit", seed, flush=True)
    weights = np.asarray(contributions)
    codes = np.random.default_rng(SEED).permutation([f"F{i:02}" for i in range(1, 37)]).tolist()
    cases, key = {}, {}
    for i, (idx, row) in enumerate(fields.iterrows()):
        record = data.loc[idx]
        code = codes[i]
        cases[code] = pack_case(row, record.score, base, weights[:, i])
        key[code] = dict(row=int(idx), family=record.family, truth=int(record.truth),
                         outcome=OUTCOMES[2*int(record.truth)+int(record.score >= .5)],
                         set=i//12+1, triple=i%12+1)
    slots = rotations([codes[i:i+12] for i in (0, 12, 24)])
    for name, obj in [("cases", dict(sorted(cases.items()))), ("key", key), ("slots", slots)]:
        path = out/(name+".json")
        save(path, obj)
        report[name+"_sha256"] = digest(path)
    save(out/"manifest.json", report)
    print(out/"manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("anchor", type=Path)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run(args.archive, args.anchor, Path("results/case-sets")/stamp)
