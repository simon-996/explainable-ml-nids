"""Apply the pre-specified E4 display comparison to validation refits only."""
import argparse
from pathlib import Path

import numpy as np

from ..explain import OUTCOMES, SEED
from ..repeats import SEEDS
from .summary import agreement, load_runs, output, rank

GROUPS = ((0,), (1, 2), (3, 4), (5, 6), (7,))
INDIVIDUAL = tuple((i,) for i in range(8))
GRID = {"standard": (False, None)} | {
    f"{name}-{penalty:g}": (grouped, penalty)
    for name, grouped in (("features", False), ("groups", True))
    for penalty in (0., .5, 1.)
}


def display(fixed, panel, grouped, penalty):
    groups = GROUPS if grouped else INDIVIDUAL
    if penalty is None:
        indices = rank(fixed)
    else:
        refits = np.column_stack([panel[:, g].sum(axis=1) for g in groups])
        scores = np.maximum(0, abs(refits.mean(axis=0))-penalty*refits.std(axis=0, ddof=1))
        indices = [i for i in rank(scores) if scores[i] > 0]
    components = [list(groups[i]) for i in indices]
    members = sorted(j for g in components for j in g)
    values = [float(fixed[g].sum()) for g in components]
    total = float(np.abs(fixed).sum())
    return dict(indices=indices, components=components, members=members, entries=len(indices),
                member_count=len(members), values=values,
                retained=float(np.abs(fixed[members]).sum()/total) if total else None,
                net_fraction=sum(map(abs, values))/total if total else None)


def compare_case(panel, base, score, grouped, penalty):
    fixed = panel[0]
    a, b = (display(fixed, half, grouped, penalty) for half in np.split(panel, 2))
    final = display(fixed, panel, grouped, penalty)
    final["overlap"] = agreement(a["members"], b["members"])[0]
    final["entry_overlap"], final["order"], _ = agreement(a["indices"], b["indices"])
    final["error"] = abs(score-base-sum(final["values"]))
    final["halves"] = [a["indices"], b["indices"]]
    return final


def aggregate(cases):
    summary = dict(cases=len(cases), empty=sum(c["entries"] == 0 for c in cases),
                   full_coverage=sum(c["member_count"] == 8 for c in cases))
    for k in ("entries", "member_count", "retained", "net_fraction", "error",
              "overlap", "entry_overlap", "order"):
        values = [c[k] for c in cases if c[k] is not None]
        summary[k] = float(np.median(values)) if values else None
        summary["undefined_"+k] = len(cases)-len(values)
    return summary


def select(options):
    ref = options["standard"]["overall"]
    eligible = []
    for name, opt in options.items():
        a = opt["overall"]
        if (name == "standard" or not opt["distinct_cases"]
                or ref["retained"] is None or a["retained"] is None or a["overlap"] is None
                or a["retained"] < ref["retained"] - 1e-12 or a["error"] > ref["error"] + 1e-12):
            continue
        eligible.append((-a["overlap"], a["entries"], opt["penalty"], opt["grouped"], name))
    return min(eligible)[-1] if eligible else None


def compare(runs):
    refits = [runs[s, SEED]["records"] for s in SEEDS]
    options = {}
    for name, (grouped, penalty) in GRID.items():
        cases = []
        for rows in zip(*refits, strict=True):
            anchor = rows[0]
            panel = np.asarray([r["shap"] for r in rows])
            result = compare_case(panel, anchor["shap_base"], anchor["score"], grouped, penalty)
            cases.append(dict(row=anchor["row"], stratum=anchor["stratum"], **result))
        standard = options["standard"]["cases"] if options else cases
        options[name] = dict(grouped=grouped, penalty=penalty, cases=cases, overall=aggregate(cases),
                             distinct_cases=sum(a["components"] != b["components"]
                                                for a, b in zip(cases, standard, strict=True)),
                             strata={o: aggregate([c for c in cases if c["stratum"] == o])
                                     for o in OUTCOMES})
    return dict(options=options, provisional=select(options), groups=GROUPS,
                fixed_seed=SEED, ranking_panels=[SEEDS[:5], SEEDS[5:]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    output(folder, "displays", compare(load_runs(folder)))
