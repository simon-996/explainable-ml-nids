# Matched validation cases for offline review

This builds candidate material only. It does not run a participant session or score the reserved test split. Keep all outputs in a restricted local workspace, outside cloud sync and version control. The answer key and assignment schedule are for researchers only.

## Build

Use the [explanation environment and completed fixed run](explanations.md), the verified source archive and the frozen [display settings](../configs/review-v1.json). Run from the repository root with the virtual environment active. Replace the last argument with the completed directory containing the panel, background, reserved review pool and manifest.

```sh
python -m src.case_sets data/raw/cic2017/GeneratedLabelledFlows.zip results/explain/COMPLETED_RUN
```

Use the new directory under `results/case-sets/` only after the manifest has been written. Check the source revision and hashes, including all ten tree fingerprints against the corresponding [refits](stability.md). Keep failed directories separate. Do not relax matching or reuse a case to complete a block.

## Selection

The reference label and fixed detector at 0.5 define true negatives (TN), false positives (FP), true positives (TP) and false negatives (FN). From the validation review pool exclude duplicate eight-feature vectors, matches to training or the explanation panel, missing or negative measurements and nonpositive duration. Matching uses scores before computing case explanations. The targets are design choices informed by validation exploration.

| Selection order | Target scores in order | Additional constraint |
| --- | --- | --- |
| TN | 0.45, 0.30, 0.20, 0.14 | Score at least 0.10 |
| FP | 0.60, 0.75, 0.92 | Normal reference label |
| TP | 0.62, 0.77, 0.90, 0.98 | A different attack family per triple |
| FN | 0.24 | One missed attack per set |

For each target, sort unused candidates within a family by score and consider three adjacent rows at a time. Minimize the sum of the mean absolute distance from the target and the within-triple score range. Reject ranges above 0.05. Assign one row to each set using the permutation that minimizes the running range of set score totals. This greedy procedure controls selected attributes. It cannot establish equal human difficulty or prevalence in real traffic.

## Local files and checks

- `cases.json` contains scores, measurements and explanation components by randomized code. Even without labels this file contains individual validation records. It is not a participant interface.
- `key.json` links each code to its source row, label, outcome, set and matched triple. Restrict access separately from any future response system.
- `slots.json` has 15 unassigned slots. Repeat A1–B3–C2, B2–C1–A3 and C3–A2–B1 five times. Letters are [display conditions](../dashboard/README.md) and numbers are sets. Seed 17 controls within-block permutations. Every slot uses all 36 codes once. Each set appears five times with each condition and in each position. The cyclic schedule does not balance every directed carryover effect.
- `manifest.json` records design settings, model fingerprints and output checksums. Verify 12 disjoint triples, one case per set in each triple, the outcome quotas, and five uses of every code under each condition across all slots. These are planned exposures only.

The [synthetic preview](../dashboard/README.md) allows switching conditions. Do not use it for measured trials. A reviewed protocol and a separate tested session workflow are needed before recruitment or response collection.
