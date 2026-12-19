# Held-out detection protocol v1

This prospective evaluation follows validation and offline display selection. It is an internal analysis plan. It estimates detection performance on two reserved partitions. It does not evaluate explanations or human decisions. Keep the [validation configuration](../configs/e1-v1.json) unchanged, including its disabled test flag. Only the separate held-out command implements this protocol.

## Locked comparison

- Reconstruct both development partitions and verify the file and membership SHA-256 values in E1. Fit fresh Random Forest and LightGBM estimators separately on each original fitting subset. No validation rows enter fitting. Use the recorded eight inputs in order, all estimator parameters, one worker and seed 17. Do not pool datasets. Use both models on identical test rows within each dataset.
- CICIDS2017 uses the [within-label time blocks](pilot.md) after full-row deduplication. Keep finite negative durations, replace nonfinite entries using fitting medians, and use the residual test partition. Expect 1,960,533 fit, 448,235 validation and 421,772 test rows. The 60-second group and negative-duration refits are validation sensitivity checks only. The primary partition does not ensure session independence or a common deployment date.
- UNSW-NB15 uses the [verified release roles](unsw.md). Retain the grouped development split of 146,672 fit and 28,669 validation rows. Use all 82,332 rows of the predefined test file without redistribution. Verify unique IDs within each file, finite predictors and agreement between Normal and label zero. Identical vectors may recur between files. This comparison is a separate fit under another sampling scheme.
- The [display selection rules](stability.md) and [frozen views](../configs/review-v1.json) stand regardless of test results. Check the CICIDS2017 LightGBM tree fingerprint against the fixed display detector. Do not change models, thresholds, inputs, groups or case selection in response to these scores.

## Reporting

Predict attack at probability ≥ 0.5. Record TN, FP, FN, TP in that order, attack F1 = 2TP / (2TP + FP + FN), recall = TP / (TP + FN) and false-positive rate = FP / (TN + FP). Include normal and attack totals. Show false alarms among normal flows and misses and recall within each attack family. Use null for undefined ratios and flag denominators below 30 as descriptive only. Report LightGBM minus Random Forest changes in false alarms and misses together. The 1% and 2% ceilings remain validation-only.

Warm up on one row. Time five full predictions on the same matrix for each fitted model and verify identical scores. Compute one confusion matrix per model from a single vector. Report median batch microseconds per flow, excluding loading, fitting and metric calculation. Record wall time and peak process memory where available. Timings depend on the machine.

## Execution and custody

Use a clean checkout, Python 3.13 and the [pinned environment](explanations.md). Place the three original files at the documented paths. Run the full synthetic suite and demo first. The synthetic integration test exercises preparation, fitting, reporting and duplicate refusal on artificial inputs only.

| Step | macOS or Linux | Windows PowerShell |
| --- | --- | --- |
| Prepare without scoring | `.venv/bin/python -m src.heldout --prepare` | `.\.venv\Scripts\python.exe -m src.heldout --prepare` |
| Score once after release | `.venv/bin/python -m src.heldout --score-once FREEZE_SHA256` | `.\.venv\Scripts\python.exe -m src.heldout --score-once FREEZE_SHA256` |

Preparation parses the shared CICIDS2017 archive to reconstruct membership. It only hashes the UNSW test file. Archive the resulting freeze.json and its printed digest privately before any scoring. Record the chosen checkout and the release decision in the shared research log. Replace FREEZE_SHA256 only for the authorized evaluation. The scoring step requires the same revision, settings and verified inputs. It reserves a fixed local attempt directory before opening the separate test table or making predictions.

Keep results/heldout-v1 local. A complete attempt has a report and a completion receipt matching its digest. Check the counts, subgroup sums, rates, timings, version and fingerprints against the archived plan. Preserve failed attempts. Never delete a lock or switch computers to retry. The local guard cannot coordinate clones. Check the shared log before release. Document any failure or deviation, date and reason before considering another protocol. Replications after disclosure cannot serve as a new independent evaluation.
