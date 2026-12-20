# Compare E1 validation runs across machines

Use this check after the [CICIDS2017 pilot](pilot.md) and [UNSW-NB15 validation run](unsw.md). It reads only the two completed run directories, the E1 settings, Git metadata and an optional aggregate reference. It hashes each membership file locally. It does not fit models, open raw traffic files, prepare a held-out evaluation or generate predictions.

## Export the original reference once

Run from a clean checkout with the [project environment](../README.md#quick-start) active. Replace CIC_DIR and UNSW_DIR with the exact directories printed by the two validation commands. Each must contain manifest.json and membership.csv. They can be absolute paths to existing results from earlier clean revisions on the same computer.

```sh
python -m src.replication CIC_DIR UNSW_DIR --export
```

Inspect the new file under results/replication and record the printed SHA-256 separately. The JSON includes the two original commits, run timestamps, operating systems, Python versions, configuration and file digests, partition sizes and validation confusion matrices in TN, FP, FN, TP order. It excludes local paths, per-flow values, timings and identifiers. Keep this reference private. Only transfer the reviewed summary and independently recorded digest. Keep each membership file with its original run.

## Check fresh outputs

On the other machine, use a clean checkout of the revision containing the checker. Install dependencies, run the tests and demo, verify input file roles and run both validation commands on that revision. Do not prepare or score reserved data. Use the two newly printed directories. Replace REFERENCE_JSON and DIGEST with the original reference path and its archived SHA-256. Quote paths containing spaces.

```sh
python -m src.replication CIC_DIR UNSW_DIR --compare REFERENCE_JSON --sha256 DIGEST
```

The commands work in a shell or PowerShell with the environment active. Otherwise replace python with .venv/bin/python on macOS or Linux, or .\\.venv\\Scripts\\python.exe on Windows.

- A match returns exit code 0 and writes a comparison with an empty differences list. Record its digest and the device and operating system used.
- A changed matrix returns 1 and preserves a comparison naming the affected dataset and detector. Check that file alongside the baseline. Investigate changed predictions before using any rerun results.
- Missing inputs, reuse of either original manifest or run timestamp, dirty or mismatched repeat revisions, unexpected settings, inconsistent metrics, a wrong reference digest or changed partitions stop the check without a comparison. Preserve the failure and investigate before repeating.

For both runs, the checker compares recorded input digests, package versions, feature order, common estimator settings, threshold and membership hashes to the validation protocol. It recomputes F1, recall and false-positive rate from each matrix with absolute tolerance 1e-12 and verifies class totals. Raw files were checked by the original validation commands. A manifest cannot independently certify the original files or the machine that produced it. Matching aggregate counts do not imply identical per-flow predictions. Timings, OS and Python patch versions may vary. Record independent device evidence separately.
