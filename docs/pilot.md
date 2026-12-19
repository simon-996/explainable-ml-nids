# E1 pilot contract

## Input preflight

1. Obtain the labelled flow CSV archive through the [CICIDS2017 publisher](https://www.unb.ca/cic/datasets/ids-2017.html). Record access date, source URL, distribution name and archive SHA-256 locally. Retain the unchanged archive. Extract only the intended CSV files under `data/raw/cic2017/flows/`. Do not mix releases or add summary files to that tree.
2. Inspect each file's header, encoding, dates and time convention against the published weekday schedule. The adapter expects Latin-1, comma separators, original traffic labels, a Timestamp and the eight numeric fields in [flows.py](../src/flows.py). Confirm every non-BENIGN value denotes a known attack. Report unexpected labels before running. Files without timestamps cannot support this protocol. Never infer timestamps from row order.
3. Supply the observed Python datetime format explicitly. The following example assumes day/month/year and a 24-hour clock with seconds. Replace it if necessary. Use the interpreter in the README for your OS.

```sh
python -m src.e1 --input data/raw/cic2017/flows --time-format "%d/%m/%Y %H:%M:%S"
```

## What the pilot measures

Files are sorted by path. Row IDs are zero-based positions after concatenation, before filtering. Keep the same relative file layout. Deduplication is by timestamp, label and the eight selected numeric features after infinity handling. Distinct flows may collide under this projection. Audit these collisions with session fields before treating any output as evidence.

Within each original label, assign timestamp blocks by their first zero-based rank divided by class size. Boundaries are 0.70 and 0.85. Ties stay together so counts can vary. Missing classes in any partition stop the run. This estimates within-class performance. It does not guarantee session isolation or generalization to later days. No identifiers, timestamps or labels enter the feature matrix. Replace nonfinite values with missing values and impute training medians. The target is benign versus all verified attack classes.

Both estimators use 100 trees, seed 17, one worker and threshold 0.5. The manifest records validation F1, attack recall, false positives divided by all benign cases, confusion counts and median microseconds per record over five warmed batch predictions. Batch timing excludes input processing and differs from individual request latency. The CLI never scores the reserved test split.

## Before a formal run

Review `results/pilot/<UTC>/membership.csv` and `manifest.json` locally. Verify checksums, class counts and time boundaries. Audit label errors, same-session overlap and duplicate handling. Define the group-isolated sensitivity split, fixed hyperparameters and final evaluation protocol before unlocking test scoring. Archive run metadata and hardware details. A synthetic run only checks plumbing. The UNSW-NB15 verification needs a separate loader respecting its published split.
