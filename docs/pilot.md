# E1 pilot contract

## Reproduce the CICIDS2017 pilot

Get GeneratedLabelledFlows.zip from the [CICIDS2017 publisher](https://www.unb.ca/cic/datasets/ids-2017.html). Keep it unchanged under data/raw/cic2017/. Record the access date and checksums privately. The program reads archive members in sorted order without extracting them. This avoids the trailing space in the archive's top directory on Windows.

From the repository root use the interpreter configured in the README. On Windows PowerShell run

```powershell
.\.venv\Scripts\python.exe -m src.e1 --cic2017 data/raw/cic2017/GeneratedLabelledFlows.zip
```

On macOS or Linux run

```sh
.venv/bin/python -m src.e1 --cic2017 data/raw/cic2017/GeneratedLabelledFlows.zip
```

The release adapter requires SHA-256 `7bdbef286f8893f31c6db12105fa097fa5c2dcc6733179037a08129d150ea27a`. A different archive needs its own inspection. It handles exactly these release characteristics.

- Eight CSV members use Windows-1252 text. Empty delimiter-only records are counted and excluded. Identical complete records are identified by SHA-256 of the original row excluding line endings. Keep the first occurrence before selecting eight numeric predictors.
- Monday uses seconds, the other days use minutes. Dates follow day/month/year. Hours 1–5 are interpreted as afternoon based on the published daytime schedule. Hours 8–12 are unchanged. Reject other hours or dates inconsistent with the weekday. This assumption is specific to these captures.
- Membership row IDs refer to concatenated nonempty records before duplicate removal. No address, port, timestamp, flow ID or class label enters the feature matrix.

### Other CSV fixtures

For small custom fixtures use `python -m src.e1 --input path/to/fixtures --time-format "%d/%m/%Y %H:%M:%S"` with the observed format. This path requires consistent, unambiguous timestamps and Latin-1 input. Check the original label vocabulary first. Each file must have Timestamp, Label and the eight columns in [flows.py](../src/flows.py). This generic adapter deduplicates the projected columns only, which can merge distinct flows. Use --cic2017 for the official release.

## What the pilot measures

Within each original label, sort distinct timestamps and choose the cumulative count closest to 70%, leaving at least two later blocks. Then choose the closest remaining boundary to 85%, leaving at least one test block. Earlier boundaries win ties. Reject classes with fewer than three timestamps. For rare attacks the realized fractions may differ substantially from 70/15/15. Report the counts. This estimates within-class performance. It does not guarantee session isolation or generalization to later days. Map infinities to missing values and impute training medians. The target is benign versus all verified attack classes.

Both estimators use 100 trees, seed 17, one worker and threshold 0.5. The manifest records validation F1, attack recall, false positives divided by all benign cases, confusion counts and median microseconds per record over five warmed batch predictions. Batch timing excludes input processing and differs from individual request latency. The CLI never scores the reserved test split.

## Before a formal run

Review `results/pilot/<UTC>/membership.csv` and `manifest.json` locally. Verify checksums, class counts and time boundaries. Audit label errors, same-session overlap and duplicate handling. Define the group-isolated sensitivity split, fixed hyperparameters and final evaluation protocol before unlocking test scoring. Archive run metadata and hardware details. A synthetic run only checks plumbing. The UNSW-NB15 verification needs a separate loader respecting its published split.

## Check the saved split

Use the project interpreter with the actual run directory printed by E1 in place of RUN_DIR.

```sh
python -m src.audit data/raw/cic2017/GeneratedLabelledFlows.zip RUN_DIR
```

The audit checks the archive and membership hashes, row counts and within-label time order. It reports how many validation records have a Flow ID seen in training. Flow IDs can recur across sessions. Treat reuse as a reason to compare session-isolated partitions, not a measured leakage rate. The command prints aggregate counts only.

## Session sensitivity

Use the project interpreter from the README. The first command prints only counts. The second fits the same two estimators under each training condition. It writes two local membership files and comparison.json under results/sessions/ in a fresh UTC directory.

```sh
python -m src.compare_sessions data/raw/cic2017/GeneratedLabelledFlows.zip --audit-only
python -m src.compare_sessions data/raw/cic2017/GeneratedLabelledFlows.zip --gap-seconds 300
```

The grouping key consists of protocol and the unordered pair of (address, port) endpoints. Within a key, a new group starts when the gap between consecutive start times exceeds the chosen interval. Equal gaps stay together, including chains of adjacent records. The grouping ignores labels. The default 300 seconds is exploratory. Coarse timestamps and repeated connections can produce long chains. This approximation does not reconstruct TCP sessions or measure inactivity since the last packet. The audit compares 60, 300 and 900 seconds without choosing a setting by detector performance.

Keep the original chronological boundaries. For a group touching several partitions, retain only its rows in the latest partition (test before validation before train). Exclude earlier rows without moving them. All original test rows are preserved. No test predictions are made. Verify that no retained group spans two partitions. Exclusions can remove entire classes. Inspect counts before interpreting any score.

Both fits use training-only medians and the same feature list, seed, threshold and estimator parameters as E1. The baseline full report uses the original validation rows for replication. Compare **baseline.common** and **isolated.common** on the identical retained validation rows. Do not compare the original full validation score directly to the filtered score. Report changes in training size and class balance as potential confounders.

Each report includes confusion counts in TN, FP, FN, TP order at 0.5. Exploratory recall at false-positive rate caps of 1% and 2% uses the highest attainable recall under each cap, breaking ties in favor of the higher finite threshold. A null entry means that no finite candidate met the cap. Thresholds selected and evaluated on these validation cases are descriptive only.

## Duration and label checks

Run from the project root with a new local output path.

```sh
python -m src.quality data/raw/cic2017/GeneratedLabelledFlows.zip results/quality/release-audit.json
```

The report checks nonempty records and whole-row duplicates, the captured timestamp resolution, negative and zero durations, and the packet-rate identity for positive durations. Duration is interpreted in microseconds. A negative value contributes zero span only when computing an estimated end. No raw values, training features or labels are overwritten.

A conflict at the record level requires identical bytes before the final label field. The eight numeric predictors can also map to multiple labels after nonfinite values are treated as missing. Report this ambiguity separately. Neither collisions within the projection nor mixed-label session groups justify relabeling. Packet order, intent and capture-level duplication cannot be established from these summary rows alone.

The main within-class analysis retains the original chronological partitions. Use the 60-second start-gap rule as the primary grouping sensitivity check, chosen for timestamp resolution and class coverage, independently of scores. The duration-aware variant compares the next start with the maximum estimated prior end for the same bidirectional key. This accounts for nested and overlapping intervals. Both variants are proxies. Minute rounding can move a record across a boundary. Repeat at 300 and 900 seconds to disclose dependence on chaining. Treat absent classes as unevaluable and report small denominators explicitly. The audit checks that no kept group crosses partitions and all original test memberships are preserved. It never fits or scores a model.
