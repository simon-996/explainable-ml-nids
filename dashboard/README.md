# Offline review preview

Open [index.html](index.html) from a local checkout in a browser. Keep its sibling files together. No web server or account is needed. The three views are for interface verification. There is no study session, timing, response storage, network access or correctness feedback. A case or condition change clears the practice decision.

| Condition | Shared evidence | Explanation |
| --- | --- | --- |
| A | Eight flow measurements, model class and attack score | None |
| B | Same | Top five individual absolute contributions of the fixed model |
| C | Same | Up to five groups ordered by the absolute mean of signed group contributions across ten fits |

A score at or above 0.5 predicts attack. The baseline for explanations is the average background score. All values shown in B and C belong to the fixed detector. Positive and negative values are in percentage points, with a shared bar scale for each case across both views. Expand groups to inspect signs and cancellation. The five groups can cover all eight features. A higher coverage rate does not demonstrate analyst usefulness.

## Portable synthetic copy

Use the repository Python environment. Run from the repository root.

```sh
python -m src.review --demo
```

Open the printed index.html. This single file embeds all styles, scripts and six artificial cases. Only this synthetic version is suitable for public demonstration. Its training examples, scores and background are synthetic. It uses a smaller bin construction sample and 32 reference rows to keep the demonstration lightweight. It enumerates the 256 feature subsets and computes contributions on the probability scale. The bundled demo.js contains only those six cases. The Python tests compare it against regenerated values.

## Private validation check

Use the [frozen comparison](../docs/stability.md) first. Replace REPEATS with the completed directory containing manifest.json. No participant cases are used.

```sh
python -m src.review --validation data/raw/cic2017/GeneratedLabelledFlows.zip REPEATS
```

The builder checks the [versioned protocol](../configs/review-v1.json), the provisional selection, repeat digests, fixed tree hash, reconstructed scores and validation membership. It refits the fixed model and checks its predictions against the stored scores. A mismatch stops the build. Never bypass a mismatch by editing the hash. Verify the release, environment and model parameters first.

Keep this version under the ignored results/review directory. It contains case measurements and attribution values even though source identifiers and ground truth are omitted. Inspect the manifest flag before sharing any file. The 32 validation cases are for software checks only. A participant interface would require separate matched cases, fixed presentation order per assigned sequence and an approved data collection procedure.
