# Validation protocol and explanation checks

## E1 version 1

[The analysis configuration](../configs/e1-v1.json) records the feature order, model parameters, input and membership fingerprints, split rules, thresholds and reporting units. This is a prospective lock for held-out evaluation after validation exploration. Validation commands never score the test partition. See the separate [held-out protocol](heldout.md). For a change in scope, retain this version and document the change separately.

Run the [CICIDS2017 pilot](pilot.md) and [UNSW-NB15 replication](unsw.md) separately. Compare both estimators on identical rows at attack score ≥ 0.5. Report false alarms among normal flows and misses within each attack family, including denominators. Mark rates undefined at zero. Treat subgroups below 30 observations as descriptive. The 1% and 2% false-positive ceilings are exploratory validation comparisons only.

For the primary CICIDS2017 analysis retain finite duration values. Run these checks separately, from the repository root with the virtual environment activated.

```sh
python -m src.compare_sessions data/raw/cic2017/GeneratedLabelledFlows.zip --gap-seconds 60
python -m src.protocol data/raw/cic2017/GeneratedLabelledFlows.zip
```

Compare the two common subsets in the session report. Compare the negative-duration refit in results/duration with the full original validation run. The latter changes only negative duration values to missing before estimating training medians. It checks the original membership against the configuration before fitting. Match all membership digests to the configuration before interpreting results.

## E2 fixed-model check

Use Python 3.13 and the [README environment](../README.md). LIME is built from its source distribution. The other dependencies install from wheels.

```sh
python -m pip install --only-binary=:all: --no-binary=lime -r requirements-explain.txt
python -m pip check
python -m unittest discover -s tests -v
python -m src.explain data/raw/cic2017/GeneratedLabelledFlows.zip
```

The command refits LightGBM on the original training rows. It reserves validation vectors with a pandas feature hash divisible by five for possible later review. From the rest it draws eight distinct vectors per outcome in TN, FP, FN, TP order. The background is a sample of 100 training rows. All draws use seed 17. The pool has already been part of detector validation. It is separate from display selection and cannot serve as an independent test.

The first probability-scale TreeSHAP check failed additivity on the real panel. The program retains the discrepancy as a diagnostic. With eight features, [ExactExplainer](https://shap.readthedocs.io/en/stable/generated/shap.ExactExplainer.html) can enumerate all 256 subsets. The independent masker treats only equal values as unchanged. Check that the base equals the mean background attack probability and that base plus contributions reproduces each attack probability within 0.00001. Time one warm-up separately.

[LIME](https://lime-ml.readthedocs.io/en/latest/lime.html) uses quartile bins, the same background and 1,000 neighborhood samples. Each case starts with a freshly seeded explainer. Store the interval labels and all eight weights in original feature order. Intercept plus weights must reconstruct the local surrogate at the query. Compare that value separately with the detector score. Report local R², absolute error, out-of-range predictions and threshold disagreement. Do not substitute the surrogate prediction for the detector score.

Use only completed results/explain folders with explanations.json. Repeat the command and compare the three membership hashes, model scores and attribution vectors. Timings are machine dependent. These balanced checks do not estimate error prevalence or stability across refits. Keep every case-level file local.
