# E2 repeats and E4 offline comparison

## Analysis rules, version 1

These rules apply to the existing balanced validation panel and precede the offline comparison. No participant or test data enter either analysis. This is an internal protocol, not a registration.

- Start from a completed [fixed-model check](explanations.md). Keep the same 32 cases, original outcome strata, 100 training references, eight features and review exclusion for every run. A changed prediction remains in the original stratum.
- First hold LightGBM at seed 17 and vary the LIME seed from 17 through 26. Recompute deterministic exact SHAP as a control. Next hold the explanation seed at 17 and refit LightGBM at seeds 17 through 26 on identical rows. Share the (17, 17) run across the two arms. Hash the fitted tree contents to detect unchanged fits. Do not change sampling parameters to induce variation.
- Rank by descending absolute weight, breaking ties in input order. For each method and case, compare the top five over all 45 unordered run pairs. Compute Jaccard overlap and Spearman correlation after re-ranking shared entries. Compute sign agreement on shared features with nonzero weights in both runs. Flag undefined comparisons and exclude them only from the affected statistic. Average pairs within each case, then average cases equally. Also report summaries by original outcome.
- Use a paired stratified case bootstrap with 2,000 draws and seed 17. Resample eight cases with replacement per original outcome. Use the same draws for both methods. Report the 2.5th and 97.5th percentiles of the mean and paired differences. These intervals describe panel composition conditional on the fitted runs. They do not quantify seed uncertainty or traffic prevalence.
- Preserve probabilities, threshold crossings, signed weights, times, SHAP residuals, LIME local R² and the absolute gap and threshold disagreement between the surrogate and detector. Keep model changes separate from surrogate disagreement.

## Offline display rules, version 1

1. Use only exact SHAP from the refit arm. Fix the detector at seed 17 for every display value and fidelity reference. Standard SHAP shows its top five absolute contributions. Compare six candidates, crossing penalties 0, 0.5 and 1 with grouped or individual features. Group indices are zero-based in the [configured order](../configs/e1-v1.json). Duration [0], packet counts [1, 2], byte totals [3, 4], rates [5, 6] and mean forward size [7] partition all eight features.
2. Sum signed values within each group per refit. Rank by the absolute mean minus the penalty times sample standard deviation. Show at most five strictly positive scores with input-order ties. Use signed contributions from the fixed detector for display. Expand groups into original features when measuring coverage. An empty display keeps no features.
3. Use seeds 17–21 and 22–26 as disjoint ranking panels. Measure Jaccard overlap on expanded feature sets. Two empty sets give an undefined value. Report entry overlap and order separately. Standard SHAP is fixed by definition. Its repeated display is a reference, not a refit comparison.
4. Use all ten refits for the final ranking. For each case report visible entries, underlying feature count, absolute attribution retained and absolute probability reconstruction error. Use the original absolute member contributions before cancellation for retention. Report net displayed magnitude separately to expose cancellation. A zero absolute total gives undefined retention.
5. Exclude a candidate identical to standard on every case, any candidate with undefined aggregate eligibility metrics, and candidates with lower median retention or higher median error than standard. Allow 1e-12 numerical tolerance for fidelity comparisons. Prefer the highest median expanded overlap, then fewer median entries, smaller penalty and finally individual features. If no distinct candidate qualifies, report this explicitly. Report results by original outcome as well as overall.
6. Five groups can include all eight inputs. Perfect set overlap and reconstruction can therefore be automatic. Report this limitation, the entry order and member counts alongside any provisional selection. Human usefulness requires separate evaluation.

## Reproduce locally

Use the explanation environment from [the fixed-model check](explanations.md). Replace ANCHOR with the directory containing the completed explanations.json and its three index files. Replace REPEATS with the new directory printed by the first command, then SUMMARY with the report.json printed by the second. Use fresh output names.

```sh
python -m src.repeats data/raw/cic2017/GeneratedLabelledFlows.zip ANCHOR
python -m src.stability.summary REPEATS
python -m src.stability.displays REPEATS
python -m src.stability.figure SUMMARY results/figures/stability.png
```

The first step checks the three frozen input hashes and the original training and validation memberships. Wait for manifest.json before analyzing the 19 files. Each analysis checks the complete schedule and content digests. Check the recorded Git status and source manifest digest in each report. A summary interval is stored as [mean, lower percentile, upper percentile]. The figure accepts PNG and SVG output and checks the plotting range. The display report contains a provisional choice. Check coverage, cancellation and visibility of opposing evidence before implementing any interface.

Keep the output folders local. The review pool is checked for exclusion only. Never train or select displays on reserved test cases.
