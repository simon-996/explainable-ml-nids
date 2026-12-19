# Experiment handoff

Start with [the project README](README.md), [the E1 protocol](docs/pilot.md) and [data handling](docs/data-handling.md). Use only synthetic input in CI. Check the current Git revision and [CI run](https://github.com/simon-996/explainable-ml-nids/actions/workflows/pilot.yml) before relying on local outputs.

## Current checkpoint

The E1 pilot supports class-wise chronological splits, a Flow ID audit and a session sensitivity comparison on the same validation cases. Validation commands keep test scoring disabled. The [held-out protocol](docs/heldout.md) separates preparation from release. A repeated Flow ID alone does not establish that two records came from one session. Grouping by consecutive start times is an approximation that can join many short records.

1. Install dependencies and run the README tests and demo. Keep the source ZIP outside version control.
2. Run the [session audit](docs/pilot.md#session-sensitivity) before fitting. Inspect the three gap settings, then compare the per-label counts for the original and filtered splits. Check that the test rows are identical and retained groups are disjoint.
3. Run the [duration and label checks](docs/pilot.md#duration-and-label-checks). Keep class-wise chronological performance distinct from session sensitivity. Run the [UNSW-NB15 replication](docs/unsw.md) separately. The validation command checks both file fingerprints and reads features only from the training file. Implementation checkpoint 4703ec8 passed 21 local tests. A clean repeat reproduced the split and both confusion matrices.
4. Follow the [frozen detection settings and E2 checks](docs/explanations.md). The validation-only sensitivity checks and the fixed-seed replay are complete. Commit bb072cf passed 28 local tests. Use probability-scale exact SHAP. Keep the failed TreeSHAP reconstruction diagnostic and report LIME fidelity separately.
5. Reproduce the [two seed schedules and offline display comparison](docs/stability.md) using a completed fixed-model run. The collection and analysis checkpoints are ccfc6f9 and 98d95f4. The analysis uses the same sample identities across refits. The fixed and refit arms share one run.
6. Reproduce the [offline preview](dashboard/README.md) at implementation checkpoint 9c5befe. Keep generated validation pages in the ignored output directory. The tracked demo contains only synthetic cases. Reproduce the [matched case design](docs/case-sets.md) at implementation checkpoint e37a2a8. Verify the 15 unassigned schedules and tree fingerprints locally. Keep study recruitment and response collection disabled pending review.
7. The [held-out protocol](docs/heldout.md) was specified at f6e7f63 and implemented at 49b965d. Run the full synthetic suite and demo on a clean revision. Only the designated checkout should prepare the freeze. First check the shared log for a previous freeze or attempt. Use `python -m src.heldout --prepare` once and archive the printed digest and freeze.json privately. The UNSW test file is hashed only at this stage. Do not release scores during preflight. A local lock cannot prevent another clone from running.
8. For the next handoff, record the commit, clean/dirty status, commands, checks and limitations. Keep local run identifiers, aggregate results and manuscript decisions with the research notes. Avoid copying private records into GitHub issues or logs.

[Experiment sequence](experiments/README.md) · [Contributor instructions](AGENTS.md)
