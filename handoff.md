# Experiment handoff

Start with [the project README](README.md), [the E1 protocol](docs/pilot.md) and [data handling](docs/data-handling.md). Use only synthetic input in CI. Check the current Git revision and [CI run](https://github.com/simon-996/explainable-ml-nids/actions/workflows/pilot.yml) before relying on local outputs.

## Current checkpoint

The E1 pilot supports class-wise chronological splits, a Flow ID audit and a session sensitivity comparison on the same validation cases. Test scoring remains disabled. A repeated Flow ID alone does not establish that two records came from one session. Grouping by consecutive start times is an approximation that can join many short records.

1. Install dependencies and run the README tests and demo. Keep the source ZIP outside version control.
2. Run the [session audit](docs/pilot.md#session-sensitivity) before fitting. Inspect the three gap settings, then compare the per-label counts for the original and filtered splits. Check that the test rows are identical and retained groups are disjoint.
3. Run the [duration and label checks](docs/pilot.md#duration-and-label-checks). Keep class-wise chronological performance distinct from session sensitivity. Run the [UNSW-NB15 replication](docs/unsw.md) separately. The validation command checks both file fingerprints and reads features only from the training file. Implementation checkpoint 4703ec8 passed 21 local tests. A clean repeat reproduced the split and both confusion matrices.
4. Next, document and lock the analysis protocol, including timestamp and duration sensitivity, features, seeds, decision thresholds and error summaries. Keep test scoring disabled until review.
5. For the next handoff, record the commit, clean/dirty status, commands, checks and limitations. Keep local run identifiers, aggregate results and manuscript decisions with the research notes. Avoid copying private records into GitHub issues or logs.

[Experiment sequence](experiments/README.md) · [Contributor instructions](AGENTS.md)
