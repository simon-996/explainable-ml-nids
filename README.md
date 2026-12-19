# Explainable ML for Network Intrusion Detection

Can more stable explanations help people distinguish genuine attacks from false alarms? This project studies how detection performance, explanation stability and human decisions interact on network flow data.

The repository currently contains the research layout and [experiment plan](experiments/README.md). Training, evaluation and the study interface are planned. No results have been collected here.

## Research workflow

1. Benchmark the detectors using fixed data splits.
2. Measure how explanations change when a model is retrained or the explanation procedure is repeated.
3. Compare feature selection and grouping methods offline. Choose the display settings on validation data.
4. Evaluate the selected displays in a controlled study and report the trade-offs for the conditions people actually saw.

## Working directories

| Directory | Contents |
| --- | --- |
| `configs/` | Shareable model, split and experiment settings |
| `notebooks/` | Exploratory analyses with sensitive outputs cleared |
| `src/` | Preprocessing, model training, explainers, stability and evaluation code |
| `experiments/` | Protocols and reproducible experiment definitions |
| `dashboard/` | The planned study interface |
| `tests/` | Checks for data separation, metrics and reproducibility |
| `docs/` | Technical notes and [data handling](docs/data-handling.md) |

The local directories `data/`, `models/` and `results/` are ignored by Git. To create them in another checkout, run the following command from the repository root.

```sh
mkdir -p data/raw data/processed data/splits models results/figures results/tables results/logs
```

Keep manuscript drafts, university records and participant information outside the repository. Review notebook outputs and staged files before sharing code.
