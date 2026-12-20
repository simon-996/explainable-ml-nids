# Explainable ML for network intrusion detection

[![E1 pilot](https://github.com/simon-996/explainable-ml-nids/actions/workflows/pilot.yml/badge.svg)](https://github.com/simon-996/explainable-ml-nids/actions/workflows/pilot.yml)

When a detector is wrong, does a more stable explanation help someone correct it? The project separates detection performance, explanation stability and human decisions. Start with the [experiment plan](experiments/README.md) and [handoff](handoff.md).

**Status** — E1 provides a validation-only pilot with a synthetic demonstration, a verified CICIDS2017 archive reader, a local CSV adapter, a [session sensitivity analysis](docs/pilot.md#session-sensitivity) and a separate [UNSW-NB15 replication](docs/unsw.md). No benchmark scores or participant outcomes are claimed. The [E1 settings and E2 checks](docs/explanations.md) cover a fixed validation panel, exact SHAP and LIME. The [repeated explanations and offline display comparison](docs/stability.md) are reproducible from that panel. The [offline preview](dashboard/README.md) offers three conditions on six synthetic cases. The [case builder](docs/case-sets.md) prepares three matched sets for local review. The [held-out protocol](docs/heldout.md) has a separate preparation command that checks membership without scoring. Participant evaluation remains open.

## Try the preview

Open `dashboard/index.html` in a local checkout. Switch between prediction only, top five features and grouped contributions. Expand a group to inspect its signed components. No answers are saved.

## Quick start

Use Git and 64-bit Python 3.13. Clone once, then run commands from the repository root. A fresh virtual environment belongs on each computer.

```sh
git clone https://github.com/simon-996/explainable-ml-nids.git
cd explainable-ml-nids
```

### Windows PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.e1 --demo
```

### macOS or Linux

On macOS install OpenMP with `brew install libomp`. On Linux ensure the GNU OpenMP runtime is installed.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m src.e1 --demo
```

Expect three artificial labels, each with 70 training, 15 validation and 15 reserved records. Each run creates a new local directory under `results/demo/`. Check `source`, `commit`, `dirty` and `split_sha256` in its manifest. Timings depend on hardware.

## Local data

Read the [pilot contract](docs/pilot.md) before running on real flows. Follow [data handling](docs/data-handling.md). Keep raw traffic, individual records, models, manuscript drafts and university files outside Git. No data are distributed here.

Compare completed validation runs across machines with the [aggregate replication check](docs/replication.md). Keep the reference and comparison receipts private.

## License

[MIT](LICENSE) covers the repository code and documentation. Obtain datasets from their publishers under their own terms.
