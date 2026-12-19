# Independent UNSW-NB15 replication

Use the predefined subset described by [UNSW Canberra](https://research.unsw.edu.au/projects/unsw-nb15-dataset). Cite [Moustafa and Slay (2015)](https://doi.org/10.1109/MilCIS.2015.7348942) and [Moustafa and Slay (2016)](https://doi.org/10.1080/19393555.2015.1125974). The repository distributes no data.

Place unchanged files in `data/raw/unsw-nb15/`. The program accepts the following byte fingerprints for reproducibility. They are local checksums of the replicated copies. UNSW supplies the partition sizes. Some mirrors reverse the names. Verify the roles by content before copying under the names below. Re-exporting CSVs can change the encoding or line endings and will fail the check.

| File | Data rows | SHA-256 |
| --- | ---: | --- |
| UNSW_NB15_training-set.csv | 175,341 | bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa |
| UNSW_NB15_testing-set.csv | 82,332 | 734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559 |

Run from the repository root using the virtual environment in the [README](../README.md).

```powershell
.\.venv\Scripts\python.exe -m src.unsw data/raw/unsw-nb15
```

```sh
.venv/bin/python -m src.unsw data/raw/unsw-nb15
```

The reserved file is hashed only. In the training file, check unique IDs and consistency between the binary target and the Normal family. Use only dur, spkts, dpkts, sbytes, dbytes, rate, smean and dmean. Reject nonfinite values. The compact numeric subset omits categorical fields and contextual counts. It is a separate representation from CICIDS2017.

Group equal eight-value vectors in sorted key order before a single GroupShuffleSplit with seed 17. Validation receives 20% of the groups rounded up. Row fractions and class frequencies can differ. Preserve all observations and labels, including conflicts within a vector. This controls exact overlap in the selected representation between fitting and validation. It cannot establish session independence, chronological generalization or absence of overlap with the reserved file.

Fit both E1 detectors from scratch, use the 0.5 threshold and measure five warmed batch predictions. Inspect the new local folder in `results/unsw/`. Compare the split digest, counts by family and confusion counts across reruns. Timing is hardware dependent. Keep the membership file private. Interpret results within this split only. The [held-out protocol](heldout.md) uses a separate command for the reserved partition.
