# Data handling

Use the publishers’ [CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) and [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) pages to identify the data release. Record the source, download date, filenames and checksums.

- Keep original downloads unchanged in `data/raw/`. Save cleaned tables in `data/processed/` and split assignments in `data/splits/`.
- Check time and session fields before splitting. Keep related records together and exclude identifiers from model features.
- Fit imputation, encoding and scaling on the training partition. Apply resampling only to training data.
- Keep trained models in `models/` and generated tables, figures and logs in `results/`. Export only reviewed, aggregate outputs for the manuscript.
- Keep consent forms, participant identifiers and individual responses in a separate access-controlled location. Clear embedded notebook outputs before sharing.
