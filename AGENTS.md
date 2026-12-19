# Contributor handoff

Read handoff.md, README.md, experiments/README.md, docs/pilot.md and docs/data-handling.md. Check the current branch, status, latest commit and CI before working. If a checkout has a .codegraph directory, use CodeGraph first for code navigation. Do not create an index automatically.

- The E4 offline preview is frozen. Read dashboard/README.md before preparing study materials. Read docs/stability.md and docs/explanations.md and install the explanation dependencies for the full test suite. Run the README tests and demo from a clean checkout. A successful demo verifies software only.
- Follow handoff.md for the next experiment and document the evidence behind each decision. Before any held-out work read docs/heldout.md. Use only --prepare for preflight. Never run --score-once without explicit release and a check of the shared research log.
- Retain the primary comparison of Random Forest and LightGBM. Keep SHAP and LIME for E2. Select display settings on validation data in E4, then use the same detector across E3 conditions. Treat extra models and explainers as optional.
- No participant recruitment or data collection without the applicable review and consent process. Never put private records in issues, notebooks, prompts, CI or commits.
- On handoff record the commit, checks run, unresolved decisions and next executable step. Commit only reviewed paths. Pull with --ff-only before switching computers and push completed changes. Never sync a virtual environment or working Git directory via a cloud drive.
