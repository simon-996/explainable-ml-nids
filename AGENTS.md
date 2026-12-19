# Contributor handoff

Read README.md, experiments/README.md, docs/pilot.md and docs/data-handling.md. Check the current branch, status, latest commit and CI before working. If a checkout has a .codegraph directory, use CodeGraph first for code navigation. Do not create an index automatically.

- Current milestone is the E1 validation pilot. Run the README tests and demo from a clean checkout. A successful demo verifies software only.
- The archive reader is ready. Next, replicate the local validation run, define session boundaries and measure overlap under a group-isolated sensitivity split. Add tests for grouping and assess rare classes separately. Record findings in a local data log. Keep test scoring disabled until the split and analysis plan are fixed.
- Retain the primary comparison of Random Forest and LightGBM. Keep SHAP and LIME for E2. Select display settings on validation data in E4, then use the same detector across E3 conditions. Treat extra models and explainers as optional.
- No participant recruitment or data collection without the applicable review and consent process. Never put private records in issues, notebooks, prompts, CI or commits.
- On handoff record the commit, checks run, unresolved decisions and next executable step. Commit only reviewed paths. Pull with --ff-only before switching computers and push completed changes. Never sync a virtual environment or working Git directory via a cloud drive.
