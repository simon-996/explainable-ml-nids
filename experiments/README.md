# Experiment plan

The experiment IDs follow the original proposal. The offline part of E4 precedes E3 because participants need a fixed interface.

| Order | Experiment | Primary comparison | Evidence to retain |
| --- | --- | --- | --- |
| 1 | E1 · Detection | LightGBM and Random Forest on identical splits | F1, recall, false-positive rate and inference time |
| 2 | E2 · Stability | Repeated explanations for the same flows, separating model retraining from explainer randomness | Top-k overlap, ranking changes and explanation time |
| 3 | E4 · Offline comparison | Mean attribution, variability penalty, feature grouping and their combination | Stability, fidelity and number of displayed features |
| 4 | E3 · User study | Prediction alone, standard SHAP and the selected display | Decision accuracy, time, confidence and corrections of model errors |

For E4, evaluate changes to the detector separately from changes to the display. For E3, hold the detector fixed and rotate matched case sets across display conditions. Report usability only for displays evaluated by participants.

For each run, record the dataset version, split identifier, commit, configuration, random seed, elapsed time and output paths. Tune on validation data and reserve the test data for final evaluation.
