# Revised reference experiments

These CSV files record the revised no-retention experiments with seed 42 and final epoch 100. Metric columns are percentages at full stored precision; display values in the paper use decimal half-up rounding to two places. `value` is the varied hyperparameter, and is empty for ablations. Each row reports the same trained model/settings as the original experiment, changing only the retired final-assignment rule.

- `stagewise_ablation.csv`: A/B/C/D, 8 datasets, 32 rows. A is the internal baseline, B adds feature participation, C adds response-quality relations with equal view fusion, and D adds adaptive view fusion.
- `design_ablation.csv`: 7 variants, 8 datasets, 56 rows. `no_gate`, `shared_gate`, `without_gate_regularization`, `without_reconstruction`, `without_RQ`, `without_NP`, and `full` have their literal ablation meanings. The runner in the repository does not execute these additional training variants.
- `sensitivity_density.csv`: 10 density values, 8 datasets, 80 rows.
- `sensitivity_gate.csv`: 5 gate-regularizer values, 8 datasets, 40 rows.
- `sensitivity_reconstruction.csv`: 5 reconstruction weights, 8 datasets, 40 rows.

The two split manuscript design tables use the same `full` result: one compares `no_gate`, `shared_gate`, `without_RQ`, `full`; the other compares `without_gate_regularization`, `without_reconstruction`, `full`. Rankings in each displayed table are recalculated within that table. The main-method reference file remains `configs/reference_results.csv`.

See [the revision note](../docs/inference-update-20261130.md) for protocol and limitations.
