# Final-assignment revision (2026-11-30)

The final soft assignments are now the row-normalized mixture of the input assignments and their neighborhood propagation:

`Q_final = RowNorm((1 - mu) * Q_in + mu * P^t * Q_in)`.

Final labels are `argmax(Q_final, axis=1)`. There is no confidence-based rollback to the input assignment. `P^t` denotes repeated matrix propagation. `mu` and all existing propagation, relation and training settings are unchanged.

## Changes

- Removed assignment retention from `method/graph_fusion.py`.
- Removed the retired `confidence_preserving` and `confidence_margin` fields from every dataset configuration.
- Updated reference metrics and reference-result verification.
- Allowed old runner checkpoints to be reevaluated when only retired settings or result metadata differ. Other configuration differences are rejected.
- Included the revised stagewise ablation, design ablation and parameter-sensitivity reference CSVs.

## Main-result differences

| Dataset | Previous ACC / NMI / Purity (%) | Revised ACC / NMI / Purity (%) |
|---|---|---|
| Caltech-5V | 95.14 / 91.14 / 95.14 | 95.00 / 90.94 / 95.00 |
| BDGP | 99.36 / 97.99 / 99.36 | 99.28 / 97.82 / 99.28 |
| CCV | 34.70 / 31.27 / 37.16 | 33.86 / 30.95 / 36.41 |

MNIST-USPS was reevaluated and remains unchanged. CUB, NUS-WIDE, MSRC and COIL20 previously had retention disabled, so their main results are unchanged. Internal A/B results do not use relation refinement and remain unchanged.

## Evaluation scope

The revised reference experiments reuse the same seed-42, epoch-100 trained models. No training parameter or inference hyperparameter was reselected. For the four datasets that previously enabled retention, 84 existing model checkpoints were reevaluated, covering 124 table/parameter-result entries. The 124 entries for the other four datasets retain the already-disabled inference rule.

The original-rule scores, predictions and response-quality arrays were reproduced exactly. Revised metrics were independently recalculated from saved predictions, with raw label order and checkpoint hashes verified. This is a fixed single-seed evaluation and does not establish statistical significance across seeds.

## Interpreting the ablations

The full method is not best in every ablation comparison. For CCV, the variants without response-quality weighting or without the reconstruction term exceed the full method on ACC, NMI and Purity. For Caltech-5V, the equal-fusion C stage exceeds the full D stage. These results are retained as measured.

The reference CSVs include `without_NP` even though it is omitted from the two split design tables in the manuscript. It remains an evaluated variant and is not silently discarded.
