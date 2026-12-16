# 03b - Ensemble learning v2: source-grouped OOF, seven learners, greedy selection, confidence intervals

*Executed notebook: `3-ensemble-v2` (notebook 03b). Same crops and train/validation rows as notebooks 02 and 03. The test split is not used.*

## What changed compared with notebook 03
* Out-of-fold (OOF) folds grouped by **source image** (file-name part before `.rf.`): 2,929 train sources, 813 validation sources, **0 shared**.
* **Seven base learners**: logistic regression on DINOv2, on ResNet50 and on both concatenated (+ box geometry); XGBoost; sklearn histogram gradient boosting; bagging of trees; Random Forest on handcrafted descriptors.
* Combiners: simple average, **greedy ensemble selection** (15 steps on the OOF predictions, validation not used), logistic stacking with C = 0.1 and C = 1.
* **Cluster bootstrap over the 813 validation sources** (1,000 resamples) for 95 % intervals and for differences with the best single learner (XGBoost).

## Results (validation macro-F1, 15 classes)
| model | macro-F1 | 95 % interval | difference vs XGBoost (95 % interval) |
|---|---|---|---|
| **greedy selection (weights from OOF)** | **0.829** | 0.774 - 0.847 | +0.045 (0.034 to 0.058) |
| average of the 7 learners | 0.824 | 0.766 - 0.841 | +0.040 (0.027 to 0.050) |
| XGBoost (best single learner) | 0.784 | 0.734 - 0.804 | reference |
| logistic regression, DINOv2 + ResNet50 + geometry | 0.783 | 0.745 - 0.803 | -0.001 (-0.013 to 0.017) |
| stacking, C = 0.1 | 0.773 | 0.742 - 0.794 | -0.011 (-0.028 to 0.012) |
| histogram gradient boosting | 0.771 | 0.720 - 0.789 | -0.013 (-0.022 to -0.004) |
| stacking, C = 1 | 0.765 | 0.734 - 0.784 | -0.019 (-0.036 to 0.004) |
| logistic regression, DINOv2 / ResNet50 | 0.752 / 0.745 | - | -0.032 / -0.039 |
| bagging / Random Forest on descriptors | 0.701 / 0.692 | - | -0.083 / -0.092 |

Greedy weights: Random Forest on descriptors 0.40; DINOv2, concatenation and gradient boosting 0.13 each; ResNet50, XGBoost, bagging 0.07 each.

![Macro-F1 with confidence intervals](figures/03b_macro_f1_with_ci.png)

## Analysis
* **The ensemble gain is solid**: +0.040 to +0.045 over the best single learner, and the interval of the difference excludes zero. It is the first time in the project that a model comparison comes with an uncertainty estimate.
* **Stacking does not beat XGBoost alone** (intervals contain zero) and stays well below the simple average (0.765-0.773 vs 0.824). It collapses on three small classes (Wire 0.54, Post-core 0.28, Primary teeth 0.35), as in notebook 03.
* **The hypothesis written in the analysis of notebook 03 is refuted.** We thought the optimistic OOF scores came from folds grouped by image instead of by source. With source-grouped folds the OOF optimism **remains about 0.10** (for example logistic regression on DINOv2: OOF 0.859, validation 0.752; XGBoost +0.09; only the descriptor Random Forest is lower, +0.035). The cause is something else. A candidate, **not tested**: the training set is capped at 1,000 crops per class (nearly balanced) while the validation split has the natural class distribution, where the precision of the rare classes is lower, so macro-F1 is mechanically higher on balanced out-of-fold data.
* **Diversity matters**: the Random Forest on handcrafted descriptors is the weakest learner alone (0.692) but receives 40 % of the greedy weight because it sees different information from the embedding-based models, and it is the least optimistic.

## Limits
* The best combination is chosen among 11 candidates on the same validation split; the bootstrap is unpaired (resampling sources, not pairs of models).
* Greedy weights and the stacking meta-learner are fitted on OOF predictions that are themselves optimistic.
* Crops come from annotations, not from detections.

## Files produced
`final_comparison_v2.csv`, `bootstrap_ci_by_source.csv`, `oof_vs_val_by_source.csv`, `per_class_f1_v2.csv`, `val_probas_v2.npz`, `macro_f1_with_ci.png`, `run_info_03b.json`.
