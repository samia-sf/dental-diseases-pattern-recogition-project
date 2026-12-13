# Notebook 08 - Self-supervised (SimCLR) fine-tuning: result analysis

**Question.** Starting from an ImageNet pre-trained ResNet18, does a short SimCLR fine-tuning on our own unlabeled dental crops give better features than the frozen ImageNet encoder, especially with few labels?

**Setup.** ResNet18 (ImageNet weights) fine-tuned with SimCLR (NT-Xent, temperature 0.2, batch 256, 60 epochs, 128 px) on the train crops of notebook 02 (labels ignored) plus 20 000 random patches of the train panoramas (SSL pool 31 021 images). Validation and test images are never used for SSL. Evaluation: frozen features + logistic regression (linear probe) with 1 %, 10 % and 100 % of the train labels (3 random label subsets for 1 % and 10 %), validation macro-F1 on the 15 evaluable classes. The regularisation C is chosen on validation.

## Results (validation macro-F1)

| representation | 1 % labels (122) | 10 % labels (1103) | 100 % labels (11021) |
|---|---|---|---|
| handcrafted descriptors | 0.358 +- 0.033 | 0.554 +- 0.010 | 0.658 |
| ImageNet ResNet18 (frozen) | 0.485 +- 0.020 | 0.643 +- 0.012 | 0.701 |
| ImageNet ResNet18 + SimCLR (ours) | **0.722 +- 0.011** | **0.794 +- 0.004** | **0.824** |

(+- = std over 3 label subsets; the 100 % column is a single run, so it has no std.) Accuracy follows the same order (SimCLR 0.816 / 0.880 / 0.904 vs frozen ImageNet 0.566 / 0.742 / 0.803).

Figure: `figures/ssl_few_labels.png`. Files: `linear_probe_summary.csv`, `linear_probe_all_runs.csv`, `run_info_08.json`.

## Analysis

1. **SimCLR adaptation clearly helps.** The gain over the frozen ImageNet encoder is +0.237 (1 %), +0.151 (10 %) and +0.124 (100 %). At 1 % and 10 % the gaps are many times larger than the std between label subsets, so this is not noise.
2. **The gain is largest when labels are scarce.** It shrinks as labels grow (+0.237 -> +0.124), which is the expected behaviour of better unsupervised features: with few labels the representation matters most.
3. **Label efficiency.** With only 122 labels (1 %), the SimCLR features (0.722) already beat the frozen ImageNet features with 100 % of the labels (0.701) and the handcrafted descriptors with 100 % of the labels (0.658).
4. **Handcrafted features are the weakest** at every fraction, and degrade fastest with few labels (0.358 at 1 %). ImageNet features already help (+0.13 at 1 %), and the domain adaptation adds a lot more.
5. **Training behaves well.** The NT-Xent loss decreases smoothly and flattens after about epoch 40. The kNN monitor goes 0.680 (epoch 0, i.e. frozen ImageNet) -> 0.809 (20) -> 0.833 (40) -> 0.832 (60): most of the gain is obtained in the first 20 to 40 epochs and the last 20 epochs add nothing, so 60 epochs is enough.
6. **Comparison with the other notebooks (same 15 classes, validation).** The 100 % SimCLR probe (0.824) is above the best crop classifiers listed in the README: SVM 0.747, DINOv2-S probe 0.753, XGBoost 0.783 and the average of 4 learners 0.811. The supervised fine-tuned ResNet18 of notebook 09 (random order) is higher still at 0.871, so SSL pre-adaptation plus a linear head does not replace supervised fine-tuning when all labels are available. These comparisons are across notebooks with different heads and settings, so they are indicative only.

## Limits
- Only one SSL run (seed 42); the std in the table measures the variability of the label subset, not of the SSL training.
- The 100 % column is a single run without std.
- C is chosen on the validation split (same split used to report), which slightly favours all methods equally.
- The notebook-03 outputs were not attached, so DINOv2, ResNet50 and the autoencoder are not in this table.
- Linear probe on descriptors (0.658) is below the SVM of notebook 02 (0.747): the heads and the feature sets (the SVM also uses box geometry) are different.
- Crops are small (64 px upsampled to 128 px), which limits what any encoder can extract.

## Conclusion for the report
A short SimCLR fine-tuning of an ImageNet ResNet18 on unlabeled dental crops is the best representation-learning result so far: +0.12 to +0.24 macro-F1 over the frozen encoder, and the advantage is biggest with few labels. It is a positive result, kept with its limits (single SSL run, C tuned on validation).
