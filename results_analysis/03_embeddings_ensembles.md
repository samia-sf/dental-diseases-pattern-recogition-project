# 03 - Learned representations and ensembles on lesion crops

*Executed notebook: `03-embeddings-ensembles` (notebook 03). Same crops and the same train/val rows as notebook 02, so all numbers are comparable. The test split is not used.*

## What is compared
1. **Pre-trained embeddings + linear probe**: DINOv2-small (self-supervised ViT, CLS + mean patch token = 768 dims) and ResNet50 (ImageNet, 2,048 dims); the 64x64 crops are upsampled to 224x224 and the encoders are frozen. Logistic regression with balanced weights; C chosen on validation.
2. **Autoencoder** (convolutional, latent 128, 40 epochs, trained on the train crops only) + linear probe. *This model is trained from scratch, which is why it was not repeated in later notebooks.*
3. **Ensembles**: bagging of 100 decision trees (**out-of-bag error**), XGBoost (300 trees, depth 6), Random Forest on the handcrafted descriptors, and **stacking** with 5-fold out-of-fold predictions grouped by source image, with a logistic meta-learner on log-probabilities; plus a plain average of the four base learners.

## Results (validation, 15 classes, 7,755 crops)
| model | accuracy | balanced acc. | macro-F1 |
|---|---|---|---|
| **average of the 4 base learners** | 0.874 | 0.866 | **0.811** |
| XGBoost (PCA-128 of DINOv2 + geometry) | 0.847 | 0.840 | 0.783 |
| DINOv2-S linear probe (C = 0.1) | 0.847 | 0.847 | 0.753 |
| stacking (logistic meta-learner) | 0.856 | 0.878 | 0.752 |
| [02] SVM on handcrafted descriptors | 0.832 | 0.803 | 0.747 |
| ResNet50 linear probe (C = 0.01) | 0.837 | 0.821 | 0.745 |
| bagging of trees (OOB error 0.164) | 0.776 | 0.773 | 0.699 |
| Random Forest on descriptors | 0.783 | 0.719 | 0.692 |
| autoencoder linear probe (C = 1) | 0.672 | 0.658 | 0.522 |
| majority class | 0.080 | 0.067 | 0.010 |

![PCA and t-SNE](figures/03_pca_tsne.png)

### Per-class F1 (selected models)
| class | val crops | [02] SVM | DINOv2 probe | XGBoost | stacking |
|---|---|---|---|---|---|
| Caries | 547 | 0.660 | 0.760 | 0.758 | 0.794 |
| Crown | 618 | 0.767 | 0.764 | 0.724 | 0.786 |
| Filling | 2,821 | 0.882 | 0.880 | 0.869 | 0.883 |
| Implant | 119 | 0.821 | 0.882 | 0.900 | 0.859 |
| Mandibular Canal | 54 | 0.991 | 0.964 | 1.000 | 1.000 |
| Missing teeth | 213 | 0.762 | 0.737 | 0.679 | 0.789 |
| Periapical lesion | 187 | 0.662 | 0.760 | 0.799 | 0.825 |
| Root Canal Treatment | 886 | 0.804 | 0.815 | 0.825 | 0.864 |
| Root Piece | 124 | 0.448 | 0.500 | 0.470 | 0.557 |
| Impacted tooth | 1,632 | 0.936 | 0.967 | 0.970 | 0.958 |
| Maxillary sinus | 41 | 1.000 | 0.976 | 1.000 | 1.000 |
| Bone Loss | 417 | 0.896 | 0.894 | 0.943 | 0.947 |
| Post-core | 33 | 0.391 | 0.327 | 0.390 | 0.289 |
| Wire | 32 | 0.885 | 0.763 | 0.781 | 0.432 |
| Primary teeth | 31 | 0.300 | 0.306 | 0.635 | 0.295 |

![Confusion matrix of the average ensemble](figures/03_confusion_average.png)

Most frequent confusions of the best model: Filling -> Crown 286, Filling -> Caries 153, Root Canal Treatment -> Root Piece 58, Caries -> Filling 34.

## Analysis
* **Pre-trained encoders are at least as good as handcrafted descriptors**: a frozen DINOv2 with a linear classifier (0.753) equals the tuned SVM (0.747) and has higher accuracy (0.847 vs 0.832). Gains concentrate on Caries (+0.10 F1) and Periapical lesion (+0.10).
* **Ensembling helps by a few points**: the average of four heterogeneous learners (embedding-based and descriptor-based) reaches 0.811 macro-F1: +0.058 over the DINOv2 probe (0.753) but only +0.028 over its best member, XGBoost (0.783).
* **Macro-F1 is dominated by the three smallest classes** (Wire, Primary teeth, Post-core: 31-33 validation crops each). XGBoost's advantage over the DINOv2 probe comes largely from one class (Primary teeth 0.635 vs 0.306, i.e. +0.33 F1 = +0.022 macro-F1 on its own). Differences of about 0.03 between models should therefore not be over-interpreted.
* **Stacking does not beat the plain average (0.752 vs 0.811)** although it has the highest balanced accuracy (0.878) and the best F1 on most frequent classes (Caries 0.794, Periapical 0.825, Root Canal Treatment 0.864). Its macro-F1 is pulled down by Wire (0.432 vs 0.75-0.89 for the other models), Post-core and Primary teeth. Out-of-fold macro-F1 of the base learners (0.76-0.88) is much higher than their validation macro-F1 (0.69-0.78): the out-of-fold predictions are optimistic, likely because folds were grouped by image name, not by source image, so near-duplicate crops of the same source fall in different folds (an explanation consistent with notebook 00, **not verified here**). The meta-learner then trusts the base learners too much.
* **Bagging**: OOB error 0.164 vs validation error 0.224 (accuracy 0.776), same direction of optimism as above.
* **The autoencoder is clearly worse** (0.522): optimising reconstruction does not produce class-discriminative features, in line with the PCA/t-SNE figure where its latent space is less structured than DINOv2's.

## Limits
* Choice of the best model among about a dozen candidates on the same validation split (selection bias), single runs, small classes of about 30 crops.
* Crops come from annotations; see notebook 06 for detections.
* Stacking folds grouped by image, not by source (see above).

## Files produced
`embeddings.npz`, `stack_final.joblib` (base models, PCA, scaler, meta-learner), `val_probas_03.npz`, `final_comparison_03.csv`, `per_class_f1_03.csv`, figures, `run_info_03.json`.
