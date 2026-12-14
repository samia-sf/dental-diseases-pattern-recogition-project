# 02 - Lesion crops and classical descriptors (HOG, LBP, GLCM) with SVM and Random Forest

*Executed notebook: `02-crop-descriptors` (notebook 02). Only train and validation crops are built; the test split is not used.*

## Task
Classify the crop of one annotated lesion into one of the 15 evaluable classes. This isolates the classification difficulty from the detection difficulty.

## Setup
| item | value |
|---|---|
| crops | square window of 1.15x the largest side of the box, resized to 64x64 grey; boxes under 6 px are dropped (260 train, 24 val) |
| train crops | 11,021 (capped at 1,000 per class: Filling alone has 35,192 instances) |
| val crops | 7,755 (all validation lesions are kept: natural class distribution) |
| descriptors | HOG (1,764), LBP (50), GLCM (48), intensity statistics (4), box geometry (6) |
| models | RBF-SVM (balanced class weights, C chosen on val among 1/10/100), Random Forest (400 trees, balanced) |
| seed | 42; metrics are macro-F1 (main), accuracy, balanced accuracy |

## Descriptor ablation (SVM, C = 10, validation)
| descriptors | macro-F1 | accuracy | features |
|---|---|---|---|
| HOG | 0.701 | 0.789 | 1,764 |
| LBP | 0.472 | 0.575 | 50 |
| GLCM | 0.576 | 0.682 | 48 |
| intensity statistics | 0.241 | 0.382 | 4 |
| box geometry only | 0.527 | 0.595 | 6 |
| HOG + LBP + GLCM | 0.751 | 0.827 | 1,862 |
| HOG + LBP + GLCM + stats | 0.757 | 0.831 | 1,866 |
| **all + geometry** | **0.766** | 0.839 | 1,872 |

## Final models (validation)
| model | accuracy | balanced acc. | macro-F1 |
|---|---|---|---|
| majority class | 0.080 | 0.067 | 0.010 |
| Random Forest (all + geometry), OOB accuracy 0.801 | 0.788 | 0.720 | 0.691 |
| **SVM (all + geometry, C = 10), saved model with probabilities** | **0.832** | 0.803 | **0.747** |

The SVM that outputs probabilities (Platt scaling, argmax) has macro-F1 0.747; the same SVM with plain `predict` reached 0.766 (the table above). The saved/probability version is the one used later. C = 10 and C = 100 are identical to 3 decimals.

### Per-class F1 of the SVM
| class | precision | recall | F1 | val crops |
|---|---|---|---|---|
| Maxillary sinus | 1.000 | 1.000 | 1.000 | 41 |
| Mandibular Canal | 0.982 | 1.000 | 0.991 | 54 |
| Impacted tooth | 0.970 | 0.904 | 0.936 | 1,632 |
| Bone Loss | 0.854 | 0.942 | 0.896 | 417 |
| Wire | 0.931 | 0.844 | 0.885 | 32 |
| Filling | 0.931 | 0.837 | 0.882 | 2,821 |
| Implant | 0.750 | 0.908 | 0.821 | 119 |
| Root Canal Treatment | 0.944 | 0.700 | 0.804 | 886 |
| Crown | 0.667 | 0.901 | 0.767 | 618 |
| Missing teeth | 0.701 | 0.836 | 0.762 | 213 |
| Periapical lesion | 0.561 | 0.807 | 0.662 | 187 |
| Caries | 0.645 | 0.675 | 0.660 | 547 |
| Root Piece | 0.331 | 0.694 | 0.448 | 124 |
| Post-core | 0.315 | 0.515 | 0.391 | 33 |
| Primary teeth | 0.217 | 0.484 | 0.300 | 31 |

![Confusion matrix of the SVM](figures/02_confusion_svm.png)
![PCA of the descriptors](figures/02_pca_descriptors.png)

Most frequent confusions (true -> predicted): Filling -> Crown 271, Filling -> Caries 117, Caries -> Filling 88, Root Canal Treatment -> Root Piece 87, Crown -> Filling 44, Root Canal Treatment -> Periapical lesion 39.

## Analysis
* **HOG carries most of the information** (macro-F1 0.70 alone); texture descriptors alone are weak, and combining everything adds about 0.065.
* **Box geometry alone already gives 0.527 macro-F1**: position and size of the box identify the large anatomical structures. Maxillary sinus (F1 1.00) and Mandibular Canal (0.99) are therefore not evidence of fine visual discrimination; both have box-like masks and a stereotyped location.
* **Classification is not the bottleneck for Bone Loss** (F1 0.896 on crops) although detection AP is 0.175 in notebook 01: the lesion is recognised when it is localised, but YOLO rarely localises it. This separation is useful for the discussion of errors.
* **Precision of rare classes is low** (Primary teeth 0.217, Post-core 0.315, Root Piece 0.331) because the models are trained with balanced class weights on a capped, nearly balanced train set, but evaluated on the natural distribution where Filling is 36 % of the lesions.
* **Filling / Crown / Caries confusions** are expected (radio-opaque restorations with similar texture; labels for these overlap spatially).
* RF is clearly below the SVM (0.691 vs 0.747); its out-of-bag accuracy (0.801) is above its validation accuracy (0.788), a small optimism consistent with crops of the same image sharing both bootstrap and out-of-bag samples.

## Limits
* Crops come from **annotations**; detections are noisier (see 06).
* The validation split chose the descriptor set and C (selection on validation).
* 64x64 grey crops discard fine detail of small lesions.

## Files produced
`crops.npz`, `crops_meta.csv`, `features.npz`, `svm_final.joblib`, `rf_final.joblib`, `val_probas_02.npz`, `final_comparison_02.csv`, `descriptor_ablation_svm.csv`, per-class report, figures.
