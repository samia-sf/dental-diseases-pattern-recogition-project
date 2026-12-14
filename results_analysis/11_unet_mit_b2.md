# 11 - Semantic segmentation: U-Net with a SegFormer MiT-B2 encoder, and comparison with YOLO

*Executed notebook: `11-segmentation-semantique-segformer` (notebook 11, `ARCH = "Unet"`, `ENCODER = "mit_b2"`). Validation only; the test split was not used.*

## Setup
Same data, resolution (640x640), loss (BCE + Dice), classes and evaluation as `11_unet_resnet34.md`. Differences:

| item | ResNet34 run | **MiT-B2 run** |
|---|---|---|
| encoder | ResNet34 (ImageNet) | SegFormer MiT-B2 (ImageNet), hierarchical transformer |
| batch size | 16 | **8** |
| learning rate | 3e-4 | **1e-4** |
| duration | 1.5 h (7.4 min / epoch) | **2.6 h** (13 min / epoch) |
| best epoch on the 300-image subset | 9 (0.4692) | 11 (0.4735) |

**The two runs differ in the encoder, the batch size and the learning rate**: the comparison below is therefore not a controlled test of the encoder alone.

## Results (validation, full 820 images)
| threshold | mean Dice | mean IoU |
|---|---|---|
| 0.3 | 0.4674 | 0.3391 |
| **0.5** | **0.4659** | **0.3379** |
| 0.7 | 0.4629 | 0.3357 |

Versus the ResNet34 run (0.4654 / 0.3356 at threshold 0.5): **+0.0005 Dice, i.e. no difference**, for 1.7x the training time.

![Dice per class](figures/11_dice_unet_mit_b2.png)

| class | Dice ResNet34 | Dice MiT-B2 | difference |
|---|---|---|---|
| Caries | 0.370 | 0.411 | +0.041 |
| Crown | 0.798 | 0.800 | +0.002 |
| Filling | 0.628 | 0.634 | +0.006 |
| Implant | 0.808 | 0.802 | -0.006 |
| Mandibular Canal | 0.376 | 0.312 | -0.064 |
| Missing teeth | 0.554 | 0.578 | +0.024 |
| Periapical lesion | 0.278 | 0.272 | -0.006 |
| Root Canal Treatment | 0.700 | 0.727 | +0.027 |
| Root Piece | 0.517 | 0.514 | -0.003 |
| Impacted tooth | 0.807 | 0.812 | +0.005 |
| Maxillary sinus | 0.271 | 0.275 | +0.004 |
| Bone Loss | 0.356 | 0.375 | +0.019 |
| Post-core | 0.252 | 0.216 | -0.036 |
| Wire | 0.245 | 0.261 | +0.016 |
| Primary teeth | 0.021 | 0.000 | -0.021 |

## Comparison with YOLO (pixel Dice, same pixels)
The notebook rasterises YOLO's predicted instance polygons (final YOLOv8n-seg, confidence >= 0.25) at 640x640 and compares them with the U-Net/MiT-B2 maps on the **first 150 validation images**. Three classes (Mandibular Canal, Maxillary sinus, Primary teeth) have no ground truth in this subset and are excluded from the mean.

| class | YOLO Dice | U-Net MiT-B2 Dice | GT pixels (subset) |
|---|---|---|---|
| Caries | 0.405 | 0.370 | 22,665 |
| Crown | 0.763 | 0.770 | 129,810 |
| Filling | 0.579 | 0.603 | 326,478 |
| Implant | 0.780 | 0.806 | 6,743 |
| Missing teeth | 0.016 | 0.298 | 6,386 |
| Periapical lesion | 0.222 | 0.316 | 17,152 |
| Root Canal Treatment | 0.695 | 0.720 | 124,812 |
| Root Piece | 0.340 | 0.234 | 8,269 |
| Impacted tooth | 0.816 | 0.830 | 713,701 |
| Bone Loss | 0.302 | 0.394 | 325,599 |
| Post-core | 0.271 | 0.247 | 2,042 |
| Wire | 0.078 | 0.087 | 12,223 |
| **mean over the 12 classes present** | **0.4389** | **0.4730** | |

(In the notebook table the U-Net column is labelled "Unet dice"; it refers to the MiT-B2 model. The U-Net values on the subset differ slightly from the full-validation values above because the subset is only 150 images.)

## Analysis
* **The encoder change does not matter here**: ResNet34 and MiT-B2 reach the same mean Dice (0.465 vs 0.466). The global attention of the transformer does not help the classes where context should matter (Maxillary sinus 0.27 for both; Mandibular Canal gets worse, 0.38 -> 0.31). Where MiT-B2 is better (Caries +0.04, Root Canal Treatment +0.03, Missing teeth +0.02), the differences are of the size expected from run-to-run variation, and the runs also differ in batch size and learning rate.
* **The dense model has a higher mean pixel Dice than YOLO on the 150-image subset (0.473 vs 0.439)**, but this must be read carefully:
  * YOLO's Dice depends on the confidence threshold (0.25 here: low-confidence detections of small lesions are dropped, which lowers recall); a lower threshold would raise YOLO's recall and lower its precision;
  * the comparison is on 150 images, with classes of a few thousand pixels each; the biggest gap (Missing teeth 0.016 vs 0.298) comes from one class with 6,386 pixels;
  * Dice at the pixel level and mAP at the instance level answer different questions: the U-Net has no notion of instances or scores, and cannot be ranked like a detector.
* YOLO is better than the U-Net on Caries (0.405 vs 0.370) and Root Piece (0.340 vs 0.234): classes with small instances where an instance detector is expected to help.
* **Qualitative overlays** (6 validation images, not reproduced in this repository because radiographs can carry identifying text): the predictions follow the box-like annotation style on standard panoramas; on one atypical scan with a different layout the model predicted large sinus and canal regions that do not correspond to the annotation. Six images are anecdotal.

## Limits
* Encoder, batch size and learning rate changed together; single runs.
* Checkpoint chosen on a validation subset, then evaluated on the full validation set.
* Comparison with YOLO on 150 images, at one YOLO confidence threshold.
* Images of two shapes are all stretched to a square; the Primary teeth class is not learned by either model.

## Files produced
`Unet_mit_b2_best.pt`, `training_history.csv`, `per_class_pixel_metrics_val.csv`, `threshold_sweep_val.csv`, `comparison_yolo_vs_seg.csv`, `colour_overlays*.png` (kept in the notebook output, not in this repository), `run_info_11.json`.
