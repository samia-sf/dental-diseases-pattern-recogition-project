# 11 - Semantic segmentation: DeepLabV3+ with a ResNet34 encoder

*Executed notebook: `11-segmentation-deeplab` (notebook 11, `ARCH = "DeepLabV3Plus"`, `ENCODER = "resnet34"`). Validation only; the test split was not used.*

## Setup
Same data, resolution (640x640), loss (BCE + Dice), 15 classes and evaluation as the two U-Net runs (`11_unet_resnet34.md`, `11_unet_mit_b2.md`).

| item | value |
|---|---|
| model | `segmentation_models_pytorch` DeepLabV3+, ResNet34 encoder (ImageNet weights), new decoder |
| optimisation | AdamW, learning rate 1e-4, **batch 8**, 12 epochs, mixed precision |
| duration | 6,243 s = 1.73 h (about 8.7 min per epoch) |
| model selection | best epoch on a 300-image validation subset (epoch 9, mean Dice 0.4734) |

## Results (validation, full 820 images)
| threshold | mean Dice | mean IoU |
|---|---|---|
| 0.3 | 0.4857 | 0.3471 |
| **0.5** | **0.4866** | **0.3474** |
| 0.7 | 0.4855 | 0.3462 |

| class | Dice | IoU | precision | recall | GT pixels |
|---|---|---|---|---|---|
| Impacted tooth | 0.804 | 0.672 | 0.790 | 0.818 | 3,581,023 |
| Implant | 0.794 | 0.658 | 0.781 | 0.807 | 102,680 |
| Crown | 0.790 | 0.653 | 0.756 | 0.826 | 782,101 |
| Root Canal Treatment | 0.701 | 0.539 | 0.753 | 0.655 | 779,624 |
| Filling | 0.614 | 0.443 | 0.666 | 0.569 | 1,781,702 |
| Missing teeth | 0.577 | 0.405 | 0.601 | 0.554 | 409,618 |
| Root Piece | 0.508 | 0.341 | 0.537 | 0.483 | 121,922 |
| Mandibular Canal | 0.398 | 0.249 | 0.333 | 0.494 | 617,870 |
| Bone Loss | 0.362 | 0.221 | 0.287 | 0.491 | 1,340,849 |
| Caries | 0.351 | 0.213 | 0.519 | 0.265 | 207,825 |
| Maxillary sinus | 0.347 | 0.210 | 0.259 | 0.523 | 867,555 |
| **Primary teeth** | **0.317** | 0.189 | **0.193** | **0.900** | 95,436 |
| Wire | 0.256 | 0.147 | 0.180 | 0.444 | 58,823 |
| Periapical lesion | 0.254 | 0.146 | 0.502 | 0.170 | 106,482 |
| Post-core | 0.225 | 0.127 | 0.220 | 0.231 | 15,502 |

## Comparison with the other dense models (full validation, threshold 0.5)
| run | encoder / decoder | batch, lr | mean Dice | mean Dice without Primary teeth (14 classes) |
|---|---|---|---|---|
| U-Net | ResNet34 | 16, 3e-4 | 0.4654 | 0.497 |
| U-Net | MiT-B2 | 8, 1e-4 | 0.4659 | 0.499 |
| **DeepLabV3+** | ResNet34 | 8, 1e-4 | **0.4866** | 0.499 |

## Analysis
* **DeepLabV3+ has the highest mean Dice (0.487 vs 0.465-0.466), but the whole gain comes from one class.** Primary teeth goes from Dice 0.02 / 0.00 (U-Nets) to 0.317, i.e. +0.30 / 15 = +0.020 of mean Dice, which is the entire difference. On the other 14 classes the three models are identical within 0.002 (0.497-0.499).
* That Primary-teeth result is not a "better detection": recall is 0.90 and precision 0.19, meaning the model labels many pixels as primary teeth. The Dice metric rewards this over-prediction compared with the U-Nets that almost never predict the class. With 31 validation instances, this class is the least reliable of the table.
* Other differences are small and mixed: Maxillary sinus 0.347 (vs 0.27), Mandibular Canal 0.398 (vs 0.31-0.38), Bone Loss 0.362 (vs 0.36-0.38), Caries 0.351 (vs 0.37-0.41), Implant 0.794 (vs 0.80-0.81).
* **Conclusion for the report:** changing the dense architecture (U-Net vs DeepLabV3+) or the encoder (ResNet34 vs MiT-B2) does not change the performance on the 14 reliably evaluated classes; the dense models are limited by the same factors as the detectors (small and low-contrast findings, box-like annotations).
* Training loss kept decreasing (0.19 at epoch 12) while the validation Dice peaked at epochs 8-9 (0.4734 on the subset) and dropped to 0.462 at epoch 12: mild over-fitting, handled by keeping the best epoch (selected on a validation subset, slightly optimistic).

## Comparison with YOLO (first 150 validation images, pixel Dice, YOLO confidence 0.25)
| class | YOLO | DeepLabV3+ | GT pixels (subset) |
|---|---|---|---|
| Caries | 0.405 | 0.353 | 22,665 |
| Crown | 0.763 | 0.765 | 129,810 |
| Filling | 0.579 | 0.597 | 326,478 |
| Implant | 0.780 | 0.634 | 6,743 |
| Missing teeth | 0.016 | 0.349 | 6,386 |
| Periapical lesion | 0.222 | 0.272 | 17,152 |
| Root Canal Treatment | 0.695 | 0.683 | 124,812 |
| Root Piece | 0.340 | 0.142 | 8,269 |
| Impacted tooth | 0.816 | 0.819 | 713,701 |
| Bone Loss | 0.302 | 0.366 | 325,599 |
| Post-core | 0.271 | 0.284 | 2,042 |
| Wire | 0.078 | 0.078 | 12,223 |
| **mean, 12 classes present in the subset** | **0.4389** | **0.4452** | |

On this subset the three classes not present (Mandibular Canal, Maxillary sinus, Primary teeth) are excluded, which are exactly the classes where DeepLabV3+ gains in the full validation. **The ranking of the dense models therefore depends on the evaluation set** (subset: U-Net MiT-B2 0.473 > DeepLabV3+ 0.445 > YOLO 0.439; full validation: DeepLabV3+ 0.487 > U-Net MiT-B2 0.466), and the statement "the dense model beats YOLO" is **not robust**: the dense models and YOLO are comparable at pixel level, with different strengths (the dense models are better on Missing teeth and Bone Loss, YOLO on Root Piece, Implant and Caries).

## Limits
* Batch size and learning rate differ between the ResNet34 U-Net run and the two others, so no pair of runs isolates a single factor.
* Single runs; checkpoints chosen on a validation subset; pixel Dice depends on the YOLO confidence threshold for the comparison.

## Files produced
`DeepLabV3Plus_resnet34_best.pt`, `training_history.csv`, `per_class_pixel_metrics_val.csv`, `threshold_sweep_val.csv`, `comparison_yolo_vs_seg.csv`, `run_info_11.json`.
