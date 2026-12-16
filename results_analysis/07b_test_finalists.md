# 07b - Final test of the two detector finalists (used once)

*Executed notebook: `7-test-finalists` (notebook 07b). This is the **only** evaluation of the detectors on the test split.*

## Protocol
* Finalists and the decision rule were fixed on validation **before** looking at test: a variant replaces the baseline only if it beats it by more than about 0.01 box mAP50 on the 15 reliable classes (RT-DETR-L: +0.026 on validation; YOLO11s-seg: +0.008, not a finalist).
* Each finalist is evaluated **once** with the same Ultralytics `val` call as on validation (conf 0.001, IoU 0.7). Nothing is tuned here.
* Test split: 820 images, 7,839 instances, **28 classes present** (one fewer than in validation), 15 reliable classes (at least 30 test instances).

## Results (test)
| metric | YOLOv8n-seg (final recipe, 960 px) | RT-DETR-L (640 px) | difference |
|---|---|---|---|
| box mAP50, 28 classes present | 0.2778 | **0.3272** | +0.0494 |
| box mAP50, 15 reliable classes | 0.4664 | **0.5137** | +0.0473 |
| box mAP50-95, 28 classes / 15 reliable | 0.1504 / 0.2547 | 0.1766 / 0.2756 | +0.026 / +0.021 |
| mask mAP50, 28 classes / 15 reliable | 0.2648 / 0.4470 | not applicable (no masks) | - |
| inference per image (order of magnitude) | 7.4 ms | 38.4 ms | about 5x slower |

### Per-class box AP50 on test (15 reliable classes)
| class | test instances | YOLOv8n-seg | RT-DETR-L |
|---|---|---|---|
| Filling | 2,818 | 0.605 | **0.641** |
| Impacted tooth | 1,632 | 0.934 | **0.939** |
| Root Canal Treatment | 900 | 0.703 | **0.730** |
| Crown | 617 | 0.725 | **0.760** |
| Caries | 551 | 0.276 | **0.319** |
| Bone Loss | 417 | 0.176 | **0.197** |
| Missing teeth | 213 | 0.248 | **0.327** |
| Periapical lesion | 187 | 0.080 | **0.098** |
| Root Piece | 125 | 0.576 | **0.631** |
| Implant | 119 | 0.931 | **0.956** |
| Mandibular Canal | 54 | 0.462 | **0.474** |
| Maxillary sinus | 41 | 0.370 | **0.383** |
| Post-core | 33 | **0.299** | 0.282 |
| Wire | 32 | 0.322 | **0.336** |
| Primary teeth | 31 | 0.290 | **0.633** |

## Analysis
* **The validation conclusion is confirmed on data never used to choose anything**: RT-DETR-L beats YOLOv8n-seg by +0.047 (15 reliable classes) and +0.049 (28 classes), and is better on **14 of 15 classes** (only Post-core, 33 instances, is lower).
* The test gap (+0.047) is **larger** than the validation gap (+0.026). The baseline is slightly better on test (0.466) than on validation (0.447): there is no sign that the choices made on validation over-fitted it.
* The hard classes remain hard: Periapical lesion reaches only 0.08-0.10 AP50 on test, Bone Loss about 0.19, Caries 0.28-0.32.
* **Cost**: about 9x the parameters, about 5x slower inference, and no masks. YOLOv8n-seg remains the model to use when masks or speed are needed.
* The largest per-class gain (Primary teeth 0.290 -> 0.633) concerns a class with 31 test instances: do not interpret it alone.

## Limits
* One run per model, no confidence interval on the test split; comparison at different input sizes (640 vs 960 px); the test split must not be used for any further choice.

## Files produced
`test_summary_finalists.csv`, `test_per_class_*.csv`, `test_per_class_comparison.csv`, `run_info_07b.json`.
