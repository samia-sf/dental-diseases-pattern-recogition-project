# 07 - Detector variant: RT-DETR-L (transformer detector, boxes only)

*Executed notebook: `07-variantes-realtimedetection` with `VARIANT = "rtdetr-l"`. Validation only; the test split was not used.*

## Setup
| item | RT-DETR-L | baseline YOLOv8n-seg (01) |
|---|---|---|
| weights | COCO-pretrained | COCO-pretrained |
| output | **boxes only (no masks)** | boxes + masks |
| parameters (fused) / GFLOPs | 32.05 M / 105.5 | 3.39 M / 11.9 |
| input, batch | **640 px**, 8 (2 x T4, DDP) | 960 px, 32 |
| epochs run / budget | 22 / 30, patience 12, **best epoch 10** | 41 / 50, best epoch 26 |
| training time | 3.01 h | 2.79 h |
| labels | the segmentation polygons are converted to boxes by Ultralytics | |

## Results (validation)
| metric | baseline YOLOv8n-seg | YOLO11s-seg | **RT-DETR-L** |
|---|---|---|---|
| box mAP50, 29 classes present | 0.2742 | 0.2729 | **0.2897** |
| box mAP50, 15 reliable classes | 0.4470 | 0.4552 | **0.4726** |
| box mAP50-95, 15 reliable classes | - | 0.2517 | 0.2586 |

![Training curves](figures/07_rtdetr_training_curves.png)

### Per-class box AP50 (15 reliable classes)
| class | YOLOv8n-seg | YOLO11s-seg | RT-DETR-L |
|---|---|---|---|
| Impacted tooth | 0.929 | 0.926 | 0.924 |
| Implant | 0.908 | 0.939 | 0.922 |
| Crown | 0.801 | 0.782 | 0.747 |
| Root Canal Treatment | 0.767 | 0.780 | 0.788 |
| Filling | 0.585 | 0.599 | 0.619 |
| Root Piece | 0.457 | 0.516 | 0.540 |
| Mandibular Canal | 0.435 | 0.531 | 0.477 |
| Caries | 0.353 | 0.356 | 0.370 |
| Maxillary sinus | 0.284 | 0.312 | 0.342 |
| Wire | 0.270 | 0.254 | 0.291 |
| Missing teeth | 0.259 | 0.238 | 0.305 |
| Post-core | 0.190 | 0.136 | 0.160 |
| Bone Loss | 0.175 | 0.204 | 0.223 |
| Primary teeth | 0.169 | 0.092 | 0.206 |
| Periapical lesion | 0.124 | 0.163 | 0.175 |

## Analysis
* **RT-DETR-L is the only variant that passes the decision rule** fixed before the runs (gain above about 0.01 box mAP50 on the 15 reliable classes): +0.026 on the reliable classes and +0.016 on all 29 classes, **at a lower input resolution** (640 px vs 960 px).
* The gain is **broad, not driven by one class**: RT-DETR is above the baseline on 12 of the 15 classes (largest: Root Piece +0.083, Maxillary sinus +0.058, Periapical lesion +0.051, Bone Loss +0.048, Missing teeth +0.046, Mandibular Canal +0.042) and below on 3 (Crown -0.054, Post-core -0.030, Impacted tooth -0.005). It improves most of the classes that were weakest in the baseline (Periapical lesion, Bone Loss, Missing teeth, Primary teeth).
* Plausible, **untested** explanations: global attention helps context-dependent findings; the end-to-end set prediction avoids NMS-related suppression of neighbouring findings. Neither was tested here.
* **Costs:** about 9x the parameters and 9x the compute of the baseline; about 2x slower than YOLO11s in the same setting (9.4 vs 4.7 ms in the trainer's validation pass, 42.8 vs 21.0 ms in the explicit one; absolute values depend on the setting); **no masks**, so it cannot feed the mask-based parts of the project (mask mAP, colour masks in the demo).
* The best epoch was 10 and training stopped at 22 (patience 12): the validation curve is flat after epoch 10, so the result might change with other schedules (not explored).

## Limits
* Single run; the checkpoint was selected on the validation split used for the comparison; 15 classes with about 30 to 2,800 validation instances, the gains on the smallest classes are noisy.
* Resolution differs from the baseline (640 vs 960), so the comparison is "RT-DETR-L at 640 px against YOLOv8n-seg at 960 px", not a controlled architecture comparison.
* RT-DETR-L and the baseline are both declared **finalists** for the single test evaluation (notebook 07b); this file reports validation only.

## Files produced
`runs/rtdetr-l_640/weights/best.pt`, `results_rtdetr-l/val_per_class.csv`, `variant_summary.json`.
