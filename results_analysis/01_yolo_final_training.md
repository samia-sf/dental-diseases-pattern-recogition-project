# 01 - YOLOv8n-seg final training (baseline of the project)

*Executed notebook: `00-train-final` (notebook 01). The test split was **not** used (`RUN_TEST=False`).*

## Setup
| item | value |
|---|---|
| model | YOLOv8n-seg, COCO-pretrained (3.39 M parameters fused, 11.9 GFLOPs) |
| data | leak-free split (train 9,951 / val 820 / test 820, fingerprints checked at the start of the run) |
| recipe | 960 px, repeat-factor sampling (12,036 training entries per epoch), default augmentation, early stopping |
| training | batch 32 over 2 x Tesla T4 (DDP), optimizer chosen automatically by Ultralytics, patience 15 |
| duration | 41 epochs in 2.79 h; **best epoch 26**; early stop at epoch 41 |
| evaluation | Ultralytics `val`, conf 0.001, IoU 0.7, 960 px, validation split (820 images, 7,847 instances) |

## Results (validation)
| metric | all 29 classes present | 15 evaluable classes |
|---|---|---|
| box mAP50 | **0.2742** | **0.4470** (mean of the per-class table) |
| box mAP50-95 | 0.1515 | - |
| mask mAP50 | 0.2586 | **0.4210** |
| mask mAP50-95 | 0.1190 | 0.1970 |

Reference: the same architecture trained earlier at 640 px without RFS on the same clean split reached box mAP50 0.250 (see `history_earlier_iterations.md`), so the final recipe gains **+0.024** on the 29 classes. The ablation (`00_...`) suggested a gain about three times larger; the subset and short training of the ablation overstated it.

![Training curves](figures/01_training_curves.png)

Validation mAP50 plateaus around epoch 20-26 (about 0.27 box, 0.25 mask); epoch-to-epoch fluctuations (about 0.258-0.275) are of the order of the differences we would like to detect between variants.

### Per-class box AP50, 15 evaluable classes
| class | val instances | box AP50 |
|---|---|---|
| Impacted tooth | 1,632 | 0.929 |
| Implant | 119 | 0.908 |
| Crown | 618 | 0.801 |
| Root Canal Treatment | 902 | 0.767 |
| Filling | 2,824 | 0.585 |
| Root Piece | 124 | 0.457 |
| Mandibular Canal | 54 | 0.435 |
| Caries | 552 | 0.353 |
| Maxillary sinus | 41 | 0.284 |
| Wire | 32 | 0.270 |
| Missing teeth | 213 | 0.259 |
| Post-core | 33 | 0.190 |
| Bone Loss | 417 | 0.175 |
| Primary teeth | 31 | 0.169 |
| Periapical lesion | 187 | 0.124 |

![Instances per class](figures/01_instances_per_class.png)

## Analysis
* **Large, distinctive classes work** (Impacted tooth, Implant, Crown: AP50 0.80-0.93). **Small or diffuse findings do not**: Periapical lesion (box recall 0.073), Bone Loss (recall 0.126), Missing teeth (recall 0.207), Caries, Post-core.
* The weak classes are **not** the rarest ones: Periapical lesion has 3,762 training instances and Bone Loss 2,240, yet their AP50 is below 0.2. The limiting factors are small size (Caries: 35 % of the instances under 8 px at 640 px), low visual contrast, and probably label ambiguity; the model finds too few of them (low recall).
* The 14 train-only classes have AP near 0 on validation (1 to 12 instances each), which is why the headline numbers use the 15 evaluable classes.
* Overall mask mAP50 (0.259) is slightly below box mAP50 (0.274), and the masks of 61.9 % of the annotations are near-rectangles (see 00), so box mAP50 is the primary metric.

## Limits
* Single run; `best.pt` was selected by early stopping on the validation split, so the validation numbers are slightly optimistic. The unbiased number comes from the test evaluation of the finalists (notebook 07b), run once at the end.
* Hyper-parameters (resolution, RFS) were chosen on a subset ablation with single runs.

## Files produced
`runs/final_960/weights/best.pt`, `results_baseline/val_per_class.csv`, training curves.
