# 00 - Data audit, leak-free split, class policy and ablation

*Executed notebook: `final-preprocessing` (notebook 00, run with `RUN_ABLATION = True`). Validation/test splits of the original dataset are described here; nothing is trained on test.*

## What this notebook does
1. Audits the raw dataset (image statistics, label quality).
2. Detects leakage between the original splits (perceptual hash, source names, patient names).
3. Builds a new split without leakage and a class policy.
4. Measures how small the objects are, how rectangular the masks are, and how rare classes could be oversampled (repeat-factor sampling, RFS).
5. Runs a short ablation of preprocessing choices (aspect ratio, resolution, RFS, augmentation) on a subset.

Privacy note: file names of the dataset contain patient names (9.9 % of files). **No file name and no radiograph is reproduced in this repository.**

## Dataset as downloaded
| split | images | label lines | clipped | degenerate | near-duplicate lines | kept |
|---|---|---|---|---|---|---|
| train | 9,481 | 94,794 | 4 | 94 | 1 | 94,700 |
| val | 2,871 | 27,141 | 1 | 33 | 0 | 27,108 |
| test | 1,580 | 14,956 | 1 | 37 | 0 | 14,919 |

136,727 valid instances after cleaning. No unparsable lines, bad classes or bad coordinates. Original split fingerprints (md5 of the image list): train `5070acd43974`, val `b7db7d012ece`, test `b6cc3432997d`.

Images: 3 channels, 8 bits, 87.2 % are gray-like (R = G = B) on a sample of 1,200 images. Only **two resolutions** exist: 640x640 (8,423 images) and 1615x840 (5,509 images). In the original split, every test image is a 640-wide square copy, whereas train and val mix "native" and "square" (distorted) copies.

## The original split leaks
| | val | test |
|---|---|---|
| images with a near-duplicate in train (pHash distance <= 4) | **47.79 %** | **96.27 %** |
| median distance to the nearest train image | 6 | 0 |
| images whose source image is also in train | 42.9 % | 95.9 % |

* 100 % of the file names carry the Roboflow export suffix; 5,976 unique source images, 2.33 export copies per source on average, and 2,676 sources appear in more than one split.
* 388 patients are identifiable from file names; 67 patients have several source images and 221 are spread over several splits.

**Consequence:** any result on the original split is inflated (the test split is almost entirely made of near-copies of training images).

## New leak-free split
Patient names and perceptual hashes were used to merge sources into groups (5,976 sources -> 5,462 groups; 67 merges by patient name, 447 by pHash; the largest group has 618 images, flagged by the notebook as a warning), then groups were assigned to splits with rare classes spread across them.

| | images | fingerprint |
|---|---|---|
| train | 9,951 | `8609e9b02646` |
| val | 820 | `da3ee9892e88` |
| test | 820 | `26b2d8039833` |

After the re-split, 0.00 % of val/test images are within the merge threshold (distance 4) of a train image; at the looser distance 6, 17.8 % (val) and 21.5 % (test) still are (before: 47.8 % and 96.3 % at distance 4). So the leak is removed at the chosen threshold, but visually similar images remain at looser thresholds: this is a limit to mention.

## Class policy
31 classes. **15 evaluable** (at least 30 val instances), **15 train-only**, 1 absent from train (Plating). Nothing is deleted from training.

| class | train | val | test |
|---|---|---|---|
| Filling | 35,192 | 2,824 | 2,818 |
| Impacted tooth | 20,119 | 1,632 | 1,632 |
| Root Canal Treatment | 13,604 | 902 | 900 |
| Crown | 7,948 | 618 | 617 |
| Caries | 7,538 | 552 | 551 |
| Periapical lesion | 3,762 | 187 | 187 |
| Missing teeth | 2,494 | 213 | 213 |
| Bone Loss | 2,240 | 417 | 417 |
| Root Piece | 1,897 | 124 | 125 |
| Implant | 1,204 | 119 | 119 |
| Mandibular Canal | 431 | 54 | 54 |
| Maxillary sinus | 318 | 41 | 41 |
| Post-core | 210 | 33 | 33 |
| Wire | 165 | 32 | 32 |
| Primary teeth | 157 | 31 | 31 |

The 15 train-only classes have between 0 and 12 val instances (for example Retained root 12, Orthodontic brackets 18, Cyst 1): their AP is not interpretable, which is why the main metric is computed on the 15 evaluable classes.

## Object size and mask shape
![Share of tiny objects](figures/00_tiny_objects_vs_resolution.png)

* Overall share of training instances with a smaller side under 8 px: **9.7 % at 640 px, 3.8 % at 960 px, 1.5 % at 1280 px**.
* Most affected: Caries (35.4 % at 640, 12.4 % at 960), Root Canal Treatment (33.5 % -> 16.2 %), Post-core (32.4 % -> 9.0 %), Metal band (21.3 % -> 2.1 %).
* **61.9 % of the training masks have 5 vertices or fewer (box-like).** Mandibular Canal and Maxillary sinus are 100 % box-like, Periapical lesion 78.0 %, Missing teeth 80.5 %; Bone Loss (5.4 %) and Primary teeth (5.1 %) have genuine polygons (median 14 vertices). Hence the main metric is the box mAP50.
* Repeat-factor sampling lengthens an epoch by 1.21x on average; rare classes get a repeat factor up to 6 (for example Bone defect 1 instance -> 6 effective).
* CLAHE raises the contrast of the images (std 59.6 -> 66.4 with clip 2.0 and 69.6 with clip 4.0; entropy 7.49 -> 7.70 / 7.77).

## Ablation (preprocessing choices)
Setup: 1,500 train images, 500 val images, 12 epochs, one run, seed 42, YOLOv8n-seg, scored on the 15 classes with at least 20 instances in the subset.

| variant | box mAP50 | mask mAP50 | mask mAP50-95 | minutes | delta mask mAP50 vs raw_640 |
|---|---|---|---|---|---|
| raw_640 | 0.3217 | 0.2895 | 0.1310 | 5.1 | 0 |
| aspect_640 | 0.3116 | 0.2746 | 0.1185 | 4.5 | -0.0149 |
| raw_960 | 0.3442 | 0.3114 | 0.1422 | 8.5 | +0.0219 |
| aspect_960 | 0.3294 | 0.2911 | 0.1315 | 8.1 | +0.0016 |
| **raw_960_rfs** | **0.4048** | **0.3728** | **0.1716** | 10.1 | **+0.0832** |
| aspect_960_rfs | 0.3626 | 0.3320 | 0.1524 | 9.9 | +0.0425 |
| raw_960_xray | 0.3657 | 0.3351 | 0.1541 | 8.3 | +0.0456 |

![Ablation](figures/00_ablation_mask_map50.png)

(The chart and the delta column use the mask mAP50.)

## Analysis
* **Resolution:** 960 px beats 640 px in both comparisons (+0.023 box mAP50 for the raw images), consistent with the share of tiny objects shrinking from 9.7 % to 3.8 %.
* **Repeat-factor sampling is the largest effect** (+0.061 box mAP50 over `raw_960`), as expected when many classes have few examples.
* **Restoring the aspect ratio hurts** in all three pairs (-0.010, -0.015, -0.042 box mAP50): not adopted.
* **The "X-ray" augmentation preset helps without RFS** (+0.022 over `raw_960`); its combination with RFS was **not tested**.
* CLAHE was tested in an earlier iteration on the old split (see `history_earlier_iterations.md`): it lowered the score.
* Decisions for the final recipe: 960 px, RFS, default augmentation, no CLAHE, no aspect restoration.

## Limits (to write in the report)
* One run per variant on a 1,500-image subset and 12 epochs: gaps of about 0.01-0.02 are within run-to-run noise. The gain of the final recipe on the full data was much smaller than in this ablation (see `01_yolo_final_training.md`), so the ablation overstates what these choices bring on full training.
* The leak is removed at distance 4, not at every similarity level.
* Both resolutions are mixed in the data; all images are resized by the detectors.

## Files produced by the notebook
Cleaned dataset, new split (`YOLO_final` is built by the next notebook run), `class_policy.csv`, `ablation_results.csv`, figures.
