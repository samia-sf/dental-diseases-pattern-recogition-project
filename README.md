# Dental panoramic X-ray: detection, segmentation and classification of findings

Master 2 I2A, *Pattern Recognition* module project, Université M’Hamed Bougara de Boumerdès (UMBB).

**Authors:** SEFSAF Samia and BAGHDALI Riham

> Research prototype. This is **not a medical device** and must not be used for diagnosis.

## Overview

The project detects, segments and classifies dental findings (caries, fillings, crowns, implants, bone loss, periapical lesions and more) on panoramic X-rays. It covers data auditing, a leakage-free split, instance detection, lesion-crop classification, self-supervised learning, ensembles, semantic segmentation, external evaluation and an interactive demo. Negative results are reported too.

## Data

- Kaggle `dental-disease-panoramic-detection-dataset` (Roboflow-derived, YOLO segmentation format, 31 classes).
- The original split leaked: 47.8 % of validation and 96.3 % of test images had a near-duplicate in train.
- Images were regrouped by source and patient name, giving a new split of **9,951 / 820 / 820** (train / val / test).
- 15 classes have at least 30 validation instances and are used for the main metrics.
- About 62 % of the masks are nearly rectangular, so the main detection metric is **box mAP50**.
- External dataset: DENTEX (Hamamci et al., 2023, arXiv:2305.19112).

Images and trained weights are not included in this repository.

## Main results

### Detection (box mAP50, 15 classes)

| Model | Input | Validation | Test |
|---|---|---|---|
| YOLOv8n-seg | 960 px | 0.447 | 0.466 |
| YOLO11s-seg | 960 px | 0.455 | not evaluated |
| RT-DETR-L | 640 px | **0.473** | **0.514** |

The test split was used once, for the two finalists chosen on validation.

A box fusion (WBF) of YOLO11s-seg and RT-DETR-L reached 0.483 against 0.475 for RT-DETR-L alone on the same evaluator (validation). The gain is below the 0.01 decision threshold.

### Lesion-crop classification (validation macro-F1, 15 classes)

| Method | Macro-F1 |
|---|---|
| Handcrafted descriptors + SVM | 0.747 |
| DINOv2-S linear probe | 0.753 |
| SimCLR ResNet18 + linear probe | 0.824 |
| Ensemble of seven learners (greedy selection) | 0.829 |
| Fine-tuned ResNet18 (mean of 3 seeds) | **0.871** |

### Semantic segmentation (validation mean Dice)

| Model | Dice |
|---|---|
| U-Net, ResNet34 | 0.465 |
| U-Net, MiT-B2 | 0.466 |
| DeepLabV3+, ResNet34 | 0.487 |

The DeepLabV3+ lead comes almost entirely from one class (primary teeth).

### What did not help

- Reranking YOLO detections with a crop classifier (+0.001 mAP50).
- Router and expert hierarchy, for 2 to 12 groups.
- Curriculum learning compared with random order.

## Repository structure

```
notebooks/            source notebooks
executed notebooks/   notebooks with their outputs
results/              result tables (CSV / JSON)
results_analysis/     written analysis of each experiment
demo_app.py           Gradio demo
requirements.txt      Python dependencies
```

## Notebooks

| Number | Content |
|---|---|
| 00 | Data audit, new split, preprocessing ablation |
| 01 | YOLOv8n-seg final training |
| 02 | Lesion crops, classical descriptors, SVM and Random Forest |
| 03, 03b | Learned representations and ensembles |
| 04, 04b | Class groups, router and experts |
| 06 | Reranking and ceiling analysis |
| 07, 07b | Other detectors and final test |
| 08 | SimCLR self-supervised learning |
| 09 | Curriculum learning |
| 10 | DENTEX external dataset |
| 11 | Semantic segmentation |
| 12 | Demo |
| 13 | Experiment log |
| 14 | Detector ensemble (WBF) |

## Running the notebooks

The notebooks were run on Kaggle.

1. Import the notebook (*File > Import notebook*).
2. Add the original dataset or the outputs of the earlier notebooks as inputs. Start with 00, then 01 and 02.
3. Enable the GPU for training, and Internet to download pretrained weights.
4. Run all cells.

The random seed is 42. Library versions are not pinned.

## Running the demo

```bash
pip install -r requirements.txt
python demo_app.py --weights best.pt
```

`best.pt` is the YOLO model produced by notebook 01. A segmentation tab can be added with a checkpoint from notebook 11:

```bash
python demo_app.py --weights best.pt --seg-ckpt Unet_resnet34_best.pt --seg-arch Unet --seg-encoder resnet34
```

## Limitations

- Most experiments use a single seed.
- Rare classes have only about 30 validation instances.
- Many choices were made on the validation split.
- A strict separation by patient cannot be guaranteed.
- Annotation quality was not reviewed by a clinician.

