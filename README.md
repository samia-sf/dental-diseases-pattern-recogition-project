# Dental panoramic X-ray: detection, segmentation and classification of findings

Master 2 I2A, *Pattern Recognition* module project (UMBB). Defense: December 17, 2026.
**Research prototype, not a medical device.**

## Goal
Detect and classify dental findings (caries, fillings, crowns, implants, bone loss, periapical lesions...) on panoramic X-rays with a complete, reproducible pipeline: data cleaning and a leak-free split, a baseline, learned representations, ensembles, other model families, rigorous evaluation, error analysis and honest limits. Every notebook states what it tests; **negative results are kept**.

## Data
* Main dataset: Kaggle `dental-disease-panoramic-detection-dataset` (YOLO segmentation format, 31 classes; Roboflow-derived). *Fill in: licence and exact source URL from the dataset page.*
* The original split was contaminated: 47.8 % of val and 96.3 % of test images had a near-duplicate in train (perceptual hash, Roboflow source names, patient names). Notebook 00 rebuilds a **leak-free split: train 9951 (`8609e9b02646`), val 820 (`da3ee9892e88`), test 820 (`26b2d8039833`)**. Each notebook prints this fingerprint; if it differs, stop.
* 15 classes have enough validation instances to be evaluated reliably; the others are kept for training only (nothing is deleted). 61.9 % of the masks are close to rectangles, so the main metric is **box mAP50**.
* External dataset (notebook 10): DENTEX, Hamamci et al. 2023, arXiv:2305.19112, Zenodo record 7812323 (check the licence of the copy you use).

## Notebooks (run in this order; each one writes a `results_*` folder that the next ones read)
| # | Notebook | What it does | Needs as Input | GPU |
|---|---|---|---|---|
| 00 | `00_build_final` | cleaning, leak detection, new split, class policy, ablation, builds `YOLO_final` | original dataset | no (ablation: T4) |
| 01 | `01_train_final` | YOLOv8n-seg, 960 px, repeat-factor sampling, early stopping | 00 output | T4 x2, ~3 h |
| 02 | `02_crops_descriptors` | lesion crops, HOG/LBP/GLCM, SVM / Random Forest | 00 output | no |
| 03 | `03_embeddings_ensembles` | DINOv2 / ResNet50 embeddings + linear probe, autoencoder, bagging (OOB), XGBoost, stacking | 02 output | T4 |
| 04 | `04_groups_router_experts` | class grouping from confusions, router and experts | 02 output | no |
| 06 | `06_rerank_final` | rerank YOLO detections with the crop classifier; **final test: run once** | 00, 01, 02, 03 outputs | T4 |
| 07 | `07_detector_variants` | YOLO11n/s, YOLOv8s, RT-DETR (COCO-pretrained) on the same split | 00 (+01) output | T4 x2, hours |
| 08 | `08_ssl_simclr` | SimCLR fine-tuning of an ImageNet ResNet18 + few-label linear probing | 02 (+03, 00) output | T4 |
| 09 | `09_curriculum_learning` | curriculum vs random order, fine-tuned ResNet18, 3 seeds | 02 output | T4 |
| 10 | `10_external_dataset_dentex` | zero-shot transfer and fine-tuning on DENTEX, overlap check | 00, 01 outputs, Internet | T4 |
| 11 | `11_semantic_segmentation` | U-Net-type dense segmentation with colour overlays, compared with YOLO | 00 (+01) output | T4 x2 |
| 12 | `12_demo_gradio` / `demo_app.py` | interactive demo | 01 (+11) output | T4 or laptop |
| 13 | `13_experiment_log` | collects every result file into `experiment_log.md` | all outputs | no |

Rules followed everywhere: seed 42; **models are pre-trained and fine-tuned** (no model trained from scratch from notebook 07 on, except the new heads/decoder); selection on the validation split only; the **test split is used once**, in notebook 06, with the configuration frozen on validation.

## How to run (Kaggle)
1. New notebook, *File > Import notebook*, upload the `.ipynb`.
2. *Add Input*: the outputs of the notebooks listed in the table (a notebook's output is added from *Notebooks*, not *Datasets*). Turn the GPU on when needed, and Internet on for the notebooks that download weights (03, 06, 08, 09, 10, 11, 12).
3. Change only the parameters at the top of the second code cell (for example `VARIANT` in 07, `ARCH` in 11, `SPLIT` and `FROZEN` in 06).
4. *Save Version > Save & Run All*, then download the executed notebook and commit it to this repository.

## Results so far (validation, single runs)
*(Filled by `13_experiment_log`; the main numbers known at the time of writing:)*
* YOLOv8n-seg, clean split: box mAP50 0.250 baseline; final recipe 0.274 (29 classes present), 0.458 on the 15 evaluable classes.
* Lesion-crop classification, macro-F1: SVM 0.747, RF 0.692, DINOv2-S linear probe 0.753, XGBoost 0.783, average of 4 learners 0.811, stacking 0.752.
* Reranking YOLO with the crop classifier: no significant gain (+0.001).

## Limitations
Single runs (no confidence intervals), rare classes with about 30 validation instances, rectangular masks, two image resolutions (640x640 and 1615x840) mixed in the dataset, hyper-parameters chosen on the validation split, and the crop classifiers were trained on annotation crops whereas detections are noisier.

## Team
*Fill in: who did what (data, models, evaluation, demo, report) and the Git history should show it.*

## References
Ultralytics YOLO; Oquab et al., DINOv2 (2023); Chen et al., SimCLR (ICML 2020); Ronneberger et al., U-Net (2015); Bengio et al., Curriculum learning (ICML 2009); Hamamci et al., DENTEX (2023, arXiv:2305.19112).
