# 06 - Reranking YOLO detections with the crop classifier (validation run)

*Executed notebook: `06-rerank` run with `SPLIT = "val"`. The test split is **not** used here; the final test run is separate and is done only once on frozen settings.*

## Idea
YOLO's class decision is mixed with the probabilities of the best crop model (average of the four base learners of notebook 03, on DINOv2 + handcrafted features):

`q = (1 - alpha) * onehot(YOLO class) + alpha * p_crop_corrected`, `p_crop_corrected ~ p_crop * prior^beta`

and each (box, class k) is emitted with score `YOLO confidence * q_k` (top-3 classes, q >= 0.02), followed by per-class NMS. `alpha = 0` is exactly YOLO alone, so both use the same evaluation code. `beta` corrects the balanced class weights used to train the crop models. Only the 24,682 most confident boxes (30.1 per image, confidence >= 0.02, at most 60 per image) out of 138,554 detections (169 per image, confidence >= 0.001) on the 820 validation images are reclassified (24,634 usable crops).

**Evaluator check:** my own box-AP50 code gives 0.276 for YOLO alone on the 29 classes present, against 0.274 reported by Ultralytics (gap below the 0.01 tolerance fixed in advance). On the 15 evaluable classes it gives 0.4582, whereas the mean of Ultralytics' per-class table is 0.4470 (different matching details); numbers from the two evaluators should not be mixed in one table.

## Results (validation, mean box AP50 over the 15 evaluable classes)
| alpha | beta = 0 | beta = 0.5 | beta = 1 |
|---|---|---|---|
| 0 (YOLO alone) | **0.4582** | - | - |
| 0.25 | 0.4564 | **0.4594** | 0.4589 |
| 0.50 | 0.4502 | 0.4549 | 0.4542 |
| 0.75 | 0.4364 | 0.4445 | 0.4386 |
| 1.0 (class from the crop model only) | 0.4076 | 0.4101 | 0.3961 |

Best on validation: alpha 0.25, beta 0.5, clf = average: **0.4594 vs 0.4582 (+0.0012)**. Frozen setting for the single test run: `FROZEN = dict(alpha=0.25, beta=0.5, clf="average")`.

![Per-class AP50](figures/06_per_class_ap.png)

Per class, changes are between -0.010 (Crown) and +0.011 (Mandibular Canal); 7 of the 15 classes improve, 8 do not.

## Analysis
* **The reranking brings nothing measurable** (+0.0012 is far below the noise of a single run), and it **degrades monotonically** when the crop model gets more weight (-0.05 to -0.06 at alpha = 1).
* This happens although the crop classifier is accurate on *annotated* lesions (macro-F1 0.75-0.81 in notebooks 02 and 03). Hypotheses, **not verified in this run**:
  1. the crop classifier never saw background or false-positive boxes, so it assigns a confident lesion class to boxes that are not lesions, which cannot help ranking true against false detections;
  2. the dominant error of the detector is **missed lesions** (recall), which a classifier applied to existing boxes cannot fix: Periapical lesion, Bone Loss and Missing teeth have low recall in notebook 01;
  3. YOLO's own class scores already use the whole-image context, which the 64x64 crop lacks.
* A ceiling analysis (oracle classifier, oracle verifier, localisation recall) was added to the notebook after this run; run it on validation to turn the hypotheses into numbers.

## Limits
* (alpha, beta) chosen on the same validation split used to report the result; the grid is small (13 combinations) so selection bias is limited but real.
* Only box AP50 is reported (masks are unchanged by this procedure).

## Files produced
`summary_val.json`, `grid_alpha_beta_average.csv`, `per_class_ap_val.csv`, figure.
