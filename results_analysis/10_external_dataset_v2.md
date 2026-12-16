# Notebook 10 - External dataset (DENTEX): zero-shot transfer, fine-tuning and forgetting: result analysis

**Question.** (1) Does our final YOLO model transfer to another panoramic dataset (DENTEX) without any training on it? (2) Does a short fine-tuning on DENTEX help there? (3) What does that fine-tuning cost on our own validation split (forgetting), and does replaying part of our own training images remove that cost?

**Setup.** Model: our final YOLOv8n-seg (`final_960`, inference at 960 px). DENTEX: the 705 public training images (Zenodo 7812323), of which 678 have at least one mapped finding; only **3 classes overlap** with ours (Caries, which also takes DENTEX "Deep Caries"; Periapical lesion; Impacted tooth). Mapped annotations: Caries 2 767, Impacted tooth 604, Periapical lesion 158. Random split by image (DENTEX gives no patient id): **599 images for fine-tuning, 106 for the hold-out** (399 Caries, 29 Periapical lesion, 78 Impacted tooth boxes). Fine-tuning: 10 epochs, first 10 layers frozen, AdamW, lr0 3e-4, batch 8, last checkpoint evaluated (nothing selected on the hold-out). Two variants: `dx_only` (599 DENTEX images; the 28 classes DENTEX does not label count as background) and `dx_plus_replay` (the same + 1 000 random images of our train split with their full labels). Metric: box AP50 (same evaluator as notebook 06, per image), mean over the 3 shared classes on the hold-out and over the 15 evaluable classes on **our val (820 images)**. Intervals: paired bootstrap (300 resamples) over hold-out images. Single run (seed 42), our test split not used.

**Checks passed.** The evaluator reproduces notebook 06 on our val (mean AP50 over 15 classes 0.4581 vs 0.4582). Converted DENTEX polygons all match the image sizes (0 mismatches). Near-duplicate check: **0 of 705** DENTEX images have a twin in our dataset (threshold 0.957 calibrated on our val vs train, whose best-correlation percentiles 50/90/99/max are 0.872/0.911/0.934/0.947; DENTEX percentiles 50/75/90/99 are 0.714/0.781/0.820/0.861), so the "no duplicates" rows are identical to the "all" rows.

## Results

DENTEX hold-out (106 images), box AP50:

| class | zero-shot | fine-tuned `dx_only` | fine-tuned `dx_plus_replay` |
|---|---|---|---|
| Caries | 0.000 | 0.468 | 0.463 |
| Periapical lesion | 0.000 | 0.404 | 0.365 |
| Impacted tooth | 0.814 | 0.938 | 0.918 |
| **mean (3 shared classes)** | **0.271** [0.228, 0.307] | **0.603** [0.538, 0.689] | **0.582** [0.525, 0.663] |
| difference vs zero-shot | - | +0.335 [+0.266, +0.411] | +0.314 [+0.250, +0.387] |

Our val (820 images), box AP50:

| setting | zero-shot | `dx_only` | `dx_plus_replay` |
|---|---|---|---|
| mean, 15 classes | 0.458 | 0.144 (-0.314) | 0.395 (-0.063) |
| mean, 3 shared classes | 0.472 | 0.297 (-0.174) | 0.366 (-0.106) |

Per class on our val (change vs zero-shot in brackets):

| class | zero-shot | `dx_only` | `dx_plus_replay` |
|---|---|---|---|
| Caries | 0.353 | 0.001 (-0.352) | 0.100 (-0.252) |
| Crown | 0.800 | 0.394 (-0.406) | 0.600 (-0.200) |
| Filling | 0.579 | 0.000 (-0.579) | 0.496 (-0.083) |
| Implant | 0.927 | 0.294 (-0.633) | 0.883 (-0.043) |
| Mandibular Canal | 0.469 | 0.000 (-0.469) | 0.496 (+0.027) |
| Missing teeth | 0.274 | 0.220 (-0.054) | 0.270 (-0.003) |
| Periapical lesion | 0.129 | 0.013 (-0.116) | 0.068 (-0.061) |
| Root Canal Treatment | 0.778 | 0.000 (-0.778) | 0.731 (-0.047) |
| Root Piece | 0.450 | 0.000 (-0.450) | 0.338 (-0.112) |
| Impacted tooth | 0.933 | 0.877 (-0.056) | 0.928 (-0.005) |
| Maxillary sinus | 0.294 | 0.144 (-0.150) | 0.360 (+0.066) |
| Bone Loss | 0.191 | 0.026 (-0.165) | 0.194 (+0.004) |
| Post-core | 0.221 | 0.000 (-0.221) | 0.125 (-0.096) |
| Wire | 0.305 | 0.190 (-0.116) | 0.227 (-0.078) |
| Primary teeth | 0.169 | 0.000 (-0.169) | 0.114 (-0.056) |

Findings per image at confidence >= 0.25 (predicted / annotated):

| class | DENTEX hold-out | our val |
|---|---|---|
| Caries | 1.14 / 3.76 | 0.36 / 0.67 |
| Periapical lesion | 0.09 / 0.27 | 0.06 / 0.23 |
| Impacted tooth | 0.79 / 0.74 | 2.22 / 1.99 |

Fine-tuning time: 165 s (`dx_only`), 350 s (`dx_plus_replay`) on a T4.

Figures: `figures/dentex_label_check.png`, `dentex_overlap.png`, `dentex_summary.png`, `dentex_qualitative.png`. Files: `dentex_results.csv`, `dentex_bootstrap.csv`, `our_val_per_class.csv`, `findings_per_image.csv`, `dentex_overlap.csv`, `summary_dentex.json`.

## Analysis

1. **DENTEX is really external.** No image has a confirmed twin in our dataset, and DENTEX images are less similar to ours than our own val images are to our train images (DENTEX 99th percentile 0.861, below the median 0.872 of the val-vs-train reference). The zero-shot numbers are therefore a genuine transfer test, and the similarity gap also points to a different acquisition source.
2. **Zero-shot transfer works for one class out of three.** Impacted tooth transfers almost fully (AP50 0.814 on DENTEX against 0.933 on our val), while Caries (0.000) and Periapical lesion (0.0001) get nothing. The mean of 0.271 is essentially 0.814 / 3 and hides this split, so the per-class rows are the result, not the mean.
3. **The zero for Caries and Periapical lesion is mostly a labelling-convention effect, not blindness.** On our val the same classes reach 0.353 and 0.129, and the model does predict 1.14 caries per DENTEX image at confidence >= 0.25, yet none of these boxes reaches IoU 0.5 with a DENTEX box. In the qualitative figure (3 hold-out images, the only ones looked at) the DENTEX caries ground truth outlines the **whole tooth**, whereas the zero-shot model draws small boxes on the **lesion** itself. DENTEX is also far denser in caries (3.76 annotated per image against 0.67 on our val). The impacted-tooth boxes (blue) agree between the two datasets. Periapical lesion has a similar density in both sets (0.27 vs 0.23), so its zero is explained by box extent rather than count; this stays a visual impression from 3 images, to be confirmed on more.
4. **Impacted tooth is a real transfer, not a label artefact.** The notebook warns that a gap between predicted and annotated counts would signal a different use of the label. Here the predicted count follows the annotated count in both datasets (0.79 vs 0.74 on DENTEX, 2.22 vs 1.99 on ours), even though DENTEX has about 2.7 times fewer impacted teeth per image than ours. The model adapts its output to the data, which supports 0.814 as genuine transfer.
5. **Fine-tuning on DENTEX helps a lot on the hold-out, and mainly by learning DENTEX's labelling.** The mean AP50 goes from 0.271 to 0.603 (+0.335, interval [+0.266, +0.411]) for `dx_only` and to 0.582 (+0.314, [+0.250, +0.387]) with replay; both intervals exclude 0. Most of the gain is Caries (0.000 -> 0.46) and Periapical lesion (0.000 -> 0.37 to 0.40), the two classes of point 3; Impacted tooth gains +0.104 to +0.124 (no per-class interval). This is consistent with the fine-tuned model drawing tooth-sized caries boxes, and it means that the gain measures adaptation to a new annotation protocol as much as adaptation to a new image domain.
6. **Replay costs little on DENTEX.** `dx_only` (0.603) and `dx_plus_replay` (0.582) differ by 0.021, which is small against the width of each interval (about 0.14 to 0.15). The interval of this paired difference was not computed, so the data do not show that replay hurts the hold-out, only that any cost is small.
7. **Without replay the forgetting is severe.** On our val the mean AP50 falls from 0.458 to 0.144 (-0.314, 69 % of the score). Classes that DENTEX does not label collapse to 0 or close to it (Filling 0.579 -> 0.000, Root Canal Treatment 0.778 -> 0.000, Mandibular Canal 0.469 -> 0.000, Root Piece, Post-core and Primary teeth to 0.000), as expected when they are trained as background. Caries (0.353 -> 0.001) and Periapical lesion (0.129 -> 0.013) also collapse although DENTEX labels them: the DENTEX definition conflicts with ours. Impacted tooth, the one class with matching semantics, barely moves (0.933 -> 0.877).
8. **Replaying 1 000 of our train images (about 10 % of it) removes about 80 % of the forgetting.** The loss on our val goes from -0.314 to -0.063, for twice the fine-tuning time (350 s vs 165 s). Seven of the 15 classes stay within +-0.05 of zero-shot (Implant, Mandibular Canal, Missing teeth, Root Canal Treatment, Impacted tooth, Maxillary sinus, Bone Loss); the two largest gains are +0.066 (Maxillary sinus) and +0.027 (Mandibular Canal). The remaining losses are concentrated on Caries (-0.252), Crown (-0.200), Root Piece (-0.112), Post-core (-0.096), Filling (-0.083) and Wire (-0.078).
9. **Replay keeps the other classes alive but cannot reconcile two definitions of the same class.** With replay the three shared classes still lose 0.106 on our val (against 0.174 without), and Caries is the largest single loss (-0.252). Training on both conventions at once degrades each; no variant improves DENTEX without costing something on our val. Whether Crown's -0.200 comes from the same background effect (DENTEX does not label it) is plausible but not tested.

## Limits
- Single run (seed 42); one learning rate, one number of epochs (10), one replay size (1 000), one freezing depth, last checkpoint only; nano-size model.
- The hold-out has 106 images and only 29 Periapical lesion and 78 Impacted tooth boxes: the per-class APs have no interval and are noisy; only the 3-class mean has one.
- The hold-out is a random image split of DENTEX (no patient id), so images of the same patient may sit on both sides and the fine-tuning gain may be somewhat optimistic.
- The forgetting numbers on our val have no confidence interval; per-class changes below about 0.05 should not be read as an effect.
- The labelling explanation of points 3, 5 and 9 rests on the density table and on 3 qualitative images; it was not measured (for example with a looser IoU threshold or a tooth-box conversion of our lesion boxes).
- AP on Caries and Periapical lesion measures agreement with a different annotation protocol (and Deep Caries is merged into Caries here), so it is not a pure transfer measure; box AP50 only, no segmentation metric.
- Only 3 of our 15 evaluable classes exist in DENTEX, so the external evidence covers a small part of the label set.

## Conclusion for the report
Our final model transfers to DENTEX for the class whose definition matches (Impacted tooth, AP50 0.814) and not for the two whose annotation convention differs (Caries and Periapical lesion, about 0 at IoU 0.5). A short fine-tuning on DENTEX raises the 3-class mean from 0.271 to 0.58 to 0.60 (intervals exclude 0), mainly by learning that convention, but without replay it destroys our own model (mean AP50 on our val 0.458 -> 0.144). Replaying 1 000 of our training images limits the loss to 0.063 at almost no cost on DENTEX, yet the shared classes, Caries above all, still lose. The model fine-tuned on DENTEX is therefore not a replacement for the final model; the main finding is that label conventions, more than image domain, limit transfer between panoramic datasets. Kept with its limits (single seed, 106 hold-out images, random split, no per-class intervals).
