# Notebook 09 - Curriculum learning: result analysis

**Question.** Does the order in which the lesion crops are shown (easy -> hard, rare classes later) improve a fine-tuned ResNet18 compared with standard random training?

**Setup.** ImageNet ResNet18, 15 epochs, same number of gradient steps for every method, 3 seeds, validation macro-F1 at the **last** epoch (no best-epoch selection). Difficulty = 1 - out-of-bag probability of the true class from a Random Forest on handcrafted descriptors.

## Results (mean over 3 seeds)

| method | macro-F1 | std | accuracy | delta vs random |
|---|---|---|---|---|
| random (reference) | 0.8706 | 0.0023 | 0.9203 | 0 |
| easy_to_hard | 0.8479 | 0.0016 | 0.9114 | -0.0228 |
| hard_to_easy (control) | 0.8735 | 0.0058 | 0.9184 | +0.0028 |
| class_curriculum | 0.8532 | 0.0054 | 0.9123 | -0.0175 |

Figure: `figures/curriculum_curves.png`. Per-class table: `per_class_f1_seed0.csv`. Settings: `run_info_09.json`.

## Analysis

1. **No curriculum beats random order.** The best curriculum variant (hard_to_easy, +0.003) is inside its own standard deviation (0.006): that is a tie, not an improvement.
2. **Two curricula are significantly worse.** easy_to_hard (-0.023) and class_curriculum (-0.017) are several standard deviations below random, and the std values are small (0.002 to 0.005), so this gap is probably real, at least for this setup.
3. **The control tells us ordering is not what matters.** If "easy first" were a useful idea, hard_to_easy (the reverse order) should be clearly worse. It is not: it matches random. What hurts easy_to_hard is more likely what the model *does not see* early: with a linear pacing and a cosine learning rate, rare and hard classes only appear when the learning rate is already decaying (hypothesis, not tested here).
4. **Per-class F1 (seed 0 only) points the same way as the hypothesis.** The losses of easy_to_hard are concentrated on the rarest classes (train crops in brackets): Primary teeth 0.557 vs 0.688 for random (157), Post-core 0.470 vs 0.566 (209), Wire 0.709 vs 0.783 (165). Frequent classes barely move (Filling 0.921 vs 0.927, Impacted tooth 0.979 vs 0.984). class_curriculum shows the same pattern (Primary teeth 0.535, Post-core 0.496, Root Piece 0.696 vs 0.756). Caution: these classes have only 31 to 33 validation crops and one seed, so one or two crops change F1 by several points; this is supporting evidence, not proof.
5. **class_curriculum** starts at macro-F1 about 0.16 because 10 of the 15 classes are never seen in the first epochs, then catches up once all classes are available (epoch 9). It ends below random, so delaying whole classes costs more than it brings.
6. **All methods converge** to 0.85-0.87 by epoch 12: curves are nearly flat afterwards, so the choice of schedule only changes the early phase.

## Limits
- The per-class numbers come from seed 0 only; the three rare classes have about 30 validation crops.
- Only 3 seeds: differences smaller than the std are not conclusions.
- Difficulty comes from a Random Forest on handcrafted features, not from the network itself (a model-based difficulty could behave differently).
- One pacing function (linear, 30 % start, full data at 60 % of training); one network; validation split only, the test split was not used.

## Conclusion for the report
Curriculum learning, as implemented here, gives **no gain** over standard training; this negative result is kept. The simplest recipe (random order) is also the best.
