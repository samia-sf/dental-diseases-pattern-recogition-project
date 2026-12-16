# Notebook 04b - How many groups? Router + experts, sweep of the number of groups: result analysis

**Question.** Notebook 04 fixed 5 groups. If we group the 15 evaluable classes by their out-of-fold confusions and classify in two steps (router -> one expert per group), is there a number of groups (2, 3, 5, 8, 12) for which this hierarchy beats the flat classifier? Where do the errors go (router or experts), and which classes gain or lose?

**Setup.** Handcrafted descriptors of notebook 02 (1872 features: HOG, LBP, GLCM, statistics, box geometry), Random Forest (300 trees, `balanced_subsample`) for the flat model, the router and every expert; 11 021 train crops, 7 755 val crops, 15 classes. The groups come from the dendrogram of the symmetrised out-of-fold confusion of the train crops (5 folds grouped by source image, average linkage); the dendrogram is computed once and cut at 2, 3, 5, 8 and 12 groups. Three decision rules: **hard** routing (expert of the predicted group), **soft** routing (group probability x expert probability), **oracle** (true group given, an upper bound, not a real model). Single run (seed 42), test split not used. Intervals = 95 % paired bootstrap (100 resamples) over the val **source images**.

## Results (validation)

Flat Random Forest: macro-F1 **0.696** [0.657, 0.725], accuracy 0.787, balanced accuracy 0.724, fit 76 s. Majority-class reference: macro-F1 0.010.

| groups | router acc | hard macro-F1 | soft macro-F1 | oracle macro-F1 | soft accuracy | fit time (s) |
|---|---|---|---|---|---|---|
| flat | - | - | 0.696 | - | 0.787 | 76 |
| 2 | 1.000 | 0.694 | 0.695 | 0.695 | 0.790 | 97 |
| 3 | 1.000 | 0.689 | 0.691 | 0.691 | 0.791 | 97 |
| 5 | 0.891 | 0.648 | 0.683 | 0.714 | 0.794 | 120 |
| 8 | 0.864 | 0.692 | 0.692 | 0.814 | 0.794 | 108 |
| 12 | 0.846 | 0.696 | 0.671 | 0.888 | 0.788 | 84 |

Paired bootstrap of the difference with the flat model (macro-F1, 95 % interval):

| groups | hard - flat | soft - flat |
|---|---|---|
| 2 | -0.002 [-0.009, +0.010] | -0.001 [-0.008, +0.010] |
| 3 | -0.007 [-0.018, +0.003] | -0.005 [-0.015, +0.005] |
| 5 | **-0.048 [-0.069, -0.029]** | -0.012 [-0.024, +0.002] |
| 8 | -0.004 [-0.015, +0.007] | -0.004 [-0.012, +0.008] |
| 12 | +0.000 [-0.008, +0.009] | **-0.025 [-0.036, -0.007]** |

Where the val errors come from (hard routing; the flat model makes 1 650 errors):

| groups | wrong group (router) | right group, wrong class (expert) | total | fixed vs flat | introduced vs flat |
|---|---|---|---|---|---|
| 2 | 1 | 1 630 | 1 631 | 171 | 152 |
| 3 | 3 | 1 621 | 1 624 | 181 | 155 |
| 5 | 843 | 1 170 | 2 013 | 222 | 585 |
| 8 | 1 057 | 587 | 1 644 | 240 | 234 |
| 12 | 1 193 | 405 | 1 598 | 235 | 183 |

Figures: `figures/dendrogram_cuts.png`, `sweep_metrics.png`, `sweep_errors.png`, `sweep_cost_shape.png`, `sweep_groups_and_per_class.png`. Files: `groups_per_cut.json`, `sweep_table.csv`, `sweep_router_and_errors.csv`, `sweep_per_class_delta_f1_soft.csv`, `sweep_bootstrap.csv`, `val_probas_04b.npz`, `hierarchy_sweep_models.joblib`, `run_info_04b.json`.

## Analysis

1. **No number of groups beats the flat model.** The best cut on val is 2 groups (soft macro-F1 0.695 vs 0.696 flat), and its paired interval [-0.008, +0.010] contains 0. For every other configuration the point estimate is below the flat model (12 groups with hard routing is level with it, +0.000), and for two of them (5 groups hard, 12 groups soft) the interval excludes 0 on the negative side. Choosing the best cut on val would be optimistic, but here even the best one is not better than flat.
2. **The 2- and 3-group cuts are the flat model in disguise.** They only isolate Mandibular Canal (and Maxillary sinus at 3 groups), two classes that the flat model already classifies with F1 = 1.000; the router is perfect (0.9999 and 0.9996) and the remaining 13-class expert is just another Random Forest on almost the same data. The result is also a **noise floor**: between two near-identical forests, 171 val crops are fixed and 152 are broken at 2 groups (about 2 % of val in each direction). Net gains of a few dozen crops at the finer cuts (+6 at 8 groups, +52 at 12 groups, hard routing) are therefore within what a re-seeded forest can do.
3. **The errors move from the experts to the router, they do not disappear.** Expert errors fall from 1 630 (2 groups) to 405 (12 groups), but wrong-group errors rise from 1 to 1 193, so the total stays around 1 600 to 1 650 (flat: 1 650). Finer groups make each expert's task easier (oracle accuracy 0.790 -> 0.841 -> 0.912 -> 0.944) while the router, which is almost a flat classifier again, pays the difference. The router accuracy falls from 1.000 to 0.891 exactly when the cut goes from 3 to 5 groups, i.e. when the groups Crown + Filling and Bone Loss + Wire appear.
4. **5 groups is the worst cut with hard routing.** 843 crops go to the wrong group, 585 crops are broken against 222 fixed, and macro-F1 drops by 0.048 (the only clearly negative hard result). Soft routing recovers most of it (0.683) because an expert that is confident can overrule a doubtful router. The outputs do not say which group the router misses (its confusion matrix is not printed). A plausible cause, not verified here, is that classes which were never confused (distance 1, tied in the dendrogram) are merged by the tie handling rather than by visual similarity (for example Bone Loss + Wire), which gives a group the router cannot recognise.
5. **The oracle is not an upper bound on what a hierarchy can reach at fine cuts.** At 12 groups, 9 of the 12 groups contain a single class (`singletons` = 9), so knowing the true group already gives the class for 9 classes: the oracle macro-F1 of 0.888 mostly measures that leak. Only three groups (Crown + Filling, Root Canal Treatment + Post-core, Root Piece + Primary teeth) are real expert tasks. The same holds, less strongly, at 8 groups (3 singletons).
6. **Per-class effects are small, and the losses fall on the rarest classes.** Gains of soft routing never exceed +0.041 F1 (Periapical lesion at 8 groups); Root Canal Treatment gains +0.025 to +0.032 for 2 to 8 groups and Caries +0.016 to +0.018 at 5 and 8 groups. Losses are larger and concentrated on classes with about 30 val crops: Post-core (33 crops) -0.033, -0.123, -0.077 and -0.276 for 3, 5, 8 and 12 groups; Primary teeth (31 crops) -0.037 to -0.097 from 3 groups on; Wire (32 crops) -0.015 to -0.039. Mandibular Canal and Maxillary sinus stay at F1 = 1.000 (flat) with changes of 0 or -0.012. Macro-F1 gives each class the same weight, so a few crops of these three classes decide the verdict: soft accuracy is slightly above flat (0.788 to 0.794 vs 0.787, i.e. about +0.001 to +0.007, not tested by bootstrap) while soft macro-F1 is slightly below.
7. **Soft routing is not systematically better than hard routing.** It is better at 5 groups (0.683 vs 0.648), equal at 2 and 8 groups, and worse at 12 groups (0.671 vs 0.696). The drop at 12 groups goes with the Post-core collapse (-0.276 F1); a likely reason (not checked, the per-class table is only computed for soft routing) is that the small group probability of the router multiplies the expert probability of a rare class inside a two-class group.
8. **The hierarchy costs more and gains nothing.** Training from scratch takes 84 to 120 s against 76 s for the flat model (1.1 to 1.6 times, Kaggle CPU, indicative only), and prediction needs the router plus the experts. With no measurable gain in macro-F1, the extra complexity is not justified.
9. **Comparison with the other notebooks (same 15 classes, validation, indicative only).** The flat Random Forest on descriptors (0.696) is below the SVM (0.747), the DINOv2-S probe (0.753) and XGBoost (0.783) of the README, and far below the SimCLR probe of notebook 08 (0.824). Changing the decision structure does not close that gap; changing the features or the classifier does.

## Limits
- One run (seed 42), one classifier family (Random Forest), one feature set (descriptors); `embedding:DINOv2-S` or `ResNet50` features were not tried, and an SVM was not used (too slow for a sweep).
- The bootstrap resamples the val images only (100 resamples, so the interval ends are coarse); it does not measure the variability of the forests. The 2-group run suggests that this variability is of the order of 150 crops flipped in each direction.
- The per-class deltas have no interval and rest on about 30 val crops for the rarest classes; treat them as indications.
- Only macro-F1 is tested by bootstrap; the small accuracy differences (about +0.001 to +0.007) are not.
- The oracle is leaky when groups are single classes (point 5), and the router's own confusion is not printed, so the cause of the router errors at 5 groups is a hypothesis.
- The 5-group cut is the cut of notebook 04 only up to the tie handling of `cut_tree` versus `fcluster`; the outputs of notebook 04 were not attached, so the two were not compared.
- Val is used both to compare cuts and to report them; the test split is untouched (`test_used: false`).

## Conclusion for the report
Splitting the 15 classes into 2 to 12 groups with a router and one Random Forest expert per group does not improve on the flat Random Forest (macro-F1 0.696): 2 and 3 groups are equivalent to flat, 5 groups is clearly worse with hard routing, 8 groups is equal, and 12 groups is equal with hard routing and worse with soft routing. The hierarchy moves errors from the experts to the router without removing them, and its losses fall on the rarest classes. It is a negative result, kept with its limits (single seed, descriptors only, router errors not analysed); the flat model is kept.
