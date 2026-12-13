# Notebook 04 - Groups, router and experts: result analysis

**Question.** Does a hierarchy (first predict a group of confusable classes, then use an expert inside the group) beat a single flat classifier on the 15 evaluable lesion classes?

**Setup.** Groups are built by hierarchical clustering of the out-of-fold (OOF) confusion matrix on the train crops. A router predicts the group, one Random Forest expert per group predicts the class. Validation crops, seed 42.

## Results

| model | accuracy | balanced acc. | macro-F1 | weighted-F1 |
|---|---|---|---|---|
| majority class | 0.080 | 0.067 | 0.010 | 0.012 |
| flat RF | 0.787 | 0.724 | 0.696 | 0.791 |
| hierarchy, hard routing (RF) | 0.741 | 0.701 | 0.650 | 0.754 |
| hierarchy, soft routing (RF) | 0.794 | 0.716 | 0.684 | 0.798 |
| oracle router, experts only (RF) | 0.841 | 0.740 | 0.714 | 0.845 |
| [02] SVM (all + geom, C=10) | 0.832 | 0.803 | 0.747 | 0.841 |

Figures: `figures/grouping.png` (dendrogram and OOF confusion ordered by group), `figures/router_confusion.png` (router on validation). Other files: `groups.json`, `per_class_f1_04.csv`, `run_info_04.json`.

## Groups found (5 groups, average linkage on OOF confusion, 5 folds grouped by source image)

| group | classes |
|---|---|
| G0 | Bone Loss, Wire |
| G1 | Crown, Filling |
| G2 | Caries, Implant, Missing teeth, Periapical lesion, Root Canal Treatment, Root Piece, Impacted tooth, Post-core, Primary teeth |
| G3 | Maxillary sinus |
| G4 | Mandibular Canal |

Two of the five groups are single classes and G2 holds 9 of the 15 classes, so the hierarchy only really separates "G0, G1, G2" and most of the difficulty stays inside one big expert.

## Router accuracy on validation (7755 crops)

| true group | crops | correctly routed | main error |
|---|---|---|---|
| G0 | 449 | 361 (80 %) | 87 sent to G2 |
| G1 | 3439 | 2717 (79 %) | 717 sent to G2 |
| G2 | 3772 | 3749 (99 %) | - |
| G3 | 41 | 41 (100 %) | - |
| G4 | 54 | 54 (100 %) | - |

Overall router accuracy is 89.3 % (6922/7755). Of the 833 routing errors, 717 (86 %) are Crown/Filling crops sent to the big G2 group.

## Analysis

1. **The hierarchy does not beat the flat model.** Hard routing loses 0.046 macro-F1 (0.650 vs 0.696): a wrong group decision cannot be corrected by the expert. Soft routing recovers most of it (0.684) and has the best weighted-F1/accuracy of the RF variants, but its macro-F1 is still 0.012 below the flat RF.
2. **The ceiling of the idea is low.** Even a perfect router (oracle) only reaches 0.714, i.e. +0.018 over the flat RF. So the hierarchy cannot give a large gain, whatever the router quality.
3. **A better base model matters more than the structure.** The SVM of notebook 02 (0.747) is above every RF-based variant, including the oracle, and has much better balanced accuracy (0.803 vs 0.724): it helps rare classes more.
4. **What the grouping shows.** Maxillary sinus and Mandibular Canal are isolated (no confusion at all). The remaining confusions are limited: Crown <-> Filling, Bone Loss <-> Wire, Post-core <-> Root Canal Treatment, and Primary teeth <-> Root Piece / Impacted tooth. The dendrogram merges are at distances of 0.85 to 1.0, so the classes are only weakly confusable and there is little clear group structure to exploit, which explains point 2.
5. **Where hard routing loses.** The router is the bottleneck: Crown/Filling (the two most frequent classes) are sent to G2 in about 21 % of cases, where no expert can recover them. Filling drops from 0.861 (flat) to 0.790 (hard routing).
6. **Soft routing: gains and losses are on different classes.** It improves Root Canal Treatment (+0.032), Root Piece (+0.023), Caries (+0.020), Bone Loss (+0.020), but loses on the three smallest classes: Post-core (-0.123), Primary teeth (-0.097), Wire (-0.039). These classes have only 31 to 33 validation crops, so one or two crops move their F1 a lot, yet they alone explain the net macro-F1 loss (-0.012).
7. Everything above the majority baseline (0.010) confirms the crops carry real signal.

## Limits
- Single run, seed 42, validation only; differences of 0.01 are within noise.
- Groups are learned from train OOF confusion, with a threshold chosen by us.
- RF comparisons are fair with each other; the SVM comparison mixes a different model family.
- Per-class F1 of the three smallest classes rests on about 30 crops each.
- README says RF = 0.692 while this run gives 0.696: update one of them so both match.

## Conclusion for the report
A group/router/expert hierarchy gives **no benefit** here: routing errors cost more than the easier expert problems bring. Improving the base classifier (SVM, embeddings, ensembles) is the better lever. Negative result kept.
