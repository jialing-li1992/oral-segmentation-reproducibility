# Source composition and replacement of an empty training reference

This post hoc analysis used 15 new SegFormer MiT-B0 fits from random initialization. It retained split 11, the original validation and test populations, all 6,000 updates per fit, and the V2.4 normalization and MPS FP32 settings. We used the same three seeds (101, 202 and 303) in every arm. Each checkpoint analysis comprises 30 new evaluations. Only the replacement comparison reuses the three earlier B-D scratch controls, evaluated on both targets.

The label comparison matched image counts within each source. Both groups excluded empty references and training photographs flagged against held-out images. SMART-OM contributed 60 images in each arm, from 28 patients in the restricted arm and 49 in the mixed arm. OralTriD contributed 154 images per arm. The target subset comprised 21 SMART-OM images from 15 patients with a homogeneous leukoplakia label, including one mixed diagnosis, and 57 OralTriD OLK images. Label overlap does not establish clinical equivalence. The full validation populations remained unchanged.

The replacement comparison retained the original 48,000 training slots. In each affected slot a nonempty image from the same released OralTriD class replaced the record with the line-only reference. The 447 eligible images retained the historical similarity candidates. The contrast combines replacement content and altered sampling frequencies. The control comes from V2.4 B-D training with 448 images, including the empty reference.

A difference is the restricted arm minus its matched mixed arm, or replacement minus the prior control. Absolute Dice is in percent. Differences, paired 95% limits and sample standard deviations (SD) over three seed-specific differences are in percentage points (pp). We averaged within SMART-OM patients, treated each OralTriD image as a unit, averaged seeds within units and weighted units equally. Pointwise percentile intervals used 5,000 paired draws from sorted units with PCG64 seed 20260927. The same draws served all conditions on each target subset. They condition on these fits and do not capture training variability or unknown patient clustering.

## Source-validation selection

The primary checkpoint was the earliest maximum of source validation Dice.

| Comparison | Source | Target | Target set | Images / units | Control (%) | Alternative (%) | Change [95% CI] (pp) | Seed SD |
|---|---|---|---|---:|---:|---:|---:|---:|
| Restriction | OralTriD | SMART-OM | Label | 21 / 15 | 33.12 | 40.95 | 7.83 [1.90, 13.89] | 6.90 |
| Restriction | SMART-OM | SMART-OM | Label | 21 / 15 | 62.69 | 63.43 | 0.74 [−0.66, 2.18] | 2.21 |
| Restriction | SMART-OM | OralTriD | Label | 57 / 57 | 25.90 | 28.02 | 2.12 [1.01, 3.24] | 2.37 |
| Restriction | OralTriD | OralTriD | Label | 57 / 57 | 51.57 | 55.05 | 3.48 [−0.19, 7.32] | 2.88 |
| Restriction | OralTriD | SMART-OM | Full | 26 / 16 | 30.28 | 38.59 | 8.31 [2.56, 13.77] | 6.68 |
| Restriction | SMART-OM | SMART-OM | Full | 26 / 16 | 61.75 | 61.81 | 0.06 [−1.52, 1.64] | 2.21 |
| Restriction | SMART-OM | OralTriD | Full | 160 / 160 | 20.80 | 21.86 | 1.06 [0.43, 1.66] | 1.91 |
| Restriction | OralTriD | OralTriD | Full | 160 / 160 | 36.07 | 34.40 | −1.67 [−3.65, 0.31] | 2.23 |
| Replacement | OralTriD | OralTriD | Full | 160 / 160 | 42.49 | 42.85 | 0.37 [−0.96, 1.77] | 2.55 |
| Replacement | OralTriD | SMART-OM | Full | 26 / 16 | 16.77 | 19.31 | 2.54 [−2.42, 6.50] | 13.13 |

## Final update sensitivity

These estimates used update 6,000 throughout, regardless of validation scores.

| Comparison | Source | Target | Target set | Images / units | Control (%) | Alternative (%) | Change [95% CI] (pp) | Seed SD |
|---|---|---|---|---:|---:|---:|---:|---:|
| Restriction | OralTriD | SMART-OM | Label | 21 / 15 | 17.48 | 20.15 | 2.67 [−3.04, 8.29] | 9.10 |
| Restriction | SMART-OM | SMART-OM | Label | 21 / 15 | 53.08 | 56.04 | 2.97 [−2.27, 7.97] | 7.21 |
| Restriction | SMART-OM | OralTriD | Label | 57 / 57 | 23.08 | 35.39 | 12.30 [8.93, 15.84] | 0.84 |
| Restriction | OralTriD | OralTriD | Label | 57 / 57 | 38.73 | 51.53 | 12.80 [7.92, 18.03] | 13.84 |
| Restriction | OralTriD | SMART-OM | Full | 26 / 16 | 16.54 | 19.20 | 2.66 [−2.77, 8.05] | 7.09 |
| Restriction | SMART-OM | SMART-OM | Full | 26 / 16 | 51.48 | 53.24 | 1.76 [−3.54, 6.94] | 6.12 |
| Restriction | SMART-OM | OralTriD | Full | 160 / 160 | 19.06 | 26.79 | 7.73 [5.94, 9.54] | 1.61 |
| Restriction | OralTriD | OralTriD | Full | 160 / 160 | 26.77 | 29.21 | 2.44 [−0.46, 5.37] | 7.18 |
| Replacement | OralTriD | OralTriD | Full | 160 / 160 | 37.68 | 38.32 | 0.64 [−0.98, 2.19] | 4.65 |
| Replacement | OralTriD | SMART-OM | Full | 26 / 16 | 11.81 | 13.37 | 1.55 [−3.17, 6.41] | 10.98 |

## Reading the primary estimates

- On the SMART-OM label subset, restricting training in OralTriD changed Dice by 7.83 pp (95% CI 1.90 to 13.89).
- On the OralTriD label subset, restricting training in SMART-OM changed Dice by 2.12 pp (95% CI 1.01 to 3.24).
- On the full OralTriD target, replacing the empty training reference changed Dice by 0.37 pp (95% CI −0.96 to 1.77).
- On the full SMART-OM target, replacing the empty training reference changed Dice by 2.54 pp (95% CI −2.42 to 6.50).

The numbers of altered positions were 101 (107 slots), 202 (107 slots), 303 (107 slots). The label-restricted comparisons concern one architecture and one mixed training sample per source. They cannot separate disease composition from patient composition, repeated sampling, acquisition or annotation differences. The replacement results cannot reconstruct what would have happened in the historical CUDA runs. Intervals spanning zero do not establish equivalence.

## Internal verification

All 5,580 new image scores and 1,116 prior control scores were linked by image identity, unit and reference digest. The maximum Dice discrepancy on recomputing the original masks was 1.11e-16 on the 0–1 scale. A second computation using multiplicity weights reproduced 780 aggregate values with a maximum absolute difference of 4.26e-14 pp. The CSV tables provide separate estimates and intervals for each seed.
