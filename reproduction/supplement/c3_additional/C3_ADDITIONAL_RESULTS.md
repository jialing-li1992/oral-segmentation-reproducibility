# Exploratory transfer results

Of 24 planned cells, eight were split-11 replays and 16 were additional evaluations, eight within and eight across datasets. All used new FP32 inference with validation-selected archived weights. Twelve source checkpoints were loaded, including eight for the two additional splits. No new fits and no direct reuse of archived metrics in the comparisons. The main historical 60 evaluations remain separate.

Across 2,224 image evaluations, 84 predictions were empty, 166 had zero Dice and 2,140 contributed to each boundary measure. The Dice contrast is transferred minus within-dataset performance. Within-dataset and transfer Dice are fractions. Differences and their 95% limits are in percentage points. Empty counts are within then transfer. The denominator for failures is images. SMART-OM inferential units are patients.

| Model | Target | Split | Units / images | Within Dice | Transfer Dice | Difference (95% interval) | Empty |
|---|---|---:|---:|---:|---:|---:|---:|
| U-Net | SMART-OM | 11 | 16 / 26 | 0.6185 | 0.0153 | -60.32 (-68.87, -49.28) | 0 / 13 |
| U-Net | SMART-OM | 23 | 16 / 26 | 0.5629 | 0.0634 | -49.95 (-61.59, -38.19) | 1 / 12 |
| U-Net | SMART-OM | 37 | 16 / 26 | 0.5301 | 0.0447 | -48.54 (-60.09, -35.59) | 0 / 14 |
| U-Net | OralTriD | 11 | 160 / 160 | 0.5091 | 0.2374 | -27.17 (-31.39, -22.83) | 8 / 0 |
| U-Net | OralTriD | 23 | 159 / 159 | 0.4937 | 0.2508 | -24.29 (-29.00, -19.55) | 16 / 8 |
| U-Net | OralTriD | 37 | 159 / 159 | 0.5189 | 0.2411 | -27.77 (-31.90, -23.84) | 10 / 0 |
| SegFormer MiT-B0 | SMART-OM | 11 | 16 / 26 | 0.5470 | 0.1260 | -42.10 (-53.08, -30.55) | 0 / 0 |
| SegFormer MiT-B0 | SMART-OM | 23 | 16 / 26 | 0.6375 | 0.2415 | -39.60 (-51.53, -27.34) | 0 / 0 |
| SegFormer MiT-B0 | SMART-OM | 37 | 16 / 26 | 0.5494 | 0.3021 | -24.72 (-39.51, -8.48) | 0 / 0 |
| SegFormer MiT-B0 | OralTriD | 11 | 160 / 160 | 0.4307 | 0.1896 | -24.11 (-27.09, -21.08) | 0 / 0 |
| SegFormer MiT-B0 | OralTriD | 23 | 159 / 159 | 0.4345 | 0.2404 | -19.41 (-22.57, -16.28) | 2 / 0 |
| SegFormer MiT-B0 | OralTriD | 37 | 159 / 159 | 0.4216 | 0.1619 | -25.97 (-29.03, -22.85) | 0 / 0 |

All 12 Dice differences were negative. Split-dependent magnitude was most apparent for SegFormer on SMART-OM. The spread was 17.38 points. No intervals were pooled. All 96 paired contrasts retained 5,000 finite bootstrap replicates.

## Changes in the sign of other measures

The following differences changed sign. Values are percentage points for splits 11, 23 and 37. Precision excludes empty predictions and therefore compares different finite subsets.

- U-Net, SMART-OM, precision -17.94, -9.99, +6.37.
- U-Net, OralTriD, recall -0.72, +15.60, +17.89.
- SegFormer MiT-B0, SMART-OM, precision -7.36, +0.59, +16.21.
