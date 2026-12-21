# Supplemental SegFormer source comparisons

This directory contains aggregate output from the exploratory source-training and empty-reference sensitivity analysis. The analysis combines 15 newly fitted scratch models with three existing B-D scratch controls for the replacement contrast only. The original ImageNet initialization analysis remains separate. The released source category name is used as an eligibility label. Clinical equivalence between the two datasets has not been established.

## Files

- EXPLORATORY_PROTOCOL.md gives the scope fixed before these fits. EXTENSION_REPORT.md summarizes all comparisons with both checkpoints.
- EXTENSION_DICE_BEST.csv uses the earliest highest source-validation Dice. EXTENSION_DICE_FINAL.csv uses update 6,000. Each table has ten comparisons, with one row per seed (101, 202, 303) and one pooled row per comparison.
- EXTENSION_FIT_SUMMARY.csv reports the training sample counts, altered record slots, budgets and validation selection for the 15 new runs. Unknown patient counts remain explicit.
- EXTENSION_CHECKS.json records aggregate verification counts, tolerances and discrepancies. No case identifiers or model files are required for the offline checks.
- SOURCE_SHA256SUMS.txt covers the distributed files in this directory except the checksum list itself.

## Reading estimates

LABEL_MINUS_MIX compares restricted-source training with a mixed sample from the same source matched on image count. The main descriptive comparison concerns transfer to the named label subset. REPLACE_MINUS_ORIGINAL compares replacement of the one empty training reference with the original B-D condition on each complete target. The primary target for this question is OralTriD.

The subset column identifies the evaluation population. FULL includes all 26 fixed SMART-OM photographs from 16 patients or 160 OralTriD images. LABEL uses 21 SMART-OM photographs from 15 patients or 57 OralTriD images. The source and target match for within-dataset evaluation and differ for transfer. Count columns refer to the sampled target, with patients as the SMART-OM unit and distinct images as the OralTriD unit.

Control and intervention Dice values and their limits are percentages. The difference is intervention minus control, in percentage points. The columns lo95 and hi95 give the paired 95% percentile interval for this difference. We shared 5,000 resamples across conditions on each target subset. Within-patient photographs were averaged before averaging the three seeds within each unit. Units then received equal weight. Intervals represent case-sampling uncertainty conditional on these fits. Sample standard deviations across seeds appear only in pooled rows. The estimates do not account for unobserved clustering in OralTriD.

## Offline verification

Run `python -B check_source.py` in this directory with Python 3.12. This independent standard-library program checks the frozen design, condition and unit counts, arithmetic, pooled seed means, seed standard deviations, interval ordering and recorded tolerances. No clinical records, network access or GPU are needed. These summaries cannot recreate the paired resampling distribution. Additional file 4, extensions/source, documents the controlled case-score and saved-mask replay paths.
