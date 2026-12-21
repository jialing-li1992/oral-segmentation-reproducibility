# C3 split sensitivity tables

Read C3_ADDITIONAL_RESULTS.md with C3_ADDITIONAL_LIMITATIONS.md. S11–S14 in the parent collection address the historical three-seed experiment. These tables describe a common-backend replay on split 11 and additional evaluations on 23 and 37 using only training seed 101. Each direction uses a validation-selected source model. No training was added.

| File or suffix | Unit and interpretation |
|---|---|
| SPLIT_COMPARISON | 12 fixed-target Dice contrasts underlying Figure S2. Within and cross are fractions. The difference equals cross minus within. Empty counts are image counts. |
| FULL_METRICS | 192 rows, one per evaluation and metric. Scores are means over available units. Finite images and finite analysis units are distinct denominators. |
| FIXED_TARGET_EFFECTS | 96 paired differences. The suffix pp denotes percentage points for Dice, IoU, precision and recall. Blank percentage-point fields on distances are inapplicable. |
| BOOTSTRAP_RESULTS | Frequencies are paired within target. The 95% limits are in native units. The finite draw count describes the paired difference. 5,000 draws do not measure generalization across new training samples. |
| FAILURE_COUNTS | 24 cells. Image empty rates are fractions. Zero Dice includes nonempty predictions with no overlap. The two distances and precision use only images with defined values. |
| DIRECTION_STABILITY | Four descriptive Dice ranges in percentage points. Reversals are measured against the sign of the corresponding replay on split 11. |
| BASELINE_REPLAY | Eight pairs of original CUDA and new MPS evaluation means. Differences are raw fractions, with a per-cell maximum absolute single-image Dice difference and a mean pixel disagreement fraction. |
| SOURCE_FITS and RUN_REGISTRY | Source validation-selected update and evaluation status. The failure count refers to execution errors. An empty prediction is a scored outcome. |
| TARGET_COUNTS, TARGET_COHORTS, ELIGIBILITY_AND_EXCLUSIONS | SMART-OM OPMD test after the class filter and OralTriD unique test identities. Counts refer to the frozen parent test split. |
| REFERENCE_SELECTION_AUDIT, OVERLAP_AUDIT, BETWEEN_SPLIT_OVERLAP | Counts of bound reference masks, exact images, identical reference arrays, recorded near candidates and shared identities. Unknown patient linkage remains unknown. |
| INDEPENDENT_VERIFICATION and DISCREPANCY_LOG | Project-internal recomputation from predictions. An empty discrepancy log contains headers only. |
| Protocol, matrix and fingerprint | Post-review design and file-level checksums from before the new comparisons. The fingerprint refers to the archived inputs and programs. It contains no per-image or per-patient digests. |

For SMART-OM the analysis unit is the patient after averaging the defined image scores. For OralTriD it is a unique photograph. All overlaps are dimensionless. ASSD and HD95 are in original pixels. Their normalized forms are fractions of the original image diagonal. No physical units are available. Pointwise limits condition on the fitted models, split and available case mix.

From the root of Additional file 2 run the following with Python 3.12. Both commands work without clinical records.

~~~sh
python method_code/check_extension.py c3_additional
python method_code/check_c3_v2.py . --self-test --out ../historical-audit
~~~

To recompute from approved records, follow c3_additional/README.md in Additional file 4.
