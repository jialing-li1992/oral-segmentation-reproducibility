# Input and output dictionary

UTF-8 CSV files have headers. Historical estimates retain the native units until display. Blank or NA values denote unavailable quantities. Keep zero values.

| Restricted file | Unit and fields |
|---|---|
| historical.csv | One unique image per fit and target. `contribution` is C1, C2 or C3. `protocol_or_direction` identifies the arm or source→target direction. `model`, `split_seed` and `training_seed` identify the fit. `case_rank` and `image_rank` are sorted ordinals within study, split and target. The former is shared by a SMART-OM patient's images. OralTriD uses one unit per unique image. `aggregation_unit` identifies the unit. Columns Dice, IoU, Precision, Recall, ASSD_pixels, HD95_pixels, ASSD_normalized, HD95_normalized, empty_prediction_failure preserve per-image observations. For C2 on splits 23/37 the D2.1 common-reference scores replace the earlier values. |
| alternates.csv | Historical C2 split 11. `model,protocol,training_seed,case_rank` identify unchanged predictions. `reference_Dice,reference_IoU,alternate_Dice,alternate_IoU` permit reference sensitivity analysis. Each of 16 identities has one alternative. |
| original_means.csv | Historical split-23/37 model × protocol × split means before common-reference rescoring. Only for measuring the change introduced by the correction. |
| controlled.csv | One independent score per `experiment,checkpoint,model,seed,arm,case_rank,version`. Experiments C1, C2_A and C2_B use best or final weights. Arm is control or exposure. `registered` indicates the prespecified targeted subset. `version` is canonical or alternate. Scores are dice, iou, empty_failure, assd, hd95, assd_normalized, hd95_normalized, precision, recall. One image per unit. C2-C uses C2_A alternate and canonical rows with the same prediction. The six original exports have a different schema documented in `supplement/method_code/README.md`. |
| C3 split extension | Additional scores distinguish split seed from training seed. The local ordinal export preserves paired unit order within split and target. Use the separate `c3_additional/` analysis. |

Order is part of this finite-sample replay. Replacing a key with a differently sorted token can change a finite bootstrap realization. Ordinals permit linkage within scope and may be matched to source ordering. They do not establish anonymity. Do not pool overlapping splits. The score-only candidate omits filenames, original identifiers, individual hashes, clinical attributes, masks and weights. It cannot independently authenticate the original prediction-to-reference bindings.

## Measurement and denominators

Dice and IoU are proportions. Precision and recall are proportions of predicted and reference foreground pixels respectively. The original threshold is ≥0.5. ASSD is a symmetric boundary distance in original image pixels. HD95 uses the maximum of the two directional 95th percentiles. Normalized distances divide by the original image diagonal and have no physical units. A nonempty reference and empty prediction count as a failure, with Dice and IoU zero. Zero Dice also includes disjoint nonempty masks. Precision and distance estimates exclude undefined values where appropriate. Image-run, patient-run, seed-averaged unit and valid-pair denominators answer different questions.

Raw differences are second minus first. For proportions, multiply by 100 to express percentage points. Fixed-target C3 uses cross-source minus within-source on that target. Same-source C3 changes the target and has independent target resampling. Validation-selected and final checkpoints have separate estimates. Training-seed SD is a sample SD across three fits. The controlled 98.75% intervals apply to exactly four comparisons.

The replay writes newly computed fields and identifies the numeric columns compared and their maximum errors in comparison.json. Table S4 is checked against reconstructed manifests. Table S15 is interpretive text. Design inputs for Table 10 are aggregate matching and partition summaries. Tables 11–17 use statistical estimates before display rounding.

## V2.4 extension

See [the private schema and estimands](pretraining/README.md#replay-from-approved-scores-only). All tables under pretraining/aggregate are at model, run or condition level. Individual weights and patient or image results are excluded.
