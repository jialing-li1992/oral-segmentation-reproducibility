# Controlled segmentation comparisons

This folder contains the original analysis program and a separate aggregate-table checker. It contains no individual scores, images, masks, training weights or patient identifiers.

## Verify the aggregate tables without individual data

The checker uses the Python standard library. Run it from this folder, giving the directory that contains the four Controlled S1–S4 CSV files. For example, when those tables are in the adjacent `controlled` folder, run

```sh
python check_tables.py --tables ../controlled
```

It checks the four primary comparisons, interval scales, effects against arm means, seed standard deviations, valid denominators, shared controls, the decomposition of the 160 targets into 16 and 144, and the paired reference contrasts. Independent verification of individual masks or bootstrap quantiles requires the restricted source files. Aggregate consistency alone cannot establish their correctness.

## Recompute the frozen analyses with authorized local score exports

The program `analyze_r2.py` is the unmodified estimator used in the study. Its SHA-256 digest is `6f13d6ef70e6ab406bb3efed7cb1eea3e55b3eaf3ab3d3a50079fef67e6418a8`. The recorded environment used Python 3.12.16 and NumPy 2.5.5. The program reads locally held CSV files and writes new aggregate results. It performs no network requests.

The input is one record per arm × model × seed × image × reference version. Each command uses a single checkpoint. Headers are case-sensitive. Extra columns are ignored. These fields are required.

| Fields | Definition |
|---|---|
| experiment, split | C1, C2_A or C2_B and the split label primary |
| model, seed, checkpoint, arm | unet or segformer_mit_b0, 101 / 202 / 303, best or final, control or exposure |
| image_id, unit_id | Stable private pairing keys. The unit is a patient for C1 or the same key as the image for C2. Keep the original sort order of the keys when reproducing finite bootstrap draws. |
| exposed | Prespecified target indicator 0 or 1, identical across arms. All C1 patients and the 16 selected C2-A images are flagged. The flag is zero throughout C2-B. |
| reference_version | canonical, or alternate followed by a colon and the registered mask digest for the 16 C2-A images. Alternate rows use the same prediction as their canonical row. |
| prediction_sha256, reference_sha256 | Lowercase 64-digit hexadecimal SHA-256 digests of the stored prediction file and of the original-resolution binary reference array |
| dice, iou | Original-resolution foreground overlap in [0, 1] |
| assd, hd95, assd_normalized, hd95_normalized | Distances in pixels and as fractions of the original image diagonal. Leave all four fields blank for empty predictions. |
| empty_prediction, reference_empty | Binary indicators. A positive reference and empty prediction yield Dice and IoU of zero. All references here are positive. |

For authorized local use, the following relative paths illustrate the score-file layout. Each output directory must be new. Combining the three final-checkpoint experiments in one invocation is equivalent to running the original C2-A and subsequently completed C1 and C2-B analyses separately because each cohort has its own deterministic resampling stream.

```sh
python analyze_r2.py --mode formal --checkpoint best --scores scores/C1_best.csv --scores scores/C2_A_best.csv --scores scores/C2_B_best.csv --out results/best
python analyze_r2.py --mode formal --checkpoint final --scores scores/C1_final.csv --scores scores/C2_A_final.csv --scores scores/C2_B_final.csv --out results/final
python check_tables.py --tables ../controlled --formal-dir results/best --formal-dir results/final
```

Each estimator run produces `effects.csv`, `seed_effects.csv` and `analysis_metadata.json`. The optional formal comparison checks all archived fields on the 220 effect rows and 660 seed rows. Raw effects and limits use fractions for overlap and empty prediction, pixels for raw distances and fractions of the diagonal for normalized distances. The supplied tables also express proportion differences in percentage points.

## Interpretation of supplementary rows

Each fitted arm and reference is held fixed while sampling the same patients or images with replacement across paired observations. The estimator uses 5,000 samples with PCG64 seed 20260927. Only four validation-selected Dice comparisons receive family-adjusted 98.75% limits. The registered C2-A cohort is the primary C2-A target.

The estimator outputs both within-arm changes under alternate scoring and their difference. Additional rows labeled supplementary in Controlled S1 and S2 present the arm contrast under the alternate reference and precision and recall computed from saved masks. Those rows are outside the frozen program's export. To reconstruct them locally, use true-positive pixels divided by positive predictions for precision and by positive reference pixels for recall. Precision is undefined for an empty prediction. For every paired metric, restrict each image and training seed to jointly defined values, average the paired seed values within each unit, then average the defined unit means. For alternate arm effects, keep the 16 eligible identities and switch both arms to alternate scoring. Apply the same paired sampling rule for descriptive 95% limits. Controlled S3 separately shows each arm on its own defined set, and S4 reports the corresponding counts.

These checks do not address the unavailable patient and lesion mapping in OralTriD, validate clinical diagnoses or establish permission for a new use of the underlying data.
