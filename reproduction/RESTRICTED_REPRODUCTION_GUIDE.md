# Controlled-access replay

Use this workflow only in an approved local environment. Work in a private output area that is excluded from synchronization and version control. The candidate contains no real inputs for these commands. Keep raw sources, archive objects and approved backups read-only.

## The minimum score route

Set SCORES to the directory containing the four extracts described in [the dictionary](DATA_DICTIONARY.md). This route uses the historical D2 estimators and the controlled verification grid. It does not require a patient lookup table.

```sh
python -B scripts/recalculate.py --scores "$SCORES" --output "$WORK/tables"
python -B scripts/manuscript_tables.py --input "$WORK/tables" --output "$WORK/display"
```

The first command computes the numerical fields for S1–S3, S5–S14, historical seedwise contrasts, original-versus-fixed C2 sensitivity and Controlled S1–S4. Files contain the fields computed by this workflow. Editorial notes and precomputed labels need not be reproduced. See `comparison.json` for field coverage and every out-of-tolerance value. The script compares numeric values using absolute tolerance 1e−10 and also reports the largest relative error for nonzero reference values. Near zero, relative errors may be large despite negligible absolute discrepancies. The split audit separately covers S4 and its exposure measures. S15 is a narrative summary. Table 10 uses archived matching and partition summaries. The second command regenerates displayed Tables 10–17 and compares every cell against its archived counterpart.

## Original controlled exports

The original prespecified estimator and the V2.1 aggregate checker are in `supplement/method_code/`. See its README for the detailed contract. For six approved score exports, point BEST and FINAL to directories holding the three files for each checkpoint policy. If two batches contain different final files, point to each file in its own authorized location.

```sh
python -B replication/verify_controlled_archive.py --attachment supplement \
  --best-scores "$BEST/C1_best.csv" "$BEST/C2_A_best.csv" "$BEST/C2_B_best.csv" \
  --final-scores "$FINAL/C1_final.csv" "$FINAL/C2_A_final.csv" "$FINAL/C2_B_final.csv" \
  --report "$WORK/controlled_check.json"
```

The program runs the original estimator separately for each policy and checks 220 prespecified pooled and 660 per-seed estimates. The S1/S2 totals also contain 92 and 276 supplementary rows. For the independent full-grid check add `--verification-dir "$VERIFY"`. That directory must contain the archived `base.json` and `extra.json` score caches and their frozen `aggregate.py` and `validate_masks.py` programs. This second pathway checks supplementary precision, recall, alternative references and the S3/S4 denominators too.

## Custodian export

For an authorized archive with the original directory layout, D2 points to the statistical tree containing intermediate image scores and the D2.1 correction tables. R3 and R5 point to the two original score directories. VERIFY points to the archived independent cache directory. All exports below remain controlled.

```sh
python -B scripts/export_scores.py --d2 "$D2" --verify "$VERIFY" \
  --inputs "$R3" "$R5" --output "$WORK/ordinal"
python -B scripts/recalculate.py --scores "$WORK/ordinal" --output "$WORK/recomputed"
```

The export checks coverage, cache implementation identity and source score-file hashes. It uses ordinal positions in the existing sampling order. No identity crosswalk is exported. The four files preserve deterministic pairing and are still linkable. The post-review C3 grid is separate. With approval, use `python -B c3_additional/export_ordered.py --scores "$PRIVATE_C3" --out "$WORK/ordered_c3.csv"` followed by `python -B c3_additional/analyze.py --scores "$WORK/ordered_c3.csv" --out "$WORK/extension"`. This grid does not supply inter-split linkage for an overlap audit.

Before granting access, document the purpose, recipient, institution, requested columns, local compute location, retention period, destruction or return process and permitted aggregate exports. Access to identifiers, exact source paths, images, labels, patient groupings, predicted masks, model parameters or logs requires a separate decision.

For V2.4 use the [controlled procedure](pretraining/README.md#restricted-workflow). The supplied D0 digests identify complete tables and manifests. Individual records are excluded.
