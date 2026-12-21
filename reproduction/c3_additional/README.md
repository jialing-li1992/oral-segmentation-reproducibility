# Three-split C3 evaluation

Use Python 3.12 from the release root. POSIX locking is used by inference and mask verification. This directory contains the actual post-review workflow. The legacy transfer harness elsewhere in the package is a separate synthetic exercise.

## What a reader can run immediately

~~~sh
python -B c3_additional/test_extension.py
python -B scripts/check_extension.py supplement/c3_additional
python -B scripts/check_c3_v2.py supplement --self-test --out ../s11-14
~~~

The first checks paired processing, incomplete denominators, recoding, duplicate keys and invalid inputs on synthetic records. The second checks six aggregate tables. The third audits the original split-11 S11–S14 arithmetic, design labels and failure counts. These are distinct from recomputing a clinical interval. For definitions see [the result index](../supplement/c3_additional/DATA_DICTIONARY.md).

## Authorized score replay

~~~sh
python -B c3_additional/analyze.py --scores "$EXTENSION_CSV" --out "$WORK/analysis"
~~~

This reads one row per image and evaluation (2,224 rows). The stored columns are run_id, split_seed, training_seed, model, source, target, source_run_id, protocol, role, image_key, unit_key, reference, prediction, dice, iou, precision, recall, empty_prediction, zero_dice, assd, hd95, normalized_assd and normalized_hd95. Use the combinations in protocol/C3_ADDITIONAL_SPLIT_MATRIX.csv. Within a target and split, preserve the image-to-unit assignment, the original order of patient or image keys and the common reference across sources. Image and unit keys coincide for OralTriD. The two failure flags are 0/1. Overlaps are fractions. Native distances are pixels, normalized distances are fractions of the image diagonal. Precision and distances are blank on empty predictions. Use the original order of photos within a patient to minimize roundoff.

A custodian may run the following to replace digests and identifiers with split-local ordered keys for a separate access review. The resulting file remains restricted. Equality of the outputs does not demonstrate anonymity.

~~~sh
python -B c3_additional/export_ordered.py --scores "$PRIVATE/scores.csv" --out "$WORK/ordered.csv"
python -B c3_additional/analyze.py --scores "$WORK/ordered.csv" --out "$WORK/recalculated"
~~~

No precomputed inter-split links are exported. Rebuild from authorized source data for overlap estimates.

## Authorized saved predictions plus upstream data

After rebuild/all_protocols.py, MANIFESTS contains report.json, three SMART-OM and OralTriD C3 test allocations and three reference maps. PRED contains one subdirectory per run_id with one restored binary 0/255 PNG named by its original image digest. The image digest is a private locator. Use the complete input grid. The code rebuilds original-resolution reference masks directly from the supplied VIA and LabelMe annotations.

~~~sh
python -B c3_additional/raw_replay.py --manifests "$MANIFESTS" --predictions "$PRED" --out "$WORK/rescored.csv"
python -B c3_additional/analyze.py --scores "$WORK/rescored.csv" --out "$WORK/reanalysis"
~~~

## Custodian replay with the original archive

This route requires the authorized historical D0 tree (ARCHIVE), including original registry, frozen_splits, manifests, experiment weights, configuration and logs, data_validation, evaluations, scripts and src. DATA_ARCHIVE has subdirectories SMART-OM, OralTriD and frozen_mask_cache_d0_exact in archived relative order. Use trusted copies. The archived code must match the fingerprint. Do not substitute the portable code for this source snapshot. D2_MAPS holds EXPECTED_FIXED_REFERENCE_SEED23.csv and EXPECTED_FIXED_REFERENCE_SEED37.csv. ATLAS has candidate-pair columns sha256_a and sha256_b. CANDIDATES is the archived table of 36 candidates indexed by dataset_scope and source_csv_row_a/b in the two canonical manifests. These last three flags may be omitted for a narrower reconstruction. Without them the corresponding candidate or independent map checks are unavailable. The input digests in the protocol document the study run. Rebuilt absolute paths will change byte digests.

Use a fresh local workspace outside this package. Use the same device for every cell. The study used Apple MPS in FP32. CPU or CUDA execution is a separate numerical environment. Verify access to both sources and the permitted purpose before starting.

~~~sh
python -B c3_additional/prepare.py --archive "$ARCHIVE" --data "$DATA_ARCHIVE" --protocol c3_additional/protocol --audit "$WORK/audit" --private "$PRIVATE" --d2 "$D2_MAPS" --near "$ATLAS" --candidates "$CANDIDATES"
python -B c3_additional/infer.py --archive "$ARCHIVE" --data "$DATA_ARCHIVE" --protocol c3_additional/protocol --audit "$WORK/audit" --private "$PRIVATE" --device mps --workers 4
python -B c3_additional/analyze.py --scores "$PRIVATE/scores.csv" --out "$WORK/analysis"
python -B c3_additional/verify_masks.py --archive "$ARCHIVE" --data "$DATA_ARCHIVE" --protocol c3_additional/protocol --audit "$WORK/audit" --private "$PRIVATE" --stats "$WORK/analysis" --out "$WORK/verification" --workers 4
~~~

Add --baseline-only to the inference command to stop after the eight baseline cells. Reissue without it to continue. Completed cells and independent chunks are checked before reuse. Use different directories for a changed configuration. A baseline discrepancy above the specified bound stops the extension. Investigate the execution environment and asset bindings without selecting an alternative based on target results. The historical files retain their original three-seed estimates throughout.

The training seed was held at 101. No retraining, target tuning, pretraining, grouping inference or clinical relabeling is part of this workflow. This image-level diagnostic evaluation cannot resolve OralTriD patient identity. A numerical verification only certifies the checked operations.
