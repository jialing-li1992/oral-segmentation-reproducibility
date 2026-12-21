# Oral photograph segmentation and evaluation protocols

**Version 2.4.1-rc1 · Additional file 4 · Local release candidate**

This package accompanies *Evaluation protocol sensitivity in oral photograph segmentation*. The experiments compare patient grouping on SMART-OM (C1), duplicate and reference handling on OralTriD (C2), and transfer between the two sources (C3). The archive contains code, aggregate results, synthetic examples and exact reconstruction rules. It has no issued repository URL or software DOI. Distribution and software licensing await approval.

## Source composition and empty-reference extension

This candidate retains the v2.4.0-rc1 core and adds [the SegFormer source extension](extensions/source/README.md). Fifteen additional split-11 scratch fits generated 30 validation-selected and 30 final-update evaluations. Three previously fitted B-D scratch controls served only in the empty-reference comparison. See [the new results](extensions/source/EXTENSION_REPORT.md) and [release notes](RELEASE_NOTES_V2_4_1.md). The new estimates are post hoc and separate from the paired ImageNet comparison.

From the extracted package root, run `python -B verify_candidate.py` to check the overall file inventory and earlier aggregate checks. Run `python -B extensions/source/check_source.py` to check this extension offline. The source guide distinguishes reconstruction from authorized case scores, verification from saved masks, and full training in an external private workspace.

## Post-review ImageNet sensitivity analysis

[Read the V2.4 guide](pretraining/README.md) for the two encoder sources and use restrictions, paired scratch controls, frozen study protocol, training commands, case-level replay and independent verification. The 24 additional fits generated 48 primary and 48 final-checkpoint evaluations. Historical 95-fit and 30-fit experiments and the subsequent additional splits are preserved separately.

After the installation below, run these offline checks from the package root.

```sh
python -B pretraining/replay.py
python -B pretraining/06_statistics/test_analyze.py
python -B pretraining/07_verification/test_independent.py
python -B pretraining/03_weight_mapping/WEIGHT_CONVERSION_TESTS.py --synthetic --out ../mapping-test
python -B pretraining/08_figures/plot.py --input pretraining/aggregate/PRETRAINING_BOOTSTRAP_RESULTS.csv --out ../figures-pretraining
```

Archive checks and synthetic exercises require no clinical records. The aggregate plots and arithmetic can be regenerated locally. Recomputing case intervals or starting a training run requires separately approved restricted inputs. No model or clinical data are distributed. See [release notes](RELEASE_NOTES_V2_4.md).

## First run

Extract the archive into a fresh directory. Work from the directory containing this README. Keep all inputs, generated files, environments and temporary caches outside this directory. Use Python 3.12. The installation needs an approved package index or local wheel cache. Subsequent checks run offline.

```sh
python3.12 -m venv ../oral-env
. ../oral-env/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -B scripts/environment.py
python -B verify_candidate.py
python -B scripts/manuscript_tables.py --output ../display
python -B scripts/check_c3_v2.py supplement --self-test --out ../c3-audit
python -B figures/plot.py --out ../output/figures
```

The first verification checks the package inventory, Controlled S1–S4, the synthetic patient-union interval and the eight controlled manuscript tables. The C3 checker verifies historical aggregate arithmetic and detects deliberately corrupted copies. The plotting command uses aggregate sources only. The C1 toy estimate is 0.25 with a 95% interval of [−0.0625, 0.50] and 4,673 defined draws out of 5,000. These exercises do not recover patient-level uncertainty from published means.

## Exercise the implementations

```sh
python -B -m pytest -q -p no:cacheprovider tests
python -B verify_candidate.py --smoke
python -B verify_candidate.py --smoke --model segformer_mit_b0
python -B scripts/historical.py exercise --run C1_AP_UNET_SPLIT11_TRAIN101 --output ../synthetic-fit
```

These commands use generated images only. They exercise the five architecture definitions, controlled training, inference, eligibility failure paths, pairing, bootstrap calculations, and a short checkpoint restart. Synthetic scores have no clinical meaning.

## Choose the evidence available to you

| Material available | Entry point and output |
|---|---|
| This archive alone | The checks above. Review original summaries in `supplement/`, the data for plotting in `figures/data/`, and model and protocol settings under `D0_experiment_freeze/configs/` and `major_revision/stage_r2/configs/`. |
| Both authorized upstream releases | `python -B rebuild/all_protocols.py --data-root "$DATA" --output "$WORK/manifests"` reconstructs 21 ordered partitions and three common-reference maps. `python -B scripts/audit_splits.py --manifests "$WORK/manifests"` checks exposure counts and Table S4. See [data access](DATA_ACCESS.md) for directory layout. |
| Approved historical and controlled score extracts | `python -B scripts/recalculate.py --scores "$SCORES" --output "$WORK/tables"` regenerates estimates, intervals and failure counts. `python -B scripts/manuscript_tables.py --input "$WORK/tables" --output "$WORK/display"` verifies Tables 10–17 at display precision. |
| Original evaluation archive or source weights | [Reproduction guide](REPRODUCIBILITY.md) covers training, strict checkpoint loading, reference handling and scoring. |
| Additional split scores | `python -B c3_additional/analyze.py --scores "$EXTENSION_CSV" --out "$WORK/extension"` recomputes the single-training-seed, three-split analysis. The original three-seed analysis remains separate. |

[Environment](ENVIRONMENT.md) · [Data dictionary](DATA_DICTIONARY.md) · [Restricted replay](RESTRICTED_REPRODUCTION_GUIDE.md) · [Privacy](SECURITY_AND_PRIVACY.md) · [License review](LICENSE_STATUS.md) · [Changes](CHANGELOG.md).

The archival programs retain historical module names so the original functions remain traceable. Use the commands in this README and the reproduction guide. Some legacy queue drivers require the original archive and are retained as provenance. The local checks did not rerun the 95 historical or 30 controlled fits. No independent external replication has been documented.

For the split extension, [follow the dedicated guide](c3_additional/README.md). Run the synthetic checks with `python -B c3_additional/test_extension.py` and check aggregate differences with `python -B scripts/check_extension.py supplement/c3_additional`. [Expected results](supplement/c3_additional/C3_ADDITIONAL_RESULTS.md) include the sign changes in secondary outcomes.
