# SegFormer source restrictions and empty-reference replacement

This extension belongs to the local v2.4.1-rc1 code candidate. It adds a post hoc analysis on split 11. Fifteen new SegFormer MiT-B0 fits used random initialization throughout. Label-restricted training and a size-matched mixed training sample were compared in each source. A separate experiment replaced the empty OralTriD training reference with nonempty records of the same released class. That comparison reused three V2.4 B-D scratch controls. No new ImageNet arm belongs to this extension.

Start with EXPLORATORY_PROTOCOL.md and EXTENSION_REPORT.md. The module source_config.json records the shared training settings and the 15 arm-by-seed settings without photograph keys, sampled indices or replacement positions. The original extension.py and analyze_extension.py retain their frozen relative layout. The launcher recreates that layout in a new private workspace. Use the launcher for the commands below.

## Offline checks

From the package root, run the following commands. Python 3.12 and its standard library suffice. The checks use no network, weights, clinical records or accelerator.

```sh
python -B extensions/source/check_source.py
python -B extensions/source/source_replay.py check
```

The second command calls the same arithmetic check through the launcher. The independent checker reads 15 fit summaries and 80 aggregate rows. It checks the condition matrix, denominators, replacement counts, checkpoint labels, effect arithmetic, seed pooling and sample standard deviations. It checks interval ordering and recorded audit tolerances. Case-level interval reconstruction requires authorized data. See the [table guide](TABLE_GUIDE.md) for the column definitions.

## Controlled inputs

Run only within an approved environment. Supply absolute paths through environment variables. The following input directories are managed externally and are never included in this package. The source manifest files, folder names and versions must match the frozen study archive. The table of paths refers to directory roots, without any file-level clinical identifiers.

| Variable | Required contents |
|---|---|
| SOURCE_V24 | Approved V2.4 analysis workspace. The original case CSV is under 05_inference/private and its analysis record under 06_statistics. Full runs also require the original predictions there and the SegFormer scratch initial and completion records under 04_training/real for each source and seed. |
| SOURCE_ROSTER | Authorized candidate pairs and fixed-target membership as pairs.csv and membership.csv, from the project robustness checks. Membership supplies target, image_key, unit_key and label. Pairs supplies dataset, two file digests i and j, and distances p and d. |
| SOURCE_ARCHIVE | Approved extension evidence root containing queue.csv and evaluation/private with the saved case CSV. Mask-level verification also needs the matching lock.json, FROZEN_CONFIGS, real and evaluation trees. |
| D0_ARCHIVE | Frozen source archive containing registry, manifests, frozen_splits and data_validation, as documented in the core pretraining guide. |
| D0_DATA | Separately authorized original dataset trees and the frozen_mask_cache_d0_exact arrays. |
| SOURCE_WORK | New, nonexistent private directory outside the release and every input tree. Use different workspaces for existing evidence and retraining. |
| SOURCE_ENGINE | Optional explicit path to the original v2.4.0-rc1 pretraining directory. The integrated archive resolves this automatically. |
| SOURCE_WEIGHTS | Authorized local directory containing the exact mit-b0.bin required by the inherited trainer’s file-digest check. Needed only when preparing a workspace for fitting. See the access note below. |

Use the environment described in the package root ENVIRONMENT.md and requirements-lock-macos-arm64.txt. The controlled workflow was tested with Python 3.12.13, NumPy 2.5.3, Pillow 12.3.0, SciPy 1.18.1 and PyTorch 2.14.0. Fitting and model inference use Apple MPS in FP32. Case score replay and saved-mask verification use CPU calculations. Full workspace preparation imports the original training modules and requires the corresponding dependencies even for saved-mask verification. Use a local filesystem supporting symbolic links. Set `umask 077` before starting. Use matching original versions for each analysis and keep all generated artifacts under restricted access.

## Recompute from approved case scores

Set SOURCE_V24, SOURCE_ROSTER and SOURCE_ARCHIVE. This route reads the two controlled case tables, original bootstrap receipt, membership and queue. It requires NumPy and Pillow. It checks every released estimate, interval and standard deviation using all 5,580 new and 1,116 previously scored image observations. It does not open raw clinical photographs or reconstruct predictions.

```sh
python -B extensions/source/source_replay.py scores
```

## Recompute from saved masks and verify training records

Set the preceding variables, D0_ARCHIVE, D0_DATA and a fresh SOURCE_WORK. The first command stages only the required code and links the external evidence. This workspace permits analysis only. The second command validates the frozen inputs, recorded training steps, checkpoint selection, image and unit linkage, prediction and reference checksums, and paired sampling. It recalculates Dice from the full-resolution binary masks. All new outputs go to the private workspace, leaving original evidence unchanged.

```sh
python -B extensions/source/source_replay.py prepare-existing
python -B extensions/source/source_replay.py analyze
```

Read the new aggregates under `$SOURCE_WORK/09_extension/results`. To compare the reconstructed case statistics with the original release, run the separate scores command above.

## Reconstruct the design and run approved fits

Set SOURCE_V24, SOURCE_ROSTER, D0_ARCHIVE, D0_DATA and a different, nonexistent SOURCE_WORK. The original control records and the exact source archive are required. SOURCE_ARCHIVE is unnecessary here. Preparation reconstructs the frozen 15-run queue, private indices and replacement schedule. It performs no model training. If fitting is authorized, set SOURCE_WEIGHTS before preparation. Skip the later commands if authorization covers only review.

```sh
python -B extensions/source/source_replay.py prepare
```

The optional smoke command performs one update per arm and writes only to the private smoke directory. The fit command runs the frozen order serially. The original schedule allowed up to two concurrent fits. Serial execution reduces peak memory. Keep a single writer for each workspace. After an interruption, resolve the cause and repeat the same fit command. The trainer checks the saved state and restores the latest committed 100-step boundary. To resume only one arm replace `all` with its run_id from source_config.json. Do not rerun preparation in an existing workspace.

```sh
python -B extensions/source/source_replay.py smoke
python -B extensions/source/source_replay.py fit --run-id all
python -B extensions/source/source_replay.py infer
python -B extensions/source/source_replay.py analyze
```

Inference requires all 15 completion records. It evaluates both fixed targets at the first validation maximum and at update 6,000. Repeating inference verifies and reuses completed evaluations. The final analysis reads the resulting private score table and the prior B-D scratch observations. The targets, source-validation rules, threshold, seed order and sampling plan remain fixed. Reruns on another system may differ numerically. The original publication values remain separately identifiable.

## Privacy, permissions and interpretation

The release contains no photograph, segmentation mask, trained parameters, original case scores, patient or lesion identifiers, private roster or replacement positions. Never redistribute a generated workspace, even when it contains links instead of copies. Follow the parent package’s DATA_ACCESS.md, SECURITY_AND_PRIVACY.md and LICENSE_STATUS.md and the applicable study, dataset and third-party terms. The candidate conveys no new license, approval, patient linkage or permission to publish clinical material.

All new networks start from random weights. The unmodified common trainer still verifies the digest of the local NVIDIA MiT-B0 file before training. The scratch path never imports those tensors. Use the file only under applicable research or evaluation authorization. No weight is supplied or fetched. Scores, mask replay and aggregate checks do not need the file. The inherited provenance and restrictions are described in the core pretraining guide.

These checks use the original cohorts. The label-restricted and size-matched arms may differ in patient composition. The shared diagnosis wording does not establish comparable clinical definitions. Replacement changes both training content and sampling frequency. Neither analysis determines the causes of transfer differences.
