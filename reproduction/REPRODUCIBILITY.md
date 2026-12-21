# Reproduction guide

All examples start at the extracted repository root in the environment in [README](README.md). Set the variables to approved paths on the local machine. WORK is a fresh, writable directory outside the repository and source data. Every generated manifest, score, prediction and fit directory requires controlled handling. New outputs must have unique names.

## Data, grouping and reference selection

```sh
python -B rebuild/all_protocols.py --data-root "$DATA" --output "$WORK/manifests"
python -B scripts/audit_splits.py --manifests "$WORK/manifests" > "$WORK/overlap.json"
```

The first program canonicalizes the released VIA and LabelMe files, checks pairings and eligibility, and invokes the original C5A functions. The hash comparison covers ordered, release-relative records. Local paths vary. The second program checks the files against their recorded digests and recomputes overlap. Published hashes refer to whole tables. Individual hashes are written locally only.

* SMART-OM has 280 eligible records on 279 exact images in 139 patients. A-I stratifies records by category. A-P allocates patients. For the SMART C3 target, filter A-P to the specified disease categories first. Only OPMD is eligible. The two labels on one image require this ordering. The A-I comparison deliberately permits exposure and estimates protocol sensitivity.
* OralTriD excludes two records of one cross-label exact duplicate. B-R stratifies 806 records. B-G moves identical images together with test taking precedence over validation and train. B-D also keeps a single canonical record per identity. The common reference is chosen from the full eligible pool in canonical relative image path order, then annotation path order. This yields 160, 159 and 159 test identities for splits 11, 23 and 37. The original split-23/37 scoring was superseded by D2.1 rescoring against the common reference. Patient and lesion linkage is unknown.
* Split seeds 11, 23 and 37 govern allocation. Training seeds 101, 202 and 303 govern fitting. Only U-Net and SegFormer MiT-B0 at training seed 101 have the two additional historical partitions. No clinical label, identifier, filename or path enters the network as a feature. Perceptual candidate checks use the R1 pHash and dHash routines and decoded RGB identity. Candidate flags do not adjudicate identity.

To rebuild the registered controlled designs, use the same data command with separate authorization records supplied by the relevant custodian. The local template in `major_revision/stage_r2/configs/real_eligibility.json` does not assert permission. The historical rebuild checks ordered membership, pixel and mask identities, alternatives and sampling weights against archived design fingerprints. Controlled C2-C is the unchanged-prediction reference analysis in C2-A. The R2 allocation seed is 261214.

```sh
python -B rebuild/all_protocols.py --data-root "$DATA" --output "$WORK/controlled" \
  --controlled "$SMART_AUTH" "$ORAL_AUTH"
R2=major_revision/stage_r2
python -B "$R2/scripts/r2_manifest.py" check --manifest "$WORK/controlled/C2_B.json" \
  --parent-manifest "$WORK/controlled/C2_A.json"
python -B "$R2/scripts/run_r2.py" plan
```

The old plan lists optional proposals. The actual 30 controlled fits are recorded in `supplement/controlled/Fit_summary.csv`. C1 and C2-A each used 12 fits. C2-B used six weighted fits, reusing the six C2-A controls. The C2-A-SAME and SMART-duplicate optional entries in the planning matrix were not part of those 30 fits.

## Original models and historical execution

The local implementations in `D0_experiment_freeze/src/models.py` are the originals. The historical comparisons use random initialization. The [V2.4 analysis](pretraining/README.md) compares matched random initialization and ImageNet encoder initialization under a separate protocol. The five configurations preserve implementation and parameter records. Clinical images are RGB, scaled to [0,1], resized to fit a 512 × 512 canvas with centered padding, and augmented only in training. Loss combines masked binary cross-entropy and Dice. See `src/data.py`, `src/augment.py`, `src/metrics.py` and `src/trainer.py` in the same tree.

Use a row in `configs/historical_runs.csv`. For an authorized example with the patient-grouped source, the following commands show a complete reconstructed fit and a C3 direction. Keep both source and target authorizations in AUTH for a transfer. Check each dataset's operations with its custodian. Exposure comparators describe historical protocol effects only.

```sh
RUN=C1_AP_UNET_SPLIT11_TRAIN101
python -B scripts/historical.py train --run "$RUN" --manifests "$WORK/manifests" \
  --authorization "$AUTH" --device cuda --output "$WORK/source"
python -B scripts/historical.py inspect --run "$RUN" --checkpoint "$WORK/source/best.pt"
python -B scripts/historical.py evaluate --run "$RUN" --manifests "$WORK/manifests" \
  --authorization "$AUTH" --device cuda --checkpoint "$WORK/source/best.pt" \
  --c3-target OralTriD --output "$WORK/transfer"
```

Omit `--c3-target` for the source protocol's own test. C3 accepts only A-P and B-D sources and either SMART-OM or OralTriD as target. The original 60 directions and fit references are in `configs/historical_c3.csv`. Use the separate `c3_additional/` programs for the post-review extension. The portable fit follows AdamW, 3e−4, 1e−4 weight decay, 300 warmup steps, cosine descent to 1e−6, one image per microbatch and eight accumulated gradients. It validates every 100 updates through 6,000, preserving the earliest validation Dice maximum and the last state. Add `--resume` to the same portable training command after interruption to reload the latest saved validation boundary, optimizer, shuffle cursor and random states. The archived original launcher restarted interrupted attempts. A resumed reconstruction is a new fit.

The portable evaluator checks the declared configuration and training seed, strictly loads the state dict and accepts a validation winner for testing. Only the source validation score selects a checkpoint. Prediction uses sigmoid ≥0.5 before unpadding and nearest-neighbor restoration to original dimensions. Results include original-size masks, per-image measures and an analysis-unit summary. A portable run rasterizes reference polygons using the local Pillow version. The historical CUDA batch used a verified frozen mask cache after a rasterizer discrepancy. The original cache, authoritative run logs and registry remain necessary for exact archived provenance. CPU and MPS FP32 replays can differ from CUDA BF16.

```sh
python -B scripts/check_archive.py --archive "$ARCHIVE" > "$WORK/weights.json"
python -B transfer/check_historical_pairs.py --archive "$ARCHIVE" \
  --supplement supplement --report "$WORK/c3-history.json"
```

ARCHIVE is a controlled copy of the fitted D0 tree containing `registry/`, `experiments/`, `evaluations/` and `frozen_splits/`. The first program checks 95 configuration and seed bindings, update sequences, validation selection and strict model loads. The second compares saved split-11 scores and shared target references to historical Dice estimates and intervals. Neither trains a model.

## Controlled training and inference

Run the archival controlled driver in a private **working copy** of this source tree. Its original output path is the per-mode `major_revision/stage_r2/results/` inside that copy. Never redistribute the working copy. Keep the sealed release unchanged. Set BATCH to a new local identifier. For example, with the authorized C1 manifest and validation-selected checkpoint:

```sh
RUN=C1__primary__unet__s101__control
R2=major_revision/stage_r2
python -B "$R2/scripts/run_r2.py" train --mode real --device mps --batch "$BATCH" \
  --eligibility "$SMART_AUTH" --manifest "$WORK/controlled/C1.json" --run "$RUN"
python -B "$R2/scripts/run_r2.py" infer --mode real --device mps --batch "$BATCH" \
  --eligibility "$SMART_AUTH" --manifest "$WORK/controlled/C1.json" --run "$RUN" --checkpoint best
```

Repeat inference with `--checkpoint final` to score the last update. For C2-A use the corresponding run, authorization and C2_A manifest. For C2-B also supply `--parent-manifest` pointing to C2_A. The `collect` operation expects all selected run outputs, the experiment name, manifest, checkpoint and batch. Training uses the R2.1 source validation definition. The 14 weighted identities in C2-B each receive sampling weight 2, with other images retaining weight 1. Only the 16 registered C2-A alternatives support C2-C. Do not treat deliberately exposed arms as estimates of independent clinical performance.

## Statistical evidence

[Restricted replay](RESTRICTED_REPRODUCTION_GUIDE.md) documents each command and the separate source grids. Historical analyses use sorted units, a PCG64 seed of 20260927 and 5,000 multinomial frequency draws. C1 samples the partially shared patient union. C2 and the fixed-target C3 contrasts use paired frequencies. The same-source C3 descriptors sample the distinct targets independently. The historical implementation averages valid image scores within a unit, then across available fits. Empty predictions contribute zero overlap with nonempty references. Precision and boundary distances are undefined for empty predictions.

The controlled estimator uses paired observations, common case draws and separate training-seed SDs. Four primary validation-selected comparisons have 98.75% Bonferroni percentile intervals alongside pointwise 95% intervals. Additional estimates and final checkpoints remain distinct. A single seed on overlapping alternative splits provides a limited sensitivity analysis. Neither training-seed variability nor partition variability is captured by the case interval.
