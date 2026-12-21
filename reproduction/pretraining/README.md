# ImageNet initialization sensitivity analysis

Version v2.4.0-rc1. This exploratory analysis was added during peer review. Two original local architectures, DeepLabV3+ with ResNet-50 and SegFormer MiT-B0, each used two sources, two initialization strategies and training seeds 101, 202 and 303 at split seed 11. The resulting 24 fits produced 48 primary evaluations and 48 descriptive evaluations at the final step. These fits are separate from the historical and controlled comparisons.

## What can run without clinical records

Use the environment specified in the top-level README. Run these commands from the package root. The code never retrieves weights automatically.

```sh
python -B pretraining/replay.py
python -B pretraining/06_statistics/test_analyze.py
python -B pretraining/07_verification/test_independent.py
python -B pretraining/03_weight_mapping/WEIGHT_CONVERSION_TESTS.py --synthetic --out ../mapping-simulated
python -B pretraining/08_figures/plot.py --input pretraining/aggregate/PRETRAINING_BOOTSTRAP_RESULTS.csv --out ../figures-pretraining
```

The first command checks four-cell arithmetic, seed pooling, sample standard deviations, consistency with the internal verification table and the values for Figures S3 and S4. It cannot infer case-level uncertainty from published means. The next two commands exercise synthetic scores and masks, failure handling, unequal seed counts and intentional corruptions. Generated data have no clinical interpretation. The mapping test compares fixed-input features using synthetic parameters. Review the archived real-weight mapping results in `aggregate/` separately. The figure command creates vector PDFs, 600 dpi PNGs and a CSV of plotted estimates and 95% intervals.

## Rights, provenance and local weight verification

[SMART-OM](https://doi.org/10.6084/m9.figshare.31341790.v1) and [OralTriD](https://doi.org/10.5281/zenodo.15702341) have separate [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) terms. Retain author attribution, source and license links, and describe changes including split selection, deduplication, polygon rasterization and resizing. See [data access](../DATA_ACCESS.md) and [license status](../LICENSE_STATUS.md). Clinical images, identifiers, case-level scores, patient links, individual file hashes, masks, partition files and model binaries remain outside the candidate. OralTriD patient linkage is unknown. Nine unresolved near-duplicate candidates span its training and test partitions. Reuse requires an appropriate data governance determination.

The two source files contain ImageNet-1K classification models. The registry supplies the exact byte counts, SHA-256 digests, revision and study retrieval date. Obtain and store the files only in an authorized private environment. Each user must assess their own rights. Project permission does not extend to recipients.

* [TorchVision ResNet-50 IMAGENET1K_V2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html) uses [resnet50-11ad3fa6.pth](https://download.pytorch.org/models/resnet50-11ad3fa6.pth). Review the [weight notices](https://docs.pytorch.org/vision/stable/models.html) separately from the software license.
* [NVIDIA MiT-B0 model card](https://huggingface.co/nvidia/mit-b0/tree/80983a413c30d36a39c20203974ae7807835e2b4) points to [the SegFormer terms](https://github.com/NVlabs/SegFormer/blob/master/LICENSE). Section 3.3 limits use of the work and derivatives to research or evaluation. The study use was restricted to noncommercial research or evaluation. Commercial engagement requires its own clearance. Save the [pinned classification file](https://huggingface.co/nvidia/mit-b0/resolve/80983a413c30d36a39c20203974ae7807835e2b4/pytorch_model.bin) as `mit-b0.bin`. No ADE20K or Cityscapes weights were used. Image-level overlap with the pretraining corpus was not independently audited.

Both classification heads are excluded. ResNet layer 4 uses the local stride-16 design, including dilation 2 in each bottleneck. The MiT mapping combines keys before values on the output dimension. Convolutional and normalization parameters, running buffers and attention projections are checked explicitly. The segmentation heads share their random initialization within each pair. Maximum absolute feature differences and tensor-level mappings appear in the compatibility report and audit table.

## Restricted workflow

Use a new private, access-controlled directory outside the package. This pathway assumes an approved exact-format D0 archive, its corresponding data directory including the D0 reference cache, and the original internal split-audit receipt. Hash checks reject substitutes and shifted references. The historical upstream reconstruction utilities can independently check partition semantics. Their portable exports alone do not provide the private byte-identical archive. No clinical assets or weights are provided here. The following shell variables must be set by the authorized custodian.

```sh
umask 077
: "${PRIVATE:?}" "${D0_ARCHIVE:?}" "${D0_DATA:?}" "${WEIGHTS:?}" "${AUDIT_RECEIPT:?}"
export D0_ARCHIVE D0_DATA
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2
mkdir -m 700 "$PRIVATE/study"
cp -R pretraining "$PRIVATE/study/"
mkdir -p "$PRIVATE/study/D0_experiment_freeze/src"
cp D0_experiment_freeze/src/models.py "$PRIVATE/study/D0_experiment_freeze/src/"
cd "$PRIVATE/study/pretraining"
python -B prepare_inputs.py --audit "$AUDIT_RECEIPT"
python -B check_weights.py --directory "$WEIGHTS"
cp "$WEIGHTS/resnet50-11ad3fa6.pth" "$WEIGHTS/mit-b0.bin" 02_pretrained_weights/
python -B 03_weight_mapping/WEIGHT_CONVERSION_TESTS.py --resnet 02_pretrained_weights/resnet50-11ad3fa6.pth --mit 02_pretrained_weights/mit-b0.bin --out 03_weight_mapping
python -B 02_pretrained_weights/registry.py
```

For the original training conditions use Apple Silicon, PyTorch MPS, FP32 and a system with adequate free disk space and memory. The scheduler uses macOS resource checks. Before training, inspect the real source smoke results and memory pressure. The timing model is specific to the study hardware. To reproduce a bounded queue, set V24_BUDGET_END to an ISO 8601 date and time with a UTC offset before starting. If left unset, the release scheduler runs the full eligible matrix. The original resource cutoff is recorded in the frozen protocol. Resource settings must be chosen before test access.

```sh
python -B 04_training/probe.py DEEPLABV3PLUS
python -B 04_training/probe.py SEGFORMER
python -Bu 04_training/schedule.py
python -Bu 07_verification/fit_check.py
python -Bu 05_inference/infer.py
python -Bu 06_statistics/analyze.py
python -Bu 07_verification/verify.py
python -B 08_figures/plot.py --out "$PRIVATE/figures"
```

Scheduled pairs have identical 512-pixel RGB letterboxing, ImageNet channel scaling, 48,000 augmented draws and 6,000 AdamW steps. All trainable parameters are optimized. The first maximum source-validation Dice across 60 checkpoints selects the primary weights. Training can resume from the latest committed 100-step interval after the cause of any failure is resolved. Never restart a live queue. Numerical identity across different accelerators is not guaranteed.

## Replay from approved scores only

From the release root, set SCORES to the approved case score CSV and WORK to an external private directory. No images or checkpoints are needed for this command.

```sh
python -B pretraining/06_statistics/analyze.py --input "$SCORES" --out "$WORK/statistics" --inference-out "$WORK/inference"
```

Required columns are run_id, architecture, source, init, seed, checkpoint, target, image_key, unit_key, reference_sha256, prediction_sha256, prediction_path, dice, iou, precision, recall, assd, hd95, normalized_assd, normalized_hd95, empty_prediction and zero_dice. Input overlaps are fractions. Leave precision and distances blank for empty predictions. The independent verifier additionally needs the saved original-size PNG masks, frozen reference arrays, manifests and inference receipts in the private study tree.

The four levels A, B, C and D denote scratch within-source, scratch transfer, pretrained within-source and pretrained transfer Dice. Transfer gaps are B−A and D−C. The interaction is (D−C)−(B−A) in percentage points. A positive movement can reflect a worse within-source result. Read both gains. Average photographs within each SMART-OM patient and use individual OralTriD images. Average seeds within each unit before giving units equal weight. PCG64 seed 20260927 provides 5,000 paired draws per target. Percentile intervals use 95% coverage and supplementary 98.75% coverage for four planned interactions. They condition on the fitted models. Sample SD describes training-seed variation. A confidence interval including zero does not establish equivalence.
