# Synthetic fixtures

The toy patient input is `supplement/c1_patient_union_bootstrap/synthetic_patient_scores.csv`. It describes two overlapping arms with four fictional patients in the union. Run the corresponding Python script on that CSV. The expected JSON is in the same directory.

Generated image exercises use the fixture generator in `major_revision/stage_r2/tests/smoke_pipeline.py` and `transfer/run_extra.py`. Use `python -B verify_candidate.py --smoke` and the second model command in the main README. For a portable U-Net checkpoint restart run `python -B scripts/historical.py exercise --run C1_AP_UNET_SPLIT11_TRAIN101 --output ../synthetic-fit`. The run name selects the architecture and seed. All inputs for this operation are newly generated patterns. The exercise stops after one update, restores the checkpoint, completes the second update and scores a generated test image.
