# Internal verification of the split extension

A separate program matched 24 run, source and partition records to the archived registry, test memberships, original annotation entries and checkpoint digests. It read all 2,224 restored predictions and frozen references. Binary contingency tables and an independent minimum-filter and Euclidean distance transform implementation checked all eight measures and failure flags. The primary path uses nearest-neighbour search on boundary pixels. This comparison covers outputs from the same model runs.

The verification calculated within-patient means or unique-image scores anew, applied shared PCG64 multinomial frequencies in sorted unit order, and interpolated the percentile limits on sorted finite replicates. It checked levels, denominators, fixed-target subtraction, percentage-point units, 5,000-draw intervals, valid counts and three-split ranges. Tolerance was 1e-9 plus 1e-10 times absolute reported magnitude. Relative errors use a 1e-15 denominator floor.

Numeric checks 24,808. Passed 24,808. Failed 0. Maximum absolute difference 7.95807864051e-13. Maximum relative difference 1.55121814025e-14. Both-missing values count as agreements. See the field summary and discrepancy log.

This internal program does not retrain models, independently establish the source annotations, resolve patient linkage or reproduce the historical CUDA environment. MPS FP32 replay differences are tabulated separately. There was no external replication.
