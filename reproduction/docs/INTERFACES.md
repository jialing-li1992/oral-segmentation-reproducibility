# Interface map

The command sequence in the root README is the supported entry point. Original archival sources are grouped by research stage.

| Directory | Role |
|---|---|
| A3_data_canonicalization, C5A_pretraining_gate | Original pairing, polygon checks, grouping, duplicate detection and reference selection. Called by the rebuild wrapper. |
| D0_experiment_freeze/src | Original model, preprocessing, augmentation, metric and update functions. D0 archival launchers depend on the original private registry. |
| D2_statistical_analysis/scripts | Original historical statistical functions. The standalone score replay redirects generated distributions to its output directory. |
| major_revision/stage_r1 | Original image identity, candidate duplicate and cohort functions. |
| major_revision/stage_r2 | Matching, manifest checks, training, inference, both checkpoint policies, scoring and tests. |
| major_revision/stage_r3 | Archive verification and queue provenance. Remote or original queue infrastructure is unnecessary for the supported standalone checks. |
| major_revision/v2_work/verify | Independent cache aggregation and numerical checks. |
| supplement/method_code, replication | Original controlled estimator, aggregate checker and authorized six-file replay. |
| scripts, rebuild | New portable commands, source reconstruction, archive verification and custodial score export. |
| transfer, c3_additional | Historical and synthetic checks, followed separately by the post-review analysis. |
| figures | Regeneration of plots from the aggregate data. |

The software follows the original order of grouped cases for finite bootstrap draws. Clinical files and individual identifiers are absent from this package. Coverage levels mean documentation (1), executable code (2), isolated synthetic or aggregate execution (3), authorized real-input checks (4) or external researcher verification (5). No module is claimed at level 5.
