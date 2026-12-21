# C1 shared-patient union bootstrap

This attachment contains the executable historical weighting algorithm, a dependency list and a fictional input file. Access to actual patient-level scores requires separate authorization.

## Run the synthetic example

Use the activated environment from the release README. From this directory run

~~~sh
python -B historical_c1_union_bootstrap.py synthetic_patient_scores.csv
~~~

`expected_synthetic_output.json` gives the expected result. The fictional example has three entries per arm, two shared patients and a patient union of four. One arm has a missing score for a shared patient. The point estimate is +0.25 raw units, the 95% interval is [−0.0625, +0.50], and 4,673 of 5,000 replicates have a defined difference. These values describe the synthetic input.

## Input

Use a separate UTF-8 CSV for each model and metric, with header `arm,patient_id,score`. Each patient has one row per arm in which they appear. Use exactly `A-I` or `A-P` in the arm column. Keep the same patient key for a patient represented in both arms. Keep eligible patients in the input and leave the score blank when the metric is undefined for that patient. Keep scores in their original units. For the historical main comparison, the input score is the patient's mean over the available training seeds, after averaging the patient's unique-image scores within each run.

## Algorithm and interpretation

The historical contrast is the difference of the A-P and A-I patient-macro means. Sort the union of patient keys and draw 5,000 samples of union size with replacement using uniform multinomial weights and NumPy PCG64 seed 20260927. Apply each shared patient's draw count in both arms wherever their score is defined. Compute each arm's replicate mean with the sum of represented, finite patients' weights in that arm as the denominator. If either arm has no such weight, the replicate contrast is undefined and the interval uses the remaining finite contrasts. The lower and upper limits are their 2.5th and 97.5th percentiles.

The same draw for shared patients preserves their coupling and lets arm-specific patients contribute to their own cohorts. The study's main C1 comparison used 46 A-I patients, 25 A-P patients and 11 shared patients, for a union of 60. Changing protocol changed the test population, and the interval is conditional on those cohorts and retained fitted models. Training-seed variation and split sensitivity are reported separately in the aggregate tables.

The accompanying CSV tables contain group-level study results. The sum of their group sizes and means cannot recover the patient-aggregated input used for resampling.
