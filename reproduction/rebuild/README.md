# Reconstruct the historical and controlled allocations

Use [the guide](../REPRODUCIBILITY.md) and [input layout](../DATA_ACCESS.md). Run from the repository root. The combined `all_protocols.py` workflow calls the dataset-specific reconstruction and historical C5A routines. It writes ordered restricted CSV files, optional controlled manifests and a local report. `expected_all_protocols.json` contains the archive's complete-table semantic digests. `expected_controlled.json` covers each pair of ordered controlled arms, their test references and weights. Candidate screening is distinct from clinical adjudication.

Existing authorized A3 and eligibility exports can also be checked directly. The optional frozen directory compares the ordered records against their original stored counterparts. File-level path prefixes can differ between machines.

```sh
python -B rebuild/rebuild_smart_om_history.py \
  --eligibility "$C5A/tables/smart_om_experiment_eligibility.csv" \
  --canonical "$A3/tables/smart_om_lesion_canonical.csv" \
  --expected-report rebuild/expected_smart_om_ap_c3_v1.json --frozen-dir "$FROZEN"
python -B rebuild/rebuild_oraltrid_history.py \
  --canonical "$A3/tables/oraltrid_canonical.csv" \
  --duplicate-evidence "$A3/tables/oraltrid_duplicate_annotation_comparison.csv" \
  --expected-report rebuild/expected_oraltrid_bd_v2.json --frozen-dir "$FROZEN"
```

Rebuilt manifests can identify source images. Restrict access even when they contain only release-relative paths. New protocol construction, clinical use and patient-level inference on OralTriD are outside this workflow.
