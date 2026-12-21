# Access and source versions

Obtain the source archives directly from their publishers under the applicable terms. Keep both releases, annotations and metadata local.

* [SMART-OM v1, Figshare](https://doi.org/10.6084/m9.figshare.31341790.v1) and the [dataset paper](https://www.nature.com/articles/s41597-026-06954-5).
* [OralTriD v2, Zenodo](https://doi.org/10.5281/zenodo.15702341) and the [dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13052149/).

The archived publisher metadata recorded CC BY 4.0 for each source. Preserve attribution and review the terms and approved use independently for any redistribution. The datasets have separate provenance from the project software and derived files. This package redistributes no clinical photographs or masks.

Set DATA to a local directory containing the unmodified extracted releases. The names ending in .zip below denote **directories**.

```text
extracted/smart_om/SMART-OM.zip/SMART-OM/
extracted/oraltrid/OralTriD.zip/OralTriD/
```

Retain the publishers' subfolders, file names and annotation record order. Run the reconstruction command from [README](README.md). For a minimal export of A-P, SMART C3, B-D and the common split-11 annotation selection only, use `python -B rebuild/verify_from_release.py --data-root "$DATA" --report "$WORK/verification.json" --local-splits "$WORK/minimal"`. Even relative locators can identify records. Treat every generated file as restricted.

The frozen per-record partitions, reference maps, individual image hashes, keyed scores, archived predictions, source checkpoints and logs require separate access decisions. OralTriD patient and lesion grouping is unavailable. No public case-level repository or confirmed request mailbox has been designated. A researcher may identify the requested tables, minimal input, intended analyses, institution, approved environment, retention period and export needs to the corresponding author through the article or journal correspondence channel. Availability depends on the responsible authors, institution and relevant rights holders. No access is promised. An approved on-site replay returning only aggregate results is one possible route.
