# Local release candidate v2.4.1-rc1

The v2.4.0-rc1 core is preserved. The new extensions/source directory covers the post hoc SegFormer source and training-reference comparisons on split 11. Both training sources retained their original validation and test populations. Fifteen new models used random initialization. Three previously trained B-D models served as replacement controls. Aggregate results distinguish validation selection from update 6,000.

The label-restricted comparison concerns released category names. The study did not establish common clinical definitions or patient linkage within OralTriD. The empty-reference comparison changes both image content and sampling weight. The new checks do not alter the historical, controlled, split-extension or ImageNet results.

Run the [source checks](extensions/source/README.md) from the extracted root. The case-score and mask verification commands require external records. No research data, individual observations, weight files or recruitment identifiers are distributed. Access terms in DATA_ACCESS.md, LICENSE_STATUS.md and SECURITY_AND_PRIVACY.md remain applicable. This candidate has no assigned software DOI. It is not a public release.
