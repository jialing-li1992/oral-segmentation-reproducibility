# Oral photograph segmentation

**Evaluation protocol sensitivity** · [v2.4.1-rc1](https://github.com/jialing-li1992/oral-segmentation-reproducibility/releases/tag/v2.4.1-rc1) · [Citation](CITATION.cff)

How much do patient grouping, duplicate photographs and encoder initialization change segmentation scores? This repository accompanies *Evaluation protocol sensitivity in oral photograph segmentation: patient grouping, duplicate-image handling, and bidirectional cross-dataset evaluation*. It contains the analysis code, aggregate results, synthetic examples and configuration records for SMART-OM and OralTriD.

[Study package](reproduction/README.md) · [Data access](reproduction/DATA_ACCESS.md) · [Reproduction guide](reproduction/REPRODUCIBILITY.md) · [Rights and access](LICENSE_STATUS.md)

## Choose a download

| To do this | Download |
|---|---|
| Verify the code and aggregate results | [Repository source ZIP](https://github.com/jialing-li1992/oral-segmentation-reproducibility/archive/refs/tags/v2.4.1-rc1.zip). Extract it and run the check below from the directory containing `verify_release.py`. |
| Match the manuscript supplement exactly | [Additional file 4](https://github.com/jialing-li1992/oral-segmentation-reproducibility/releases/download/v2.4.1-rc1/Additional-file-4-v2.4.1-rc1.zip) and its [SHA-256 checksum](https://github.com/jialing-li1992/oral-segmentation-reproducibility/releases/download/v2.4.1-rc1/SHA256SUMS.txt). Use the README inside that archive. |

## Check the results offline

From this directory, run the following with Python 3.12. The quick check uses only the standard library. It requires no images, credentials, weights, GPU or network connection.

```sh
python3.12 -I -S -B verify_release.py
```

A successful run reports `PASS`, verifies 298 files, and runs 2,388 checks of the initialization summaries and 200 checks of the source-composition summaries. These checks cover the reported arithmetic and denominators. Rebuilding paired intervals requires authorized case-level observations and pairing keys.

## Find an analysis

| Question | Materials | Scope |
|---|---|---|
| How do patient grouping and image duplication affect evaluation? | [Protocols and test procedures](reproduction/REPRODUCIBILITY.md) · [Tables](reproduction/supplement/) | 95 historical fits and 30 controlled fits |
| Does the transfer pattern persist across partitions? | [Additional C3 evaluations](reproduction/c3_additional/README.md) | 8 baseline replays and 16 evaluations on two further partitions |
| Does ImageNet initialization change the gap between transferred and within-dataset Dice? | [Paired design](reproduction/pretraining/README.md) · [Contrasts](reproduction/pretraining/aggregate/PRETRAINING_DICE_CONTRASTS.csv) | 24 paired-design fits, 48 selected and 48 final evaluations |
| Does restricting the training labels or replacing draws from an empty reference affect Dice? | [Source analysis](reproduction/extensions/source/README.md) · [Results](reproduction/extensions/source/EXTENSION_REPORT.md) | 15 additional SegFormer fits, 30 selected and 30 final evaluations |

The last two analyses were exploratory additions during peer review. The primary estimate for initialization is the change in the transfer gap, calculated as (cross-dataset Dice − within-dataset Dice) with ImageNet initialization minus the same gap with random initialization. On split 11, the ImageNet comparison used DeepLabV3+ with ResNet-50 and SegFormer MiT-B0, two training sources and three seeds. The source analysis used random initialization throughout. It reused three existing controls only for the empty-reference comparison. Similar label names do not establish clinical equivalence.

## Run the wider test suite

Use a fresh checkout and an external virtual environment. The installation step requires a package index or a local wheel cache. Use [requirements.txt](reproduction/requirements.txt) for the current direct dependencies. The historical macOS lock file omits TorchVision and Transformers and cannot supply the full environment on its own.

```sh
python3.12 -m venv ../oral-env
. ../oral-env/bin/activate
python -m pip install -r reproduction/requirements.txt
python -m pip check
cd reproduction
python -B scripts/environment.py
python -B verify_candidate.py
python -B -m pytest -q -p no:cacheprovider tests
```

Run commands from the [full quick start](reproduction/REPRODUCIBILITY_QUICKSTART.md) inside `reproduction/`. Resolve output paths outside the entire checkout. Use a separate, access-controlled workspace for any authorized data work. Leave `SOURCE_ENGINE` unset to use the bundled engine. Legacy queue and preparation drivers preserve the archive workflow, including local Git operations, cleanup and training. They are not part of these checks.

## Package integrity and access

The 298 files under [reproduction/](reproduction/) are byte-for-byte copies of **Additional file 4**. Statements about local review, pending distribution or the absence of a repository describe when that attachment was prepared. For the current software version and terms, see the [root citation](CITATION.cff) and [rights notice](LICENSE_STATUS.md). The repository adds this navigation page, citation and rights information, Git settings and the offline checker. The original archive and a Git source download therefore have different ZIP digests. The SHA-256 of the original attachment is `948c16d4595810eb6ad5da38d98a254c150c39cb6818dc41b0f55ef8bbe3423e`.

SMART-OM is evaluated by patient. OralTriD is evaluated by unique image because patient linkage is unavailable. The repository excludes clinical photographs, masks, case scores and model weights. Keep restricted materials out of repositories, issues and build logs. This research software has no assigned open-source license or software DOI. It has not been validated for clinical use.

## Cite the data

- Madan Kumar PD, Ranganathan K, Rajeshwari S, et al. [SMART-OM v1](https://doi.org/10.6084/m9.figshare.31341790.v1). Figshare.
- Cheng B, Xiang M, Zhao Z, et al. [OralTriD v2](https://doi.org/10.5281/zenodo.15702341). Zenodo.

See [CITATION.cff](CITATION.cff) for the software version and [the change history](reproduction/CHANGELOG.md) for the study package.
