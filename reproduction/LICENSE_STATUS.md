# Rights and dependencies

The software license and distribution terms have not been assigned. Rights holders must confirm authorship, redistribution, third-party obligations, citation and release scope before any public distribution. No open-source permission is granted by this draft. No project weights or third-party model binaries are bundled.

The five historical models are local implementations in `D0_experiment_freeze/src/models.py`, with native PyTorch layers and no external pretrained parameters. The archived model configuration metadata records historical implementation provenance. For architecture attribution use the study bibliography, including Ronneberger et al. (U-Net, MICCAI 2015), Oktay et al. (Attention U-Net, 2018), Chen et al. (encoder-decoder with atrous separable convolution, ECCV 2018), Badrinarayanan et al. (SegNet, IEEE TPAMI 2017), and Xie et al. (SegFormer, NeurIPS 2021). Architecture names do not imply parity with another distribution.

The direct packages are installed separately. The following descriptions come from license files or metadata in the tested local wheels. Each upstream distribution carries its own full notices.

| Dependency | Local license record |
|---|---|
| PyTorch | BSD family with bundled components including Apache-2.0, LLVM exception, BSL-1.0 and MIT terms |
| NumPy | BSD-3-Clause, 0BSD, MIT, Zlib and CC0-1.0 components |
| SciPy | BSD family and bundled component notices in the wheel license file |
| pandas | BSD 3-Clause |
| Pillow | MIT-CMU |
| PyArrow | Apache-2.0 |
| Matplotlib | Matplotlib license agreement and bundled component notices |
| PyYAML, pytest | MIT |

These observations cover package metadata, not a legal determination. Review any modified third-party code, lockfile changes and all upstream notices before distributing a wheel or environment image. Dataset provenance and access decisions are separate. See [DATA_ACCESS.md](DATA_ACCESS.md).

For the later sensitivity analysis, see [the V2.4 weight notices](pretraining/README.md#rights-provenance-and-local-weight-verification). TorchVision and Transformers are installed separately. The candidate grants no rights to pretrained files or their derivatives.
