# Environment and precision

| Context | Recorded versions | Interpretation |
|---|---|---|
| Historical CUDA fits and C3 | Linux x86-64, Python 3.12.3, PyTorch 2.12.1+cu130, torchvision 0.27.1+cu130, CUDA 13.0, cuDNN 9.2, NumPy 2.4.6, SciPy 1.18.1, Pillow 12.2.0 | FP32 master parameters and BF16 autocast. The CUDA amendment in `D0_experiment_freeze/scripts/cuda_formal_entry.py` supersedes the earlier FP16 default recorded in the D0 template. PyArrow 25.0.1 ran separately for serialization. |
| Historical D2 statistics | Python 3.12.14, NumPy 2.3.5, pandas 2.2.3, PyArrow 25.0.0, PyYAML 6.0.3, SciPy 1.18.1 for D2.1 | Analysis and reference rescoring of saved outputs. |
| Controlled fits | Apple M4 Max, macOS, Python 3.12.16, PyTorch 2.15.0, NumPy 2.5.5, SciPy 1.18.1, Pillow 13.0.0 | FP32 on MPS. Determinism settings in warning mode cannot guarantee identical outputs. |
| Release tests | Apple Silicon, Python 3.12.13, PyTorch 2.14.0, NumPy 2.5.3, SciPy 1.18.1, Pillow 12.3.0, pandas 2.3.3, PyArrow 25.0.0, PyYAML 6.0.3, matplotlib 3.11.2, pytest 9.1.1 | Fresh virtual environment installed from local wheels. CPU package checks, synthetic exercises, archive reads and score replay. MPS visible. CUDA unavailable. |

Use `requirements.txt` for direct dependencies or `requirements-lock-macos-arm64.txt` for the tested local resolution. These are release-test dependencies. Original training environments were recorded separately. `python -B scripts/environment.py` reports accelerator availability and exits nonzero on a direct dependency version mismatch. Run `python -m pip check` after installation. Alternate operating systems and CUDA wheel combinations have not been validated for the new release. The extension uses POSIX file locking.

The model definitions use native PyTorch modules. A model card's package version describes the definition snapshot. Exact replays also depend on the training runtime, ordered manifests, selected checkpoint and rasterizer. Do not assume bitwise equivalence across devices or software versions.

The additional C3 evaluations ran locally on Apple Silicon MPS with FP32 tensors under Python 3.12.13, PyTorch 2.14.0, NumPy 2.5.3, SciPy 1.18.1 and Pillow 12.3.0. They include a matching eight-cell baseline. The largest absolute difference in a cell mean from its CUDA baseline was 0.274 Dice percentage points. Individual predictions can differ more. See supplement/c3_additional/C3_BASELINE_REPLAY.csv.

## V2.4 environment

Python 3.12.13, PyTorch 2.14.0, TorchVision 0.29.0 and Transformers 4.49.0 were used for the encoder comparisons. The fitting device was an Apple M4 Max using MPS FP32. Model-level synthetic mapping runs on CPU. The historical environment lock describes earlier checks. See the root requirements for the current direct dependencies.
