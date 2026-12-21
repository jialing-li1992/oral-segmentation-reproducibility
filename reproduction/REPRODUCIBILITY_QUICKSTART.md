# Reproducibility quick start

Use the root of Additional file 4, version 2.4.1-rc1, and a new Python 3.12 environment outside it. Keep every input and result outside the sealed package.

```sh
python3.12 -m venv ../oral-env
. ../oral-env/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -B scripts/environment.py
python -B verify_candidate.py
python -B extensions/source/check_source.py
python -B -m pytest -q -p no:cacheprovider tests
python -B scripts/check_c3_v2.py supplement --self-test --out ../c3-audit
python -B scripts/manuscript_tables.py --output ../display
python -B figures/plot.py --out ../output/figures
python -B verify_candidate.py --smoke
python -B verify_candidate.py --smoke --model segformer_mit_b0
```

These commands require no clinical records. They check the aggregates, rebuild the displayed controlled tables and plots, and run synthetic examples. With the authorized upstream releases, see DATA_ACCESS.md and rebuild/all_protocols.py. With approved ordinal score files, see RESTRICTED_REPRODUCTION_GUIDE.md and scripts/recalculate.py. The split extension is separate under c3_additional/. See docs/VALIDATION.md for local evidence and limitations.

For the ImageNet sensitivity analysis, run `python -B pretraining/replay.py` and follow [the V2.4 instructions](pretraining/README.md).

For the additional source-composition and replacement comparisons, see [the v2.4.1 guide](extensions/source/README.md). Its score and mask replay paths require separately approved external inputs.
