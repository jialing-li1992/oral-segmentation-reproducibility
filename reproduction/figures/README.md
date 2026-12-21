# Rebuild Figures A–G and S1–S2

From the extracted code root, with the dependencies installed, run

```sh
python -B figures/plot.py --out ../output/figures
```

The command uses no original images, masks or per-case identifiers. It reads aggregate records in `supplement/` and `figures/data/`. To substitute the extracted Additional file 2 root for the former, pass `--supplement /path/to/extracted/tables`. Use a fresh output directory. The program writes a vector PDF and a 600-dpi PNG per figure. It checks axis limits, overlaps and text margins, and writes a rendering report in `checks/figures.json`. No network or accelerated hardware is required.

| Figure | Input and scope |
|---|---|
| A | `data/eligibility.json` contains counts extracted from the cohort audit. The archived diagram code uses those aggregates. The article retains the original vector and embedded bitmap. |
| B | Table S4, historical SMART-OM patient overlap. |
| C | `data/scope.csv` and `data/masks.json` contain aggregate split counts and executed or canonical mask matches. The 11 distinct validation-only overlaps and the retrospective selection check use the documented audit totals. |
| D | Tables S2, S7 and S12. The script checks 30 Dice differences and intervals against a separate mask-based aggregate in `data/mask_contrasts.csv`. |
| E | `supplement/figures/FIGURE_E_*.csv` for 1,500 medians and 95 source selections. |
| F, G | `supplement/figures/FIGURES_F_G_DATA.csv` for 10 and 12 paired estimates. |
| S1 | `data/validation.csv` is the unmodified aggregate validation table `controlled/R3_validation.csv` in Additional file 2, with 1,800 checkpoints across 30 controlled fits. |
| S2 | `data/C3_ADDITIONAL_SPLIT_COMPARISON.csv` is the 12-row table in Additional file 2, directory `c3_additional`. Each point subtracts the within-dataset mean from the transfer mean on the same target. All rows use training seed 101 and the same inference backend, including the split-11 replay. |

The figures display the supplied estimates. Re-estimation needs the underlying study scores and the pairing information described in the data access guide. The script does not recover training histories, per-case outcomes or linkage from plotted points.
