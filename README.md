# Forest loss, carbon, productivity and canopy structure in protected areas of China

The analysis compares 110,096 matched pairs of 1-km cells across 1,768 protected areas. It asks how well lower persistent forest loss corresponds to six ecological attributes, predicts them in held-out areas and identifies areas that rank highly for each attribute.

## Contents

This distribution contains the analysis code and [47 aggregate data tables](source/README.md). These include group and regional estimates, spatial intervals, model performance summaries and mean contrasts in the two lists for each half-sample evaluation. They exclude site and cell records, the map, geographic coordinates, block and fold assignments, split membership and individual predictions.

| Analysis | Areas | Matched pairs | Outcomes |
|---|---:|---:|---|
| Carbon | 1,768 | 110,096 | Amount per baseline forest hectare, 2024 density and change in density since 2015 |
| Productivity | 938 | 74,599 | Mean annual GPP and relative interannual variability |
| Canopy structure | 1,029 | 42,002 | Foliage height diversity |
| Common sample | 621 | 28,633 | All six on identical pairs |

## Installation

Use a clean 64-bit Python environment. Run all commands from the directory containing `run.py`. No specialized hardware or network access after installation is needed. Arial is preferred for figures. Other fonts can change text spacing.

The analytical workflow was developed on Windows with Python 3.13.14. To install that environment, run

```sh
python -m pip install -r requirements.txt
```

For Debian GNU/Linux 13 on x86-64 with Python 3.12.16, use the following package versions instead.

```sh
python -m pip install -r requirements-linux.txt
```

Installation took about one minute in a clean Linux environment. Installation and runtime vary with network speed and hardware.

## Demonstration

```sh
python -B run.py --figures-only
```

On the Linux system described above, the demonstration took about 10 seconds. This command draws main Figs. 2, 4 and 5 and both supplementary figures in `Figures/`. It skips Figs. 1 and 3 because they use the map or individual observations. Run `python -B run.py --figures` to check the aggregate carbon calculations, nested counts, regional coverage and selection arithmetic before drawing the figures. Expected output includes a change of −2.19568 Mg C ha⁻¹ in the mean carbon-density gap and 1,334 of 1,768 protected areas with less persistent forest loss than their controls.

## Full analysis inputs

The aggregate files do not support refitting or resampling individual areas. The [data dictionary](data/README.md) describes the matched-pair inputs, spatial design and predictions. The full analysis also needs `source/areas/*.csv` and `source/main/sites_*.csv` for validation. The composite map `source/main/Fig1a_map.png` is needed to draw Fig. 1. Contact the corresponding author about access to these materials, subject to applicable permissions. Consult [SOURCES.md](SOURCES.md) for the original products.

If all analytical files are available, use `python -B run.py --figures` to run the full analysis. Add `--refit --jobs 4` to repeat model fitting. Without `data/pairs.parquet` the program runs only the aggregate checks and rejects `--refit`.

## What the software reproduces

The entry point is a fixed set of matched pairs with observations aggregated from the source products. The full analysis uses the analysis-scale values, block assignments, nested fold indices and within-area split memberships. It does not download or distribute the original geographic layers, rerun the initial match, extract native rasters, or reconstruct coordinates. The software reads Fig. 1a as a composite map when available. Statistical comparisons describe the matched samples and condition on this design.

| Code in `code/` | Calculation |
|---|---|
| `base.py`, `build.py` | Area weights, 200-km block resampling, matched outcomes and common support |
| `stats.py`, `windows.py`, `extra.py` | Changes, slopes, group contrasts, decomposition, rank correlations and list overlap |
| `predict.py`, `score.py` | Nested model fitting, held-out errors and relative error reductions |
| `split.py` | Opposite-half evaluations with reselection in shared resamples |
| `pa_balance.py`, `pair_calibration.py` | Standardized differences, adjustments and calibration |
| `sensitivity.py`, `S13_coverage.py` | Matching comparison, purity and weighting, GEDI L4B, restricted samples and sample counts |
| `trajectories.py` | Annual and three-year endpoint contrasts, sample comparisons and nested trajectory groups |
| `no_loss.py` | Estimate density changes in pairs with zero persistent loss on both sides and verify the corresponding table |
| `aggregate.py` | Check carbon accounting, nested counts, regional coverage and overlap arithmetic |
| `tables.py` | Assemble and compare 19 main and 30 supplementary numerical tables. The remaining supplementary file is verified by `no_loss.py`. |
| `figure_1_to_2.py`, `figure_3_to_5.py`, `SFig1.py`, `SFig2.py` | Draw figures from the supplied source tables |

With the full inputs, the program checks all four reconstructed area tables against `source/areas` and checks the calculated figure and supplementary tables against their reference CSVs. Numerical comparisons use absolute and relative tolerances of 10⁻¹⁰ for area summaries and 10⁻⁸ for final tables and predictions. For example, the control minus protected difference in loss should be 0.96035 percentage points. The protected minus control carbon-density gap should change by −2.19568 Mg C ha⁻¹ between 2015 and 2024. The full analysis ends with `Completed successfully.`

## How to adapt the analysis to other data

The scripts start with matched observations. To analyse another sample, prepare the input tables in the format given in the [data dictionary](data/README.md), using a consistent area identifier, weights, matching design and time periods. Rebuild the block assignments, spatial folds and split memberships from the new locations. Fit the models for that sample. Replace the study-specific cohort sizes and reference tables with independently checked values before running the comparisons or adapting figure labels. The supplied scripts do not process new satellite images.

Use [SHA256SUMS](SHA256SUMS) to check file integrity. Please cite the accompanying article and the underlying products used in any subsequent analysis.
