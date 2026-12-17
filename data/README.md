# Analytical data dictionary

These files are excluded from the aggregate distribution. The dictionary describes the inputs needed to run the full analysis.

Each row of `pairs.parquet` is one matched 1-km cell pair. Join the other pair files by `pair_id`, a unique integer. `pa_id` is the protected area code used across all samples. These codes are local to the study. T means protected and C means matched unprotected control. Blank values indicate missing support. Files are readable with `pandas.read_parquet` and `pandas.read_csv`.

## Pair observations

- `pairs.parquet` contains area category (`T_pa_type`), ecoregion (`eco`), the restricted-sample flag (`historical`), land-cover areas and environmental inputs. The flag selects 29,978 pairs in 652 areas for Supplementary Table 13. NR denotes a nature reserve, NAP a nature park and NP a national park.
- `valid_ha`, `base_ha`, `lost_ha` and `ret_ha` on each side give common valid area, 2000 forest area, forest classified as nonforest in both 2023 and 2024, and forest in both 2000 and 2024, in hectares. Loss in percent is 100 × lost / base. Loss and retention can leave a remainder because the loss criterion uses 2023 as well.
- `mass` in m² equals 1,000,000 × `T_pa_coverage` × `T_clcd_forest_frac`. Both sides receive this weight. Normalize it over eligible pairs in each area before giving areas equal weight. Areas spanning ecoregions receive the code with greatest total weight.
- `carbon.parquet` supplies annual T and C densities (`d_2015` through `d_2024`) in Mg C per hectare of the fixed endpoint forest footprint.
- `gpp_T.parquet` and `gpp_C.parquet` contain annual quality-screened GPP in kg C m⁻² yr⁻¹ and valid area fractions for 2001–2024. Retain at least 20 common years with ≥0.5 valid fraction on both sides and positive means. Convert kilograms to grams, fit linear trends against calendar year and calculate residual SD using n − 1. Divide by the original mean and multiply by 100 to obtain relative variability.
- `fhd.parquet` supplies unitless foliage height diversity and valid coverage fractions (`cov`) from native cells with at least ten observations. Each side requires coverage ≥0.5. FHD, GPP and joint samples each require at least five eligible pairs per area after filtering.
- `alternative_match.parquet` gives the control loss percentage for the match excluding baseline forest cover on 100,680 shared protected cells. The protected observations remain fixed.
- `purity.parquet` gives the smaller retained area in a pair (`ha_*`) and protected minus control density differences (`dYEAR_*`) after requiring 0%, 90% or 99% forest retention within 100-m pixels. The filtered comparisons require 50 or 90 ha on both sides. A zero density placeholder for cells with no eligible area is never used in those comparisons.
- `l4b.parquet` supplies GEDI L4B valid fractions and aboveground carbon per valid grid hectare. `main` uses the standard filters and `high` restricts quality to flag 2. The comparison is cross-sectional.

## Environmental fields

On each side, DEM is elevation, Slope_log1p and Population_log1p are log-transformed slope and population, Temperature and Precipitation describe climate, and DistanceCity, DistanceRoad and TravelTime are the three accessibility inputs. BDOD_0_30, PH_0_30, Sand_0_30 and SOC_0_30 are bulk density, pH, sand content and organic carbon in the upper 30 cm. Soil_PC1 and Soil_PC2 are their first two principal components.

Prediction uses the pairwise means of these 14 variables and the matching-record baseline forest fraction, `clcd_forest_frac`. The corresponding area fields have prefix `env_`. Balance analyses use `clcd_forest_2000_fraction` from the cell extraction. The two pair means differ by more than 10⁻⁷ in three pairs. The release retains both definitions and the analysis scales used to fit the models.

## Spatial design and predictions

- `blocks.csv` gives ordered labels for occupied 200-km squares by sample. The suffix `_shift` moves both axes by 100 km. A blank indicates an area outside that sample. Labels derive from weighted protected-cell centres and are specific to each sample. The resampling seeds are 20261214 and 20261219.
- `design/*_folds.csv` identifies each split by repeat, fold and buffer in km. For each `split_id` i, `design/*_folds.npz` stores i_train and i_test plus i_train0 through i_train2 and i_val0 through i_val2 for inner folds. Indices are zero-based positions in the corresponding area sample sorted by pa_id. Read with `numpy.load(..., allow_pickle=False)`. The partitions incorporate exclusions based on all protected and control cell centres.
- `design/*_halves.parquet` records membership in the second half (B_0 through B_19) for each of 20 spatial splits of areas with at least 40 pairs. False identifies half A. The halves exchange roles in each split.
- `prediction/*.parquet` contains one row per held-out area, target, repeat and buffer. `observed` and `mean` are the measured contrast and training mean. `ridge_*` and `rf_*` contain predictions for loss, environment or both. `depth_*` is selected tree depth. `ntrain` and `mininner` count outer training areas and the minimum inner training count. The random forest seed is 20261130.
