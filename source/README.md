# Source data

This package contains 47 aggregate CSV files, comprising 16 main and 31 supplementary datasets. The table index gives their dimensions, fields and checksums. The study map, protected-area records and plot points are excluded. These tables support direct plotting of Figs. 2, 4 and 5 and Supplementary Figs. 1 and 2.

## Main figures

| Figure | Files and interpretation |
|---|---|
| 1 | `main/Fig1bc_loss.csv` and `Fig1d_matching.csv` report the mean losses and comparison of matches. |
| 2 | `main/Fig2*.csv` includes annual density and the gap (a, b), trends (b), 2024 amount decomposition (c) and nested counts (d). `Fig2c_direction_counts.csv` tabulates sign combinations for endpoint forest area and density. See also `supplementary/trajectory_paths.csv` for the denominators in panel d. `Results2_group_comparison.csv` compares reserves and parks. |
| 3 | `Fig3_Fig4_correlations.csv` includes the six common-sample correlations. `Fig3de_means.csv` and `Fig3g_paired_comparison.csv` give productivity means and paired differences in correlations. |
| 4 | `main/Fig3_Fig4_correlations.csv` includes ecoregion-centred ranks. `Fig4_predictions.csv` contains both algorithms at 200 km. |
| 5 | `main/Fig5a_coverage.csv` reports selection overlap. `Fig5b_directions.csv` and `Fig5b_summary.csv` supply panels b and c. |

## Supplementary figures and tables

Files in `supplementary/` can serve more than one analysis. Select the relevant cohort, target and block origin.

| Item | Source file stems |
|---|---|
| Supplementary Fig. 1 | Carbon_on_restricted_pairs, L4B_cross_section, L4B_weight_sensitivity |
| Supplementary Fig. 2 | SFig2 |
| Table 1 | balance_15 |
| Table 2 | pa_regression, pa_rank, gpp_pair_calibration |
| Table 3 | S3_windows, trends |
| Table 4 | S4_types |
| Table 5 | aux_weight_and_minimum_pairs, aux_purity, aux_threshold, aux_coverage95, no_loss |
| Table 6 | assoc, regional, aux_paired |
| Table 7 | prediction, error for carbon and GPP |
| Table 8 | lists, directions, split_summary |
| Table 9 | L4B_cross_section, L4B_weight_sensitivity |
| Table 10 | prediction, error and assoc for the FHD sample |
| Table 11 | lists and assoc for the joint sample. Rows with x = fhd include density, change and the partial rank correlation with change controlling for the ranks of d2015 and initialmean. The carbon-density comparison beneath the table uses trajectory_means for all pairs in the 621 common areas and for the other 1,147 areas. |
| Table 12 | prediction and error for all six joint-sample targets |
| Table 13 | S13_coverage |
| Table 14 | trajectory_means and trajectory_paths for endpoint years and three-year averages |
| Table 15 | regional, filtered to cohort = carbon, x = loss and y = change, for 14 ecoregions at each block origin (offset 0 and 0.5) |

Other files document annual GPP coverage, means, signs of paired contrasts and changes across time periods. In S13_coverage the restricted sample uses 29,978 pairs in 652 areas. The same_areas group includes all matched pairs in those areas. The remaining_areas group contains the other 1,116 areas.

## Reading the measurements

Each cohort uses its own eligible pairs. Carbon covers 1,768 areas, gpp covers 938, gedi represents foliage height diversity in 1,029 areas, and joint covers 621 areas with all six attributes on the same pairs. NR, NAP and NP indicate nature reserves, nature parks and national parks. The `eco` field gives the dominant ecoregion. Counts are `pairs`, `n_pairs` or `n_pa`.

T denotes protected cells and C controls. Loss is the control minus protected percentage of baseline forest persistently lost, in percentage points. Other contrasts subtract control from protected. The retained fraction q is the area forested in 2000 and 2024 divided by baseline forest area. Carbon amount qD, area_term and density_term use Mg C per baseline forest hectare. Annual density D and its contrasts d2015 through d2024 use Mg C per hectare of endpoint forest. Change is d2024 minus d2015. Initialmean is the two-side mean in 2015. Slopes are annual. The separate L4B estimates use Mg C per valid grid hectare.

GPP and detrended SD use g C m⁻² yr⁻¹. CV is 100 × SD / mean and its contrast uses percentage points. FHD is dimensionless. Coverage fractions range from 0 to 1.

Low and high (or lo and hi) give 95% spatial intervals from 10,000 resamples of 200-km blocks. Offset 0.5 shifts both axes by 100 km. Rho is a rank correlation and r_within uses ranks centred by ecoregion. Empty fields indicate unavailable or inapplicable values. Prediction columns loss, env and both give percentage reductions in mean squared error against the training mean. Added compares the combined model with environment alone. Negative gains indicate higher errors. RF denotes random forest. List coverage is 100 × hits / quota, with low CV ranked first. Split differences subtract the score for loss-based selection from that for density-based selection on the opposite half.


In `supplementary/no_loss.csv`, the sample consists of 45,314 pairs in 1,330 protected areas. Both cells in each pair have zero area of baseline forest classified as nonforest in both 2023 and 2024. This criterion allows temporary losses and disturbance. The calculation renormalizes weights within each area and uses the original carbon sample’s occupied blocks for the retained areas. T indicates protected cells, C controls and D their difference (T minus C).

## Carbon trajectories

`supplementary/trajectory_means.csv` and `supplementary/trajectory_paths.csv` describe changes in aboveground carbon density on land mapped as forest in both 2000 and 2024. Each protected area has equal weight. The gap is protected minus matched unprotected carbon density in Mg C per hectare of this land. Changes are end minus start. The single-year comparison uses 2015 and 2024. The sensitivity comparison averages 2015–2017 and 2022–2024 separately within each area and side before calculating changes and assigning groups. Both comparisons use the same annual satellite estimates.

In `trajectory_means.csv`, `carbon` covers all carbon pairs and `joint` covers only pairs with all six attributes in eligible areas. `common_areas_all_pairs` restores all carbon pairs in those same areas. `other_areas` covers the remaining protected areas, and `other_minus_common_areas` subtracts the mean for the common areas with all carbon pairs from the mean for the remaining areas. `control_share_pct` equals 100 times the mean change in controls divided by the decline in the mean gap. This percentage describes the arithmetic contribution of controls to the observed narrowing.

In `trajectory_paths.csv`, `parent` gives the denominator for each `group`. A strictly positive control minus protected difference in persistent forest loss defines `lower_loss`. Within that group, a positive carbon-density gap defines an advantage. Zero is included in nonpositive gaps. Among areas with positive gaps at both dates, the gap can narrow, widen or stay unchanged. The table gives the frequency of narrowing among both the end-positive areas and the areas positive at both dates. For narrowing cases the table distinguishes changes on each side, including any case of zero change on one side. `positive_every_year` requires a positive gap in all ten annual estimates. Classification by sign describes area estimates, without testing individual areas.

For the main spatial grid use `offset = 0`. At `offset = 0.5` the grid moves 100 km along both axes. The intervals are the 2.5th and 97.5th percentiles from 10,000 resamples of 200-km blocks. A single draw weights both sides, all years, and all nested sets of areas. The common-pair series uses its own block assignments. The group labels are fixed and the numerator and denominator of each proportion are recomputed within each draw. `draws` counts the replicates with a defined statistic. These intervals condition on the matched observations and omit retrieval error.
