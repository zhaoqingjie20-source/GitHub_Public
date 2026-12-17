# Data sources and processing scope

The accompanying study describes cell eligibility, matching and spatial extraction. The tables here contain derived analytical values. For geographic layers, native observations and the conditions governing their reuse, consult the original providers.

## Forest attributes

| Input | Source and use |
|---|---|
| Protected areas | [China Nature Reserve Specimen Resource Sharing Platform](http://www.papc.cn/), 2021 boundaries applied throughout the series. National parks were digitized separately from [National Forestry and Grassland Administration master plans](https://www.forestry.gov.cn/ghjh.jhtml) |
| Forest cover | [China Land Cover Dataset, v1.0.5](https://doi.org/10.5281/zenodo.18180184), 2000, 2023 and 2024 |
| Aboveground carbon | [ESA CCI Biomass v7.0](https://doi.org/10.5285/6429d1aafe1e43b9b414e4a5a7f8b903), annual maps for 2015–2024 |
| Gross primary productivity | [MOD17A3HGF Collection 6.1](https://doi.org/10.5067/MODIS/MOD17A3HGF.061), annual Gpp and Npp_QC fields for 2001–2024 |
| Foliage height diversity | [Gridded GEDI vegetation structure metrics](https://doi.org/10.3334/ORNLDAAC/2339), 1-km FHD, 17 April 2019 to 16 March 2023 |
| Cross-sectional comparison | [GEDI L4B v2.1](https://doi.org/10.3334/ORNLDAAC/2299), 18 April 2019 to 16 March 2023 |

Carbon density uses the fixed footprint mapped as forest in both 2000 and 2024. The analysis assigns carbon to this footprint by area within each 100-m pixel. The time series follows the same footprint in all ten years. The separate L4B comparison uses valid grid area, which can include nonforest land. Both carbon datasets already incorporate the 0.47 carbon fraction.

## Matching and environmental covariates

| Field group | Source |
|---|---|
| Biome and ecoregion | Olson et al. (2001), *Terrestrial ecoregions of the world*, BioScience 51, 933–938 |
| Elevation and slope | [NASADEM HGT v001](https://doi.org/10.5067/MEASURES/NASADEM/NASADEM_HGT.001) |
| Temperature and precipitation | [TerraClimate](https://doi.org/10.1038/sdata.2017.191), 1990–2000 |
| Population | [LandScan Global 2000](https://doi.org/10.48690/1524196) |
| Urban boundaries | [Global Urban Boundaries 2000](https://data-starcloud.pcl.ac.cn/iearthdata/14), [Li et al. (2020)](https://doi.org/10.1088/1748-9326/ab9be3) |
| Roads | [Global Roads Open Access Data Set, v1](https://doi.org/10.7927/H4VD6WCT), 1980–2010 |
| Travel time | [Nelson, European Commission Joint Research Centre](https://forobs.jrc.ec.europa.eu/gam/download), travel time to the nearest city with at least 50,000 people in 2000 |
| Soil properties | [SoilGrids 2.0](https://doi.org/10.5194/soil-7-217-2021), top 30 cm |

Urban and road distances enter the analysis as derived covariates. Travel time is a separate accessibility variable. Separate inputs retain the analytical scales of the predictors.

The composite map in Fig. 1a uses the Ministry of Natural Resources of China standard base map GS(2023)2767. This artwork is excluded from the aggregate distribution.

