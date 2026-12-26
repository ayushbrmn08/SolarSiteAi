# Assumptions and parameter basis

The configured values below are **model inputs**, not measured conditions unless explicitly identified as observations. Reference IDs resolve to the verified bibliography in [docs/references/sources.md](docs/references/sources.md).

- **Published range / method:** a real source supports the stated range or equation; a selected value within a range is still a project choice.
- **Derived:** arithmetic from stated inputs or results from the supplied data.
- **Project choice:** a scenario, screening rule, preference or algorithm setting, not an externally validated threshold.

## Stage 1 — exclusion and usable area

| Parameter | Value | Basis |
|---|---|---|
| `cell_size_m` | 1,000 m | Analysis grid; actual grid, extent and CRS are read from the supplied rasters. Not the native resolution of all sources. |
| `max_slope_deg` | 10° | Project choice within slope limits discussed in the review table of M2 (5–15°). Slope degrees and percent grade differ. Exact raster aggregation is unconfirmed. |
| `excluded_lulc` | Water, forest, cropland, built-up (0, 1, 3, 4) | Project screening rule. M2 discusses land-use constraints; M3 focuses on suitable wasteland. Neither establishes a universal cropland prohibition. The remaining class 2 includes grass/shrub/bare land and is not necessarily legally available wasteland. |
| `max_flood_risk` | 0.5 | Project risk screen. The intended D8 preprocessing estimates cell fraction with RP100 depth above 0.5 m; both the intended depth threshold and fraction cutoff are choices. The supplied flood raster is in [0, 1], but its exact hazard definition is unverified. |
| `exclude_protected` | True | Project environmental screen (intended source D9). No buffer is applied. Not a legal determination; actual WDPA snapshot unconfirmed. |
| Missing mandatory raster data | Excluded | Technical validity requirement for the screening and scoring workflow. |

An OR mask prevents double-counting overlapping exclusions. The supplied study mask defines the accounting region; this is not an independent survey of administrative area.

## Stage 1 — energy

| Parameter | Value | Basis |
|---|---|---|
| `land_use_ha_per_mwp` | 1.8 ha/MWp | Project capacity-density assumption, approximately 4.45 acres/MWp (unit conversion). M4 uses at least 5 acres/MW for solar parks; the park-level requirement is not identical to this assumption, and MW need not mean MWp. No claim that 1.8 is an official norm. |
| `temp_coeff` | −0.0037 /°C (−0.37%/°C) | Selected within the c-Si range in M5 (−0.3 to −0.5%/°C); not a measured or module-specific coefficient. |
| `noct_c` | 45°C | Selected within the 42–50°C range in M5; not a site or module measurement. |
| Cell-temperature approximation | T_air + (NOCT − 20) × G / 800 | NOCT relation supported by M6, Eq. (1). Uses the supplied mean air temperature instead of hourly operating conditions. |
| `operating_irradiance_wm2` | 700 W/m² | Project representative-irradiance assumption for temperature rise, not measured operational irradiance. |
| `performance_ratio` | 0.86 | Project residual system-loss multiplier, derived as 1 − 0.14 from the system-loss conventions in M7 and M8. Thermal derating is modeled separately; 0.86 is not a measured whole-system performance ratio. PVGIS and PVWatts have additional models not identical to this implementation. |
| `radiation_mode` | `all_sky` | The intended all-sky GHI (D1) already accounts for clouds; no additional attenuation is applied. |
| `cloud_cover_factor` | 1.0 | Default, no additional correction in all-sky mode. For explicit clear-sky mode, use the paired D2 raster or a justified scalar sensitivity assumption; never combine both. |
| `cloud_frequency.tif` | Fraction [0,1] | Supplied historical cloud-occurrence diagnostic (attributed to D3). Not an irradiance-loss fraction, cutoff, or weighted suitability input. |

The implemented annual energy model is installed DC capacity times annual specific yield:

- Capacity (kWp) = 1,000 × usable cell area (ha) / land-use assumption (ha/MWp).
- Specific yield (kWh/kWp/year) = (H / G_STC) × [1 + β × (T_cell − 25°C)] × PR, where G_STC = 1 kW/m², the STC reference irradiance; dividing by its numerical value in these units is implicit in the code.
- E (kWh/year) = capacity × specific yield.

This is a capacity-based form of E = A × H × η × PR: the installed capacity per land area already represents the combined module efficiency and land coverage, and the thermal factor adjusts it. No independent module efficiency is fitted or multiplied twice. The code uses horizontal radiation, not an explicit plane-of-array model. An optional correction fitted to the supplied PV simulation reference may account for some model differences, but does not prove a specific tilt gain or actual yield.

The paired clear-sky factor is H_all_sky / H_clear_sky from the same ERA5 source and period. See [cloud methodology](docs/methodology/cloud.md). The derived factor reconstructs paired all-sky irradiation, not an independent observation of cloud loss.

## Stage 2 — independent hard cutoffs

All thresholds here are project screening choices, not standards or validated siting requirements. M2 supports consideration of these criteria, not the specific numerical values below.

| Parameter | Value | Interpretation |
|---|---|---|
| `max_dist_road_km` | 25 km | Maximum distance from the designated road features. |
| `max_dist_grid_km` | 40 km | Maximum distance from the designated power infrastructure. |
| `max_ndvi` | 0.65 | High vegetation-index cutoff; NDVI is not a direct measure of canopy density. |
| `min_ghi_kwh_m2` | 1,000 kWh/m²/year | Minimum effective annual irradiation. |
| `max_temp_c` | 45°C | Maximum supplied mean air temperature. |
| `min_income` | None | Preference-only by default; optional hard minimum in [0,1]. Economic proxy source is unconfirmed. |

Any failed enabled cutoff disqualifies a cell before the AHP overlay. Disabling a threshold does not make the associated input a measured or reliable quantity.

## Stage 2 — AHP, Stage 3 — ranking and ML

| Setting | Value | Basis |
|---|---|---|
| `weighting` | AHP | M1 supports pairwise comparison and consistency assessment; entropy weighting is an alternative in the implementation. |
| AHP matrix | `src/solarsiteai/methodology/ahp_matrix.csv` | Provisional project judgments, not sourced individual comparisons or surveyed expert responses. CR = 0.023 is computed internal consistency, not expert agreement or external validity. |
| `candidate_top_fraction` | 0.45 | Scenario choice: seed the top 45% of Stage 2 eligible cells by suitability percentile. |
| `candidate_growth_fraction` | 0.55 | Expansion constraint: grow only into the top 55% of Stage 2 eligible cells. |
| `candidate_growth_steps` | 1 | Four-neighbour steps; one cell edge (~1 km) on the supplied grid. Zero restores seed-only grouping. |
| `min_candidate_mwp` | 200 MWp | Larger-site screening choice; 360 ha nominally, rounded up to four 100 ha cells. Not a regulatory definition of utility-scale solar. |
| `candidate_display_top` | 15 | Statewide map display count; does not filter the candidate table or alter rankings. |
| `rank_suitability_weight`, `rank_energy_weight` | 0.50, 0.50 | Project ranking preferences. |
| `n_reference_points`, `block_size_cells`, `n_splits`, `seed` | 300, 40, 5, 42 | Sample and spatial cross-validation configuration. Supplied CSV has 300 rows, attributed to PVGIS simulations (D13); request logs absent. |
| `enable_ml_suitability_refinement`, `ml_suitability_blend` | False, 0.25 | Experimental branch; without independent labels it learns from AHP scores. |
| `enable_ml_candidate_ranking` | False | Experimental branch learning from existing combined scores, not observed siting outcomes. |

The printed model metrics compare predicted values with the supplied simulation reference in spatial cross-validation; they do not evaluate measured energy generation. Input provenance affects how confidently those metrics can be interpreted.

## Standalone indices

The presets in `src/solarsiteai/indices/indices_config.json`, including index weights, environmental class scores, eligibility classes and priority fraction, are project choices. They describe relative priorities, not measured environmental impact, cost, household electrification or legal eligibility. Night lights, if used, are an indirect activity proxy.

## Limits on interpretation

- The supplied study grid yields 6,775 km² passing Stage 1 and 6,771 km² passing Stage 2. See [threshold sensitivity](docs/methodology/threshold_sensitivity.md) for the observed effect of relaxing the three cutoffs. These adjustments are screening assumptions, not engineering or regulatory limits. M3 reports a national wasteland-based estimate; the area definitions and screens differ, so the figures cannot be directly compared. This project estimates theoretical scenario potential, not certified available land or an electricity-generation forecast.
- Radiation and weather inputs are modeled at their source resolution; resampling to 1 km does not generate independent local measurements. The EarthEnv historic period differs from the intended 2015–2024 all-sky baseline.
- Original local GIS exports and the PV reference CSV lack a complete source trail. Unknown acquisition dates, layer semantics, original release versions, calibration request settings and the exact district geometry version must be established before claims of full reproducibility or source-specific empirical validation. The district dataset itself is identified as geoBoundaries gbOpen India ADM2 (2021), reference D14. See [input verification](docs/input_validation.md).
