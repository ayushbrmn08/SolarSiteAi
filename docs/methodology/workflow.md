# SolarSiteAI Sequential Methodology

SolarSiteAI implements a three-stage sequential pipeline that separates physical/environmental exclusion, energy potential estimation, independent suitability cutoff filtering, AHP weighting, and candidate ranking.

## Stage 1 — Exclusion Mask, Usable Area, and Energy Potential

1. **Exclusion Mask (`src/solarsiteai/core/data.py`):**
   Every exclusion criterion (restricted land cover, protected areas, supplied flood-risk value > 0.5, slope > 10°) is evaluated independently and combined via a logical **OR** operation into a binary mask (`1` = excluded, `0` = usable).
2. **Usable Area:**
   $$A = A_{\text{total}} - A_{\text{exclusion}}$$
3. **Energy Potential (`src/solarsiteai/core/energy.py`):**
   $$H = H_{\text{input}} \times F_{\text{cloud}}, \qquad E = A \times H \times \eta \times PR$$
   The supplied `ghi.tif` is treated as annual all-sky radiation (intended source ERA5-Land; actual provenance unverified), with no additional multiplier. Explicit `clear_sky` mode requires `ghi_clear_sky.tif` and a paired spatial transmission factor `cloud_factor.tif` (or a justified scalar). EarthEnv cloud frequency is a separate diagnostic, not cloud transmission, an exclusion criterion or an AHP weight. All downstream stages use the same effective radiation H. See [cloud methodology](cloud.md). Implemented via installed capacity (`1.8 ha/MWp`), thermal derating (`temp_coeff = -0.0037 /°C`, `noct_c = 45.0 °C`, `operating_irradiance_wm2 = 700 W/m²`), `performance_ratio = 0.86`, and optional spatial-CV calibration to the supplied simulation reference (attributed to PVGIS) (with automatic fallback to constant-ratio calibration if ML does not beat baseline RMSE).

## Stage 2 — Independent Cutoff Filtering and AHP Suitability

1. **Hard Threshold Cutoffs (`src/solarsiteai/core/suitability.py`):**
   Evaluated independently over Stage 1 usable cells using Stage 1 effective (cloud-corrected) radiation $H$ and rejecting any `NaN`/`NoData` cells (`max_slope_deg`, `max_dist_road_km`, `max_dist_grid_km`, `max_ndvi`, `excluded_lulc`, `min_ghi_kwh_m2`, `max_temp_c`, plus optional `min_income` which is `None`/preference-only by default). Crossing even one mandatory threshold hard-excludes the cell before weighting to prevent data drowning. The configured grid-distance and NDVI cutoffs are 40 km and 0.65, respectively; see [threshold sensitivity](threshold_sensitivity.md).
2. **AHP Weighted Overlay (`src/solarsiteai/methodology/ahp.py`):**
   $$S(x, y) = \sum_{i=1}^{n} w_i \, s_i(x, y)$$
   Computed strictly on eligible cells (`NaN` elsewhere), using the project’s provisional pairwise comparison matrix (`ahp_matrix.csv`, CR = 0.023), not surveyed expert judgments. See [parameter basis](../../ASSUMPTIONS.md).
3. **Optional ML1 Refinement (`src/solarsiteai/ml/ml_branch.py`):**
   Operates strictly inside eligible cells (`--ml-suitability`) and never re-introduces excluded locations.

The cutoff-impact audit compares the top fraction of scoreable Stage 1 usable land without Stage 2 thresholds against the actual Stage 2 mask, using the same weights and normalizing over the baseline population. Per-rule overlaps are not additive. Counterfactual scores are diagnostic only and never enter Stage 3.

## Stage 3 — Candidate Generation and Ranking

1. **Contiguous Grouping (`src/solarsiteai/core/candidates.py`):**
   Start with eligible cells in the top `45%` of suitability percentiles. Expand by one four-neighbour step, admitting only Stage 2 eligible cells in the top `55%`; connect and label the union with the same edge connectivity. Drop groups below `min_candidate_mwp = 200.0 MWp` (at least four full cells at 1 km). Expansion must not cross hard exclusions or low-ranked land; candidate area is the union of the actual retained cells, not a filled buffer or hull. `candidate_selection.csv` reconciles seed, expanded, removed, and retained areas. Set `candidate_growth_steps = 0` to disable expansion.
2. **Multi-Metric Ranking:**
   Sites are ranked by `combined_rank` (suitability + energy), `energy_rank`, and `suitability_rank`, with optional ML2 ranking (`--ml-ranking`). The top 15 statewide map uses combined rank; district-best reporting selects the highest-ranked site per primary district and assigns consecutive shortlist positions while retaining statewide ranks. Cross-district sites are assigned by largest mapped cell overlap.

The suitability and candidate maps differentiate Stage 1 exclusions and Stage 2 cutoff failures. The energy map remains scoped to Stage 1 usable land. The energy statistics report the effective radiation, temperature factor and calibration contribution actually applied to that usable region.
