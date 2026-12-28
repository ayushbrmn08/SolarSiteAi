# SolarSiteAi

**A remote-sensing, GIS, Analytic Hierarchy Process (AHP), and machine-learning framework for utility-scale solar farm energy potential estimation and site suitability assessment using satellite data.**

Minor Project — Department of Computer Science and Engineering, Indian Institute of Information Technology Ranchi.

| | |
|---|---|
| **Authors** | Ayush Burman (2023UG1010), Pritam Das (2023UG1032) |
| **Supervisor** | Dr. Dhiran Mahto |
| **Case Study Region** | Jharkhand, India (generalizable to any region with prepared geospatial layers) |

<p align="center">
  <img src="docs/images/decision_map.png" width="95%" alt="Decision map showing candidate solar farm areas, excluded land, power grid, main roads, and district boundaries in Jharkhand">
</p>

*Representative decision map for Jharkhand showing candidate solar areas (orange), Stage 1 exclusions (grey), Stage 2 cutoff failures (purple), other eligible land (pale green), power grid (blue), main roads (brown), and district boundaries.*

---

## Contents

[Objectives and Key Features](#objectives-and-key-features) · [Methodology](#methodology) · [Data Sources and Parameters](#data-sources-and-parameters) · [Installation and Execution](#installation-and-execution) · [Results: Jharkhand Case Study](#results-jharkhand-case-study) · [Additional Features](#additional-features) · [Limitations and Future Research](#limitations-and-future-research) · [Repository Structure](#repository-structure) · [References and Acknowledgements](#references-and-acknowledgements) · [License](#license)

---

## Objectives and Key Features

Selecting utility-scale solar farm sites requires evaluating solar resource availability, terrain constraints, environmental protection, land cover, and infrastructure access without allowing favorable performance in one factor to conceal critical physical or environmental restrictions in another. SolarSiteAi addresses this through a sequential, reproducible geospatial pipeline:

* **Usable-Area Identification:** Evaluates physical and environmental exclusion rules independently and combines them via logical **OR** to produce a binary exclusion mask (`1` = excluded, `0` = usable) and usable area $A = A_{\text{total}} - A_{\text{exclusion}}$.
* **Energy Potential Estimation:** Computes annual photovoltaic (PV) electricity potential over usable land using a physics-based yield formulation ($E = A \times H \times \eta \times PR$) with all-sky radiation by default, optional explicit clear-sky cloud correction, thermal derating, and residual system-loss multiplier ($PR = 0.86$).
* **Solar Site Suitability Assessment:** Applies independent hard cutoff thresholds to mandatory suitability criteria prior to weighting (preventing data drowning), then computes Analytic Hierarchy Process (AHP) weighted suitability strictly over eligible locations.
* **Candidate Generation and Ranking:** Seeds candidate areas from the highest-suitability 45% of eligible cells, expands through eligible neighbouring cells, groups connected sites meeting a 200 MWp scenario minimum, and ranks them by suitability and energy.
* **Optional Machine-Learning Extensions:** Supports PVGIS-reference energy calibration (`src/solarsiteai/core/energy.py`) alongside optional ML branches for suitability refinement (`--ml-suitability`) and candidate ranking (`--ml-ranking`) that strictly respect hard exclusions and complement—rather than replace—the deterministic AHP framework.

---

## Methodology

The pipeline executes three sequential stages on a common 1 km projected metric grid.

```mermaid
flowchart TD
    SAT["Satellite & Geospatial Data"]

    subgraph ENERGY["1. Energy Potential Calculation"]
        EXC["Exclusion Criteria"]
        OR{"OR Operation"}
        MASK["Exclusion Mask (0 or 1)"]
        AREA["Usable Area = Total Area - Exclusion Area"]

        PVGIS["All-Sky Solar Radiation (ghi.tif)"]
        CLEAR["Optional clear-sky GHI × transmission factor"]
        H["Effective Annual Radiation (H)"]

        ETA["Capacity Density & Thermal Derating (η)"]
        PR["Residual System-Loss Factor (PR = 0.86)"]

        E["Energy Potential: E = A × H × η × PR"]

        EXC --> OR --> MASK --> AREA
        PVGIS -->|"Default: already accounts for clouds"| H
        CLEAR -->|"Explicit clear_sky mode only"| H
        AREA --> E
        H --> E
        ETA --> E
        PR --> E
    end

    subgraph SUIT["2. Suitability Assessment"]
        CRIT["Suitability Criteria"]
        CUTOFF["Independent Threshold / Cutoff Check"]
        FILTER["Hard-Exclude Locations Crossing Thresholds"]
        AHP["AHP Weighted Suitability Calculation"]
        SCORE["Final Suitability Map (Eligible Cells Only)"]

        CRIT --> CUTOFF --> FILTER --> AHP --> SCORE
    end

    subgraph RANK["3. Candidate Generation & Ranking"]
        GROUP["Top 45% Seeds + Constrained Eligible Growth"]
        CAND["Generate Candidate Sites"]
        RANKING["Rank Candidates (Suitability & Energy)"]

        GROUP --> CAND --> RANKING
    end

    SAT --> EXC
    SAT --> PVGIS
    SAT -.-> CLEAR
    SAT --> CF["EarthEnv Cloud Frequency"]
    CF --> DIAG["Cloud diagnostics only (maps and statistics)"]
    SAT --> CRIT

    MASK -.-> FILTER
    E --> CRIT
    FILTER --> AHP
    AHP --> SCORE
    SCORE --> GROUP

    FILTER -.-> ML1["Optional ML Refinement (ML1)"]
    RANKING -.-> ML2["Optional ML Ranking (ML2)"]
```

### 1. Exclusion Criteria, Cutoff Thresholds, and Suitability Criteria

To maintain methodological clarity, the pipeline separates three distinct operations:

1. **Exclusion Criteria (Stage 1 — `src/solarsiteai/core/data.py`):** Screen out land under the project’s physical and environmental rules (water bodies, forests, cropland, built-up areas, protected areas, high flood-risk values, and steep slopes) to establish physically usable land.
2. **Cutoff Thresholds (Stage 2a — `src/solarsiteai/core/suitability.py`):** Independently evaluate each suitability criterion over the Stage 1 usable region and hard-exclude any cell that violates a mandatory threshold (for example, excessive distance from roads or grid, high NDVI canopy density, insufficient radiation, or extreme temperature).
3. **Suitability Criteria (Stage 2b — `src/solarsiteai/core/suitability.py`):** Normalize and weight the relative quality of the remaining eligible land using AHP.

### 2. Stage 1: Exclusion Mask, Usable Area, and Energy Potential

* **Exclusion Mask Generation (`data.build_exclusion_mask`):** Each Stage 1 exclusion rule is evaluated independently and combined via a logical **OR** operation into a binary `uint8` grid (`1` = excluded if any rule triggers; `0` = usable).
* **Usable-Area Calculation (`data.usable_area_summary`):** Inside the study-area boundary, usable area is computed as:

$$A = A_{\text{total}} - A_{\text{exclusion}}$$

* **Solar Radiation and Cloud Correction (`src/solarsiteai/core/cloud.py`):** The default `all_sky` mode uses the supplied annual GHI (`ghi.tif`), treated as all-sky radiation. The intended ERA5-Land source already includes atmospheric cloud effects; the original raster lacks source and date metadata. In explicit `clear_sky` mode, effective radiation is calculated from a separate clear-sky reference and a transmission factor:

$$H_{\text{all-sky}} = H_{\text{clear-sky}} \times F_{\text{cloud}}, \qquad F_{\text{cloud}} = \frac{H_{\text{all-sky, paired}}}{H_{\text{clear-sky, paired}}}$$

  Both modes share a single effective radiation field throughout the energy calculation, suitability cutoffs, AHP and candidate ranking. The supplied reference CSV (attributed to PVGIS) remains an optional simulation reference for spatial-CV energy calibration (with automatic fallback to constant-ratio calibration when ML does not improve RMSE).

* **Cloud diagnostics:** The supplied mean annual cloud frequency (attributed to EarthEnv MODIS) (`cloud_frequency.tif`, 0–1) describes historical cloud occurrence during 2000–2014. It is used for a cloud-frequency map, scoped summary statistics and candidate-level diagnostics, not as an irradiance transmission multiplier or additional AHP criterion. Applying `1 - cloud_frequency` to all-sky GHI would double-count clouds and would incorrectly assume that every cloudy observation blocks all sunlight. See [cloud methodology](docs/methodology/cloud.md).
* **Energy Potential Calculation (`energy.annual_energy_kwh`):** Annual PV electricity output per usable cell is calculated from installed capacity and specific yield:

$$\text{Capacity (kWp)} = \frac{A_{\text{cell (ha)}}}{1.8\text{ ha/MWp}} \times 1000, \qquad Y_{\text{specific}} = \frac{H}{G_{\text{STC}}} \times \bigl(1 + \beta (T_{\text{cell}} - 25)\bigr) \times PR$$

$$E = \text{Capacity} \times Y_{\text{specific}} $$

  Here $G_{\text{STC}} = 1\text{ kW/m}^2$ is standard test irradiance (the numerical division is implicit in the code), and $T_{\text{cell}} = T_{\text{air}} + (\text{NOCT} - 20) \times G / 800$. The capacity per unit land area represents module efficiency combined with land coverage; the model does not assume or multiply an independent module efficiency. Thermal derating uses the selected values $\beta = -0.37\%/^\circ\text{C}$, $\text{NOCT} = 45^\circ\text{C}$ and $G = 700\text{ W/m}^2$. The configuration parameter `performance_ratio` is 0.86, a residual system-loss assumption, not measured overall PR. See [parameter basis](ASSUMPTIONS.md) (M4–M8).

### 3. Stage 2: Independent Cutoff Filtering and AHP Weighted Overlay

* **Independent Threshold Cutoff Mechanism (`suitability.apply_suitability_cutoffs`):** Every mandatory criterion is checked independently against its defined cutoff threshold over Stage 1 usable land, using Stage 1 effective (cloud-corrected) radiation $H$ and rejecting any cell with missing (`NaN`/`NoData`) values. Failing even one mandatory criterion hard-excludes the cell before AHP weighting, preventing **data drowning**. Economic activity (`income`) is classified as a **preference-only** criterion by default (`min_income = None`) so rural low-activity areas are not barred unless a threshold is explicitly configured.
* **AHP Weighted Overlay (`suitability.compute_suitability`):** For eligible cells only, each criterion is min–max normalized to $[0, 1]$ (`1` = best) and combined via:

$$S(x, y) = \sum_{i=1}^{n} w_i \, s_i(x, y)$$

  Excluded cells receive `NaN` in the production suitability map and are never ranked. Criterion weights $w_i$ are derived from Saaty's 1–9 pairwise comparison matrix (`src/solarsiteai/methodology/ahp_matrix.csv`) using the principal eigenvector method (`src/solarsiteai/methodology/ahp.py`), yielding **CR = 0.023**. The pairwise entries are provisional project judgments, not surveyed expert data. The consistency ratio measures internal consistency only (M1 in [references](docs/references/sources.md)).

**Cutoff-impact audit:** The diagnostic `cutoff_impact.csv` uses the selected weights to score and rank valid Stage 1 usable cells hypothetically, without Stage 2 thresholds. It reports how many of the top-ranked baseline cells fail each cutoff and how many fail any cutoff (unique union). It never changes the actual eligibility, suitability or candidate results. Missing-data cells are not scored.

### 4. Stage 3: Candidate Generation and Ranking

The larger-site screening scenario starts from the top **45%** of Stage 2 eligible cells. It expands each seed set by one edge-adjacent grid step into cells within the top **55%** of eligible suitability percentiles, using constrained binary dilation. Expansion cannot enter Stage 1 excluded land, Stage 2 cutoff failures, missing-percentile cells, or land below the growth threshold. The union is grouped by four-neighbour connected-component labeling (`scipy.ndimage.label`); each retained area must meet the **200 MWp** minimum (360 ha nominally, or at least four whole 100 ha cells on the 1 km grid).

The 45% is the seed fraction, not the final selected area: expansion may add cells, while capacity filtering removes small groups. The actual area is recorded in `candidate_selection.csv`. Each retained candidate uses only its grouped cells for area, capacity, mean suitability, and summed energy. Sites are ranked by:

* `combined_rank` (`combined_score`): Equal-weight (`0.50 / 0.50`) combination of normalized `mean_suitability_score` and `annual_energy_GWh`.
* `energy_rank`: Ranked by total annual energy potential (GWh/year).
* `suitability_rank`: Ranked by mean AHP suitability score.

The statewide maps show the highest 15 combined ranks by default; `candidate_areas.csv` retains every qualifying site. When district geometry is available, the separate district-best map and CSV show the highest-ranked candidate assigned to each represented district. A candidate crossing boundaries is assigned once, to the district with the largest number of mapped candidate cells (ties follow rasterized district ID); unassigned candidates remain in the statewide list. The district map numbers and CSV field `district_shortlist_rank` show consecutive shortlist positions; the original `combined_rank` is retained as the statewide rank. Statewide ranks are never changed to improve geographic representation.

All five scenario settings are in `config.py`. The earlier 30% clustering scenario can be reproduced by setting `candidate_top_fraction = 0.30` and `candidate_growth_fraction = 0.40` (keeping the one-step growth and 200 MWp minimum). To reproduce the previous seed-only grouping, set `candidate_top_fraction = 0.10`, `candidate_growth_steps = 0`, `min_candidate_mwp = 50.0`, and optionally `candidate_display_top = 10`. When growth is enabled, `candidate_growth_fraction` must be at least the seed fraction. The scenario does not relax any Stage 1 or Stage 2 threshold.

---

## Data Sources and Parameters

Numerical model parameters and their evidence status are documented in [`ASSUMPTIONS.md`](ASSUMPTIONS.md), and definitions are in [`config.py`](config.py). All original supplied rasters lack provider, acquisition period and processing metadata; the preparation scripts establish intended sources, not verified export histories. The paired ERA5 rasters have verified metadata and a documented conversion. See the [source bibliography and provenance register](docs/references/sources.md).

### Input Geospatial Datasets

| Layer (`real_data/`) | Description as used by the project | Intended/reported source (see reference IDs) |
|---|---|---|
| `ghi.tif`, `temp.tif` | Annual all-sky GHI (kWh/m²/year), mean air temperature (°C) | D1, ERA5-Land; original export unverified |
| `slope.tif` | Slope (degrees) | D5, SRTM |
| `lulc.tif` | Land cover (0 water, 1 forest, 2 bare/grass/shrub, 3 cropland, 4 built-up) | D6, ESA WorldCover |
| `ndvi.tif` | Vegetation index | D7, Sentinel-2 |
| `flood.tif` | Flood-risk value (0–1); exact hazard definition unconfirmed | D8, intended JRC/GloFAS |
| `protected.tif` | Binary protected-area mask | D9, intended WDPA; snapshot unknown |
| `dist_road.tif`, `dist_grid.tif` | Distances to designated infrastructure (km) | D12, reported OSM |
| `income.tif` | Normalized economic-activity proxy | D10, intended VIIRS or alternate preparation; actual source unknown |
| `inside.tif` | Binary study-area mask | D11, intended GAUL |
| `cloud_frequency.tif` | Historical cloud frequency (0–1); diagnostic only | D3–D4, reported EarthEnv |
| `ghi_clear_sky.tif`, `cloud_factor.tif` | Paired clear-sky GHI and transmission factor | D2, verified ERA5 conversion (2015–2024) |
| `ghi_era5_all_sky.tif` | Paired all-sky GHI; cross-check only | D2, verified ERA5 conversion |
| `pv_reference.csv` | Simulation reference yields, not metered output | D13, attributed to PVGIS; requests unverified |
| `districts.geojson` | Supplied district overlay (2021 boundary year) | D14, geoBoundaries gbOpen India ADM2; source identified by feature IDs, exact download version unverified |
| `places_context.geojson` | Optional populated-place labels and nearest-place distances, not a model criterion | D15, GeoNames via geonamescache 3.0.2, cities1000 subset around raster |
| `roads_context.geojson` | Optional named road vectors (map annotations only; not bundled) | D12, OpenStreetMap via optional export script |


### Thresholds and Energy Parameters

| Category | Parameter (`config.py`) | Default Value |
|---|---|---|
| **Stage 1 Exclusions** | `max_slope_deg`, `max_flood_risk`, `excluded_lulc`, `exclude_protected` | `10.0°`, `0.5`, `(0, 1, 3, 4)`, `True` |
| **Stage 2 Cutoffs** | `max_dist_road_km`, `max_dist_grid_km`, `max_ndvi`, `min_ghi_kwh_m2`, `max_temp_c`, `min_income` | `25.0 km`, `40.0 km`, `0.65`, `1000.0`, `45.0°C`, `None` (preference-only) |
| **Radiation mode** | `radiation_mode` | `all_sky` (no additional multiplier) |
| **Energy Physics** | `land_use_ha_per_mwp`, `temp_coeff`, `noct_c`, `operating_irradiance_wm2`, `performance_ratio`, `cloud_cover_factor` | `1.8 ha/MWp`, `-0.0037 /°C`, `45.0°C`, `700 W/m²`, `0.86`, `1.0` |
| **Candidate Sites** | `candidate_top_fraction`, `candidate_growth_fraction`, `candidate_growth_steps`, `min_candidate_mwp` | `0.45`, `0.55`, `1`, `200.0 MWp` |
| **Candidate Ranking & Display** | `rank_suitability_weight`, `rank_energy_weight`, `candidate_display_top` | `0.50`, `0.50`, `15` |

The configured numerical limits were relaxed from 5° slope, 30 km grid distance and NDVI 0.60 after comparing their effects on the supplied rasters. Environmental and land-cover exclusions are unchanged. See [threshold sensitivity](docs/methodology/threshold_sensitivity.md) for baseline comparisons and interpretation.

### AHP Criterion Weights (`src/solarsiteai/methodology/ahp_matrix.csv`, CR = 0.023)

| Criterion | Direction | AHP Weight |
|---|---|---|
| Solar radiation (`ghi`) | Benefit (higher is better) | 0.375 |
| Distance to power grid (`dist_grid`) | Cost (lower is better) | 0.222 |
| Terrain slope (`slope`) | Cost (lower is better) | 0.152 |
| Distance to roads (`dist_road`) | Cost (lower is better) | 0.093 |
| Air temperature (`temp`) | Cost (lower is better) | 0.064 |
| Vegetation cover (`ndvi`) | Cost (lower is better) | 0.059 |
| Economic activity (`income`) | Benefit (higher is better) | 0.036 |

---

## Installation and Execution

### Requirements

Python 3.9 or newer is required.

```bash
cd SolarSiteAI
pip install -r requirements.txt
```

### Data Preparation

The complete local distribution ZIP includes the prepared Jharkhand inputs in `real_data/` and the generated case-study results in `outputs/`. Both directories are excluded entirely from version control. After extracting the ZIP and installing the dependencies, you can run the pipeline directly. When starting from a Git clone without the data, prepare the GeoTIFFs on a common CRS, extent and resolution:

1. **Satellite & GIS Rasters:** Run `data_prep/earth_engine/gee_export_region.js` in the Google Earth Engine Code Editor and place the exported GeoTIFFs in `real_data/`.
2. **Infrastructure Distances:** Run `python data_prep/osm/make_distance_layers.py` to generate `dist_road.tif` and `dist_grid.tif` from OpenStreetMap.
3. **Optional Inputs:** Run `python data_prep/pvgis/fetch_pvgis_reference.py` for `pv_reference.csv` (PVGIS energy calibration), place `districts.geojson` in `real_data/` for district summaries, and use `data_prep/earth_engine/export_cloud_frequency.js` to obtain the diagnostic cloud layer. For explicit clear-sky correction, download paired ERA5 monthly averaged radiation from the CDS and convert the NetCDF with `data_prep/era5/convert_cds_radiation.py` (see [cloud methodology](docs/methodology/cloud.md)). The Earth Engine hourly export is an alternative, but large tasks can fail; the bundled inputs were generated from CDS monthly data.

4. **Optional district map context:** The distribution includes `places_context.geojson`. To recreate it: `pip install geonamescache==3.0.2`, then `python data_prep/geonames/make_place_layer.py`. To add road classes/names or route references on maps, optionally run `python data_prep/osm/export_road_context.py` (Overpass network access required). Neither changes existing model inputs.

*Portability:* To apply the pipeline to another region, update `COUNTRY`, `REGION`, and `CRS` in `data_prep/earth_engine/gee_export_region.js`, re-run data preparation, and review regional thresholds in `config.py`.

### Running the Pipeline and Tests

The pipeline creates its output directories automatically as needed. Maps, CSV tables and reports remain local in `outputs/`; no empty output folders or placeholder files need to be tracked by Git. The representative maps in `docs/images/` are separate documentation assets and are subject to the applicable dataset attribution and use terms.

```bash
python run_pipeline.py                               # Run Stage 1 -> 2 -> 3 and save maps to outputs/maps/
python run_pipeline.py --tables                      # Also export CSV tables and diagnostic charts
python run_pipeline.py --tables --ml-suitability     # Enable optional ML1 suitability refinement
python run_pipeline.py --tables --ml-ranking         # Enable optional ML2 candidate ranking

python tests/test_workflow.py                        # End-to-end sequential workflow & anti-data-drowning tests
python tests/test_energy.py                          # Stage 1 energy tests
python tests/test_cloud.py                           # Cloud modes, validation, cutoffs and diagnostics
python tests/test_suitability.py                     # Stage 2 cutoffs, AHP & sensitivity tests
python tests/test_candidates.py                      # Stage 3 candidate grouping & ranking tests
python tests/test_indices.py                         # Standalone index module tests
```

### Optional explicit cloud correction

Both radiation modes are ready to run with the included data. Aligned `ghi_clear_sky.tif` and `cloud_factor.tif` generated from the supplied 2015–2024 ERA5 monthly NetCDF are already in `real_data/`. For explicit clear-sky correction, run:

```bash
python run_pipeline.py --tables --radiation-mode clear_sky
```

Explicit-mode outputs are separated under `outputs/maps/clear_sky/`, `outputs/tables/clear_sky/` and `outputs/reports/clear_sky/`. The bundled all-sky results are not overwritten. The original `ghi.tif` remains in the project. Cloud frequency alone cannot activate clear-sky mode.

The explicit-mode case study reconstructs the paired ERA5 all-sky annual radiation, which differs slightly from the original supplied all-sky baseline. Across the study area, the mean clear-sky GHI is **2,232.61 kWh/m²/year**, effective GHI is **1,801.94 kWh/m²/year**, and the mean of per-cell transmission factors is **0.8071** (19.29% mean relative radiation reduction). All 80,019 study cells have valid paired radiation. The explicit-mode run yields 6,775 usable cells, 6,771 eligible cells, and 155 grouped candidate sites (959 km²); theoretical full-build-out energy over usable land is 565,920 GWh/year. Differences from the default results reflect the paired ERA5 field and recalibrated energy model, not a second correction applied to the original all-sky raster.

See [cloud methodology](docs/methodology/cloud.md) for conversion, limitations and provenance.


---

## Results: Jharkhand Case Study

The bundled Jharkhand dataset was evaluated using the sequential workflow on a 1 km grid (`380 × 481` cells), with 300 supplied simulation reference points attributed to PVGIS and the default AHP and exclusion thresholds. The packaged run used the Gradient Boosting fallback (XGBoost was unavailable in the validation environment); the optional suitability and candidate-ranking ML branches were left disabled. The supplied GeoTIFFs and district geometry were read and checked using GDAL in the validation environment because Rasterio was unavailable. The scientific and statistical pipeline calculations are unchanged.

| Metric | Packaged case study result |
|---|---|
| Total study area | 80,019 km² |
| Stage 1 excluded land | 73,244 km² |
| Stage 1 usable land | 6,775 km² (8.5% of study area) |
| Stage 2 eligible land | 6,771 km² |
| Additional Stage 2 exclusions | 4 km² (grid distance) |
| Top 45% without Stage 2 thresholds | 3,049 cells; 0 rejected by Stage 2 cutoffs |
| Stage 3 seed area | 3,047 km² (45.00% of eligible land) |
| Area after constrained growth | 3,209 km² (47.39% of eligible land) |
| Candidate areas identified | 155 sites (976 km² total; 14.41% of eligible land) |
| Largest candidate | 30 km² (3,000 ha) |
| Districts with an assigned qualifying candidate | 17 |
| Theoretical annual energy (all usable land) | 565,965 GWh/year (376.4 GWp installed capacity); low/high scenarios 476,290–859,909 GWh/year |
| Theoretical annual energy (Stage 2 eligible land) | 565,631 GWh/year |
| Theoretical annual energy (candidate areas) | 82,088 GWh/year (54.2 GWp installed capacity) |
| Leading districts by candidate energy in the supplied boundary overlay | Ranchi, Giridih, Bokaro, Dhanbad, Hazaribagh |
| Energy calibration (mean spatial-CV RMSE) | 8.495 kWh/kWp/year (gradient boosting), versus 11.032 for constant-ratio calibration and 76.648 for physics-only |

The broader candidate-selection scenario retains 98 km² (of 402 km² eligible) in Dhanbad, 125 km² (of 840 km² eligible) in Giridih, and 108 km² (of 411 km² eligible) in Bokaro. Their highest-ranked primary-district sites are statewide ranks 13, 4, and 5 respectively. District area totals reflect the district’s actual cell overlap; each site is assigned to a single primary district for the separate shortlist.

All generated maps and diagnostic figures, including both radiation modes and all three index presets, are available in the [findings gallery](docs/findings.md).

### District-wise eligible land (additional finding)

The [district eligibility atlas](docs/district_eligibility.md) maps the Stage 2 eligible cells in each of the 24 represented districts, not just the final Stage 3 solar farm candidates. Every district has eligible land in the supplied run, including seven districts with no retained candidate footprint. For example, Dumka has 497 km² eligible and Dhanbad has 402 km² eligible, of which 98 km² is retained in the default scenario.

<p align="center">
  <img src="docs/images/district_eligibility/individual/16-dhanbad.png" width="65%" alt="Dhanbad eligibility map: green unretained eligible cells and orange retained candidate footprints">
</p>

*Dhanbad: the green and orange cells together represent all eligible land. View [all 24 district maps and the atlas](docs/district_eligibility.md). The boundary-overlay remainder is reconciled separately (39 km² eligible, including 1 km² retained in the default scenario), preserving the statewide totals. The analysis and ranks are unchanged.*

With district geometry supplied, maps are generated automatically in `outputs/maps/district_eligibility/`. Use `--tables` to export `district_eligibility_summary.csv` and `district_eligible_cells.csv` with cell-centre coordinates. Individual district maps now also display main-road raster cells and GeoNames populated places, including nearby places outside the district for orientation. The summary includes median and mean road-grid distance and the share of eligible cells within 5 km; the cell inventory includes road-grid distance and the nearest supplied populated place (straight-line distance). Named road/route references are shown only with an optional actual vector layer. These annotations are reporting-only; the original road distance layer remains the scoring input. Results for explicit clear-sky mode are saved separately as usual.


These are computed scenario results over the supplied study mask and comparisons with the supplied simulation-reference CSV, not measured generation, confirmed deployable capacity or independently validated source-specific estimates. See [input and run verification](docs/input_validation.md) for scope, limitations and reproduction details.

The cutoff-impact audit shows that the four additional exclusions do not intersect the baseline top 45% in the default case study. The hard-cutoff mechanism remains mandatory, but these results do not demonstrate data drowning among the highest-scoring locations at the chosen thresholds.

### Ranked candidate maps

<p align="center">
  <img src="docs/images/ranked_top15_map.png" width="100%" alt="Top 15 statewide solar farm candidate sites ranked by combined suitability and energy">
</p>

*Top 15 statewide candidates, shown with their original combined ranks, area, capacity and theoretical annual energy.*

<p align="center">
  <img src="docs/images/district_best_candidates_map.png" width="100%" alt="Highest-ranked qualifying solar candidate site in each represented district of Jharkhand">
</p>

*District-wise ranked shortlist: the best qualifying candidate in each represented district. Map numbers identify positions 1–17 in this shortlist; the table also reports the original statewide rank. Cross-district sites are assigned by largest mapped cell overlap, and districts without qualifying sites are omitted. No statewide rank is adjusted to favour a district.*

### Eligibility, criteria and energy diagnostics

<p align="center">
  <img src="docs/images/reports/exclusion_chart.png" width="100%" alt="Area excluded by each geographical rule and eligibility reconciliation">
</p>

*Exclusion accounting and the effect of eligibility thresholds. Individual exclusion rules can overlap and should not be added together.*

<p align="center">
  <img src="docs/images/criteria_maps.png" width="100%" alt="Normalized suitability criteria and their AHP weights">
</p>

*Normalized per-criterion maps used for the weighted suitability overlay.*

<p align="center">
  <img src="docs/images/reports/energy_validation.png" width="100%" alt="Spatial cross-validation diagnostics against the supplied PVGIS simulation reference">
</p>

*Energy-model spatial cross-validation against simulated reference yields, not measured generation.*

<p align="center">
  <img src="docs/images/reports/district_summary.png" width="100%" alt="District-level summaries of eligible land and theoretical candidate energy">
</p>

*District-level aggregation of eligible land and estimated candidate energy. The aggregation uses actual district cell overlap, rather than assigning the whole site to one district.*

### Cloud diagnostics

| Region | Mean cloud frequency | Mean effective GHI (kWh/m²/year) | Cloud frequency / GHI Pearson r |
|---|---:|---:|---:|
| Entire study area | 46.52% | 1,801.90 | −0.614 |
| Stage 1 usable land | 47.05% | 1,802.85 | −0.661 |
| Stage 2 eligible land | 47.05% | 1,802.85 | −0.661 |
| Stage 3 candidate cells | 46.73% | 1,814.90 | −0.839 |

Cloud frequency is available for every study cell. These are descriptive historical associations, and not direct estimates of radiation loss. The diagnostic layer does not modify energy, eligibility, or ranking. See `outputs/tables/cloud_diagnostics.csv`.

<p align="center">
  <img src="docs/images/cloud_frequency_map.png" width="48%" alt="Historical annual cloud-frequency map for Jharkhand">
  <img src="docs/images/effective_radiation_map.png" width="48%" alt="Effective all-sky annual irradiation map for Jharkhand">
</p>


<p align="center">
  <img src="docs/images/suitability_map.png" width="48%" alt="Jharkhand solar suitability map">
  <img src="docs/images/energy_map.png" width="48%" alt="Jharkhand annual solar energy potential map">
</p>

*Sample suitability map (left) and annual PV energy potential map (right) for Jharkhand. The suitability and candidate maps distinguish Stage 1 exclusions (grey) from Stage 2 failures (purple); the energy map retains energy values for all Stage 1 usable land, including Stage 2 failures. Maps are saved to `outputs/maps/` (`decision_map.png`, `ranked_top15_map.png`, `district_best_candidates_map.png`, `suitability_map.png`, `energy_map.png`, `criteria_maps.png`), CSV tables (with `--tables`) to `outputs/tables/` (`candidate_areas.csv`, `candidate_selection.csv`, `district_best_candidates.csv`, `exclusion_breakdown.csv`, `suitability_cutoff_breakdown.csv`, `cutoff_impact.csv`, `energy_statistics.csv`, `energy_scenarios.csv`, `district_summary.csv`), and diagnostic charts to `outputs/reports/`. The energy statistics include effective radiation, cell temperature, thermal factor and physics-only versus calibrated energy.*

---

## Additional Features

### 1. Machine-Learning Modules (Separated by Role)

* **Energy PVGIS Calibration (`src/solarsiteai/core/energy.py` — implemented):** When `real_data/pv_reference.csv` is present, Linear Regression, Random Forest, SVR, and XGBoost/Gradient Boosting are evaluated via spatial-block cross-validation to predict the ratio `PVGIS yield / physics yield`. The ML model is applied only if it beats the constant-ratio baseline in RMSE; otherwise the pipeline falls back to the constant-ratio calibration.
* **Experimental Suitability ML Refinement (`src/solarsiteai/ml/ml_branch.py` — optional, `--ml-suitability`):** Experimental ML-assisted refinement strictly inside Stage 2 eligible cells (`NaN` elsewhere). Without external labelled siting data, it learns from AHP scores (conservative blending) rather than independent ground-truth labels.
* **Experimental Candidate-Ranking ML (`src/solarsiteai/ml/ml_branch.py` — optional, `--ml-ranking`):** Experimental ML-assisted ranking that learns from combined suitability–energy scores and appends `ml_rank_score` and `ml_rank` alongside deterministic `combined_rank`, `energy_rank`, and `suitability_rank`.

### 2. AHP Weight Sensitivity Analysis

Each pipeline run evaluates weight robustness via one-at-a-time weight perturbations and 200 Monte Carlo log-normal perturbations, measuring stability of the top 45% suitability seeds using the Jaccard overlap index. On the bundled all-sky Jharkhand run, random weight perturbations yielded a mean Jaccard overlap of **0.90** (minimum **0.69**). This is an AHP seed-selection diagnostic, not a robustness estimate for the grown and size-filtered site polygons. The per-site `weight_stability` averages the seed-selection frequency over its cells, including grown cells.

### 3. Standalone Multi-Index Generator (`run_indices.py`)

The independent index module generates relative spatial scores from 0 to 1. Parameters are normalized over complete study-area cells using the 1st and 99th percentiles, clipped to the 0–1 range, reversed where lower values are preferable, and combined using normalized signed weights. Index scores do not change the sequential pipeline's eligibility, AHP scores, energy calculations or candidate ranking.

| Index | What it measures |
|---|---|
| Solar potential | Normalized physics-based specific PV yield (effective radiation, thermal derating and PR) |
| Economic feasibility | Yield, grid and road proximity, slope and the supplied economic-activity proxy |
| Environmental and risk | Flood risk, land-cover preference, NDVI, protected areas and slope; higher values indicate lower relative risk |

<p align="center">
  <img src="docs/images/indices_overview.png" width="100%" alt="Overview of solar potential, economic feasibility, environmental and risk, and utility-scale use-case indices">
</p>

*The three standard indices and the utility-scale composite index. These are relative scenario scores, not measured economic viability or environmental risk assessments.*

#### Use-case priority maps

Each use case combines its own weights with its own land-cover, slope, flood and protected-area eligibility rules in `src/solarsiteai/indices/indices_config.json`. It highlights the highest-scoring 10% of its eligible cells by default (ties at the threshold may slightly increase the retained fraction). The independent index screening rules and priority fraction differ from the main pipeline's 45% seed / 55% growth scenario.

| Use case | Intended purpose | Eligible area (km²) | Priority area (km²) | Priority patches |
|---|---|---:|---:|---:|
| Utility | Ground-mounted solar on eligible open land | 6,742 | 675 | 470 |
| Distributed | Rooftop and near-demand screening of built-up cells | 655 | 66 | 22 |
| Off-grid | Rural electrification priority, favouring good solar resource and distance from the grid | 40,290 | 4,029 | 591 |

Results above are from the bundled all-sky index run. Use-case priority patches are connected areas, not the main pipeline's size-filtered solar farm candidates; the different use-case eligibility masks can overlap.

<p align="center">
  <img src="docs/images/indices/usecase_utility_priority_areas.png" width="80%" alt="Utility-scale solar priority areas">
</p>

<p align="center">
  <img src="docs/images/indices/usecase_distributed_priority_areas.png" width="48%" alt="Distributed solar priority areas">
  <img src="docs/images/indices/usecase_offgrid_priority_areas.png" width="48%" alt="Off-grid solar priority areas">
</p>

*Priority-area findings for utility-scale, distributed and off-grid scenarios. Individual continuous index maps and their clear-sky equivalents are available in the [findings gallery](docs/findings.md). At 1 km resolution, rooftop priority cells are not building-level rooftop assessments.*

```bash
python run_indices.py --list
python run_indices.py --use all --tables
python run_indices.py --use all --tables --radiation-mode clear_sky
```

Maps and tables are saved to `outputs/maps/indices/` and `outputs/tables/indices/` (or the matching `clear_sky/indices/` directories).

---

## Limitations and Future Research

* **Preliminary Validation and Provisional AHP Weights:** Results are preliminary and have not yet been validated against operational solar plant generation or real siting approvals. The bundled `src/solarsiteai/methodology/ahp_matrix.csv` contains provisional project judgments, not surveyed expert responses; elicitation forms are provided in `data_prep/ahp/make_expert_form.py` and `data_prep/ahp/combine_expert_judgments.py`.
* **Theoretical Energy Upper Bound:** Energy estimates assume full build-out of usable or candidate cells. Incorporating a practical land-availability factor and local parcel constraints would provide conservative deployment forecasts.
* **Cloud climatology:** The attributed EarthEnv period (2000–2014) and intended original radiation baseline (2015–2024) differ; the paired ERA5 period is verified. Cloud frequency is not irradiance loss; descriptive associations do not establish causation. The optional 1 km aligned ERA5 clear-sky fields retain their coarser native information content.
* **Spatial Resolution and Proxy Data:** Each 1 km cell carries a single supplied land-cover code; its aggregation method is unknown. ERA5-Land in Earth Engine has a nominal pixel size of about 11 km; paired ERA5 fields have 0.25° source spacing. Nighttime lights are an indirect economic proxy, OSM infrastructure coverage may be incomplete, and river flood hazard maps do not represent all local flooding. Source identities of the original rasters are not established by their metadata. The district overlay is attributed to geoBoundaries India ADM2 (D14) by matching feature IDs; its exact downloaded geometry version remains unverified. District polygons are analytical overlays, not authoritative cadastral boundaries.
* **Future Research:** Extending PVGIS calibration with independent reference samples, collecting multi-expert AHP judgments, benchmarking against measured plant generation, and training supervised suitability models once labelled siting datasets become available.

---

## Repository Structure

```text
SolarSiteAI/
├── run_pipeline.py                  # Sequential Stage 1 -> 2 -> 3 pipeline entry point
├── run_indices.py                   # Optional standalone index generator
├── config.py                        # Central thresholds, physics constants, radiation mode and ML flags
├── requirements.txt                 # Python dependencies
├── README.md                        # Project documentation
├── LICENSE                          # MIT License
├── ASSUMPTIONS.md                   # Parameter sources, literature ranges, and design justifications
│
├── src/
│   └── solarsiteai/
│       ├── __init__.py
│       ├── core/                    # Stage 1-3 logic (data, cloud, energy, suitability, candidates)
│       ├── methodology/             # AHP eigenvector solver (ahp.py, ahp_matrix.csv)
│       ├── analysis/                # Auditing, district aggregation, and weight sensitivity
│       ├── ml/                      # Optional ML1 suitability refinement & ML2 candidate ranking
│       ├── visualization/           # Map and diagnostic chart generation (plotting.py)
│       └── indices/                 # Standalone multi-index logic & presets
│
├── data_prep/                       # Organized data-prep tools (Earth Engine, OSM, GeoNames, PVGIS, income, AHP)
├── tests/                           # Automated verification suites (workflow, cloud, energy, suitability, candidates, indices)
├── docs/                            # Methodology, findings gallery (images/), and references
├── real_data/                       # Local input data (Git-ignored)
└── outputs/                         # Automatically generated local maps, tables and reports (Git-ignored)
```

---

## References and Acknowledgements

Consult the [verified bibliography and input provenance register](docs/references/sources.md) for dataset citations, official catalogs, publication identifiers, attributable sources and missing provenance. [Parameter basis](ASSUMPTIONS.md) links each literature-supported assumption to its evidence and labels project-specific choices separately. The project does not claim that a real citation proves the source of an undocumented local file.

---

## License

The MIT license applies to the project code, not to third-party datasets. The reported EarthEnv cloud-frequency source (Wilson & Jetz, 2016) is licensed CC BY-NC 4.0. Other datasets have separate terms, including OSM attribution and WDPA/GAUL restrictions. See [sources and licensing](docs/references/sources.md).

This project is licensed under the **MIT License** — see [`LICENSE`](LICENSE) for details.
