"""Central configuration. Every value is documented in ASSUMPTIONS.md with its basis and source."""
from dataclasses import dataclass
from typing import Optional


@dataclass
class Config:
    # Paths
    data_dir: str = "real_data"
    output_dir: str = "outputs"
    maps_dir: str = "outputs/maps"
    tables_dir: str = "outputs/tables"
    reports_dir: str = "outputs/reports"

    # Grid (both values are overwritten from the real rasters when they are loaded)
    shape: tuple = (0, 0)
    cell_size_m: float = 1000.0
    extent: tuple = None               # (left, bottom, right, top) of the grid in the raster's own CRS
    crs: object = None                 # CRS of the rasters
    seed: int = 42
    show_grid_and_roads: bool = True   # draw the power grid and main roads on the maps
    show_districts: bool = True        # draw district boundaries and names (needs real_data/districts.geojson)

    # ---- Stage 1: Hard geographical / physical exclusion criteria (combined via OR)
    max_slope_deg: float = 5.0         # literature range 5-15 deg for ground-mounted PV; 5 = ideal / strict end
    max_flood_risk: float = 0.5        # maximum share of a cell flooded to > 0.5 m in a 100-year flood
    excluded_lulc: tuple = (0, 1, 3, 4)  # 0 water, 1 forest, 3 cropland, 4 built-up (only barren / grass / shrub remains)
    exclude_protected: bool = True     # exclude WDPA protected areas

    # ---- Stage 1: Energy potential: E = A x H x eta x PR, where H = H_input x F_cloud
    # Primary radiation input is ERA5-Land all-sky surface downward solar radiation (ghi.tif), which already
    # includes atmospheric cloud attenuation. cloud_cover_factor therefore defaults to 1.0 to avoid double-counting
    # cloud losses; set < 1.0 or supply real_data/cloud_factor.tif only when using clear-sky radiation inputs.
    cloud_cover_factor: float = 1.0    # F_cloud scalar multiplier (overridden automatically if cloud_factor.tif exists)
    land_use_ha_per_mwp: float = 1.8   # 4.5 acres per MW (Indian norm 4-5 acres/MW for ground-mounted PV)
    temp_coeff: float = -0.0037        # power change per deg C above 25 C (c-Si modules: -0.3 to -0.5 %/deg C)
    noct_c: float = 45.0               # nominal operating cell temperature (c-Si modules: 42-50 deg C)
    operating_irradiance_wm2: float = 700.0  # typical irradiance while generating, used for the cell temperature rise
    performance_ratio: float = 0.86    # system losses of 14% (PVGIS / PVWatts default), excluding temperature effects (never assumed = 1)

    # ---- Stage 1: Energy PVGIS reference calibration (see data_prep/pvgis/fetch_pvgis_reference.py)
    pv_reference_file: str = "pv_reference.csv"
    n_reference_points: int = 300      # sample points for the PVGIS simulation reference
    block_size_cells: int = 40         # spatial CV blocks of 40x40 cells
    n_splits: int = 5

    # ---- Stage 2: Independent suitability threshold cutoffs (hard eligibility filter before AHP)
    # Any location crossing even ONE mandatory cutoff—or containing NaN/NoData in any mandatory criterion—
    # is hard-excluded from suitability scoring (prevents data drowning).
    # Set any individual cutoff to None to treat that criterion as preference-only.
    max_dist_road_km: Optional[float] = 25.0     # maximum permissible distance from main roads (km)
    max_dist_grid_km: Optional[float] = 30.0     # maximum permissible distance from power grid (km)
    max_ndvi: Optional[float] = 0.60             # maximum vegetation / forest canopy index (NDVI)
    min_ghi_kwh_m2: Optional[float] = 1000.0     # minimum effective (cloud-corrected) annual radiation (kWh/m2/year)
    max_temp_c: Optional[float] = 45.0           # maximum mean air temperature (deg C)
    min_income: Optional[float] = None           # preference-only by default (None); set in [0, 1] to enforce a hard economic-activity floor

    # ---- Stage 2: Suitability AHP weighted overlay (applied ONLY to eligible locations)
    weighting: str = "ahp"             # "ahp" (pairwise judgments in ahp_matrix.csv) or "entropy" (data spread)
    ahp_matrix_file: str = "src/solarsiteai/methodology/ahp_matrix.csv"

    # ---- Stage 3: Candidate areas and ranking
    candidate_top_fraction: float = 0.10   # scenario choice: candidate areas = best 10% of eligible land
    min_candidate_mwp: float = 50.0        # smallest block worth treating as utility-scale (design choice)
    rank_suitability_weight: float = 0.50  # weight of suitability score in combined candidate ranking
    rank_energy_weight: float = 0.50       # weight of annual energy potential in combined candidate ranking

    # ---- Experimental optional ML branches (strictly respect exclusions; complement rather than replace AHP)
    enable_ml_suitability_refinement: bool = False  # ML1: experimental suitability refinement on eligible cells only
    ml_suitability_blend: float = 0.25              # blend weight for ML1 refinement (0 = pure AHP, 1 = full ML)
    enable_ml_candidate_ranking: bool = False       # ML2: experimental ML-assisted candidate ranking on eligible sites
