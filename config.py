"""Central configuration. See ASSUMPTIONS.md for evidence and project choices."""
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
    max_slope_deg: float = 10.0         # project cutoff; within a range discussed by Kereush & Perovych (2017)
    max_flood_risk: float = 0.5        # project cutoff on supplied flood-risk value; original hazard definition unverified
    excluded_lulc: tuple = (0, 1, 3, 4)  # 0 water, 1 forest, 3 cropland, 4 built-up (only barren / grass / shrub remains)
    exclude_protected: bool = True     # exclude supplied protected-area mask

    # ---- Stage 1: Radiation modes. Existing ghi.tif is all-sky and already includes cloud attenuation.
    radiation_mode: str = "all_sky"   # "all_sky" (default) or "clear_sky" (explicit opt-in)
    # Clear-sky mode uses ghi_clear_sky.tif x cloud_factor.tif (or a justified explicit scalar).
    # Historical cloud_frequency.tif is diagnostic only and is never applied as a transmission factor.
    cloud_cover_factor: float = 1.0   # optional scalar for clear_sky mode only; do not combine with a factor raster
    land_use_ha_per_mwp: float = 1.8   # project density assumption (~4.45 acres/MWp), not an official norm
    temp_coeff: float = -0.0037        # power change per deg C above 25 C (c-Si modules: -0.3 to -0.5 %/deg C)
    noct_c: float = 45.0               # nominal operating cell temperature (c-Si modules: 42-50 deg C)
    operating_irradiance_wm2: float = 700.0  # representative irradiance assumption for cell temperature rise
    performance_ratio: float = 0.86    # residual system-loss factor (1 - 0.14); thermal derating modeled separately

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
    max_dist_grid_km: Optional[float] = 40.0     # maximum permissible distance from power grid (km)
    max_ndvi: Optional[float] = 0.65             # maximum vegetation index (NDVI)
    min_ghi_kwh_m2: Optional[float] = 1000.0     # minimum effective (cloud-corrected) annual radiation (kWh/m2/year)
    max_temp_c: Optional[float] = 45.0           # maximum mean air temperature (deg C)
    min_income: Optional[float] = None           # preference-only by default (None); set in [0, 1] to enforce a hard economic-activity floor

    # ---- Stage 2: Suitability AHP weighted overlay (applied ONLY to eligible locations)
    weighting: str = "ahp"             # "ahp" (pairwise judgments in ahp_matrix.csv) or "entropy" (data spread)
    ahp_matrix_file: str = "src/solarsiteai/methodology/ahp_matrix.csv"

    # ---- Stage 3: Candidate areas and ranking
    candidate_top_fraction: float = 0.45   # seed sites with the top 45% of Stage 2 eligible land
    candidate_growth_fraction: float = 0.55 # allow adjacent cells from the top 55%; never cross hard exclusions
    candidate_growth_steps: int = 1        # edge-connected raster steps; 0 disables expansion
    min_candidate_mwp: float = 200.0       # minimum capacity for the larger-site screening scenario
    candidate_display_top: int = 15        # number of statewide ranked sites shown on maps (CSV retains all)
    rank_suitability_weight: float = 0.50  # weight of suitability score in combined candidate ranking
    rank_energy_weight: float = 0.50       # weight of annual energy potential in combined candidate ranking

    # ---- Experimental optional ML branches (strictly respect exclusions; complement rather than replace AHP)
    enable_ml_suitability_refinement: bool = False  # ML1: experimental suitability refinement on eligible cells only
    ml_suitability_blend: float = 0.25              # blend weight for ML1 refinement (0 = pure AHP, 1 = full ML)
    enable_ml_candidate_ranking: bool = False       # ML2: experimental ML-assisted candidate ranking on eligible sites
