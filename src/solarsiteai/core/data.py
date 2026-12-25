"""Data layer.

Loads the real raster layers (needs rasterio) and builds the OR-combined binary exclusion mask
(1 = excluded, 0 = usable) used to establish usable land for Stage 1 energy potential calculation.
"""
import os
import numpy as np

# Layers the pipeline needs. 'inside' is the study-area boundary mask.
REAL_LAYERS = ["ghi", "temp", "slope", "lulc", "ndvi", "dist_road", "dist_grid",
               "flood", "protected", "income", "inside"]

# Optional layers loaded automatically when present in cfg.data_dir.
OPTIONAL_LAYERS = ["cloud_factor"]

LULC_CLASS_NAMES = {
    0: "Water",
    1: "Forest",
    2: "Barren / grass / shrub",
    3: "Cropland",
    4: "Built-up",
}


def load_layers_from_geotiffs(paths: dict):
    """paths: {layer_name: 'file.tif'}; all rasters must share one grid. Returns dict of 2-D arrays."""
    import rasterio  # optional dependency
    out = {}
    for k, p in paths.items():
        with rasterio.open(p) as src:
            out[k] = src.read(1).astype(float)
    return out


def exclusion_criteria_masks(layers, cfg):
    """Evaluate each geographical exclusion criterion independently.

    Returns dict {criterion_name: boolean array} where True = location is EXCLUDED by that criterion.
    """
    criteria = {}
    for code in cfg.excluded_lulc:
        label = LULC_CLASS_NAMES.get(code, f"class {code}").lower()
        criteria[f"Land cover: {label}"] = layers["lulc"] == code
    if getattr(cfg, "exclude_protected", True):
        criteria["Protected area"] = layers["protected"] != 0
    criteria[f"Flood layer above {cfg.max_flood_risk:g}"] = layers["flood"] > cfg.max_flood_risk
    criteria[f"Slope above {cfg.max_slope_deg:g} degrees"] = layers["slope"] > cfg.max_slope_deg
    return criteria


def build_exclusion_mask(layers, cfg):
    """Combine all individual exclusion criteria using an explicit OR operation.

    Returns (mask, criteria_masks):
        mask            uint8 array: 1 = excluded (at least one criterion triggered), 0 = usable.
        criteria_masks  dict of per-criterion boolean exclusion arrays.
    """
    criteria = exclusion_criteria_masks(layers, cfg)
    shape = layers["ghi"].shape
    excluded = np.zeros(shape, dtype=bool)
    for crit_mask in criteria.values():
        excluded |= crit_mask
    return excluded.astype(np.uint8), criteria


def exclusion_mask(layers, cfg):
    """Boolean usability mask (True = usable / mask == 0, False = excluded / mask == 1).

    Derived directly from the OR-combined binary exclusion mask in build_exclusion_mask().
    """
    excl_mask, _ = build_exclusion_mask(layers, cfg)
    return excl_mask == 0


def usable_area_summary(excl_mask, inside, cfg):
    """Compute usable area A = A_total - A_exclusion inside the study boundary.

    Returns a dictionary with cell counts, areas in hectares, and areas in km2.
    """
    inside_b = inside >= 0.5
    excluded_in = inside_b & (excl_mask.astype(bool))
    usable_in = inside_b & (~excl_mask.astype(bool))

    total_cells = int(inside_b.sum())
    exclusion_cells = int(excluded_in.sum())
    usable_cells = total_cells - exclusion_cells  # A = A_total - A_exclusion

    cell_ha = cfg.cell_size_m ** 2 / 1e4
    cell_km2 = cfg.cell_size_m ** 2 / 1e6

    return {
        "total_cells": total_cells,
        "exclusion_cells": exclusion_cells,
        "usable_cells": usable_cells,
        "total_area_ha": total_cells * cell_ha,
        "exclusion_area_ha": exclusion_cells * cell_ha,
        "usable_area_ha": usable_cells * cell_ha,
        "total_area_km2": total_cells * cell_km2,
        "exclusion_area_km2": exclusion_cells * cell_km2,
        "usable_area_km2": usable_cells * cell_km2,
        "usable_mask": usable_in,
    }


def load_real_layers(cfg):
    """Load every real raster from cfg.data_dir and set cfg.shape / cfg.cell_size_m from the grid."""
    import rasterio
    paths = {n: f"{cfg.data_dir}/{n}.tif" for n in REAL_LAYERS}
    for opt in OPTIONAL_LAYERS:
        p = f"{cfg.data_dir}/{opt}.tif"
        if os.path.exists(p):
            paths[opt] = p
    layers = load_layers_from_geotiffs(paths)
    cfg.shape = layers["ghi"].shape
    with rasterio.open(f"{cfg.data_dir}/ghi.tif") as src:
        cfg.cell_size_m = float(src.res[0])
        cfg.extent = tuple(src.bounds)          # left, bottom, right, top
        cfg.crs = src.crs
    return layers


def cells_to_lonlat(rows, cols, cfg):
    """Latitude and longitude of cell centres (rows and cols may be fractional, for example centroids)."""
    from rasterio.warp import transform
    left, _, _, top = cfg.extent
    x = [left + (c + 0.5) * cfg.cell_size_m for c in cols]
    y = [top - (r + 0.5) * cfg.cell_size_m for r in rows]
    lon, lat = transform(cfg.crs, "EPSG:4326", x, y)
    return lat, lon
