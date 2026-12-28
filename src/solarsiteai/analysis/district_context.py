"""Reporting-only main-road proximity and populated-place context.

No input here is used to change masks, suitability weights, candidate membership,
energy estimates or ranks. Distances are straight-line/grid distances, not routes.
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

NEAR_ROAD_KM = 5.0
ROAD_CLASSES = ("motorway", "trunk", "primary", "secondary")


def _load_vector(path, cfg, types, required):
    """Read an optional projected vector layer; an invalid layer cannot stop analysis."""
    if not path.exists():
        return None
    try:
        import geopandas as gpd
        frame = gpd.read_file(path)
        if frame.crs is None or not set(required).issubset(frame.columns):
            raise ValueError("missing coordinate reference system or required attributes")
        frame = frame.to_crs(cfg.crs)
        frame = frame.loc[frame.geometry.notna() & ~frame.geometry.is_empty &
                          frame.geometry.is_valid & frame.geometry.geom_type.isin(types)].copy()
        return frame.reset_index(drop=True) if not frame.empty else None
    except Exception as exc:
        warnings.warn(f"Optional context file {path.name} was ignored: {exc}", RuntimeWarning)
        return None


def load_context(cfg):
    root = Path(cfg.data_dir)
    places = _load_vector(root / "places_context.geojson", cfg, ["Point"], ["name"])
    if places is not None:
        places = places.loc[places["name"].notna() & places["name"].astype(str).str.strip().ne("")].copy()
        if places.empty:
            places = None
    # Only named or classified main roads are used for visual annotation; the
    # original raster remains the sole source of the model's road distance.
    roads = _load_vector(root / "roads_context.geojson", cfg,
                         ["LineString", "MultiLineString"], ["highway"])
    if roads is not None:
        roads = roads.loc[roads["highway"].isin(ROAD_CLASSES)].copy()
        if roads.empty:
            roads = None
    return places, roads


def road_summary(summary, report_grid, eligible, road_km):
    """Add per-district descriptive statistics with explicit valid denominators."""
    if report_grid.shape != eligible.shape or report_grid.shape != road_km.shape:
        raise ValueError("Road accessibility requires aligned masks and raster.")
    result = summary.copy()
    counts, medians, means, near, shares = [], [], [], [], []
    for k in result["district_id"]:
        mask = (report_grid == k) & eligible & np.isfinite(road_km) & (road_km >= 0)
        vals = road_km[mask]
        n = len(vals)
        counts.append(n)
        medians.append(float(np.median(vals)) if n else np.nan)
        means.append(float(np.mean(vals)) if n else np.nan)
        n_near = int(np.count_nonzero(vals <= NEAR_ROAD_KM))
        near.append(n_near)
        shares.append(100.0 * n_near / n if n else np.nan)
    result["eligible_cells_with_road_distance"] = counts
    result["median_road_distance_km"] = medians
    result["mean_road_distance_km"] = means
    result["eligible_cells_within_5km_main_road"] = near
    result["eligible_pct_within_5km_main_road"] = shares
    return result


def enrich_cells(cells, road_km, places, cfg):
    """Append road-grid distance and nearest supplied place to each eligible cell."""
    result = cells.copy()
    rr, cc = result["raster_row"].to_numpy(int), result["raster_col"].to_numpy(int)
    vals = road_km[rr, cc].astype(float)
    result["main_road_grid_distance_km"] = np.where(np.isfinite(vals) & (vals >= 0), vals, np.nan)
    result["nearest_mapped_place"] = pd.Series(pd.NA, index=result.index, dtype="string")
    result["nearest_mapped_place_id"] = pd.Series(pd.NA, index=result.index, dtype="string")
    result["nearest_mapped_place_distance_km"] = np.nan
    if places is not None and len(places) and len(result):
        left, _, _, top = cfg.extent
        x = left + (cc + 0.5) * cfg.cell_size_m
        y = top - (rr + 0.5) * cfg.cell_size_m
        xy = np.column_stack([places.geometry.x.to_numpy(), places.geometry.y.to_numpy()])
        good = np.isfinite(xy).all(axis=1)
        if good.any():
            points = places.iloc[np.flatnonzero(good)]
            distance, index = cKDTree(xy[good]).query(np.column_stack([x, y]))
            names = points.iloc[index]["name"].astype(str).to_numpy()
            result["nearest_mapped_place"] = pd.array(names, dtype="string")
            if "geonameid" in points:
                result["nearest_mapped_place_id"] = pd.array(points.iloc[index]["geonameid"].astype("string"), dtype="string")
            result["nearest_mapped_place_distance_km"] = distance / 1000.0
    return result
