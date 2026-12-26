"""District-wise summary: eligible land, theoretical energy and candidate areas for every district."""
import json

import numpy as np
import pandas as pd

NAME_KEYS = ("shapeName", "NAME_2", "district", "DISTRICT", "name")


def _name(props):
    for k in NAME_KEYS:
        if props.get(k):
            return str(props[k])
    return "unknown"


def _bbox(coords, acc=None):
    """[min lon, min lat, max lon, max lat] of any nested GeoJSON coordinate list."""
    acc = acc or [180.0, 90.0, -180.0, -90.0]
    if coords and isinstance(coords[0], (int, float)):
        acc[0], acc[1], acc[2], acc[3] = min(acc[0], coords[0]), min(acc[1], coords[1]), max(acc[2], coords[0]), max(acc[3], coords[1])
    else:
        for c in coords:
            _bbox(c, acc)
    return acc


def _project(coords, crs):
    """Reproject a nested GeoJSON coordinate list from lon/lat to the raster CRS."""
    from rasterio.warp import transform
    if coords and isinstance(coords[0], (int, float)):
        x, y = transform("EPSG:4326", crs, [coords[0]], [coords[1]])
        return [x[0], y[0]]
    if coords and isinstance(coords[0][0], (int, float)):                      # a ring
        xs, ys = transform("EPSG:4326", crs, [c[0] for c in coords], [c[1] for c in coords])
        return [[x, y] for x, y in zip(xs, ys)]
    return [_project(c, crs) for c in coords]


def district_grid(geojson_path, cfg, inside):
    """Rasterise the district polygons onto the pipeline grid. Returns (id grid, list of district names)."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from rasterio.warp import transform
    left, bottom, right, top = cfg.extent
    lon, lat = transform(cfg.crs, "EPSG:4326", [left, right, left, right], [bottom, bottom, top, top])
    box = (min(lon), min(lat), max(lon), max(lat))
    with open(geojson_path, encoding="utf-8") as fh:
        features = json.load(fh)["features"]
    shapes, names = [], []
    for f in features:
        b = _bbox(f["geometry"]["coordinates"])
        if b[2] < box[0] or b[0] > box[2] or b[3] < box[1] or b[1] > box[3]:   # skip districts far from the study area
            continue
        names.append(_name(f["properties"]))
        geom = {"type": f["geometry"]["type"], "coordinates": _project(f["geometry"]["coordinates"], cfg.crs)}
        shapes.append((geom, len(names)))
    grid = rasterize(shapes, out_shape=cfg.shape, transform=from_origin(left, top, cfg.cell_size_m, cfg.cell_size_m),
                     fill=0, dtype="int32")
    return grid, names


def district_summary(geojson_path, cfg, layers, allowed, energy_cell, cand, score):
    """One row per district that has cells inside the study area."""
    inside = layers["inside"] >= 0.5
    grid, names = district_grid(geojson_path, cfg, inside)
    cell_km2 = cfg.cell_size_m ** 2 / 1e6
    rows = []
    for i, name in enumerate(names, 1):
        d = (grid == i) & inside
        if not d.any():
            continue
        el, ca = d & allowed, d & (cand > 0)
        rows.append({"district": name, "area_km2": d.sum() * cell_km2, "eligible_km2": el.sum() * cell_km2,
                     "eligible_pct_of_district": 100 * el.sum() / d.sum(),
                     "energy_if_all_eligible_built_GWh": float(energy_cell[el].sum() / 1e6),
                     "candidate_km2": ca.sum() * cell_km2, "candidate_areas": int(len(np.unique(cand[ca]))),
                     "candidate_energy_GWh": float(energy_cell[ca].sum() / 1e6),
                     "mean_suitability_score_eligible": float(np.nanmean(score[el])) if el.any() and np.isfinite(score[el]).any() else np.nan})
    table = pd.DataFrame(rows).sort_values("candidate_energy_GWh", ascending=False).reset_index(drop=True)
    unassigned = int((inside & (grid == 0)).sum())
    if unassigned:
        print(f"Note: {unassigned} cells inside the state matched no district polygon (boundary mismatch at 1 km).")
    return table



def candidate_districts(cand, table, grid, names):
    """Assign each candidate once, to the district covering most of its mapped cells.

    Ties use the lowest rasterized district ID. Fully unmapped sites have no
    primary district. Assignment is for regional shortlisting only; the site
    area, energy and statewide rank are unchanged.
    """
    if cand.shape != grid.shape:
        raise ValueError("Candidate and district grids must have the same shape.")
    result = table.copy()
    primary = []
    for cid in result["id"]:
        ids = grid[cand == cid]
        ids = ids[(ids > 0) & (ids <= len(names))]
        primary.append(names[int(np.bincount(ids).argmax()) - 1] if ids.size else None)
    result["primary_district"] = primary
    return result


def best_by_district(table):
    """Select one site per district and number the shortlist, retaining statewide ranks."""
    shortlist = (table.dropna(subset=["primary_district"])
                 .sort_values("combined_rank")
                 .drop_duplicates(subset=["primary_district"], keep="first")
                 .reset_index(drop=True))
    shortlist["district_shortlist_rank"] = np.arange(1, len(shortlist) + 1)
    return shortlist
