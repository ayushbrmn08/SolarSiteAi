"""District eligibility inventory: Stage 2 land, independently of Stage 3 selection."""
import numpy as np
import pandas as pd

from solarsiteai.core import data

BOUNDARY_NAME = "Boundary overlay remainder"


def district_eligibility_inventory(grid, names, inside, eligible, cand, energy_cell, cfg):
    """Return a reporting grid and area inventory, with no changes to pipeline masks.

    A district is represented if at least half of its rasterized polygon cells
    within the analysis grid fall inside the study mask (the existing map-label
    convention). Other overlaps and unassigned cells are reconciled in row 0
    rather than portrayed as additional study-region districts.
    """
    inside = np.asarray(inside, dtype=bool)
    eligible = np.asarray(eligible, dtype=bool)
    grid = np.asarray(grid)
    cand = np.asarray(cand)
    energy_cell = np.asarray(energy_cell)
    if any(a.shape != inside.shape for a in (grid, eligible, cand, energy_cell)):
        raise ValueError("District inventory requires aligned grids.")
    if np.any(eligible & ~inside) or np.any((cand > 0) & ~eligible):
        raise ValueError("Candidate, eligibility and study masks must be nested.")
    if np.any((grid < 0) | (grid > len(names))):
        raise ValueError("District grid contains unknown IDs.")
    ids = [k for k in range(1, len(names) + 1)
           if (n := np.count_nonzero((grid == k) & inside)) > 0
           and 2 * n >= np.count_nonzero(grid == k)]
    ids.sort(key=lambda k: str(names[k - 1]).casefold())
    # -1 outside the study area, 0 boundary remainder, >0 represented districts.
    report_grid = np.where(inside, np.where(np.isin(grid, ids), grid, 0), -1)
    km2 = cfg.cell_size_m ** 2 / 1e6
    rows = []
    for k in ids + ([0] if np.any(report_grid == 0) else []):
        district = report_grid == k
        el = district & eligible
        ca = district & (cand > 0)
        nc, ne, nr = int(district.sum()), int(el.sum()), int(ca.sum())
        rows.append({
            "district_id": k,
            "district": str(names[k - 1]) if k else BOUNDARY_NAME,
            "category": "district" if k else "boundary_remainder",
            "total_cells": nc,
            "eligible_cells": ne,
            "eligible_km2": ne * km2,
            "eligible_pct_of_mapped_area": 100 * ne / nc,
            "eligible_not_retained_km2": (ne - nr) * km2,
            "retained_candidate_km2": nr * km2,
            "theoretical_eligible_energy_GWh_per_year": float(energy_cell[el].sum() / 1e6),
            "retained_candidate_energy_GWh_per_year": float(energy_cell[ca].sum() / 1e6),
            "mapped_area_km2": nc * km2,
        })
    return report_grid, pd.DataFrame(rows, columns=[
        "district_id", "district", "category", "total_cells", "eligible_cells",
        "eligible_km2", "eligible_pct_of_mapped_area", "eligible_not_retained_km2",
        "retained_candidate_km2", "theoretical_eligible_energy_GWh_per_year",
        "retained_candidate_energy_GWh_per_year", "mapped_area_km2",
    ])


def eligible_cell_inventory(report_grid, grid, names, eligible, cand, energy_cell, score, cfg):
    """One row per Stage 2 eligible cell; coordinates denote raster cell centres.

    Keep the original polygon name separately for boundary reconciliation.
    Candidate ID 0 means the cell was not retained by Stage 3. A cell is not a
    separately ranked or verified solar site.
    """
    rr, cc = np.nonzero(eligible)
    if rr.size:
        lat, lon = data.cells_to_lonlat(rr, cc, cfg)
    else:
        lat, lon = [], []
    report_ids = report_grid[rr, cc]
    polygon_ids = np.asarray(grid)[rr, cc]
    if np.any(report_ids < 0):
        raise ValueError("Eligible cells must be inside the study area.")
    return pd.DataFrame({
        "district_id": report_ids,
        "district": [str(names[k - 1]) if k else BOUNDARY_NAME for k in report_ids],
        "boundary_polygon_name": [str(names[k - 1]) if k else "" for k in polygon_ids],
        "raster_row": rr,
        "raster_col": cc,
        "latitude": lat,
        "longitude": lon,
        "area_km2": cfg.cell_size_m ** 2 / 1e6,
        "suitability_score": score[rr, cc],
        "theoretical_energy_GWh_per_year": energy_cell[rr, cc] / 1e6,
        "retained_candidate_id": cand[rr, cc],
        "retained_by_stage3": cand[rr, cc] > 0,
    }).sort_values(["district", "raster_row", "raster_col"]).reset_index(drop=True)
