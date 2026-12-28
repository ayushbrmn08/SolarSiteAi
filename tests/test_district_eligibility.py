"""Eligibility reporting must reconcile cells and preserve all pipeline outputs."""
import os
import sys
from unittest.mock import patch

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]

from config import Config
from solarsiteai.analysis import district_eligibility as D
from solarsiteai.visualization import district_eligibility as V


def test_district_eligibility_inventory():
    cfg = Config(shape=(4, 6), cell_size_m=500.0)
    # West and East mostly inside; Border mostly outside; one unmapped cell.
    grid = np.array([[1, 1, 2, 2, 3, 3],
                     [1, 1, 2, 2, 3, 3],
                     [1, 1, 2, 2, 3, 3],
                     [1, 1, 2, 2, 0, 3]])
    inside = np.zeros(cfg.shape, bool)
    inside[:, :4] = True
    inside[1, 4] = inside[3, 4] = True
    eligible = inside.copy()
    eligible[0, 0] = eligible[1, 3] = False
    cand = np.zeros(cfg.shape, int)
    cand[2, 1:3] = 9  # same candidate overlaps two districts
    energy = np.where(inside, 80e6, 0.0)
    score = np.where(eligible, .75, np.nan)
    original = [x.copy() for x in (grid, inside, eligible, cand, energy, score)]
    names = ["West", "East", "Border"]
    report, summary = D.district_eligibility_inventory(grid, names, inside, eligible, cand, energy, cfg)
    assert summary.district.tolist() == ["East", "West", D.BOUNDARY_NAME]
    assert summary.eligible_cells.sum() == eligible.sum()
    assert np.isclose(summary.eligible_km2.sum(), eligible.sum() * .25)
    assert np.isclose(summary.retained_candidate_km2.sum(), (cand > 0).sum() * .25)
    assert np.isclose(summary.eligible_not_retained_km2.sum(),
                      (eligible.sum() - (cand > 0).sum()) * .25)
    assert np.isclose(summary.theoretical_eligible_energy_GWh_per_year.sum(), energy[eligible].sum() / 1e6)
    assert (summary.mapped_area_km2.sum() == inside.sum() * .25)
    assert summary.loc[summary.district_id == 0, "eligible_cells"].iloc[0] == 2
    assert np.all(report[~inside] == -1)
    with patch.object(D.data, "cells_to_lonlat",
                      side_effect=lambda r, c, cfg: (r.astype(float), c.astype(float))):
        cells = D.eligible_cell_inventory(report, grid, names, eligible, cand, energy, score, cfg)
    assert len(cells) == eligible.sum()
    assert not cells.duplicated(["raster_row", "raster_col"]).any()
    assert cells.retained_by_stage3.sum() == 2
    assert set(cells.loc[cells.district_id == 0, "boundary_polygon_name"]) == {"Border", ""}
    for before, after in zip(original, (grid, inside, eligible, cand, energy, score)):
        np.testing.assert_array_equal(before, after)
    # Show all represented districts even if none has an eligible pixel.
    _, zero = D.district_eligibility_inventory(grid, names, inside, np.zeros_like(eligible),
                                               np.zeros_like(cand), energy, cfg)
    assert zero.eligible_cells.sum() == 0
    assert zero.district.tolist() == summary.district.tolist()
    assert V.district_filename(3, "Saraikela-Kharsawan") == "03-saraikela-kharsawan.png"
    # Reject inconsistent masks rather than silently plotting excluded candidates.
    try:
        D.district_eligibility_inventory(grid, names, inside, np.zeros_like(eligible), cand, energy, cfg)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid candidate nesting was not caught")


if __name__ == "__main__":
    test_district_eligibility_inventory()
    print("all district eligibility tests passed")
