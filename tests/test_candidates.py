"""Unit tests for Stage 3 candidate site grouping, multi-metric ranking, and optional ML2 ranking.

Run: python tests/test_candidates.py
"""
import os
import sys
from dataclasses import replace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from config import Config
from solarsiteai.core import candidates as C
from solarsiteai.analysis import districts
from solarsiteai.ml import ml_branch


def run_candidates_tests():
    cfg = Config(shape=(12, 12), cell_size_m=1000.0, candidate_top_fraction=0.25,
                 candidate_growth_steps=0, min_candidate_mwp=50.0)
    eligible = np.ones(cfg.shape, dtype=bool)
    eligible[0, :] = False

    score = np.full(cfg.shape, np.nan)
    pct = np.full(cfg.shape, np.nan)
    score[eligible] = 0.4
    pct[eligible] = 0.2

    # Create two distinct contiguous candidate patches inside eligible area
    score[2:4, 2:4] = 0.95
    pct[2:4, 2:4] = 0.95
    score[7:10, 7:9] = 0.85
    pct[7:10, 7:9] = 0.85

    energy_cell = np.where(eligible, 80e6, 0.0)  # 80 GWh per cell
    layers = {
        "dist_grid": np.full(cfg.shape, 2.0),
        "dist_road": np.full(cfg.shape, 1.5),
        "ghi": np.full(cfg.shape, 1950.0),
        "income": np.full(cfg.shape, 0.6),
    }

    cand, table = C.extract_candidates(score, pct, eligible, energy_cell, cfg, layers)
    assert len(table) == 2
    assert np.all(cand[~eligible] == 0)
    assert {"combined_rank", "energy_rank", "suitability_rank", "combined_score"}.issubset(table.columns)

    # Larger patch (6 cells) has higher energy_rank=1; higher-score patch (4 cells) has suitability_rank=1
    assert set(table["energy_rank"]) == {1, 2}
    assert set(table["suitability_rank"]) == {1, 2}

    # Optional ML2 ranking preserves candidate count & deterministic ranks
    table_ml = ml_branch.rank_candidates_ml(table, cfg)
    assert {"ml_rank_score", "ml_rank"}.issubset(table_ml.columns)
    assert len(table_ml) == 2

    # Empty candidate set handled gracefully without crashing
    cand_empty, table_empty = C.extract_candidates(score, np.where(eligible, 0.1, np.nan), eligible, energy_cell, cfg, layers)
    assert len(table_empty) == 0 and cand_empty.sum() == 0
    run_growth_tests()
    print("all candidates tests passed")


def run_growth_tests():
    cfg = Config(shape=(7, 9), candidate_top_fraction=0.30, candidate_growth_fraction=0.40)
    eligible = np.ones(cfg.shape, dtype=bool)
    eligible[1, 4] = False  # excluded cell with artificially high percentile
    pct = np.full(cfg.shape, 0.1)
    # Two 2-cell seed patches joined by a single eligible top-40% cell.
    pct[3, 1:6] = [.95, .9, .65, .92, .91]
    pct[3, 6] = .65  # first growth step
    pct[3, 7] = .65  # beyond one step
    pct[1, 3:6] = [.9, .99, .95]  # no bridge across excluded cell
    pct[2, 8] = .95  # isolated seed
    pct[4, 7] = np.nan  # never selected
    score = np.where(eligible, np.nan_to_num(pct, nan=.1), np.nan)
    layers = {name: np.full(cfg.shape, value) for name, value in
              [("dist_grid", 2.0), ("dist_road", 1.5), ("ghi", 1950.0), ("income", .6)]}
    energy = np.where(eligible, 80e6, 0)
    seeds, grown = C.candidate_masks(pct, eligible, cfg)
    assert not seeds[3, 3] and grown[3, 3]
    assert grown[3, 6] and not grown[3, 7]
    assert not grown[1, 4] and not grown[4, 7]
    assert np.all(grown <= eligible)
    _, grown2 = C.candidate_masks(pct, eligible, replace(cfg, candidate_growth_steps=2))
    assert grown2[3, 7] and not grown2[1, 4]
    legacy = replace(cfg, candidate_growth_steps=0, min_candidate_mwp=50)
    legacy_mask, legacy_table = C.extract_candidates(score, pct, eligible, energy, legacy, layers)
    assert np.array_equal(legacy_mask > 0, seeds) and len(legacy_table) == 5
    cand, table = C.extract_candidates(score, pct, eligible, energy, cfg, layers)
    assert len(table) == 1 and np.count_nonzero(cand) == 6
    assert table.iloc[0].area_ha == 600
    assert np.isclose(table.iloc[0].annual_energy_GWh, energy[cand > 0].sum()/1e6)
    assert (table.capacity_mwp >= cfg.min_candidate_mwp).all()
    audit = C.selection_summary(pct, eligible, cand, cfg).set_index("stage").cells
    assert audit["Suitability seeds"] + audit["Added by constrained expansion"] == audit["Before minimum capacity filter"]
    assert audit["Before minimum capacity filter"] - audit["Removed by minimum capacity filter"] == audit["Retained candidate area"] == 6
    # A district spanning site is assigned once; a tied overlap is deterministic.
    grid = np.ones(cfg.shape, dtype=int)
    grid[:, 4:] = 2
    assigned = districts.candidate_districts(cand, table, grid, ["West", "East"])
    assert assigned.primary_district.tolist() == ["West"]
    regional = districts.best_by_district(districts.candidate_districts(
        legacy_mask, legacy_table, grid, ["West", "East"]))
    assert regional.primary_district.is_unique
    assert regional.district_shortlist_rank.tolist() == list(range(1, len(regional) + 1))
    for row in regional.itertuples():
        assert row.combined_rank == legacy_table.loc[legacy_table.id == row.id, "combined_rank"].iloc[0]
    for bad in (replace(cfg, candidate_growth_steps=-1),
                replace(cfg, candidate_growth_fraction=.2),
                replace(cfg, candidate_top_fraction=0)):
        try:
            C.candidate_masks(pct, eligible, bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid growth configuration accepted")


if __name__ == "__main__":
    run_candidates_tests()
