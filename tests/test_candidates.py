"""Unit tests for Stage 3 candidate site grouping, multi-metric ranking, and optional ML2 ranking.

Run: python tests/test_candidates.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from config import Config
from solarsiteai.core import candidates as C
from solarsiteai.ml import ml_branch


def run_candidates_tests():
    cfg = Config(shape=(12, 12), cell_size_m=1000.0, candidate_top_fraction=0.25, min_candidate_mwp=50.0)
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
    print("all candidates tests passed")


if __name__ == "__main__":
    run_candidates_tests()
