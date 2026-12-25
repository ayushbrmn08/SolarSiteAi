"""Unit tests for Stage 2 independent threshold cutoffs, AHP suitability, and sensitivity analysis.

Run: python tests/test_suitability.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from config import Config
from solarsiteai.analysis import sensitivity
from solarsiteai.core import suitability as S
from solarsiteai.methodology import ahp


def run_suitability_tests():
    cfg = Config(shape=(12, 12), cell_size_m=1000.0,
                 ahp_matrix_file=os.path.join(ROOT, "src", "solarsiteai", "methodology", "ahp_matrix.csv"))
    rng = np.random.default_rng(cfg.seed)
    layers = {
        "ghi": rng.uniform(1600, 2100, cfg.shape),
        "temp": rng.uniform(22, 32, cfg.shape),
        "slope": rng.uniform(0, 4, cfg.shape),
        "lulc": np.full(cfg.shape, 2.0),
        "ndvi": rng.uniform(0.05, 0.45, cfg.shape),
        "dist_road": rng.uniform(0.5, 15.0, cfg.shape),
        "dist_grid": rng.uniform(0.5, 20.0, cfg.shape),
        "income": rng.uniform(0.2, 0.9, cfg.shape),
    }
    usable = np.ones(cfg.shape, dtype=bool)
    usable[0, :] = False  # Stage 1 excluded row

    # Anti-data-drowning test: best possible GHI/grid/road/slope/income, but NDVI > 0.60
    layers["ghi"][5, 5] = 2600.0
    layers["dist_road"][5, 5] = 0.0
    layers["dist_grid"][5, 5] = 0.0
    layers["slope"][5, 5] = 0.0
    layers["income"][5, 5] = 1.0
    layers["ndvi"][5, 5] = 0.90

    # Grid distance cutoff test
    layers["dist_grid"][6, 6] = 45.0

    eligible, cutoffs = S.apply_suitability_cutoffs(layers, usable, cfg)
    assert np.all(eligible <= usable)
    assert not eligible[5, 5], "High-NDVI cell must be hard-excluded before AHP"
    assert not eligible[6, 6], "Far-from-grid cell must be hard-excluded before AHP"

    weights, cr = ahp.load_weights(cfg.ahp_matrix_file)
    assert cr < 0.10, f"AHP consistency ratio too high: {cr}"
    assert np.isclose(sum(weights.values()), 1.0)

    score, pct, table = S.compute_suitability(layers, eligible, weights)
    assert np.isnan(score[0, 0]) and np.isnan(score[5, 5]) and np.isnan(score[6, 6])
    assert np.all(np.isfinite(score[eligible]))
    assert np.all(np.isfinite(pct[eligible]))

    oat, summary, freq = sensitivity.sensitivity_analysis(layers, eligible, weights, 0.10, n_random=50, seed=cfg.seed)
    assert len(oat) == len(weights) * 4
    assert 0.0 <= summary["min_jaccard"] <= summary["mean_jaccard"] <= 1.0
    assert len(freq) == int(eligible.sum())
    print("all suitability tests passed")


if __name__ == "__main__":
    run_suitability_tests()
