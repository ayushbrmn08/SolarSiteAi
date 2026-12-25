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

    # Anti-data-drowning test: best possible GHI/grid/road/slope/income, but NDVI exceeds the configured cutoff
    layers["ghi"][5, 5] = 2600.0
    layers["dist_road"][5, 5] = 0.0
    layers["dist_grid"][5, 5] = 0.0
    layers["slope"][5, 5] = 0.0
    layers["income"][5, 5] = 1.0
    layers["ndvi"][5, 5] = 0.90

    # Grid distance cutoff test
    layers["dist_grid"][6, 6] = 45.0

    # The relaxed defaults admit cells between the old and new thresholds,
    # but do not allow independent violations to be compensated by other scores.
    layers["slope"][8, 8] = 10.0
    layers["dist_grid"][8, 8] = 40.0
    layers["ndvi"][8, 8] = 0.65
    layers["slope"][8, 9] = 10.01
    layers["dist_grid"][9, 8] = 40.01
    layers["ndvi"][9, 9] = 0.651

    eligible, cutoffs = S.apply_suitability_cutoffs(layers, usable, cfg)
    assert eligible[8, 8], "Threshold equality must pass"
    assert not eligible[8, 9] and not eligible[9, 8] and not eligible[9, 9]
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

    # Regression 1: Stage 2 cutoff must use cloud-corrected radiation H = ghi * cloud_factor
    layers_cloud = {k: v.copy() for k, v in layers.items()}
    layers_cloud["cloud_factor"] = np.ones(cfg.shape)
    layers_cloud["ghi_clear_sky"] = layers_cloud["ghi"].copy()
    layers_cloud["ghi_clear_sky"][3, 3] = 1895.6
    layers_cloud["cloud_factor"][3, 3] = 0.10  # effective H = 189.56 < 1000.0 -> MUST fail cutoff
    cfg_clear = Config(shape=cfg.shape, radiation_mode="clear_sky")
    elig_c, _ = S.apply_suitability_cutoffs(layers_cloud, usable, cfg_clear)
    assert not elig_c[3, 3], "Cell with cloud-corrected radiation < 1000 must fail Stage 2 cutoff"

    # Regression 2: A single NaN in NDVI must be hard-excluded and MUST NOT corrupt other eligible scores
    layers_nan = {k: v.copy() for k, v in layers.items()}
    layers_nan["ndvi"][4, 4] = np.nan
    elig_n, _ = S.apply_suitability_cutoffs(layers_nan, usable, cfg)
    assert not elig_n[4, 4], "Cell with NaN NDVI must be rejected by cutoffs"
    score_n, pct_n, _ = S.compute_suitability(layers_nan, elig_n, weights, cfg=cfg)
    assert np.isnan(score_n[4, 4])
    assert np.all(np.isfinite(score_n[elig_n])), "NaN in one cell must not poison remaining eligible suitability scores"

    # Regression 3: Economic activity (`income`) is preference-only by default (min_income=None),
    # and enforces a hard cutoff when `min_income` is configured
    layers_inc = {k: v.copy() for k, v in layers.items()}
    layers_inc["income"][7, 7] = 0.0
    elig_pref, _ = S.apply_suitability_cutoffs(layers_inc, usable, cfg)
    assert elig_pref[7, 7], "income=0 should remain eligible when min_income is None (preference-only)"
    cfg_inc = Config(shape=cfg.shape, cell_size_m=cfg.cell_size_m, min_income=0.10)
    elig_cut, _ = S.apply_suitability_cutoffs(layers_inc, usable, cfg_inc)
    assert not elig_cut[7, 7], "income=0 must be hard-excluded when min_income=0.10 is set"
    print("all suitability tests passed")


if __name__ == "__main__":
    run_suitability_tests()
