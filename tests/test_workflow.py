"""End-to-end verification of the sequential SolarSiteAI workflow (no external GeoTIFFs needed).

Run: python tests/test_workflow.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from config import Config
from solarsiteai.analysis import accounting
from solarsiteai.core import candidates as C
from solarsiteai.core import data
from solarsiteai.core import energy as E
from solarsiteai.core import suitability as S
from solarsiteai.ml import ml_branch


def make_synthetic_layers(shape=(20, 20), seed=42):
    rng = np.random.default_rng(seed)
    layers = {
        "ghi": rng.uniform(1600.0, 2100.0, shape),
        "temp": rng.uniform(22.0, 32.0, shape),
        "slope": rng.uniform(0.0, 4.0, shape),
        "lulc": np.full(shape, 2.0),
        "ndvi": rng.uniform(0.05, 0.45, shape),
        "dist_road": rng.uniform(0.5, 15.0, shape),
        "dist_grid": rng.uniform(0.5, 20.0, shape),
        "flood": rng.uniform(0.0, 0.2, shape),
        "protected": np.zeros(shape),
        "income": rng.uniform(0.2, 0.9, shape),
        "inside": np.ones(shape),
    }
    layers["lulc"][0:2, :] = 0.0
    layers["lulc"][2:4, :] = 1.0
    layers["protected"][4, 0:5] = 1.0
    layers["flood"][5, 0:5] = 0.8
    layers["slope"][6, 0:5] = 12.0

    # Data-drowning test cell at (10, 10)
    layers["ghi"][10, 10] = 2500.0
    layers["dist_road"][10, 10] = 0.0
    layers["dist_grid"][10, 10] = 0.0
    layers["slope"][10, 10] = 0.0
    layers["income"][10, 10] = 1.0
    layers["temp"][10, 10] = 20.0
    layers["ndvi"][10, 10] = 0.85

    layers["dist_road"][11, 11] = 40.0
    return layers


def run_all_tests():
    cfg = Config(
        shape=(20, 20),
        cell_size_m=1000.0,
        ahp_matrix_file=os.path.join(ROOT, "src", "solarsiteai", "methodology", "ahp_matrix.csv"),
    )
    layers = make_synthetic_layers(cfg.shape, cfg.seed)

    # Stage 1: OR exclusion mask & usable area
    excl_mask, _ = data.build_exclusion_mask(layers, cfg)
    assert excl_mask.dtype == np.uint8 and set(np.unique(excl_mask)).issubset({0, 1})
    area_summary = data.usable_area_summary(excl_mask, layers["inside"], cfg)
    usable = area_summary["usable_mask"]
    assert area_summary["usable_cells"] == area_summary["total_cells"] - area_summary["exclusion_cells"]

    # Stage 1: Energy potential
    assert np.isclose(cfg.performance_ratio, 0.86)
    e_base = E.annual_energy_kwh(layers["ghi"], layers["temp"], cfg)
    e_cloud = E.annual_energy_kwh(layers["ghi"], layers["temp"], cfg, cloud_factor=0.85)
    assert np.allclose(e_cloud, e_base * 0.85)
    energy_cell = np.where(usable, e_base, 0.0)
    stats = E.energy_statistics(energy_cell, usable, cfg, area_summary=area_summary)
    assert "Usable land area (A = A_total - A_exclusion)" in set(stats["Metric"])

    # Stage 2: Independent cutoffs & AHP on eligible cells only
    eligible, _ = S.apply_suitability_cutoffs(layers, usable, cfg)
    assert np.all(eligible <= usable)
    assert not eligible[10, 10] and not eligible[11, 11]

    scaled = S.scaled_criteria(layers, eligible)
    weights = S.weights_for(cfg.weighting, scaled, eligible, cfg.ahp_matrix_file)
    score, pct, _ = S.compute_suitability(layers, eligible, weights)
    assert np.isnan(score[10, 10]) and np.isnan(score[0, 0])
    assert np.all(np.isfinite(score[eligible]))

    # Accounting verification
    b1 = accounting.exclusion_breakdown(layers, cfg, usable)
    b2 = accounting.suitability_cutoff_breakdown(layers, usable, eligible, cfg)
    assert len(b1) > 2 and len(b2) > 2

    # The counterfactual must detect the deliberately high-scoring NDVI failure
    # without modifying the production masks or suitability scores.
    impact = accounting.cutoff_impact(layers, cfg, usable, eligible, weights).set_index("check")
    assert impact.loc["Top baseline cells rejected by any Stage 2 cutoff", "cells"] >= 1
    assert impact.loc["Top baseline cells failing: Forest / vegetation NDVI > 0.65", "cells"] >= 1
    assert np.isnan(score[10, 10]) and not eligible[10, 10]
    no_cutoffs = Config(shape=cfg.shape, max_ndvi=None, max_dist_road_km=None)
    eligible_all, _ = S.apply_suitability_cutoffs(layers, usable, no_cutoffs)
    unchanged = accounting.cutoff_impact(layers, no_cutoffs, usable, eligible_all, weights).set_index("check")
    assert unchanged.loc["Top baseline cells rejected by any Stage 2 cutoff", "cells"] == 0

    # Map scope: Stage 1 excluded and Stage 2 filtered cells are disjoint.
    # Energy maps use Stage 1 only, so Stage 2 failures retain energy.
    from dataclasses import replace
    from unittest.mock import patch
    from solarsiteai.visualization import plotting
    map_cfg = replace(cfg, extent=(0, 0, 20000, 20000), show_districts=False)
    ctx = plotting.make_context(map_cfg, layers, eligible, usable=usable)
    with patch.object(plotting, "_geo_ticks"):
        fig, ax = plotting.plt.subplots()
        plotting._base(ax, ctx, show_eligible=False)
        mask1, mask2 = [~np.ma.getmaskarray(im.get_array()) for im in ax.images]
        assert np.array_equal(mask1, ctx.inside & ~usable)
        assert np.array_equal(mask2, usable & ~eligible)
        plotting.plt.close(fig)
        fig, ax = plotting.plt.subplots()
        plotting._base(ax, ctx, show_eligible=False, show_cutoffs=False)
        assert len(ax.images) == 1
        assert np.array_equal(~np.ma.getmaskarray(ax.images[0].get_array()), ctx.inside & ~usable)
        plotting.plt.close(fig)

    # Optional ML1
    ref_score, _, ml1_info = ml_branch.refine_suitability_ml(layers, score, eligible, cfg)
    assert np.isnan(ref_score[10, 10]) and np.isnan(ref_score[0, 0])
    assert ml1_info["n_eligible"] == int(eligible.sum())

    # Stage 3: Candidates & Optional ML2
    cand, table = C.extract_candidates(score, pct, eligible, energy_cell, cfg, layers)
    assert len(table) > 0 and np.all(cand[~eligible] == 0)
    table_ml = ml_branch.rank_candidates_ml(table, cfg)
    assert {"ml_rank_score", "ml_rank"}.issubset(table_ml.columns)
    assert np.array_equal(table_ml["combined_rank"].to_numpy(), table["combined_rank"].to_numpy())


    # ---- Regression 1: Raster alignment validator rejects mismatched shape / CRS / resolution / bounds
    good_meta = {
        "ghi": {"shape": (10, 10), "crs": "EPSG:32645", "res": (1000.0, 1000.0), "bounds": (0.0, 0.0, 10000.0, 10000.0)},
        "temp": {"shape": (10, 10), "crs": "EPSG:32645", "res": (1000.0, 1000.0), "bounds": (0.0, 0.0, 10000.0, 10000.0)},
    }
    data.validate_raster_alignment(good_meta)
    for bad_field, bad_val in [
        ("shape", (10, 11)),
        ("crs", "EPSG:4326"),
        ("res", (500.0, 500.0)),
        ("bounds", (1.0, 0.0, 10001.0, 10000.0)),
    ]:
        bad_meta = {k: dict(v) for k, v in good_meta.items()}
        bad_meta["temp"][bad_field] = bad_val
        try:
            data.validate_raster_alignment(bad_meta)
            raise AssertionError(f"Expected ValueError for mismatched {bad_field}")
        except ValueError:
            pass

    # ---- Regression 2: NaN in Stage 1 is excluded via OR mask and never poisons Stage 2
    layers_nan = {k: v.copy() for k, v in layers.items()}
    layers_nan["ndvi"][12, 12] = np.nan
    em_nan, _ = data.build_exclusion_mask(layers_nan, cfg)
    assert em_nan[12, 12] == 1, "NaN cell must be excluded in Stage 1 binary exclusion mask"
    us_nan = data.usable_area_summary(em_nan, layers_nan["inside"], cfg)["usable_mask"]
    el_nan, _ = S.apply_suitability_cutoffs(layers_nan, us_nan, cfg)
    sc_nan, _, _ = S.compute_suitability(layers_nan, el_nan, weights, cfg=cfg)
    assert np.isnan(sc_nan[12, 12]) and np.all(np.isfinite(sc_nan[el_nan]))

    # ---- Regression 3: Plotting uses combined_rank consistently
    with open(os.path.join(ROOT, "src", "solarsiteai", "visualization", "plotting.py"), encoding="utf-8") as fh:
        plot_txt = fh.read()
    assert "ranked by combined suitability & energy score" in plot_txt
    assert "str(r.combined_rank)" in plot_txt

    print(f"All sequential workflow tests passed! (usable={usable.sum()}, eligible={eligible.sum()}, candidates={len(table)})")


if __name__ == "__main__":
    run_all_tests()
