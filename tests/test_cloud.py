"""Cloud mode and diagnostic regression tests (no external raster dependencies)."""
from dataclasses import replace
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]
from config import Config
from solarsiteai.core import cloud, data, energy as E, suitability as S
from solarsiteai.core import candidates as C
from solarsiteai.indices import indices as I
from run_pipeline import run_energy


def expect_error(fn, phrase):
    try:
        fn()
    except ValueError as exc:
        assert phrase in str(exc), str(exc)
    else:
        raise AssertionError(f"Expected ValueError containing {phrase}")


def run_cloud_tests():
    shape = (3, 3)
    cfg = Config(shape=shape)
    arr = lambda x: np.full(shape, x, dtype=float)
    layers = dict(ghi=arr(1800), temp=arr(25), slope=arr(1), lulc=arr(2),
                  ndvi=arr(.2), dist_road=arr(1), dist_grid=arr(1), flood=arr(0),
                  protected=arr(0), income=arr(.5), inside=arr(1),
                  cloud_frequency=arr(.45), ghi_clear_sky=arr(2200), cloud_factor=arr(.75))
    layers["cloud_frequency"][0,0] = np.nan
    layers["cloud_factor"][0,0] = 1.5  # invalid but ignored in all-sky mode
    layers["cloud_factor"][0,1] = .3   # 660 kWh/m²/year in explicit mode

    # Default mode preserves all-sky H, even if unrelated frequency/factor data is present.
    default_rad = cloud.resolve_radiation(layers, cfg)
    assert default_rad.factor is None and np.all(default_rad.effective == 1800)
    assert data.valid_data_mask(layers, cfg=cfg).all()
    assert S.apply_suitability_cutoffs(layers, np.ones(shape,bool), cfg)[0].all()
    expect_error(lambda: cloud.resolve_radiation(layers, replace(cfg, cloud_cover_factor=.8)), "already accounts")
    assert np.isnan(cloud.cloud_frequency(layers)[0,0])

    explicit = replace(cfg, radiation_mode="clear_sky")
    rad = cloud.resolve_radiation(layers, explicit)
    assert np.isnan(rad.effective[0,0]) and rad.effective[0,1] == 660
    assert np.all(rad.effective[1:,:] == 1650)
    assert not data.valid_data_mask(layers, cfg=explicit)[0,0]
    # Missing data in the inactive all-sky field must not exclude a valid clear-sky cell.
    original = layers["ghi"].copy()
    layers["ghi"][1,1] = np.nan
    assert data.valid_data_mask(layers, cfg=explicit)[1,1]
    assert not data.valid_data_mask(layers, cfg=cfg)[1,1]
    layers["ghi"] = original
    eligible, _ = S.apply_suitability_cutoffs(layers, np.ones(shape,bool), explicit)
    assert not eligible[0,0] and not eligible[0,1] and eligible[1:,:].all()
    assert np.allclose(s:=S.effective_radiation(layers, explicit),rad.effective,equal_nan=True)
    assert np.allclose(E.feature_matrix(layers, cfg=explicit)[:,0], s.ravel(), equal_nan=True)

    # Must fail when the required clear-sky data is missing; no guessing.
    missing = dict(layers); del missing["ghi_clear_sky"]
    expect_error(lambda: cloud.resolve_radiation(missing, explicit), "ghi_clear_sky")
    missing = dict(layers); del missing["cloud_factor"]
    expect_error(lambda: cloud.resolve_radiation(missing, explicit), "Cloud frequency")
    expect_error(lambda: cloud.resolve_radiation(layers, replace(explicit, cloud_cover_factor=.9)), "not both")
    assert np.all(cloud.resolve_radiation(missing, replace(explicit, cloud_cover_factor=.8)).effective==1760)

    # Actual Stage 1 run uses H exactly once and reconciles scenario/candidate metrics.
    mask,_ = data.build_exclusion_mask(layers, explicit)
    area = data.usable_area_summary(mask,layers["inside"],explicit)
    _, energy, ratio, _, _, _ = run_energy(explicit,layers,area["usable_mask"],area,None)
    expected = E.annual_energy_kwh(rad.effective,layers["temp"],explicit,cloud_factor=1.0)
    assert np.allclose(energy[area["usable_mask"]],expected[area["usable_mask"]])
    assert np.all(energy[~area["usable_mask"]]==0)
    cand_mask = eligible.copy()
    scen = E.energy_scenarios(layers,area["usable_mask"],explicit,cand_mask,ratio,eligible=eligible)
    base = scen.loc[scen["scenario"]=="Base"].iloc[0]
    assert np.isclose(base.candidate_areas_GWh,energy[eligible].sum()/1e6)
    score = np.where(eligible,.9,np.nan)
    pct = score+0.1
    cand, table = C.extract_candidates(score,pct,eligible,energy,explicit,layers)
    assert len(table)>0 and np.allclose(table["mean_ghi_kwh_m2"],1650)
    assert np.allclose(table["mean_cloud_frequency_pct"],45)
    # Diagnostic missingness does not remove valid locations.
    d = cloud.diagnostics(layers,cfg,{"study_area":np.ones(shape,bool)})
    assert d.iloc[0].cloud_missing_cells == 1 and np.isclose(d.iloc[0].mean_cloud_frequency_pct,45)
    d = cloud.diagnostics(layers,explicit,{"eligible":eligible})
    assert np.isclose(d.iloc[0].mean_cloud_radiation_loss_kwh_m2,550)
    arrays = I.parameter_arrays(layers,explicit,{"2":1})
    assert np.allclose(arrays["ghi"],rad.effective,equal_nan=True)
    assert np.allclose(arrays["yield"]*E.installed_capacity_kwp(explicit),expected,equal_nan=True)
    # Visual scaling must use valid study-area values, without mutating the factor.
    from types import SimpleNamespace
    from unittest.mock import patch
    from solarsiteai.visualization import plotting
    factor = np.array([[.779978, .839351], [.40, np.nan]])
    original = factor.copy()
    ctx = SimpleNamespace(inside=np.array([[True, True], [False, True]]))
    with patch.object(plotting, "_continuous_map") as draw:
        plotting.save_cloud_transmission_map("unused.png", ctx, factor)
        assert draw.call_args.args[-2:] == (.779, .84)
        np.testing.assert_array_equal(draw.call_args.args[2], original)
        plotting.save_cloud_transmission_map("unused.png", ctx, np.full((2, 2), .8))
        assert draw.call_args.args[-2:] == (0., 1.)
    np.testing.assert_array_equal(factor, original)
    print("All cloud-mode safeguards, energy, suitability, diagnostics, visual scaling and index regression tests passed.")


if __name__ == "__main__":
    run_cloud_tests()
