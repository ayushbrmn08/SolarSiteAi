"""Unit tests for Stage 1 energy potential calculations (no external GeoTIFFs needed).

Run: python tests/test_energy.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from config import Config
from solarsiteai.core import cloud, data, energy as E


def run_energy_tests():
    cfg = Config(shape=(10, 10), cell_size_m=1000.0)
    assert np.isclose(cfg.performance_ratio, 0.86), "PR must remain 0.86 (never assumed = 1)"

    ghi = np.full((10, 10), 1900.0)
    temp = np.full((10, 10), 27.0)

    # 1. Cloud-cover radiation correction H = H_PVGIS * F_cloud
    H_default = E.corrected_annual_radiation(ghi, cfg)
    assert np.allclose(H_default, ghi * cfg.cloud_cover_factor)
    H_spatial = E.corrected_annual_radiation(ghi, cfg, cloud_factor=np.full((10, 10), 0.90))
    assert np.allclose(H_spatial, ghi * 0.90)

    # 2. Cell temperature and specific yield
    t_cell = E.cell_temperature(temp, cfg)
    expected_t = 27.0 + (45.0 - 20.0) * 700.0 / 800.0
    assert np.allclose(t_cell, expected_t)

    y_base = E.specific_yield_kwh_per_kwp(ghi, temp, cfg)
    y_cloud = E.specific_yield_kwh_per_kwp(ghi, temp, cfg, cloud_factor=0.80)
    assert np.allclose(y_cloud, y_base * 0.80)

    # 3. Installed capacity & annual energy
    cap_kwp = E.installed_capacity_kwp(cfg)
    assert np.isclose(cap_kwp, (100.0 / 1.8) * 1000.0)
    e_kwh = E.annual_energy_kwh(ghi, temp, cfg)
    assert np.allclose(e_kwh, cap_kwp * y_base)

    # 4. Usable area A = A_total - A_exclusion in statistics
    excl_mask = np.zeros((10, 10), dtype=np.uint8)
    excl_mask[0:3, :] = 1
    inside = np.ones((10, 10))
    summary = data.usable_area_summary(excl_mask, inside, cfg)
    assert summary["usable_cells"] == 70
    assert np.isclose(summary["usable_area_ha"], summary["total_area_ha"] - summary["exclusion_area_ha"])

    stats = E.energy_statistics(np.where(summary["usable_mask"], e_kwh, 0.0), summary["usable_mask"], cfg, area_summary=summary)
    metrics = set(stats["Metric"])
    assert "Usable land area (A = A_total - A_exclusion)" in metrics
    assert "Performance ratio (PR)" in metrics

    # Report actual cellwise applied energy terms in both radiation modes.
    from dataclasses import replace
    explicit = replace(cfg, radiation_mode="clear_sky")
    rad = cloud.resolve_radiation({"ghi": ghi, "ghi_clear_sky": ghi * 1.25,
                                   "cloud_factor": np.full_like(ghi, 0.8)}, explicit)
    usable = summary["usable_mask"]
    ratio = np.where(usable, 1.1, 10.0)
    phys = E.annual_energy_kwh(rad.effective, temp, explicit, cloud_factor=1.0)
    final = np.where(usable, phys * ratio, 0.0)
    detail = E.energy_statistics(final, usable, explicit, radiation=rad, temp_c=temp,
                                 physics_energy=phys, correction_ratio=ratio).set_index("Metric")["Value"]
    assert np.isclose(detail["Mean effective annual radiation (H)"], 1900.0)
    assert np.isclose(detail["Mean thermal efficiency factor"], 1 + cfg.temp_coeff * (expected_t - 25))
    assert np.isclose(detail["Mean applied energy calibration ratio"], 1.1)
    assert np.isclose(detail["Physics-only annual energy over usable land"], phys[usable].sum() / 1e6)
    assert np.isclose(detail["Annual energy change from calibration"], (final[usable] - phys[usable]).sum() / 1e6)

    # 5. Regression test: energy_scenarios must separately compute usable, eligible, and candidate GWh
    usable_m = summary["usable_mask"]
    eligible_m = usable_m.copy()
    eligible_m[3:5, :] = False  # 20 fewer cells in Stage 2 eligible than Stage 1 usable
    cand_m = np.zeros((10, 10), dtype=bool)
    cand_m[5:7, 0:5] = True     # 10 cells in Stage 3 candidates
    scen_layers = {"ghi": ghi, "temp": temp}
    scen_df = E.energy_scenarios(scen_layers, usable_m, cfg, cand_m, eligible=eligible_m)
    base_row = scen_df[scen_df["scenario"] == "Base"].iloc[0]
    assert base_row["all_usable_land_GWh"] > base_row["all_eligible_land_GWh"] > base_row["candidate_areas_GWh"] > 0
    assert np.isclose(base_row["all_eligible_land_GWh"] / base_row["all_usable_land_GWh"], 50.0 / 70.0)
    print("all energy tests passed")


if __name__ == "__main__":
    run_energy_tests()
