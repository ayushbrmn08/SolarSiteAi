"""Energy: physics-based annual PV energy (E = A x H x eta x PR), with an optional ML correction.

Stage 1 of the sequential SolarSiteAI workflow:
    1. Usable area:  A = A_total - A_exclusion  (from the OR-combined exclusion mask).
    2. Radiation:    H = H_input x F_cloud      (annual solar radiation with cloud-cover correction).
    3. Physics:      E = A x H x eta x PR       (capacity per land area, thermal derating, and residual loss factor = 0.86).

The optional ML model does NOT replace the physics. It learns a correction ratio  reference / physics  from a PV
reference (for example PVGIS simulations at sample points) and applies it to usable cells:
    final energy = physics energy x predicted correction ratio
"""
import numpy as np
import pandas as pd

from solarsiteai.core import cloud
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

ML_FEATURES = ["ghi", "temp", "ndvi", "slope"]   # satellite / terrain inputs of the ML correction


def corrected_annual_radiation(ghi, cfg, cloud_factor=None):
    """Cloud-corrected annual solar radiation: H = H_input x F_cloud.

    Low-level arithmetic helper for raw clear-sky input. The pipeline resolves
    the radiation mode once via core.cloud and passes already-effective H with
    factor=1.0 to avoid applying cloud losses twice.
    """
    factor = getattr(cfg, "cloud_cover_factor", 1.0) if cloud_factor is None else cloud_factor
    return ghi * factor


def cell_temperature(temp_c, cfg):
    """PV cell temperature from air temperature: T_cell = T_air + (NOCT - 20) x G / 800 (standard NOCT relation)."""
    return temp_c + (cfg.noct_c - 20.0) * cfg.operating_irradiance_wm2 / 800.0


def specific_yield_kwh_per_kwp(ghi, temp_c, cfg, cloud_factor=None):
    """Annual yield of 1 kWp (kWh per kWp per year) = H x (1 + beta x (T_cell - 25)) x PR.

    The numerical division by STC irradiance (1 kW/m2) is implicit. Installed
    capacity per land area represents module efficiency and land coverage;
    thermal derating and a residual system-loss factor are applied separately.
    """
    H = corrected_annual_radiation(ghi, cfg, cloud_factor=cloud_factor)
    thermal = 1.0 + cfg.temp_coeff * (cell_temperature(temp_c, cfg) - 25.0)
    return H * thermal * cfg.performance_ratio


def installed_capacity_kwp(cfg):
    """Capacity that fits in one grid cell, from the land-use norm (hectares per MWp)."""
    cell_ha = cfg.cell_size_m ** 2 / 1e4
    return cell_ha / cfg.land_use_ha_per_mwp * 1000.0


def annual_energy_kwh(ghi, temp_c, cfg, cloud_factor=None):
    """Annual energy of a fully built usable cell (kWh/year): installed capacity x specific yield."""
    return installed_capacity_kwp(cfg) * specific_yield_kwh_per_kwp(ghi, temp_c, cfg, cloud_factor=cloud_factor)


def energy_statistics(energy_cell, usable, cfg, area_summary=None, radiation=None,
                      temp_c=None, physics_energy=None, correction_ratio=None):
    """Summary of annual energy over usable cells. One unit convention: GWh per year (a cell is a fully built cell)."""
    vals = energy_cell[usable] / 1e6
    if vals.size == 0:
        raise ValueError("No usable cells available for the energy estimate.")
    cell_ha = cfg.cell_size_m ** 2 / 1e4
    cap_mwp = installed_capacity_kwp(cfg) / 1000.0
    rows = [
        ("Cell size", cfg.cell_size_m / 1000.0, "km", "Side of one grid cell"),
        ("Cell area", cell_ha, "hectares", "Area of one grid cell"),
        ("Land use", cfg.land_use_ha_per_mwp, "ha per MWp", "Land needed per MWp of installed PV"),
        ("Performance ratio (PR)", cfg.performance_ratio, "ratio", "System performance ratio (excludes temperature losses)"),
        ("Additional radiation multiplier (F_cloud)", float(np.mean(radiation.factor[usable])) if radiation is not None and radiation.factor is not None else 1.0, "factor", "Mean applied factor in clear-sky mode; 1.0 for all-sky input (not a measure of cloudiness)"),
        ("Installed capacity per cell", cap_mwp, "MWp", "Capacity of one fully built cell"),
    ]
    if area_summary is not None:
        rows += [
            ("Total geographical area (A_total)", area_summary["total_area_ha"], "hectares", "Total area inside the study boundary"),
            ("Excluded area (A_exclusion)", area_summary["exclusion_area_ha"], "hectares", "Area removed by OR-combined exclusion criteria"),
            ("Usable land area (A = A_total - A_exclusion)", area_summary["usable_area_ha"], "hectares", "Usable area remaining for energy calculation"),
        ]
    else:
        rows.append(("Usable land area", usable.sum() * cell_ha, "hectares", "Total area of usable cells"))
    rows += [
        ("Usable cells", int(usable.sum()), "cells", "Cells passing Stage 1 exclusion rules (mask == 0)"),
        ("Total installed capacity if all usable land is built", usable.sum() * cap_mwp / 1000.0, "GWp", "Theoretical upper bound"),
        ("Total annual energy if all usable land is built", vals.sum(), "GWh/year", "Theoretical upper bound, not a build-out"),
        ("Mean energy per cell", vals.mean(), "GWh/year", "Average over usable cells"),
        ("Median energy per cell", np.median(vals), "GWh/year", "Median over usable cells"),
        ("Minimum energy per cell", vals.min(), "GWh/year", "Lowest usable cell"),
        ("Maximum energy per cell", vals.max(), "GWh/year", "Highest usable cell"),
        ("10th percentile energy per cell", np.percentile(vals, 10), "GWh/year", "10% of usable cells are below this"),
        ("90th percentile energy per cell", np.percentile(vals, 90), "GWh/year", "90% of usable cells are below this"),
    ]
    # Report the actual inputs and applied calibration, not a product of averages.
    if radiation is not None:
        rows.append(("Mean effective annual radiation (H)", float(np.mean(radiation.effective[usable])),
                     "kWh/m2/year", f"Mean over usable land in {radiation.mode} mode"))
    if temp_c is not None:
        t_cell = cell_temperature(np.asarray(temp_c)[usable], cfg)
        thermal = 1.0 + cfg.temp_coeff * (t_cell - 25.0)
        rows += [
            ("Mean estimated PV cell temperature", float(t_cell.mean()), "deg C", "NOCT model over usable cells"),
            ("Mean thermal efficiency factor", float(thermal.mean()), "factor", "1 + beta * (T_cell - 25); separate from PR"),
        ]
    if physics_energy is not None:
        phys_total = float(np.asarray(physics_energy)[usable].sum() / 1e6)
        rows += [
            ("Physics-only annual energy over usable land", phys_total, "GWh/year", "Before any PVGIS-reference calibration"),
            ("Annual energy change from calibration", float(vals.sum() - phys_total), "GWh/year", "Final minus physics-only energy"),
        ]
    if correction_ratio is not None:
        rows.append(("Mean applied energy calibration ratio", float(np.broadcast_to(correction_ratio, usable.shape)[usable].mean()),
                     "factor", "Mean cellwise applied ratio; 1 if physics-only, otherwise constant or ML calibration"))
    return pd.DataFrame(rows, columns=["Metric", "Value", "Unit", "Description"])


def energy_parameter_changes(layers, usable, cfg):
    """How much each change of assumption moved the mean energy per usable cell (same cells, one change at a time)."""
    H_grid = cloud.effective_radiation(layers, cfg)
    ghi, temp = H_grid[usable], layers["temp"][usable]
    cell_ha = cfg.cell_size_m ** 2 / 1e4
    earlier = dict(kwp=cell_ha * 1e4 * 0.40 * 0.20 * 1.0, beta=-0.004, dT=20.0, pr=0.80)
    now = dict(kwp=installed_capacity_kwp(cfg), beta=cfg.temp_coeff,
               dT=(cfg.noct_c - 20.0) * cfg.operating_irradiance_wm2 / 800.0, pr=cfg.performance_ratio)

    def mean_gwh(p):
        return float((p["kwp"] * ghi * (1 + p["beta"] * (temp + p["dT"] - 25.0)) * p["pr"]).mean() / 1e6)

    steps = [("Earlier provisional values", None), ("Land use: capacity per cell", "kwp"), ("Performance ratio", "pr"),
             ("Temperature coefficient", "beta"), ("Cell temperature rise", "dT")]
    cur, rows, prev = dict(earlier), [], None
    for label, key in steps:
        if key:
            cur[key] = now[key]
        value = mean_gwh(cur)
        detail = "" if key is None else f"{earlier[key]:.4g} -> {now[key]:.4g}"
        rows.append({"step": label, "change": detail, "mean_energy_per_cell_GWh": value,
                     "change_vs_previous_pct": None if prev is None else 100 * (value / prev - 1)})
        prev = value
    return pd.DataFrame(rows)


def energy_scenarios(layers, usable, cfg, candidate_mask, correction_ratio=1.0, eligible=None):
    """Low / base / high energy using only the ranges documented in ASSUMPTIONS.md.

    Separately reports:
        - stage1_usable_land_GWh   (all_usable_land_GWh):   Stage 1 usable land (A = A_total - A_exclusion)
        - stage2_eligible_land_GWh (all_eligible_land_GWh): Stage 2 eligible land (after independent suitability cutoffs)
        - stage3_candidate_GWh     (candidate_areas_GWh):   Stage 3 candidate solar farm sites
    """
    from dataclasses import replace
    usable_b = np.asarray(usable, dtype=bool)
    eligible_b = usable_b if eligible is None else np.asarray(eligible, dtype=bool)
    cand_b = np.asarray(candidate_mask, dtype=bool)
    H_grid = cloud.effective_radiation(layers, cfg)
    scenarios = {"Low": replace(cfg, land_use_ha_per_mwp=5 * 0.4047, temp_coeff=-0.005, noct_c=50.0),
                 "Base": cfg,
                 "High": replace(cfg, land_use_ha_per_mwp=3 * 0.4047, temp_coeff=-0.003, noct_c=42.0)}
    rows = []
    for name, c in scenarios.items():
        e = annual_energy_kwh(H_grid, layers["temp"], c, cloud_factor=1.0) * correction_ratio
        usable_gwh = float(np.nansum(e[usable_b]) / 1e6) if usable_b.any() else 0.0
        eligible_gwh = float(np.nansum(e[eligible_b]) / 1e6) if eligible_b.any() else 0.0
        cand_gwh = float(np.nansum(e[cand_b]) / 1e6) if cand_b.any() else 0.0
        rows.append({
            "scenario": name,
            "land_use_ha_per_mwp": c.land_use_ha_per_mwp,
            "temp_coeff": c.temp_coeff,
            "noct_c": c.noct_c,
            "installed_capacity_GWp_candidates": float(cand_b.sum() * installed_capacity_kwp(c) / 1e6),
            "all_usable_land_GWh": usable_gwh,
            "all_eligible_land_GWh": eligible_gwh,
            "candidate_areas_GWh": cand_gwh,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- ML correction of the physics estimate
def block_ids(shape, block):
    """Spatial block id of every cell, used as CV groups so neighbouring cells stay together."""
    r, c = np.indices(shape)
    return (r // block) * (shape[1] // block + 1) + (c // block)


def feature_matrix(layers, rows=None, cols=None, cfg=None):
    """ML features use effective H rather than uncorrected input radiation."""
    H = cloud.effective_radiation(layers, cfg)
    arrays = [H if n == "ghi" else layers[n] for n in ML_FEATURES]
    if rows is None:
        return np.stack([a.ravel() for a in arrays], axis=1)
    return np.stack([a[rows, cols] for a in arrays], axis=1)


def load_reference(path, shape):
    """Reference CSV with raster_row, raster_col, reference_kwh_per_kwp. Rows outside the grid are dropped."""
    ref = pd.read_csv(path)
    missing = [c for c in ("raster_row", "raster_col", "reference_kwh_per_kwp") if c not in ref.columns]
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")
    ref = ref.dropna(subset=["raster_row", "raster_col", "reference_kwh_per_kwp"])
    ok = ref["raster_row"].between(0, shape[0] - 1) & ref["raster_col"].between(0, shape[1] - 1)
    return ref[ok].reset_index(drop=True)


def get_regressors(seed):
    """Models that predict the correction ratio. XGBoost is used if installed."""
    models = {
        "LR": make_pipeline(StandardScaler(), LinearRegression()),
        "RF": RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=seed),
        "SVR": make_pipeline(StandardScaler(), SVR(C=10.0)),
    }
    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.1, random_state=seed)
    except ImportError:
        models["Gradient boosting"] = HistGradientBoostingRegressor(max_depth=3, random_state=seed)
    return models


def regression_metrics(y, yhat):
    return dict(MAE=mean_absolute_error(y, yhat), RMSE=mean_squared_error(y, yhat) ** 0.5, R2=r2_score(y, yhat),
                MAPE_pct=100 * np.mean(np.abs((y - yhat) / y)), Bias=float(np.mean(yhat - y)))


def spatial_cv_correction(models, X, phys, ref, groups, n_splits):
    """Spatial-block CV of the ML correction. Metrics are on yield (kWh/kWp/year) against the reference."""
    ratio = ref / phys
    folds = list(GroupKFold(n_splits=n_splits).split(X, ref, groups))
    oof = {"Physics only": phys.copy(), "Physics x mean ratio": np.zeros(len(ref))}
    per_fold = {"Physics only": [regression_metrics(ref[te], phys[te]) for _, te in folds], "Physics x mean ratio": []}
    for tr, te in folds:
        oof["Physics x mean ratio"][te] = phys[te] * ratio[tr].mean()
        per_fold["Physics x mean ratio"].append(regression_metrics(ref[te], oof["Physics x mean ratio"][te]))
    for name, m in models.items():
        label = f"Physics + {name}"
        oof[label], per_fold[label] = np.zeros(len(ref)), []
        for tr, te in folds:
            oof[label][te] = phys[te] * clone(m).fit(X[tr], ratio[tr]).predict(X[te])
            per_fold[label].append(regression_metrics(ref[te], oof[label][te]))
    rows = []
    for label, res in per_fold.items():
        df = pd.DataFrame(res)
        row = {"Model": label}
        for col in ("MAE", "RMSE", "R2", "MAPE_pct", "Bias"):
            row[col], row[col + "_std"] = df[col].mean(), df[col].std()
        rows.append(row)
    return pd.DataFrame(rows).set_index("Model"), oof
