"""Suitability (Stage 2): independent threshold-based cutoff filtering followed by AHP weighted overlay.

Sequential workflow:
    1. Operate ONLY over the usable geographical region remaining after Stage 1 energy-area exclusion.
    2. Use Stage 1 effective (cloud-corrected) radiation H = H_input x F_cloud for radiation cutoffs and AHP scaling.
    3. Reject any cell with missing / NaN / non-finite values in any mandatory suitability layer.
    4. Evaluate every suitability criterion independently against its cutoff threshold (hard eligibility filter).
       Any location failing even ONE mandatory criterion is hard-excluded so high scores in other criteria
       can never compensate for a critical failure (prevents data drowning).
       Note: `income` is classified as preference-only by default (`min_income = None`), and can be given a
       hard cutoff by setting `cfg.min_income` in [0, 1].
    5. Compute AHP weighted suitability  S(x, y) = sum_i w_i * s_i(x, y)  STRICTLY on eligible locations.
       Excluded locations receive NaN (never scored).
"""
import os
import numpy as np
import pandas as pd

from solarsiteai.core import energy as E

# +1 = benefit criterion (higher is better), -1 = cost criterion (lower is better)
CRITERIA = {"ghi": 1, "temp": -1, "slope": -1, "dist_grid": -1, "dist_road": -1, "ndvi": -1, "income": 1}


def effective_radiation(layers, cfg=None):
    """Return Stage 1 effective (cloud-corrected) annual solar radiation H = H_input x F_cloud."""
    ghi = layers["ghi"]
    cloud = layers.get("cloud_factor")
    if cfg is None:
        return ghi if cloud is None else ghi * cloud
    return E.corrected_annual_radiation(ghi, cfg, cloud_factor=cloud)


def suitability_valid_data_mask(layers, cfg=None):
    """Boolean array: True where every suitability criterion (and effective radiation) has finite data."""
    eff_ghi = effective_radiation(layers, cfg)
    valid = np.isfinite(eff_ghi)
    for name in CRITERIA:
        if name == "ghi":
            continue
        if name in layers:
            valid &= np.isfinite(layers[name])
    if "lulc" in layers:
        valid &= np.isfinite(layers["lulc"])
    return valid


def suitability_cutoff_failures(layers, cfg):
    """Evaluate every Stage 2 suitability criterion independently against its defined cutoff threshold.

    Returns dict {criterion_rule_name: boolean array} where True = location CROSSES the exclusion threshold
    (or has missing/NaN data). Any threshold set to None in `cfg` is treated as preference-only.
    """
    eff_ghi = effective_radiation(layers, cfg)
    failures = {}
    failures["Missing / invalid suitability data"] = ~suitability_valid_data_mask(layers, cfg)

    if getattr(cfg, "max_slope_deg", None) is not None:
        failures[f"Slope > {cfg.max_slope_deg:g} deg"] = layers["slope"] > cfg.max_slope_deg
    if getattr(cfg, "max_dist_road_km", None) is not None:
        failures[f"Road distance > {cfg.max_dist_road_km:g} km"] = layers["dist_road"] > cfg.max_dist_road_km
    if getattr(cfg, "max_dist_grid_km", None) is not None:
        failures[f"Grid distance > {cfg.max_dist_grid_km:g} km"] = layers["dist_grid"] > cfg.max_dist_grid_km
    if getattr(cfg, "max_ndvi", None) is not None:
        failures[f"Forest / vegetation NDVI > {cfg.max_ndvi:g}"] = layers["ndvi"] > cfg.max_ndvi
    if getattr(cfg, "excluded_lulc", None) and "lulc" in layers:
        failures["Restricted land use (LULC)"] = np.isin(layers["lulc"], cfg.excluded_lulc)
    if getattr(cfg, "min_ghi_kwh_m2", None) is not None:
        failures[f"Effective solar radiation < {cfg.min_ghi_kwh_m2:g} kWh/m2/yr"] = eff_ghi < cfg.min_ghi_kwh_m2
    if getattr(cfg, "max_temp_c", None) is not None:
        failures[f"Air temperature > {cfg.max_temp_c:g} deg C"] = layers["temp"] > cfg.max_temp_c
    if getattr(cfg, "min_income", None) is not None:
        failures[f"Economic activity < {cfg.min_income:g}"] = layers["income"] < cfg.min_income
    return failures


def apply_suitability_cutoffs(layers, usable_mask, cfg):
    """Hard eligibility filter over Stage 1 usable land.

    Combines all independent criterion cutoff checks (including missing-data rejection) via logical OR.
    Any cell failing even one criterion is excluded before AHP weighting (prevents data drowning).

    Returns (eligible_mask, cutoff_failures):
        eligible_mask    boolean array (strict subset of usable_mask). True = passes all cutoffs.
        cutoff_failures  dict {rule_name: boolean array of failures restricted to usable_mask}.
    """
    usable_b = np.asarray(usable_mask, dtype=bool)
    raw_failures = suitability_cutoff_failures(layers, cfg)
    any_failed = np.zeros(usable_b.shape, dtype=bool)
    scoped_failures = {}
    for name, fail_grid in raw_failures.items():
        scoped = usable_b & np.asarray(fail_grid, dtype=bool)
        scoped_failures[name] = scoped
        any_failed |= scoped
    eligible = usable_b & ~any_failed
    return eligible, scoped_failures


def scaled_criteria(layers, eligible, cfg=None):
    """Rescale each criterion to 0-1 STRICTLY over eligible cells (1 = better; ineligible cells = NaN).

    Uses Stage 1 effective (cloud-corrected) radiation for 'ghi' when `cfg` or `cloud_factor` is provided.
    Raises ValueError if no eligible cells remain or if any eligible cell contains non-finite values.
    """
    eligible_b = np.asarray(eligible, dtype=bool)
    if not eligible_b.any():
        raise ValueError("No eligible cells remain after threshold cutoff filtering.")
    eff_ghi = effective_radiation(layers, cfg)
    out = {}
    for name, sign in CRITERIA.items():
        raw = eff_ghi if name == "ghi" else layers[name]
        v = raw[eligible_b]
        if not np.all(np.isfinite(v)):
            raise ValueError(f"Non-finite values found in criterion '{name}' within eligible mask. "
                             "Run apply_suitability_cutoffs() to reject missing-data cells first.")
        arr = np.full(eligible_b.shape, np.nan, dtype=float)
        span = float(v.max() - v.min())
        if span <= 1e-12:
            s = np.ones_like(v, dtype=float)
        else:
            s = np.clip((v - v.min()) / span, 0.0, 1.0)
        arr[eligible_b] = s if sign > 0 else 1.0 - s
        out[name] = arr
    return out


def entropy_weights(scaled, eligible):
    """Objective weights from the data: criteria that vary more across eligible cells get more weight."""
    names = list(scaled)
    X = np.stack([scaled[n][eligible] for n in names], axis=1) + 1e-9
    P = X / X.sum(axis=0)
    entropy = -(P * np.log(P)).sum(axis=0) / np.log(max(len(X), 2))
    denom = (1 - entropy).sum()
    w = (1 - entropy) / denom if denom > 0 else np.ones(len(names)) / len(names)
    return dict(zip(names, w))


def weights_for(method, scaled, eligible, ahp_matrix_path):
    """Criterion weights from AHP pairwise judgments (recommended) or from the data spread (entropy)."""
    if method == "entropy":
        return entropy_weights(scaled, eligible)
    from solarsiteai.methodology import ahp
    if not os.path.exists(ahp_matrix_path):
        ahp_matrix_path = os.path.join(os.path.dirname(ahp.__file__), "ahp_matrix.csv")
    weights, _ = ahp.load_weights(ahp_matrix_path)
    missing = set(CRITERIA) - set(weights)
    if missing:
        raise ValueError(f"AHP matrix is missing criteria: {sorted(missing)}")
    return weights


def percentile_score(score, eligible):
    """Percentile rank among eligible cells (0 to 1); excluded cells receive NaN."""
    eligible_b = np.asarray(eligible, dtype=bool)
    pct = np.full(eligible_b.shape, np.nan, dtype=float)
    n = int(eligible_b.sum())
    if n == 0:
        return pct
    if n == 1:
        pct[eligible_b] = 1.0
        return pct
    pct[eligible_b] = score[eligible_b].argsort().argsort() / (n - 1)
    return pct


def compute_suitability(layers, eligible, weights, cfg=None):
    """Compute AHP suitability S(x, y) = sum_i w_i * s_i(x, y) strictly for eligible cells."""
    eligible_b = np.asarray(eligible, dtype=bool)
    scaled = scaled_criteria(layers, eligible_b, cfg=cfg)
    score = np.full(eligible_b.shape, np.nan, dtype=float)
    score[eligible_b] = sum(weights[n] * scaled[n][eligible_b] for n in weights)
    table = pd.DataFrame({
        "criterion": list(weights),
        "direction": ["benefit" if CRITERIA[n] > 0 else "cost" for n in weights],
        "weight": list(weights.values()),
    }).sort_values("weight", ascending=False).reset_index(drop=True)
    return score, percentile_score(score, eligible_b), table


def sensitivity_analysis(layers, eligible, weights, top_fraction, n_random=200, seed=42, cfg=None):
    """Delegate to `solarsiteai.analysis.sensitivity.sensitivity_analysis` for backward compatibility."""
    from solarsiteai.analysis.sensitivity import sensitivity_analysis as _sensitivity_analysis
    return _sensitivity_analysis(layers, eligible, weights, top_fraction, n_random=n_random, seed=seed, cfg=cfg)
