"""Experimental optional ML branch for SolarSiteAI (ML1 suitability refinement & ML2 candidate ranking).

Note: Without external real-world labelled siting data, ML1 learns from AHP scores and ML2 learns from
combined suitability-energy scores. They are therefore experimental ML-assisted refinements rather than
independently validated replacements for AHP.

Design principles:
    - ML strictly complements the exclusion + AHP methodology.
    - ML1 operates ONLY on cells that already passed Stage 1 exclusions AND Stage 2 hard cutoffs
      (ineligible cells always remain NaN and can never be re-introduced).
    - ML2 operates ONLY on eligible candidate sites and appends `ml_rank_score` and `ml_rank`
      without replacing the underlying `energy_rank`, `suitability_rank`, or `combined_rank`.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from solarsiteai.core import suitability as S

SUITABILITY_ML_FEATURES = ["ghi", "temp", "slope", "dist_grid", "dist_road", "ndvi", "income"]


def refine_suitability_ml(layers, ahp_score, eligible, cfg, reference_df=None):
    """ML1: Optional suitability refinement strictly over eligible cells.

    All ineligible cells strictly remain NaN.
    Returns (refined_score, refined_pct, info_dict).
    """
    eligible_b = np.asarray(eligible, dtype=bool)
    refined = np.full(eligible_b.shape, np.nan, dtype=float)
    n_elig = int(eligible_b.sum())
    if n_elig == 0:
        return refined, S.percentile_score(refined, eligible_b), {"mode": "empty", "n_eligible": 0}

    alpha = float(np.clip(getattr(cfg, "ml_suitability_blend", 0.25), 0.0, 1.0))
    eff_ghi = S.effective_radiation(layers, cfg)
    X_all = np.stack([(eff_ghi if f == "ghi" else layers[f])[eligible_b] for f in SUITABILITY_ML_FEATURES], axis=1)
    y_ahp = ahp_score[eligible_b].astype(float)

    if n_elig < 10 or alpha == 0.0:
        refined[eligible_b] = y_ahp
        return refined, S.percentile_score(refined, eligible_b), {"mode": "passthrough_ahp", "n_eligible": n_elig}

    rf = RandomForestRegressor(
        n_estimators=100,
        max_depth=6,
        min_samples_leaf=max(2, min(5, n_elig // 10)),
        random_state=cfg.seed,
        n_jobs=-1,
    )

    if reference_df is not None and len(reference_df) >= 10:
        rr = reference_df["raster_row"].to_numpy(int)
        cc = reference_df["raster_col"].to_numpy(int)
        keep = eligible_b[rr, cc]
        rr, cc = rr[keep], cc[keep]
        if len(rr) >= 10:
            X_ref = np.stack([(eff_ghi if f == "ghi" else layers[f])[rr, cc] for f in SUITABILITY_ML_FEATURES], axis=1)
            residual = reference_df.loc[keep, "target_score"].to_numpy(float) - ahp_score[rr, cc]
            rf.fit(X_ref, residual)
            pred_res = rf.predict(X_all)
            blended = np.clip(y_ahp + alpha * pred_res, 0.0, 1.0)
            refined[eligible_b] = blended
            return refined, S.percentile_score(refined, eligible_b), {
                "mode": "supervised_residual",
                "n_eligible": n_elig,
                "n_reference_eligible": int(len(rr)),
                "blend": alpha,
            }

    n_splits = min(5, max(2, n_elig // 5))
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=cfg.seed)
    oof_pred = cross_val_predict(rf, X_all, y_ahp, cv=cv)
    blended = np.clip((1.0 - alpha) * y_ahp + alpha * oof_pred, 0.0, 1.0)
    refined[eligible_b] = blended
    return refined, S.percentile_score(refined, eligible_b), {
        "mode": "ahp_guided_oof_refinement",
        "n_eligible": n_elig,
        "blend": alpha,
        "cv_folds": n_splits,
    }


def rank_candidates_ml(table, cfg):
    """ML2: Optional ML-assisted candidate ranking on eligible sites.

    Complements `energy_rank`, `suitability_rank`, and `combined_rank` by fitting a regularized
    ensemble on standardized candidate site attributes to produce `ml_rank_score` and `ml_rank`.
    Never modifies the set of eligible sites or removes existing deterministic ranks.
    """
    out = table.copy()
    if len(out) == 0:
        out["ml_rank_score"] = pd.Series(dtype=float)
        out["ml_rank"] = pd.Series(dtype=int)
        return out

    if len(out) < 4:
        out["ml_rank_score"] = out["combined_score"].astype(float)
        out["ml_rank"] = out["ml_rank_score"].rank(ascending=False, method="first").astype(int)
        return out

    feature_cols = [
        "mean_suitability_score",
        "annual_energy_GWh",
        "area_ha",
        "mean_dist_grid_km",
        "mean_dist_road_km",
        "mean_ghi_kwh_m2",
    ]
    X = out[feature_cols].to_numpy(dtype=float)
    X_scaled = StandardScaler().fit_transform(X)
    target = out["combined_score"].to_numpy(dtype=float)

    rf = RandomForestRegressor(
        n_estimators=100,
        max_depth=4,
        min_samples_leaf=2,
        random_state=cfg.seed,
    )
    n_splits = min(5, len(out))
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=cfg.seed)
    oof = cross_val_predict(rf, X_scaled, target, cv=cv)

    ml_score = 0.7 * target + 0.3 * oof
    out["ml_rank_score"] = ml_score
    out["ml_rank"] = out["ml_rank_score"].rank(ascending=False, method="first").astype(int)
    return out
