"""Stage 3: Group contiguous suitable eligible cells into candidate areas and rank them.

Candidates are ranked using both their AHP suitability scores and annual energy potential:
    - energy_rank       rank by annual_energy_GWh (descending)
    - suitability_rank  rank by mean_suitability_score (descending)
    - combined_score    weighted combination of normalised suitability score and annual energy
    - combined_rank     rank by combined_score (descending)
"""
import numpy as np
import pandas as pd
from scipy.ndimage import label

from solarsiteai.core import cloud, energy as E


def _minmax(series):
    lo, hi = float(series.min()), float(series.max())
    if hi - lo <= 1e-12:
        return pd.Series(np.ones(len(series), dtype=float), index=series.index)
    return (series - lo) / (hi - lo)


def extract_candidates(score, pct, eligible, energy_cell, cfg, layers, stability=None):
    """Candidate areas = connected patches of the best `candidate_top_fraction` of eligible land."""
    eligible_b = np.asarray(eligible, dtype=bool)
    cell_ha = cfg.cell_size_m ** 2 / 1e4
    min_cells = max(1, int(np.ceil(cfg.min_candidate_mwp * cfg.land_use_ha_per_mwp / cell_ha)))
    pct_safe = np.where(np.isfinite(pct), pct, -1.0)
    mask = eligible_b & (pct_safe >= 1.0 - cfg.candidate_top_fraction)
    lab, n = label(mask)
    kwp_per_cell = E.installed_capacity_kwp(cfg)
    H = cloud.effective_radiation(layers, cfg)
    frequency = cloud.cloud_frequency(layers)
    rows, keep = [], np.zeros_like(lab)
    for i in range(1, n + 1):
        cells = lab == i
        k = int(cells.sum())
        if k < min_cells:
            continue
        keep[cells] = i
        rr, cc = np.nonzero(cells)
        row = dict(
            id=i,
            area_ha=k * cell_ha,
            capacity_mwp=k * kwp_per_cell / 1000.0,
            annual_energy_GWh=float(energy_cell[cells].sum() / 1e6),
            mean_suitability_score=float(np.nanmean(score[cells])),
            mean_suitability_percentile=float(np.nanmean(pct[cells])),
            mean_dist_grid_km=float(layers["dist_grid"][cells].mean()),
            mean_dist_road_km=float(layers["dist_road"][cells].mean()),
            mean_ghi_kwh_m2=float(H[cells].mean()),
            mean_economic_activity=float(layers["income"][cells].mean()),
            centroid_row=float(rr.mean()),
            centroid_col=float(cc.mean()),
        )
        if frequency is not None:
            v = frequency[cells & np.isfinite(frequency)]
            row["mean_cloud_frequency_pct"] = float(v.mean()*100) if v.size else np.nan
            row["cloud_frequency_coverage_pct"] = float(100*v.size/k)
        if stability is not None:
            row["weight_stability"] = float(stability[cells].mean())
        rows.append(row)

    base_cols = [
        "combined_rank", "energy_rank", "suitability_rank", "combined_score",
        "id", "area_ha", "capacity_mwp", "annual_energy_GWh",
        "mean_suitability_score", "mean_suitability_percentile",
        "mean_dist_grid_km", "mean_dist_road_km", "mean_ghi_kwh_m2",
        "mean_economic_activity", "centroid_row", "centroid_col",
    ]
    if frequency is not None:
        base_cols += ["mean_cloud_frequency_pct", "cloud_frequency_coverage_pct"]
    if stability is not None:
        base_cols.append("weight_stability")

    if not rows:
        return keep, pd.DataFrame(columns=base_cols)

    table = pd.DataFrame(rows)
    w_s = float(getattr(cfg, "rank_suitability_weight", 0.50))
    w_e = float(getattr(cfg, "rank_energy_weight", 0.50))
    w_tot = w_s + w_e if (w_s + w_e) > 0 else 1.0
    table["combined_score"] = (w_s * _minmax(table["mean_suitability_score"]) +
                               w_e * _minmax(table["annual_energy_GWh"])) / w_tot

    table = table.sort_values(["combined_score", "annual_energy_GWh"], ascending=False).reset_index(drop=True)
    table.insert(0, "combined_rank", table.index + 1)
    table.insert(1, "energy_rank", table["annual_energy_GWh"].rank(ascending=False, method="first").astype(int))
    table.insert(2, "suitability_rank", table["mean_suitability_score"].rank(ascending=False, method="first").astype(int))
    return keep, table
