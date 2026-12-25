"""End-to-end sequential SolarSiteAI workflow.

    python run_pipeline.py                       # saves maps to outputs/maps/
    python run_pipeline.py --tables              # also saves CSV tables (outputs/tables/) and charts (outputs/reports/)
    python run_pipeline.py --ml-suitability      # enables optional ML1 suitability refinement (eligible cells only)
    python run_pipeline.py --ml-ranking          # enables optional ML2 candidate ranking (eligible sites only)

Sequential pipeline stages:
    Stage 1: Geographical exclusion mask (OR) -> Usable Area (A = A_total - A_exclusion) -> Energy Potential (E = A x H x eta x PR)
    Stage 2: Independent suitability threshold cutoffs (hard filter) -> AHP Weighted Suitability (eligible cells only) -> [Optional ML1]
    Stage 3: Contiguous candidate site generation -> Suitability + Energy Ranking -> [Optional ML2]
"""
import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import numpy as np
from sklearn.base import clone

from config import Config
from solarsiteai.analysis import accounting, districts, sensitivity
from solarsiteai.core import candidates as C
from solarsiteai.core import data
from solarsiteai.core import energy as E
from solarsiteai.core import suitability as S
from solarsiteai.ml import ml_branch
from solarsiteai.visualization import plotting


def load_inputs(cfg):
    """Load real raster layers and construct Stage 1 OR-combined exclusion mask & usable-area summary."""
    layers = data.load_real_layers(cfg)
    excl_mask, criteria_masks = data.build_exclusion_mask(layers, cfg)
    area_summary = data.usable_area_summary(excl_mask, layers["inside"], cfg)
    return layers, excl_mask, area_summary, criteria_masks


def run_energy(cfg, layers, usable_mask, area_summary, reference):
    """Stage 1: Annual PV energy potential over usable land: E = A x H x eta x PR."""
    cloud = layers.get("cloud_factor")
    phys = E.annual_energy_kwh(layers["ghi"], layers["temp"], cfg, cloud_factor=cloud)
    inside = layers["inside"] >= 0.5
    ratio, comparison, validation = np.ones(cfg.shape), None, None

    if reference is None:
        print("\n[Stage 1] No PV reference found: energy is physics-only (E = A x H x eta x PR). "
              "Run data_prep/pvgis/fetch_pvgis_reference.py to enable PVGIS ML calibration.")
    else:
        r, c = reference["raster_row"].to_numpy(int), reference["raster_col"].to_numpy(int)
        ref_y = reference["reference_kwh_per_kwp"].to_numpy()
        cloud_pts = cloud[r, c] if cloud is not None else None
        phys_y = E.specific_yield_kwh_per_kwp(layers["ghi"][r, c], layers["temp"][r, c], cfg, cloud_factor=cloud_pts)
        X = E.feature_matrix(layers, r, c)
        groups = E.block_ids(cfg.shape, cfg.block_size_cells)[r, c]
        comparison, oof = E.spatial_cv_correction(E.get_regressors(cfg.seed), X, phys_y, ref_y, groups, cfg.n_splits)
        print(f"\n[Stage 1] Energy ML correction - spatial-block CV on {len(reference)} reference points (kWh/kWp/year)\n",
              comparison.round(3).to_string())
        ml_rows = comparison.drop(index=["Physics only", "Physics x mean ratio"])
        best_label = ml_rows["RMSE"].idxmin()
        best = best_label.replace("Physics + ", "")
        beats = ml_rows.loc[best_label, "RMSE"] < comparison.loc["Physics x mean ratio", "RMSE"]
        print(f"Best correction model (RMSE): {best}. It {'beats' if beats else 'does NOT beat'} a constant offset "
              f"(Physics x mean ratio), so the pipeline applies "
              f"{'the ML correction model' if beats else 'the constant-ratio calibration baseline (fallback)'}.")
        if beats:
            model = clone(E.get_regressors(cfg.seed)[best]).fit(X, ref_y / phys_y)
            valid_in = inside & np.all([np.isfinite(layers[n]) for n in E.ML_FEATURES], axis=0)
            ratio[valid_in] = model.predict(np.stack([layers[n][valid_in] for n in E.ML_FEATURES], axis=1))
            selected_label = best_label
        else:
            const_ratio = float(np.mean(ref_y / phys_y))
            ratio[inside] = const_ratio
            selected_label = "Physics x mean ratio"
        validation = dict(reference=reference, ref_y=ref_y, oof=oof, best=selected_label)
        if usable_mask.any():
            print(f"Mean correction ratio over usable land: {ratio[usable_mask].mean():.3f}")

    energy_all = np.where(inside, phys * ratio, np.nan)
    energy_cell = np.where(usable_mask, phys * ratio, 0.0)
    stats = E.energy_statistics(energy_cell, usable_mask, cfg, area_summary=area_summary)
    print("\n[Stage 1] Solar energy potential (usable land: A = A_total - A_exclusion)\n",
          stats.round(3).to_string(index=False))
    return energy_all, energy_cell, ratio, stats, comparison, validation


def run_suitability(cfg, layers, usable_mask):
    """Stage 2: Independent threshold cutoffs over Stage 1 usable land, followed by AHP weighted suitability."""
    eligible, cutoff_failures = S.apply_suitability_cutoffs(layers, usable_mask, cfg)
    n_usable = int(usable_mask.sum())
    n_eligible = int(eligible.sum())
    print(f"\n[Stage 2] Independent suitability threshold cutoffs: {n_eligible:,} eligible cells "
          f"remaining out of {n_usable:,} Stage 1 usable cells ({n_usable - n_eligible:,} hard-excluded).")

    if n_eligible == 0:
        raise ValueError("No eligible cells remain after Stage 2 suitability cutoff filtering. "
                         "Relax cutoff thresholds in config.py or inspect input rasters for missing data.")

    scaled = S.scaled_criteria(layers, eligible, cfg=cfg)
    weights = S.weights_for(cfg.weighting, scaled, eligible, cfg.ahp_matrix_file)
    score, pct, table = S.compute_suitability(layers, eligible, weights, cfg=cfg)
    print(f"\n[Stage 2] Suitability - AHP weighted overlay on eligible cells ({cfg.weighting} weights)\n",
          table.round(3).to_string(index=False))

    ml1_info = None
    if cfg.enable_ml_suitability_refinement:
        score, pct, ml1_info = ml_branch.refine_suitability_ml(layers, score, eligible, cfg)
        print(f"[Stage 2 - Experimental ML1] Suitability refined strictly on eligible cells: {ml1_info}")

    one_at_a_time, summary, freq = sensitivity.sensitivity_analysis(
        layers, eligible, weights, cfg.candidate_top_fraction, seed=cfg.seed, cfg=cfg
    )
    print(f"Sensitivity of the best {cfg.candidate_top_fraction:.0%} of eligible land to the weights "
          f"(Jaccard overlap, 1 = identical): mean {summary['mean_jaccard']:.2f}, "
          f"minimum {summary['min_jaccard']:.2f} over {summary['random_weight_runs']} random weight sets")
    stability = np.zeros(eligible.shape)
    stability[eligible] = freq
    return eligible, cutoff_failures, score, pct, table, one_at_a_time, stability, ml1_info


def main(tables=False, ml_suitability=False, ml_ranking=False):
    cfg = Config()
    cfg.enable_ml_suitability_refinement = bool(ml_suitability or cfg.enable_ml_suitability_refinement)
    cfg.enable_ml_candidate_ranking = bool(ml_ranking or cfg.enable_ml_candidate_ranking)

    os.makedirs(cfg.maps_dir, exist_ok=True)
    os.makedirs(cfg.tables_dir, exist_ok=True)
    os.makedirs(cfg.reports_dir, exist_ok=True)
    out_map = lambda name: os.path.join(cfg.maps_dir, name)
    out_tbl = lambda name: os.path.join(cfg.tables_dir, name)
    out_rep = lambda name: os.path.join(cfg.reports_dir, name)

    # ---- STAGE 1: Exclusion Mask (OR) -> Usable Area -> Energy Potential
    layers, excl_mask, area_summary, _ = load_inputs(cfg)
    usable_mask = area_summary["usable_mask"]
    if not usable_mask.any():
        raise ValueError("No usable cells remain after Stage 1 geographical exclusions and missing-data checks.")
    print(f"[Stage 1] Total study area: {area_summary['total_area_km2']:,.1f} km2 | "
          f"Excluded: {area_summary['exclusion_area_km2']:,.1f} km2 | "
          f"Usable (A = A_total - A_exclusion): {area_summary['usable_area_km2']:,.1f} km2")

    reference_path = os.path.join(cfg.data_dir, cfg.pv_reference_file)
    reference = E.load_reference(reference_path, cfg.shape) if os.path.exists(reference_path) else None
    energy_all, energy_cell, ratio, energy_stats, comparison, validation = run_energy(
        cfg, layers, usable_mask, area_summary, reference
    )

    # ---- STAGE 2: Independent Threshold Cutoffs -> AHP Suitability (eligible cells only) -> [Optional ML1]
    eligible, _, score, pct, weights, sens_table, stability, _ = run_suitability(cfg, layers, usable_mask)

    # ---- STAGE 3: Candidate Generation & Ranking -> [Optional ML2]
    cand, table = C.extract_candidates(score, pct, eligible, energy_cell, cfg, layers, stability)
    if len(table) > 0:
        table["latitude"], table["longitude"] = data.cells_to_lonlat(table["centroid_row"], table["centroid_col"], cfg)
        if cfg.enable_ml_candidate_ranking:
            table = ml_branch.rank_candidates_ml(table, cfg)
            print("[Stage 3 - Optional ML2] Added ML-assisted candidate ranking (`ml_rank_score`, `ml_rank`).")
        print(f"\n[Stage 3] {len(table)} candidate areas, total {table.annual_energy_GWh.sum():.1f} GWh/yr, {table.area_ha.sum():.0f} ha")
        print(table.head(5).round(2).to_string(index=False))
    else:
        print("\n[Stage 3] No candidate areas met the minimum size requirement after threshold filtering.")

    # ---- Accounting & uncertainty
    breakdown = accounting.exclusion_breakdown(layers, cfg, usable_mask)
    cutoff_breakdown = accounting.suitability_cutoff_breakdown(layers, usable_mask, eligible, cfg)
    waterfall = accounting.eligibility_waterfall(layers, cfg)
    changes = E.energy_parameter_changes(layers, usable_mask, cfg)
    scenarios = E.energy_scenarios(layers, usable_mask, cfg, cand > 0, ratio, eligible=eligible)
    print("\nStage 2 suitability cutoff breakdown\n", cutoff_breakdown.round(1).to_string(index=False))
    print("\nEligible land reconciliation\n", waterfall.round(0).to_string(index=False))
    print("\nEnergy scenarios (documented parameter ranges)\n", scenarios.round(1).to_string(index=False))

    # ---- Maps (always saved to outputs/maps/)
    ctx = plotting.make_context(cfg, layers, eligible)
    plotting.save_suitability_map(out_map("suitability_map.png"), ctx, pct)
    plotting.save_energy_map(out_map("energy_map.png"), ctx, np.where(usable_mask, energy_cell, np.nan))
    plotting.save_criteria_maps(out_map("criteria_maps.png"), ctx, weights)
    if len(table) > 0:
        plotting.save_decision_map(out_map("decision_map.png"), ctx, cand, table)
        plotting.save_ranked_map(out_map("ranked_top10_map.png"), ctx, cand, table)

    if tables:
        weights.to_csv(out_tbl("suitability_weights.csv"), index=False)
        sens_table.to_csv(out_tbl("weight_sensitivity.csv"), index=False)
        energy_stats.to_csv(out_tbl("energy_statistics.csv"), index=False)
        changes.to_csv(out_tbl("energy_assumption_changes.csv"), index=False)
        scenarios.to_csv(out_tbl("energy_scenarios.csv"), index=False)
        breakdown.to_csv(out_tbl("exclusion_breakdown.csv"), index=False)
        cutoff_breakdown.to_csv(out_tbl("suitability_cutoff_breakdown.csv"), index=False)
        waterfall.to_csv(out_tbl("eligible_land_reconciliation.csv"), index=False)
        table.to_csv(out_tbl("candidate_areas.csv"), index=False)
        if comparison is not None:
            comparison.to_csv(out_tbl("energy_model_comparison.csv"))
        plotting.save_exclusion_chart(out_rep("exclusion_chart.png"), breakdown, waterfall)
        if validation:
            plotting.save_energy_validation(out_rep("energy_validation.png"), ctx, **validation)
        geojson = os.path.join(cfg.data_dir, "districts.geojson")
        if os.path.exists(geojson):
            summary = districts.district_summary(geojson, cfg, layers, eligible, energy_cell, cand, score)
            summary.to_csv(out_tbl("district_summary.csv"), index=False)
            plotting.save_district_chart(out_rep("district_summary.png"), summary)
            print("\nDistrict summary (top 5 by candidate energy)\n", summary.head(5).round(1).to_string(index=False))
    print(f"\nSaved maps to {cfg.maps_dir}/" + (f", tables to {cfg.tables_dir}/, reports to {cfg.reports_dir}/" if tables else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", action="store_true", help="also save CSV tables (outputs/tables/) and charts (outputs/reports/)")
    parser.add_argument("--ml-suitability", action="store_true", help="enable optional ML1 suitability refinement on eligible cells")
    parser.add_argument("--ml-ranking", action="store_true", help="enable optional ML2 candidate ranking on eligible sites")
    args = parser.parse_args()
    main(tables=args.tables, ml_suitability=args.ml_suitability, ml_ranking=args.ml_ranking)
