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
from solarsiteai.analysis import accounting, districts, district_eligibility, district_context, sensitivity
from solarsiteai.core import candidates as C
from solarsiteai.core import cloud, data
from solarsiteai.core import energy as E
from solarsiteai.core import suitability as S
from solarsiteai.ml import ml_branch
from solarsiteai.visualization import plotting
from solarsiteai.visualization import district_eligibility as eligibility_maps


def load_inputs(cfg):
    """Load real raster layers and construct Stage 1 OR-combined exclusion mask & usable-area summary."""
    layers = data.load_real_layers(cfg)
    excl_mask, criteria_masks = data.build_exclusion_mask(layers, cfg)
    area_summary = data.usable_area_summary(excl_mask, layers["inside"], cfg)
    return layers, excl_mask, area_summary, criteria_masks


def run_energy(cfg, layers, usable_mask, area_summary, reference):
    """Stage 1: Annual PV energy potential over usable land: E = A x H x eta x PR."""
    radiation = cloud.resolve_radiation(layers, cfg)
    H = radiation.effective
    phys = E.annual_energy_kwh(H, layers["temp"], cfg, cloud_factor=1.0)
    inside = layers["inside"] >= 0.5
    ratio, comparison, validation = np.ones(cfg.shape), None, None
    if reference is not None and len(reference):
        # Explicit clear-sky correction can invalidate some reference cells.
        # Only fit finite, positive yield pairs and complete features.
        r, c = reference["raster_row"].to_numpy(int), reference["raster_col"].to_numpy(int)
        ref_y = reference["reference_kwh_per_kwp"].to_numpy(float)
        phys_y = E.specific_yield_kwh_per_kwp(H[r, c], layers["temp"][r, c], cfg, cloud_factor=1.0)
        X = E.feature_matrix(layers, r, c, cfg=cfg)
        keep = inside[r, c] & np.isfinite(ref_y) & (ref_y > 0) & np.isfinite(phys_y) & (phys_y > 0) & np.isfinite(X).all(axis=1)
        reference = reference.loc[keep].reset_index(drop=True)
        r, c, ref_y, phys_y, X = r[keep], c[keep], ref_y[keep], phys_y[keep], X[keep]
    if reference is None or len(reference) == 0:
        print("\n[Stage 1] No valid PV reference found: energy is physics-only (E = A x H x eta x PR).")
    else:
        groups = E.block_ids(cfg.shape, cfg.block_size_cells)[r, c]
        if len(np.unique(groups)) < cfg.n_splits or len(ref_y) < 2 * cfg.n_splits:
            ratio[inside] = float(np.mean(ref_y / phys_y))
            print(f"[Stage 1] Insufficient valid reference points/spatial groups for {cfg.n_splits}-fold CV; applying only an unvalidated constant calibration.")
        else:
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
                valid_in = inside & np.isfinite(H) & np.all([np.isfinite(layers[n]) for n in E.ML_FEATURES if n != "ghi"], axis=0)
                rr, cc = np.nonzero(valid_in)
                ratio[valid_in] = model.predict(E.feature_matrix(layers, rr, cc, cfg=cfg))
                selected_label = best_label
            else:
                ratio[inside] = float(np.mean(ref_y / phys_y))
                selected_label = "Physics x mean ratio"
            validation = dict(reference=reference, ref_y=ref_y, oof=oof, best=selected_label)
        if usable_mask.any():
            print(f"Mean correction ratio over usable land: {ratio[usable_mask].mean():.3f}")
    energy_all = np.where(inside, phys * ratio, np.nan)
    energy_cell = np.where(usable_mask, phys * ratio, 0.0)
    stats = E.energy_statistics(energy_cell, usable_mask, cfg, area_summary=area_summary, radiation=radiation,
                                temp_c=layers["temp"], physics_energy=phys, correction_ratio=ratio)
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
    print(f"Sensitivity of the top {cfg.candidate_top_fraction:.0%} suitability seeds to the weights "
          f"(Jaccard overlap, 1 = identical): mean {summary['mean_jaccard']:.2f}, "
          f"minimum {summary['min_jaccard']:.2f} over {summary['random_weight_runs']} random weight sets")
    stability = np.zeros(eligible.shape)
    stability[eligible] = freq
    return eligible, cutoff_failures, score, pct, table, one_at_a_time, stability, ml1_info


def main(tables=False, ml_suitability=False, ml_ranking=False, radiation_mode=None):
    cfg = Config()
    if not isinstance(cfg.candidate_display_top, int) or cfg.candidate_display_top < 1:
        raise ValueError("candidate_display_top must be a positive integer.")
    if radiation_mode is not None:
        cfg.radiation_mode = radiation_mode
    # Preserve default all-sky result files when experimenting with clear-sky correction.
    if cfg.radiation_mode == "clear_sky":
        cfg.maps_dir = os.path.join(cfg.maps_dir, "clear_sky")
        cfg.tables_dir = os.path.join(cfg.tables_dir, "clear_sky")
        cfg.reports_dir = os.path.join(cfg.reports_dir, "clear_sky")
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
    radiation = cloud.resolve_radiation(layers, cfg)
    frequency = cloud.cloud_frequency(layers)
    if radiation.mode == "all_sky":
        print("[Cloud] All-sky mode: supplied ghi.tif already includes cloud losses. No additional radiation multiplier applied.")
        if any(os.path.exists(os.path.join(cfg.data_dir, n + ".tif")) for n in ("cloud_factor", "ghi_clear_sky")):
            print("[Cloud] Clear-sky inputs are ignored unless --radiation-mode clear_sky is selected.")
    else:
        print("[Cloud] Clear-sky mode: effective H = ghi_clear_sky * transmission factor.")
    if frequency is not None:
        print("[Cloud] Historical cloud frequency is a diagnostic only; it does not change eligibility, AHP scores or energy.")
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

    selection = C.selection_summary(pct, eligible, cand, cfg)
    print("\n[Stage 3] Candidate selection area reconciliation\n", selection.round(2).to_string(index=False))

    # ---- Accounting & uncertainty
    breakdown = accounting.exclusion_breakdown(layers, cfg, usable_mask)
    cutoff_breakdown = accounting.suitability_cutoff_breakdown(layers, usable_mask, eligible, cfg)
    cutoff_impact = accounting.cutoff_impact(layers, cfg, usable_mask, eligible,
                                             dict(zip(weights["criterion"], weights["weight"])))
    waterfall = accounting.eligibility_waterfall(layers, cfg)
    changes = E.energy_parameter_changes(layers, usable_mask, cfg)
    scenarios = E.energy_scenarios(layers, usable_mask, cfg, cand > 0, ratio, eligible=eligible)
    print("\nStage 2 suitability cutoff breakdown\n", cutoff_breakdown.round(1).to_string(index=False))
    print("\nCutoff impact on the unfiltered weighted top land (diagnostic only)\n", cutoff_impact.round(3).to_string(index=False))
    print("\nEligible land reconciliation\n", waterfall.round(0).to_string(index=False))
    print("\nEnergy scenarios (documented parameter ranges)\n", scenarios.round(1).to_string(index=False))

    # ---- Cloud diagnostics are not an additional AHP criterion or radiation loss.
    cloud_table = cloud.diagnostics(layers, cfg, {
        "study_area": layers["inside"] >= 0.5,
        "stage1_usable": usable_mask,
        "stage2_eligible": eligible,
        "stage3_candidates": cand > 0,
    })
    if frequency is not None or radiation.factor is not None:
        print("\nCloud and effective radiation diagnostics\n", cloud_table.round(3).to_string(index=False))

    # ---- Maps (always saved to outputs/maps/)
    ctx = plotting.make_context(cfg, layers, eligible, usable=usable_mask)
    plotting.save_effective_radiation_map(out_map("effective_radiation_map.png"), ctx, radiation.effective)
    if frequency is not None:
        plotting.save_cloud_frequency_map(out_map("cloud_frequency_map.png"), ctx, frequency)
    if radiation.factor is not None:
        plotting.save_cloud_transmission_map(out_map("cloud_transmission_map.png"), ctx, radiation.factor)
        plotting.save_cloud_loss_map(out_map("cloud_radiation_loss_map.png"), ctx, radiation.clear_sky-radiation.effective)
    plotting.save_suitability_map(out_map("suitability_map.png"), ctx, pct)
    plotting.save_energy_map(out_map("energy_map.png"), ctx, np.where(usable_mask, energy_cell, np.nan))
    plotting.save_criteria_maps(out_map("criteria_maps.png"), ctx, weights)
    # District shortlist is a separate reporting view, not a change to statewide ranks.
    geojson = os.path.join(cfg.data_dir, "districts.geojson")
    district_best = None
    if os.path.exists(geojson):
        ids, names = (ctx.district_ids, ctx.district_names) if ctx.district_ids is not None else districts.district_grid(
            geojson, cfg, layers["inside"] >= 0.5)
        table = districts.candidate_districts(cand, table, ids, names)
        district_best = districts.best_by_district(table)
        # Stage 2 district eligibility is a separate inventory, not a new
        # candidate filter or a reranking. Include the boundary remainder.
        report_grid, eligibility_summary = district_eligibility.district_eligibility_inventory(
            ids, names, ctx.inside, eligible, cand, energy_cell, cfg)
        eligibility_summary = district_context.road_summary(
            eligibility_summary, report_grid, eligible, layers["dist_road"])
        places, roads = district_context.load_context(cfg)
        eligibility_maps.save_district_eligibility_maps(
            out_map("district_eligibility"), ctx, report_grid, eligibility_summary, cand, places, roads)
        print(f"\n[District eligibility] {len(eligibility_summary[eligibility_summary.category == 'district'])} "
              f"districts mapped; Stage 2 total {eligibility_summary.eligible_km2.sum():,.1f} km2 "
              "(including any boundary-overlay remainder).")

    if len(table) > 0:
        top = cfg.candidate_display_top
        plotting.save_decision_map(out_map("decision_map.png"), ctx, cand, table, top=top)
        plotting.save_ranked_map(out_map(f"ranked_top{top}_map.png"), ctx, cand, table, top=top)
    if district_best is not None and len(district_best):
        plotting.save_district_candidates_map(out_map("district_best_candidates_map.png"), ctx, cand, district_best)

    if tables:
        weights.to_csv(out_tbl("suitability_weights.csv"), index=False)
        sens_table.to_csv(out_tbl("weight_sensitivity.csv"), index=False)
        energy_stats.to_csv(out_tbl("energy_statistics.csv"), index=False)
        cloud_table.to_csv(out_tbl("cloud_diagnostics.csv"), index=False)
        changes.to_csv(out_tbl("energy_assumption_changes.csv"), index=False)
        scenarios.to_csv(out_tbl("energy_scenarios.csv"), index=False)
        breakdown.to_csv(out_tbl("exclusion_breakdown.csv"), index=False)
        cutoff_breakdown.to_csv(out_tbl("suitability_cutoff_breakdown.csv"), index=False)
        cutoff_impact.to_csv(out_tbl("cutoff_impact.csv"), index=False)
        waterfall.to_csv(out_tbl("eligible_land_reconciliation.csv"), index=False)
        table.to_csv(out_tbl("candidate_areas.csv"), index=False)
        selection.to_csv(out_tbl("candidate_selection.csv"), index=False)
        if district_best is not None:
            district_best.to_csv(out_tbl("district_best_candidates.csv"), index=False)
            eligibility_summary.to_csv(out_tbl("district_eligibility_summary.csv"), index=False)
            cells = district_eligibility.eligible_cell_inventory(
                report_grid, ids, names, eligible, cand, energy_cell, score, cfg)
            district_context.enrich_cells(cells, layers["dist_road"], places, cfg).to_csv(
                out_tbl("district_eligible_cells.csv"), index=False)
        if comparison is not None:
            comparison.to_csv(out_tbl("energy_model_comparison.csv"))
        plotting.save_exclusion_chart(out_rep("exclusion_chart.png"), breakdown, waterfall)
        if validation:
            plotting.save_energy_validation(out_rep("energy_validation.png"), ctx, **validation)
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
    parser.add_argument("--radiation-mode", choices=["all_sky", "clear_sky"], default=None,
                        help="all_sky (default; no extra loss) or explicit clear_sky correction")
    args = parser.parse_args()
    main(tables=args.tables, ml_suitability=args.ml_suitability, ml_ranking=args.ml_ranking,
         radiation_mode=args.radiation_mode)
