"""Eligible-land accounting: Stage 1 exclusion rules and Stage 2 suitability cutoff thresholds."""
from dataclasses import replace

import numpy as np
import pandas as pd

from solarsiteai.core import data
from solarsiteai.core import suitability as S

CLASS_NAMES = data.LULC_CLASS_NAMES


def rule_failures(layers, cfg):
    """{rule name: boolean grid, True where an in-state cell fails that Stage 1 exclusion rule}."""
    inside = layers["inside"] >= 0.5
    raw = data.exclusion_criteria_masks(layers, cfg)
    return {name: inside & mask for name, mask in raw.items()}


def exclusion_breakdown(layers, cfg, usable):
    """Area removed by each Stage 1 exclusion rule, checked against the OR-combined exclusion mask."""
    inside = layers["inside"] >= 0.5
    cell_km2 = cfg.cell_size_m ** 2 / 1e6
    rules = rule_failures(layers, cfg)
    stack = np.stack(list(rules.values()))
    n_fail = stack.sum(axis=0)
    removed, rows = np.zeros(inside.shape, bool), []
    for name, fails in rules.items():
        new = fails & ~removed
        removed |= fails
        rows.append({
            "rule": name,
            "cells_failing_total": int(fails.sum()),
            "km2_failing_total": fails.sum() * cell_km2,
            "cells_failing_only_this": int((fails & (n_fail == 1)).sum()),
            "cells_removed_sequentially": int(new.sum()),
            "km2_removed_sequentially": new.sum() * cell_km2,
        })
    table = pd.DataFrame(rows)
    expected_usable = inside & ~removed
    if int(expected_usable.sum()) != int((usable & inside).sum()):
        raise RuntimeError("Exclusion breakdown does not match the Stage 1 usable mask used by the pipeline.")
    state = pd.DataFrame([
        {"rule": "STATE AREA (cells inside the boundary)", "cells_failing_total": int(inside.sum()), "km2_failing_total": inside.sum() * cell_km2},
        {"rule": "USABLE LAND (passes Stage 1 OR exclusions)", "cells_failing_total": int(expected_usable.sum()), "km2_failing_total": expected_usable.sum() * cell_km2},
    ])
    return pd.concat([state.iloc[[0]], table, state.iloc[[1]]], ignore_index=True)


def suitability_cutoff_breakdown(layers, usable_mask, eligible_mask, cfg):
    """Audit of Stage 2 independent suitability threshold cutoffs applied over Stage 1 usable land."""
    usable_b = np.asarray(usable_mask, dtype=bool)
    eligible_b = np.asarray(eligible_mask, dtype=bool)
    cell_km2 = cfg.cell_size_m ** 2 / 1e6
    _, cutoffs = S.apply_suitability_cutoffs(layers, usable_b, cfg)
    if not cutoffs:
        return pd.DataFrame([
            {"cutoff_rule": "STAGE 1 USABLE LAND", "cells_failing_total": int(usable_b.sum()), "km2_failing_total": usable_b.sum() * cell_km2},
            {"cutoff_rule": "STAGE 2 ELIGIBLE LAND (passes all cutoffs)", "cells_failing_total": int(eligible_b.sum()), "km2_failing_total": eligible_b.sum() * cell_km2},
        ])
    stack = np.stack(list(cutoffs.values()))
    n_fail = stack.sum(axis=0)
    removed, rows = np.zeros(usable_b.shape, bool), []
    for name, fails in cutoffs.items():
        new = fails & ~removed
        removed |= fails
        rows.append({
            "cutoff_rule": name,
            "cells_failing_total": int(fails.sum()),
            "km2_failing_total": fails.sum() * cell_km2,
            "cells_failing_only_this": int((fails & (n_fail == 1)).sum()),
            "cells_removed_sequentially": int(new.sum()),
            "km2_removed_sequentially": new.sum() * cell_km2,
        })
    table = pd.DataFrame(rows)
    expected_elig = usable_b & ~removed
    if int(expected_elig.sum()) != int(eligible_b.sum()):
        raise RuntimeError("Suitability cutoff breakdown does not match Stage 2 eligible mask.")
    header = pd.DataFrame([
        {"cutoff_rule": "STAGE 1 USABLE LAND (input to Stage 2)", "cells_failing_total": int(usable_b.sum()), "km2_failing_total": usable_b.sum() * cell_km2},
        {"cutoff_rule": "STAGE 2 ELIGIBLE LAND (passes all cutoffs)", "cells_failing_total": int(expected_elig.sum()), "km2_failing_total": expected_elig.sum() * cell_km2},
    ])
    return pd.concat([header.iloc[[0]], table, header.iloc[[1]]], ignore_index=True)


def eligibility_waterfall(layers, cfg):
    """Why the Stage 1 usable area changed between the earlier and the current rules (same layers, one change at a time)."""
    inside = layers["inside"] >= 0.5
    cell_km2 = cfg.cell_size_m ** 2 / 1e6
    steps = [
        ("Earlier rules: slope up to 10 degrees, cropland allowed", replace(cfg, max_slope_deg=10.0, excluded_lulc=(0, 1, 4))),
        ("+ cropland excluded", replace(cfg, max_slope_deg=10.0)),
        ("Previous conservative slope limit (5 degrees)", replace(cfg, max_slope_deg=5.0)),
        (f"Configured slope limit ({cfg.max_slope_deg:g} degrees)", cfg),
    ]
    rows, prev = [], None
    for label, c in steps:
        area = float((data.exclusion_mask(layers, c) & inside).sum() * cell_km2)
        rows.append({"step": label, "eligible_km2": area, "change_km2": None if prev is None else area - prev})
        prev = area
    return pd.DataFrame(rows)
