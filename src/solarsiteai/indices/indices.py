"""Index feature (separate from the main pipeline): solar potential, economic feasibility, environmental risk and
use-case indices, built from parameters you select.

Every parameter is rescaled to 0-1 over the cells of the study area (1st to 99th percentile, so outliers do not
dominate), flipped if lower is better, multiplied by its weight and summed. All weights are signed:
    +0.4  -> higher values are better, weight 0.4
    -0.3  -> lower values are better, weight 0.3
and are rescaled so the absolute weights sum to 1. The result is an index from 0 (worst) to 1 (best).
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.ndimage import label

from solarsiteai.core import energy as E

CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "indices_config.json")

PARAMETER_HELP = {
    "yield": "annual yield of 1 kWp (kWh/kWp/year): radiation, temperature and losses",
    "ghi": "annual solar radiation (kWh/m2/year)",
    "temp": "mean air temperature (deg C)",
    "slope": "terrain slope (degrees)",
    "dist_grid": "distance to the power grid (km)",
    "dist_road": "distance to main roads (km)",
    "ndvi": "vegetation index",
    "income": "economic activity proxy (night-time lights, 0-1)",
    "flood": "flood hazard (share of the cell flooded)",
    "protected": "protected area (1 inside, 0 outside)",
    "land_cover_score": "environmental score of the land cover (1 = low impact), set in indices_config.json",
    "builtup": "built-up land (1 yes, 0 no)",
}


def load_config(path=None):
    path = path or CONFIG_FILE
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _clean(spec):
    """Drop documentation keys (those starting with '_') from a weights dictionary."""
    return {k: float(v) for k, v in spec.items() if not k.startswith("_")}


def parameter_arrays(layers, cfg, land_cover_score):
    """Raw arrays for every parameter name that can be used in an index."""
    lc = np.zeros(cfg.shape)
    for code, score in _clean(land_cover_score).items():
        lc[layers["lulc"] == int(code)] = score
    from solarsiteai.core import cloud
    H = cloud.effective_radiation(layers, cfg)
    return {
        "yield": E.specific_yield_kwh_per_kwp(H, layers["temp"], cfg, cloud_factor=1.0),
        "ghi": H, "temp": layers["temp"], "slope": layers["slope"],
        "dist_grid": layers["dist_grid"], "dist_road": layers["dist_road"], "ndvi": layers["ndvi"],
        "income": layers["income"], "flood": layers["flood"],
        "protected": (layers["protected"] != 0).astype(float), "land_cover_score": lc,
        "builtup": (layers["lulc"] == 4).astype(float),
    }


def scale01(values, inside):
    """Rescale to 0-1 using the 1st and 99th percentile of the study-area cells (values beyond are clipped)."""
    lo, hi = np.percentile(values[inside], [1, 99])
    if hi <= lo:                       # constant layer: carries no information
        return np.zeros(values.shape)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


def parse_custom(text):
    """'ghi:+0.4,dist_grid:-0.3,slope:-0.3' -> {'ghi': 0.4, 'dist_grid': -0.3, 'slope': -0.3}"""
    spec = {}
    for part in text.split(","):
        if not part.strip():
            continue
        if ":" not in part:
            raise ValueError(f"'{part}' must look like name:weight, for example ghi:+0.4")
        name, weight = part.split(":", 1)
        try:
            spec[name.strip()] = float(weight)
        except ValueError:
            raise ValueError(f"Weight '{weight}' for '{name.strip()}' is not a number")
    if not spec:
        raise ValueError("The custom index has no parameters.")
    return spec


def build_index(spec, arrays, indices, inside, label_for_errors="index"):
    """Weighted index (0-1) from a signed weights dictionary. Names may be parameters or already-built indices."""
    spec = _clean(spec)
    unknown = [n for n in spec if n not in arrays and n not in indices]
    if unknown:
        raise ValueError(f"Unknown name(s) in {label_for_errors}: {unknown}. Parameters: {sorted(arrays)}. Indices: {sorted(indices)}.")
    total = sum(abs(w) for w in spec.values())
    if total == 0:
        raise ValueError(f"All weights in {label_for_errors} are zero.")
    result = np.zeros(inside.shape)
    for name, w in spec.items():
        scaled = indices[name] if name in indices else scale01(arrays[name], inside)
        result += abs(w) * (scaled if w > 0 else 1.0 - scaled)
    return result / total


def build_standard_indices(config, arrays, inside):
    """The three standard indices, in the order they are defined in the config."""
    indices = {}
    for name, spec in config["indices"].items():
        indices[name] = build_index(spec, arrays, indices, inside, name)
    return indices


def eligibility(layers, rules):
    """Cells allowed for a use case: land cover, slope, flood and protected-area rules."""
    inside = layers["inside"] >= 0.5
    ok = inside & np.isin(layers["lulc"], rules["lulc_allowed"])
    ok &= layers["slope"] <= rules["max_slope_deg"]
    ok &= layers["flood"] <= rules["max_flood_risk"]
    if rules.get("exclude_protected", True):
        ok &= layers["protected"] == 0
    return ok


def priority_areas(index, eligible, top_fraction, cfg, layers):
    """Best `top_fraction` of the eligible cells, grouped into connected patches. Returns (cell mask, table)."""
    if not eligible.any():
        return np.zeros(eligible.shape, bool), pd.DataFrame()
    cutoff = np.quantile(index[eligible], 1 - top_fraction)
    mask = eligible & (index >= cutoff)
    lab, n = label(mask)
    cell_ha = cfg.cell_size_m ** 2 / 1e4
    rows = []
    for i in range(1, n + 1):
        cells = lab == i
        rr, cc = np.nonzero(cells)
        rows.append(dict(area_ha=cells.sum() * cell_ha, mean_index=float(index[cells].mean()),
                         mean_dist_grid_km=float(layers["dist_grid"][cells].mean()),
                         mean_dist_road_km=float(layers["dist_road"][cells].mean()),
                         centroid_row=float(rr.mean()), centroid_col=float(cc.mean())))
    table = pd.DataFrame(rows).sort_values(["area_ha", "mean_index"], ascending=False).reset_index(drop=True)
    table.insert(0, "rank", table.index + 1)
    return mask, table


def describe(config):
    """Text listing the parameters, standard indices and use-case presets (for --list)."""
    lines = ["Parameters you can use:"] + [f"  {k:17s} {v}" for k, v in PARAMETER_HELP.items()]
    lines += ["", "Standard indices:"]
    for name, spec in config["indices"].items():
        lines.append(f"  {name}: {spec.get('_description', '')}")
        lines.append("    " + ", ".join(f"{k} {v:+g}" for k, v in _clean(spec).items()))
    lines += ["", "Use cases (index weights may also include parameters):"]
    for name, uc in config["use_cases"].items():
        lines.append(f"  {name}: {uc.get('_description', '')}")
        lines.append("    weights: " + ", ".join(f"{k} {v:+g}" for k, v in _clean(uc["weights"]).items()))
        r = uc["eligible"]
        lines.append(f"    eligible land cover {r['lulc_allowed']}, slope <= {r['max_slope_deg']} deg, flood <= {r['max_flood_risk']}, "
                     f"protected areas {'excluded' if r.get('exclude_protected', True) else 'allowed'}")
    return "\n".join(lines)
