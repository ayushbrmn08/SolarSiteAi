"""Index feature: solar potential, economic feasibility, environmental and risk, and use-case indices.

A separate feature: it does not change the outputs of run_pipeline.py.
Maps are saved to outputs/maps/indices/ and CSV tables (with --tables) to outputs/tables/indices/.

    python run_indices.py --list
    python run_indices.py
    python run_indices.py --use distributed
    python run_indices.py --use custom --name wind_free --custom "ghi:+0.4,dist_grid:-0.3,slope:-0.3"
    python run_indices.py --only solar_potential --tables
"""
import argparse
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import numpy as np
import pandas as pd

from config import Config
from solarsiteai.analysis import districts
from solarsiteai.core import data
from solarsiteai.indices import indices as I
from solarsiteai.visualization import plotting

STYLES = {"solar_potential": ("Solar potential index", "YlOrRd"),
          "economic_feasibility": ("Economic feasibility index", "YlGnBu"),
          "environmental_risk": ("Environmental and risk index (higher = lower risk)", "YlGn")}


def _slug(text):
    return re.sub(r"[^a-z0-9_]+", "_", text.lower()).strip("_")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="list the parameters, indices and use cases, then stop")
    p.add_argument("--only", default="all", help="standard indices to map, comma separated (default: all)")
    p.add_argument("--use", default="utility", help="use case: a preset name, 'all', 'custom' or 'none'")
    p.add_argument("--custom", help="custom index weights, for example ghi:+0.4,dist_grid:-0.3,slope:-0.3")
    p.add_argument("--name", default="custom", help="name for the custom index")
    p.add_argument("--eligible-like", default="utility", help="preset whose eligibility rules the custom index uses")
    p.add_argument("--top", type=float, help="share of eligible land kept as priority areas (default from the config file)")
    p.add_argument("--config", default=I.CONFIG_FILE, help="index configuration file")
    p.add_argument("--tables", action="store_true", help="also save CSV tables")
    p.add_argument("--radiation-mode", choices=["all_sky", "clear_sky"], default=None,
                   help="same effective radiation mode as run_pipeline.py")
    return p.parse_args()


def selected_use_cases(args, config):
    """[(name, weights, eligibility rules)] for the use cases requested on the command line."""
    presets = config["use_cases"]
    if args.use == "none":
        return []
    if args.use == "custom":
        if not args.custom:
            raise SystemExit("--use custom needs --custom, for example --custom \"ghi:+0.4,dist_grid:-0.3\"")
        if args.eligible_like not in presets:
            raise SystemExit(f"--eligible-like must be one of {sorted(presets)}")
        return [(_slug(args.name), I.parse_custom(args.custom), presets[args.eligible_like]["eligible"])]
    names = list(presets) if args.use == "all" else [args.use]
    unknown = [n for n in names if n not in presets]
    if unknown:
        raise SystemExit(f"Unknown use case {unknown}. Choose from {sorted(presets)}, 'all', 'custom' or 'none'.")
    return [(n, presets[n]["weights"], presets[n]["eligible"]) for n in names]


def main():
    args = parse_args()
    config = I.load_config(args.config)
    if args.list:
        print(I.describe(config))
        return
    only = list(config["indices"]) if args.only == "all" else [s.strip() for s in args.only.split(",")]
    bad = [s for s in only if s not in config["indices"]]
    if bad:
        raise SystemExit(f"Unknown index {bad}. Choose from {sorted(config['indices'])}.")
    cases = selected_use_cases(args, config)
    top = args.top if args.top is not None else config.get("top_fraction", 0.10)
    if not 0 < top < 1:
        raise SystemExit("--top must be between 0 and 1, for example 0.10")

    cfg = Config()
    if args.radiation_mode is not None:
        cfg.radiation_mode = args.radiation_mode
    if cfg.radiation_mode == "clear_sky":
        cfg.maps_dir = os.path.join(cfg.maps_dir, "clear_sky")
        cfg.tables_dir = os.path.join(cfg.tables_dir, "clear_sky")
    maps_dir = os.path.join(cfg.maps_dir, "indices")
    tables_dir = os.path.join(cfg.tables_dir, "indices")
    os.makedirs(maps_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    out_map = lambda name: os.path.join(maps_dir, name)
    out_tbl = lambda name: os.path.join(tables_dir, name)

    layers = data.load_real_layers(cfg)
    inside = layers["inside"] >= 0.5
    arrays = I.parameter_arrays(layers, cfg, config["land_cover_score"])
    inside &= np.logical_and.reduce([np.isfinite(v) for v in arrays.values()])
    if not inside.any():
        raise ValueError("No complete raster cells remain for index calculation.")
    standard = I.build_standard_indices(config, arrays, inside)
    ctx = plotting.make_context(cfg, layers, inside)

    overview = []
    stats = []
    for name, values in standard.items():
        v = values[inside]
        stats.append({"index": name, "min": v.min(), "p5": np.percentile(v, 5), "mean": v.mean(), "p95": np.percentile(v, 95), "max": v.max()})
        if name in only:
            title, cmap = STYLES.get(name, (name, "viridis"))
            plotting.save_index_map(out_map(f"{name}_index.png"), ctx, values, title, title, cmap)
            overview.append((title, values, cmap))
            print(f"{title}: mean {v.mean():.2f}, range {v.min():.2f} to {v.max():.2f}")

    summaries = {}
    for name, weights, rules in cases:
        index = I.build_index(weights, arrays, standard, inside, f"use case '{name}'")
        eligible = I.eligibility(layers, rules) & inside
        mask, table = I.priority_areas(index, eligible, top, cfg, layers)
        title = f"Use-case index: {name}"
        plotting.save_index_map(out_map(f"usecase_{name}_index.png"), ctx, index, title, title, "PuBuGn")
        plotting.save_priority_map(out_map(f"usecase_{name}_priority_areas.png"), ctx, eligible, mask,
                                   f"Priority areas for '{name}' (best {top:.0%} of eligible land)", f"Priority areas ({top:.0%} best)")
        overview.append((title, index, "PuBuGn"))
        cell_km2 = cfg.cell_size_m ** 2 / 1e6
        print(f"{title}: eligible {eligible.sum() * cell_km2:,.0f} km2, priority {mask.sum() * cell_km2:,.0f} km2 in {len(table)} areas")
        summaries[name] = (index, eligible, mask, table)
        stats.append({"index": f"usecase_{name}", "min": index[inside].min(), "p5": np.percentile(index[inside], 5), "mean": index[inside].mean(),
                      "p95": np.percentile(index[inside], 95), "max": index[inside].max()})

    if overview:
        plotting.save_indices_overview(out_map("indices_overview.png"), ctx, overview[:4])

    if args.tables:
        pd.DataFrame(stats).to_csv(out_tbl("index_statistics.csv"), index=False)
        all_idx = {**standard, **{f"usecase_{n}": s[0] for n, s in summaries.items()}}
        pd.DataFrame({k: v[inside] for k, v in all_idx.items()}).corr().round(3).to_csv(out_tbl("index_correlations.csv"))
        for name, (index, eligible, mask, table) in summaries.items():
            if len(table):
                table["latitude"], table["longitude"] = data.cells_to_lonlat(table["centroid_row"], table["centroid_col"], cfg)
            table.to_csv(out_tbl(f"usecase_{name}_areas.csv"), index=False)
        geojson = os.path.join(cfg.data_dir, "districts.geojson")
        if os.path.exists(geojson):
            grid, names = districts.district_grid(geojson, cfg, inside)
            rows = []
            for k, nm in enumerate(names, 1):
                cells = (grid == k) & inside
                if cells.sum() >= 0.5 * (grid == k).sum() and cells.any():
                    rows.append({"district": nm, **{key: float(v[cells].mean()) for key, v in all_idx.items()}})
            pd.DataFrame(rows).sort_values("district").to_csv(out_tbl("district_index_means.csv"), index=False)
    print(f"\nSaved index maps to {maps_dir}/" + (f" and tables to {tables_dir}/" if args.tables else ""))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, KeyError) as err:
        raise SystemExit(f"Error: {err}")
