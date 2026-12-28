"""Additional district eligibility maps, preserving the main statewide ranking."""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from shapely.geometry import box

from solarsiteai.visualization.plotting import _geo_ticks, ROAD_COLOR

# All colours describe the existing mask states, never a new scoring criterion.
COLORS = ("#d9d9d9", "#9467bd", "#379653", "#e8590c")
LABELS = ("Stage 1 excluded", "Stage 2 cutoff failure",
          "Eligible, not retained", "Retained candidate (also eligible)")
CMAP = ListedColormap(COLORS)
CMAP.set_bad("white", alpha=0)
NORM = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5], len(COLORS))


def _mask_values(ctx, cand):
    """Categorical cells: 1 excluded, 2 cutoff failed, 3 eligible, 4 retained."""
    return np.select([cand > 0, ctx.allowed, ctx.usable, ctx.inside], [4, 3, 2, 1],
                     default=0)


def _draw_district(ax, ctx, report_grid, values, district_id):
    # Crop to a district's own mapped raster footprint; no neighbouring pixels
    # can become eligible from resampling, buffering or displayed geometry.
    rr, cc = np.nonzero(report_grid == district_id)
    pad = 3
    r0, r1 = max(0, rr.min() - pad), min(report_grid.shape[0], rr.max() + pad + 1)
    c0, c1 = max(0, cc.min() - pad), min(report_grid.shape[1], cc.max() + pad + 1)
    sl = np.s_[r0:r1, c0:c1]
    size = ctx.cfg.cell_size_m
    left, _, _, top = ctx.extent
    extent = (left + c0 * size, left + c1 * size, top - r1 * size, top - r0 * size)
    district = report_grid[sl] == district_id
    ax.imshow(np.ma.masked_where(~district, values[sl]), cmap=CMAP, norm=NORM,
              extent=extent, interpolation="nearest", origin="upper")
    # Square raster-cell outlines describe the analysis footprint, not a legal boundary.
    border = np.pad(district.astype(float), 1)
    x = extent[0] + (np.arange(border.shape[1]) - 0.5) * size
    y = extent[3] - (np.arange(border.shape[0]) - 0.5) * size
    ax.contour(x, y, border, levels=[0.5], colors="#4b5563", linewidths=0.55)
    ax.set_xlim(extent[:2])
    ax.set_ylim(extent[2:])
    ax.set_aspect("equal")
    return extent


def _legend():
    return [Patch(facecolor=c, label=l) for c, l in zip(COLORS, LABELS)]


def _draw_context(ax, ctx, extent, places, roads):
    """Road pixels/optional vectors and independently sourced nearby place points."""
    handles = []
    left, right, bottom, top = extent
    if ctx.cfg.show_grid_and_roads:
        if roads is None:
            # Raster proximity = 0 identifies the road-burned grid cells, not exact lines.
            size = ctx.cfg.cell_size_m
            x0, _, _, y0 = ctx.extent
            c0, c1 = int(round((left-x0)/size)), int(round((right-x0)/size))
            r0, r1 = int(round((y0-top)/size)), int(round((y0-bottom)/size))
            layer = ctx.layers["dist_road"][r0:r1, c0:c1]
            rr, cc = np.nonzero(layer == 0)
            # Small marks at road-cell centres leave the underlying eligibility
            # colour visible instead of recolouring the entire analysis cell.
            mark_pt = np.clip(0.36 * 72 * ax.get_position().width * ax.figure.get_figwidth()
                              * size / (right-left), 1.2, 3.2)
            ax.scatter(left + (cc + .5)*size, top - (rr + .5)*size,
                       marker="s", s=mark_pt**2, c=ROAD_COLOR, alpha=0.85,
                       linewidths=0, zorder=2, clip_on=True)
            handles.append(Line2D([], [], marker="s", linestyle="None", color=ROAD_COLOR,
                                  markersize=5, label="Main-road raster cells"))
        else:
            # Optional vectors are purely cartographic; do not replace the distance raster.
            visible = roads.cx[left:right, bottom:top]
            for classes, color, width, label in [
                (("motorway", "trunk"), "#86462d", 1.25, "Motorway / trunk"),
                (("primary",), "#ae6436", 0.95, "Primary road"),
                (("secondary",), "#a57959", 0.65, "Secondary road"),
            ]:
                part = visible[visible["highway"].isin(classes)]
                if not part.empty:
                    part.plot(ax=ax, color=color, linewidth=width, alpha=0.8, zorder=2)
                    handles.append(Line2D([], [], color=color, lw=width, label=label))
            # Prefer genuine mapped route references; use actual road names if present.
            tagged = []
            for item in visible.itertuples():
                ref = getattr(item, "ref", None)
                name = getattr(item, "name", None)
                label = next((str(v).strip() for v in (ref, name)
                              if v is not None and str(v).strip() not in ("", "nan", "<NA>", "None")), "")
                if not label:
                    continue
                geom = item.geometry.intersection(box(left, bottom, right, top))
                if geom.is_empty or geom.length == 0:
                    continue
                lines = ([geom] if geom.geom_type == "LineString" else
                         [g for g in getattr(geom, "geoms", ()) if g.geom_type == "LineString"])
                if lines:
                    line = max(lines, key=lambda g: g.length)
                    tagged.append((line.length, label, line.interpolate(.5, normalized=True)))
            used = set()
            for _, label, p in sorted(tagged, key=lambda item: -item[0]):
                if label in used or len(used) >= 5:
                    continue
                ax.text(p.x, p.y, label, fontsize=6.5, color="#64371f", ha="center",
                        clip_on=True, zorder=4, path_effects=[pe.withStroke(linewidth=2, foreground="white")])
                used.add(label)
    if places is not None:
        visible = places.cx[left:right, bottom:top].copy()
        if not visible.empty:
            xx, yy = visible.geometry.x, visible.geometry.y
            ax.scatter(xx, yy, s=10, c="#203b68", edgecolors="white", linewidths=0.45,
                       zorder=5, clip_on=True)
            handles.append(Line2D([], [], marker="o", color="#203b68", markersize=5,
                                  linestyle="None", label="Mapped populated place"))
            # Prefer larger recorded settlements; cap and separate labels to protect legibility.
            if "population" in visible:
                visible = visible.sort_values("population", ascending=False, na_position="last")
            used = []
            for item in visible.itertuples():
                x, y = item.geometry.x, item.geometry.y
                if len(used) >= 8:
                    break
                if any(abs(x-u) < 0.18*(right-left) and abs(y-v) < 0.085*(top-bottom)
                       for u, v in used):
                    continue
                dx, ha = (-4, "right") if x > right - 0.22*(right-left) else (4, "left")
                dy, va = (-4, "top") if y > top - 0.045*(top-bottom) else (4, "bottom")
                ax.annotate(str(item.name), (x, y), xytext=(dx, dy), textcoords="offset points",
                            fontsize=7, fontweight="normal", color="#172a4c", ha=ha, va=va,
                            clip_on=True, zorder=6,
                            path_effects=[pe.withStroke(linewidth=2.1, foreground="white")])
                used.append((x, y))
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    return handles


def district_filename(district_id, district_name):
    slug = re.sub(r"[^a-z0-9]+", "-", district_name.lower()).strip("-") or "district"
    return f"{district_id:02d}-{slug}.png"


def save_district_eligibility_maps(output_dir, ctx, report_grid, summary, cand, places=None, roads=None):
    """Save an atlas plus one zoomed map per represented district.

    The panels use the same colours but different geographic extents. A
    retained candidate cell is counted within, not in addition to, eligible land.
    """
    output_dir = Path(output_dir)
    individual = output_dir / "individual"
    individual.mkdir(parents=True, exist_ok=True)
    district_rows = summary.loc[summary["category"] == "district"]
    boundary = summary.loc[summary["category"] == "boundary_remainder"]
    if district_rows.empty:
        return
    vals = _mask_values(ctx, cand)
    mode = "All-sky" if ctx.cfg.radiation_mode == "all_sky" else "Explicit clear-sky"
    n = len(district_rows)
    ncols = min(4, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.1 * ncols, 3.1 * nrows + 1.4),
                             squeeze=False)
    for ax, row in zip(axes.flat, district_rows.itertuples()):
        _draw_district(ax, ctx, report_grid, vals, row.district_id)
        ax.set_title(row.district, fontsize=12, fontweight="bold", pad=6)
        ax.text(0.5, -0.035, f"Eligible {row.eligible_km2:,.0f} km² ({row.eligible_pct_of_mapped_area:.1f}%)"
                f"\nRetained {row.retained_candidate_km2:,.0f} km²",
                transform=ax.transAxes, ha="center", va="top", fontsize=9)
        ax.set_axis_off()
    for ax in axes.flat[n:]:
        ax.set_axis_off()
    fig.suptitle(f"District eligibility atlas — {mode.lower()}",
                 fontsize=20, fontweight="bold", y=0.985)
    fig.text(0.5, 0.955,
             f"{n} represented districts • {district_rows.eligible_km2.sum():,.0f} km² eligible within these district footprints",
             ha="center", va="top", fontsize=11)
    fig.legend(handles=_legend(), loc="lower center", bbox_to_anchor=(0.5, 0.035),
               frameon=False, ncol=4, fontsize=10)
    residual = (f" Boundary-overlay remainder: {boundary.eligible_km2.sum():,.0f} km² eligible; accounted separately."
                if not boundary.empty else "")
    fig.text(0.5, 0.016, "Panels are independently zoomed; percentages refer to mapped district area."
             + residual, ha="center", fontsize=9)
    fig.subplots_adjust(top=0.925, bottom=0.09, left=0.025, right=0.975, hspace=0.48, wspace=0.24)
    fig.savefig(output_dir / "district_eligibility_atlas.png", dpi=170, facecolor="white")
    plt.close(fig)

    for row in district_rows.itertuples():
        fig, ax = plt.subplots(figsize=(9, 8))
        extent = _draw_district(ax, ctx, report_grid, vals, row.district_id)
        context_handles = _draw_context(ax, ctx, extent, places, roads)
        _geo_ticks(ax, ctx)
        fig.suptitle(f"{row.district} — eligible solar land", fontsize=18, fontweight="bold", y=0.97)
        ax.set_title(f"{mode} | Mapped district area: {row.mapped_area_km2:,.0f} km²",
                     fontsize=10, pad=10)
        fig.text(0.5, 0.185,
                 f"Eligible: {row.eligible_km2:,.0f} km² ({row.eligible_pct_of_mapped_area:.1f}%)  |  "
                 f"Not retained: {row.eligible_not_retained_km2:,.0f} km²  |  "
                 f"Retained: {row.retained_candidate_km2:,.0f} km²",
                 ha="center", fontsize=10, fontweight="bold")
        median = getattr(row, "median_road_distance_km", np.nan)
        near = getattr(row, "eligible_pct_within_5km_main_road", np.nan)
        if np.isfinite(median) and np.isfinite(near):
            fig.text(0.5, 0.155, f"Main-road grid distance: median {median:.1f} km  |  "
                     f"{near:.1f}% of eligible cells with valid distance within 5 km",
                     ha="center", fontsize=10)
        fig.legend(handles=_legend() + context_handles, loc="lower center", bbox_to_anchor=(0.5, 0.055),
                   frameon=False, ncol=3, fontsize=9)
        credits = "Roads: supplied distance grid (reported OSM)" if roads is None else "Roads: supplied vector context"
        if roads is not None and "source" in roads and set(roads["source"].dropna()) == {"OpenStreetMap"}:
            credits = "Roads: © OpenStreetMap contributors (ODbL)"
        if places is not None:
            source = "GeoNames (CC BY)" if "source" in places and set(places["source"].dropna()) == {"GeoNames"} else "supplied places layer"
            credits += f"  |  Places: {source}; labels are selected"
        else:
            credits += "  |  Place layer not supplied"
        fig.text(0.5, 0.035, credits, ha="center", fontsize=8, color="#444")
        fig.text(0.5, 0.018, "Screening cells only. Nearby places may be outside the district; no route distances.",
                 ha="center", fontsize=8, color="#444")
        fig.subplots_adjust(top=0.86, bottom=0.25, left=0.10, right=0.95)
        fig.savefig(individual / district_filename(row.district_id, row.district),
                    dpi=150, facecolor="white")
        plt.close(fig)
