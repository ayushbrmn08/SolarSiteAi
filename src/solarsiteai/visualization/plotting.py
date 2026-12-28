"""Map outputs. All maps share the same base: state outline, eligible land, excluded land and lat/lon axes."""
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from solarsiteai.core import data
from solarsiteai.analysis import districts

GREY, ELIGIBLE = "#d9d9d9", "#e7f1dc"
CUTOFF_FAILED = "#9467bd"


def _visible(name, start=0.18):
    """Colormap without its near-white end, so low values stay visible against blank (white) excluded land."""
    return ListedColormap(plt.get_cmap(name)(np.linspace(start, 1, 256)))


def make_context(cfg, layers, allowed, usable=None):
    """Everything the maps need about the grid."""
    import os
    left, bottom, right, top = cfg.extent
    inside = layers["inside"] >= 0.5
    allowed = np.asarray(allowed, dtype=bool)
    # Index maps still use a single eligibility mask. Main decision maps
    # additionally carry the actual, independent Stage 1 usable mask.
    stage_masks = usable is not None
    usable = allowed if usable is None else np.asarray(usable, dtype=bool)
    if usable.shape != inside.shape or allowed.shape != inside.shape or np.any(allowed & ~usable) or np.any(usable & ~inside):
        raise ValueError("Map masks must be nested: eligible within usable within study area.")
    ids, names, centres = None, [], {}
    path = os.path.join(cfg.data_dir, "districts.geojson")
    if cfg.show_districts and os.path.exists(path):
        ids, names = districts.district_grid(path, cfg, inside)
        for k in range(1, len(names) + 1):
            rr, cc = np.nonzero((ids == k) & inside)
            if len(rr) > 0 and len(rr) >= 0.5 * (ids == k).sum():     # keep districts that lie mostly inside the state
                centres[k] = (left + (cc.mean() + 0.5) * cfg.cell_size_m, top - (rr.mean() + 0.5) * cfg.cell_size_m)
    return SimpleNamespace(cfg=cfg, layers=layers, allowed=allowed, usable=usable, stage_masks=stage_masks,
                           inside=inside, extent=(left, right, bottom, top),
                           district_ids=ids, district_names=names, district_centres=centres)


def _geo_ticks(ax, ctx):
    """Label the axes with longitude / latitude instead of projected metres (uses the axes' current limits)."""
    from rasterio.warp import transform
    (left, right), (bottom, top) = ax.get_xlim(), ax.get_ylim()
    xt, yt = np.linspace(left, right, 6)[1:-1], np.linspace(bottom, top, 6)[1:-1]
    lon, _ = transform(ctx.cfg.crs, "EPSG:4326", xt.tolist(), [bottom] * len(xt))
    _, lat = transform(ctx.cfg.crs, "EPSG:4326", [left] * len(yt), yt.tolist())
    ax.set_xticks(xt)
    ax.set_xticklabels([f"{v:.2f}°E" if right - left < 2e5 else f"{v:.1f}°E" for v in lon], fontsize=8)
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{v:.2f}°N" if top - bottom < 2e5 else f"{v:.1f}°N" for v in lat], fontsize=8)
    ax.set_xlim(left, right); ax.set_ylim(bottom, top)
    ax.tick_params(length=2)


def _district_lines(ax, ctx, labels=True):
    """District boundaries (thin dark lines) and, optionally, district names."""
    if ctx.district_ids is None:
        return
    for k in ctx.district_centres:
        ax.contour(((ctx.district_ids == k) & ctx.inside).astype(float), levels=[0.5], colors="#3a3a3a", linewidths=0.6,
                   extent=ctx.extent, origin="upper", zorder=4)
    if labels:
        for k, (x, y) in ctx.district_centres.items():
            ax.text(x, y, ctx.district_names[k - 1], fontsize=6.5, ha="center", va="center", color="#222", zorder=7, clip_on=True,
                    path_effects=[pe.withStroke(linewidth=2, foreground="white", alpha=0.85)])


def _district_handle(ctx):
    return [Line2D([0], [0], color="#3a3a3a", lw=0.8, label="District boundary")] if ctx.district_ids is not None else []


def _exclusion_handles(ctx, show_cutoffs=True):
    if not ctx.stage_masks:
        return [Patch(color=GREY, label="Excluded land")]
    handles = [Patch(color=GREY, label="Stage 1 excluded land")]
    if show_cutoffs:
        handles.append(Patch(color=CUTOFF_FAILED, label="Stage 2 cutoff failures"))
    return handles


def _base(ax, ctx, show_eligible=True, labels=True, blank_excluded=False, show_cutoffs=True):
    """State outline, district boundaries, excluded land (grey) and optionally eligible land (pale green)."""
    ext = ctx.extent
    if not blank_excluded:
        ax.imshow(np.where(ctx.inside & ~ctx.usable, 1.0, np.nan), cmap=ListedColormap([GREY]), extent=ext, interpolation="nearest")
        if show_cutoffs and ctx.stage_masks:
            ax.imshow(np.where(ctx.usable & ~ctx.allowed, 1.0, np.nan), cmap=ListedColormap([CUTOFF_FAILED]), extent=ext, interpolation="nearest")
    if show_eligible:
        ax.imshow(np.where(ctx.allowed, 1.0, np.nan), cmap=ListedColormap([ELIGIBLE]), extent=ext, interpolation="nearest")
    ax.contour(ctx.inside.astype(float), levels=[0.5], colors="black", linewidths=0.8, extent=ext, origin="upper")
    _district_lines(ax, ctx, labels)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    _geo_ticks(ax, ctx)


ROAD_COLOR, GRID_COLOR = "#8b4513", "#1c4fd8"
INFRA = (("dist_road", ROAD_COLOR, "Main roads"), ("dist_grid", GRID_COLOR, "Power grid"))


def _infrastructure(ax, ctx, alpha=0.55, roads=True, grid=True):
    """Overlay main roads and / or the power grid (cells that contain a road, line or substation). Returns legend handles."""
    if not ctx.cfg.show_grid_and_roads:
        return []
    keep = [(k, c, n) for k, c, n in INFRA if (roads or k != "dist_road") and (grid or k != "dist_grid")]
    for key, color, _ in keep:
        ax.imshow(np.where(ctx.inside & (ctx.layers[key] == 0), 1.0, np.nan), cmap=ListedColormap([color]), alpha=alpha,
                  extent=ctx.extent, interpolation="nearest", zorder=3)
    return [Patch(color=c, alpha=0.7, label=n) for _, c, n in keep]


def _continuous_map(path, ctx, values, cmap, label, title, vmin=None, vmax=None):
    """A map of one variable on EVERY cell of the state (no exclusion shading), with grid, roads and districts."""
    fig, ax = plt.subplots(figsize=(10, 8))
    _base(ax, ctx, show_eligible=False, blank_excluded=True)
    im = ax.imshow(np.where(ctx.inside, values, np.nan), cmap=cmap, vmin=vmin, vmax=vmax, extent=ctx.extent, interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02).set_label(label)
    ax.legend(handles=_infrastructure(ax, ctx, 0.5) + _district_handle(ctx), loc="upper center", bbox_to_anchor=(0.5, -0.04),
              ncol=3, fontsize=8, frameon=False)
    ax.set_title(title, fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)


SCORE_LABEL = "Suitability percentile (0-1, relative to eligible land, 1 = best)"


def save_cloud_frequency_map(path, ctx, frequency):
    """Historical cloudy-observation frequency, independently of exclusions."""
    vals = frequency[ctx.inside & np.isfinite(frequency)]
    vmin, vmax = (float(vals.min()*100), float(vals.max()*100)) if vals.size else (0, 100)
    if vmax <= vmin:
        vmin, vmax = 0, 100
    _continuous_map(path, ctx, frequency*100, "Blues", "Cloud frequency (%)",
                    "Historical annual cloud frequency (EarthEnv MODIS, 2000–2014)", vmin, vmax)


def save_effective_radiation_map(path, ctx, H):
    _continuous_map(path, ctx, H, "YlOrRd", "Annual effective radiation (kWh/m²/year)",
                    "Annual effective solar radiation (selected radiation mode)")


def save_cloud_transmission_map(path, ctx, factor):
    """Stretch colours to the study-area range, without changing physical factor values."""
    vals = factor[ctx.inside & np.isfinite(factor)]
    vmin, vmax = 0.0, 1.0
    if vals.size and vals.max() > vals.min():
        # Round outward to 0.001 so the colour scale includes all data.
        vmin = max(0.0, float(np.floor(vals.min() * 1000) / 1000))
        vmax = min(1.0, float(np.ceil(vals.max() * 1000) / 1000))
    _continuous_map(path, ctx, factor, "viridis", "Cloud transmission factor (local colour scale)",
                    "Cloud transmission factor (explicit clear-sky correction)", vmin, vmax)


def save_cloud_loss_map(path, ctx, loss):
    _continuous_map(path, ctx, loss, "YlOrBr", "Radiation difference (kWh/m²/year)",
                    "Estimated radiation reduction from clouds (explicit mode)", 0, None)


def save_suitability_map(path, ctx, pct_eligible):
    """Final suitability over eligible cells, with different colours for both exclusion stages."""
    fig, ax = plt.subplots(figsize=(10, 8))
    _base(ax, ctx, show_eligible=False, blank_excluded=False)
    im = ax.imshow(np.where(ctx.inside & ctx.allowed, pct_eligible, np.nan), cmap="YlGn", vmin=0, vmax=1,
                   extent=ctx.extent, interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02).set_label(SCORE_LABEL)
    handles = _exclusion_handles(ctx) + _infrastructure(ax, ctx, 0.5) + _district_handle(ctx)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=3, fontsize=8, frameon=False)
    ax.set_title("Solar suitability map (eligible locations only)", fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)


def save_energy_map(path, ctx, energy_usable):
    """Annual PV energy potential over usable land (GWh per cell per year); excluded land shown in grey."""
    valid = ctx.inside & ctx.usable & np.isfinite(energy_usable)
    vals = energy_usable[valid] / 1e6
    lo, hi = np.percentile(vals, [1, 99.5]) if vals.size > 0 else (0.0, 1.0)
    if hi <= lo:
        hi = lo + 1e-6
    fig, ax = plt.subplots(figsize=(10, 8))
    _base(ax, ctx, show_eligible=False, blank_excluded=False, show_cutoffs=False)
    im = ax.imshow(np.where(valid, energy_usable / 1e6, np.nan), cmap="YlOrRd", vmin=lo, vmax=hi,
                   extent=ctx.extent, interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02).set_label("Annual PV energy on usable land (GWh per cell per year)")
    handles = _exclusion_handles(ctx, show_cutoffs=False) + _infrastructure(ax, ctx, 0.5) + _district_handle(ctx)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=3, fontsize=8, frameon=False)
    ax.set_title("Annual solar energy potential over usable land", fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)


def save_criteria_maps(path, ctx, weights):
    """The seven criteria that make up the suitability score, with their weights."""
    from solarsiteai.core import suitability as S
    names = {"ghi": "Solar radiation (kWh/m²/yr)", "slope": "Slope (degrees)", "dist_grid": "Distance to power grid (km)",
             "dist_road": "Distance to roads (km)", "income": "Economic activity (night lights, 0-1)",
             "ndvi": "Vegetation (NDVI)", "temp": "Air temperature (°C)"}
    w = dict(zip(weights["criterion"], weights["weight"]))
    order = list(weights["criterion"])
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    for ax, name in zip(axes.ravel(), order):
        _base(ax, ctx, show_eligible=False, labels=False)
        raw = S.effective_radiation(ctx.layers, ctx.cfg) if name == "ghi" else ctx.layers[name]
        v = np.where(ctx.inside, raw, np.nan)
        cmap = "viridis_r" if S.CRITERIA[name] < 0 else "viridis"
        im = ax.imshow(v, cmap=cmap, extent=ctx.extent, interpolation="nearest")
        better = "lower is better" if S.CRITERIA[name] < 0 else "higher is better"
        ax.set_title(f"{names[name]}\nweight {w[name]:.0%} ({better})", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        ax.set_xticks([]); ax.set_yticks([])
    axes.ravel()[-1].axis("off")
    axes.ravel()[-1].text(0, 0.5, "Each map is scaled 0-1, multiplied by its\nweight and summed. Distance to grid\nand roads are two of the seven criteria.",
                          fontsize=10, va="center")
    fig.suptitle("Criteria used in the suitability score (yellow = better for solar)", fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def save_decision_map(path, ctx, cand, table, top=15):
    """Candidate areas on the state map, the top areas numbered, with a table of the top areas."""
    cfg, layers = ctx.cfg, ctx.layers
    top = min(top, len(table))
    if not top:
        return
    fig = plt.figure(figsize=(16, max(8, (top + 1) * 0.35 + 2)))
    ax = fig.add_axes([0.04, 0.06, 0.58, 0.88])
    _base(ax, ctx)
    ext = ctx.extent
    ax.imshow(np.where(cand > 0, 1.0, np.nan), cmap=ListedColormap(["#e8590c"]), extent=ext, interpolation="nearest")
    # power grid and roads (cells that contain a line or substation / a main road)
    for key, color, name in (("dist_road", ROAD_COLOR, "Main roads"), ("dist_grid", "#1c4fd8", "Power grid")):
        ax.imshow(np.where(ctx.inside & (layers[key] == 0), 1.0, np.nan), cmap=ListedColormap([color]), alpha=0.45,
                  extent=ext, interpolation="nearest")
    lat, lon = data.cells_to_lonlat(table["centroid_row"].head(top), table["centroid_col"].head(top), cfg)
    topt = table.head(top)
    points = [(ext[0] + (r.centroid_col + 0.5) * cfg.cell_size_m,
               ext[3] - (r.centroid_row + 0.5) * cfg.cell_size_m) for r in topt.itertuples()]
    _number_labels(ax, topt, points, 0.035 * (ext[1] - ext[0]))
    ax.legend(handles=[Patch(color="#e8590c", label="Candidate areas (after grouping and size filter)"),
                       Patch(color=ELIGIBLE, label="Other eligible land")] + _exclusion_handles(ctx) + [
                       Patch(color="#1c4fd8", alpha=0.6, label="Power grid (cells with a line / substation)"),
                       Patch(color=ROAD_COLOR, alpha=0.6, label="Main roads")] + _district_handle(ctx), loc="lower left", fontsize=8, frameon=True)
    ax.set_title("Solar decision map: top candidate areas (combined suitability & energy rank)", fontsize=12.5, fontweight="bold")

    tx = fig.add_axes([0.63, 0.20, 0.36, 0.70]); tx.axis("off")
    tx.set_title(f"Top {top} candidate areas (combined rank)", fontsize=11, fontweight="bold")
    rows = [[str(int(r.combined_rank) if hasattr(r, "combined_rank") else (i + 1)), f"{r.area_ha:,.0f}",
             f"{r.annual_energy_GWh:,.0f}", f"{r.mean_suitability_score:.2f}", f"{r.mean_dist_grid_km:.1f}",
             f"{la:.2f}, {lo:.2f}"] for (i, r), la, lo in zip(table.head(top).iterrows(), lat, lon)]
    tb = tx.table(cellText=rows, colLabels=["Rank", "Area (ha)", "GWh/yr", "Score", "Grid km", "Lat, Lon"], loc="upper center",
                  cellLoc="center", colWidths=[0.09, 0.16, 0.15, 0.12, 0.14, 0.30],
                  bbox=[0, 1-min(1, (top+1)*0.31/(fig.get_figheight()*0.70)), 1, min(1, (top+1)*0.31/(fig.get_figheight()*0.70))])
    tb.auto_set_font_size(False); tb.set_fontsize(9)
    for (r, c), cell in tb.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1F3864"); cell.set_text_props(color="white", fontweight="bold")
    fig.text(0.63, 0.17, f"Seeds: top {cfg.candidate_top_fraction:.0%} of eligible land. "
             + (f"Growth: top {cfg.candidate_growth_fraction:.0%}, {cfg.candidate_growth_steps} step(s).\n"
                if cfg.candidate_growth_steps else "No spatial expansion.\n")
             + f"Minimum capacity: {cfg.min_candidate_mwp:g} MWp. Theoretical full-build energy.\n"
             "Grid distance is averaged over the site's cells.", fontsize=8, va="top")
    fig.savefig(path, dpi=180); plt.close(fig)


def _place_labels(points, min_dist):
    """Move number labels apart so none overlap (simple ring search around each centroid)."""
    placed = []
    for x, y in points:
        done = False
        for k in range(0, 14):
            r = k * min_dist * 0.9
            for a in (np.linspace(0, 2 * np.pi, 8, endpoint=False) if k else [0.0]):
                c = (x + r * np.cos(a), y + r * np.sin(a))
                if all(np.hypot(c[0] - q[0], c[1] - q[1]) >= min_dist for q in placed):
                    placed.append(c); done = True; break
            if done:
                break
        if not done:
            placed.append((x, y))
    return placed


def _draw_candidates(ax, ctx, cand, topt, label_frac):
    """Base map, candidate areas, grid and roads, outlined top areas and non-overlapping rank numbers."""
    ext, cell, layers = ctx.extent, ctx.cfg.cell_size_m, ctx.layers
    _base(ax, ctx)
    ax.imshow(np.where(cand > 0, 1.0, np.nan), cmap=ListedColormap(["#f4a261"]), extent=ext, interpolation="nearest")
    for key, color in (("dist_road", ROAD_COLOR), ("dist_grid", GRID_COLOR)):
        ax.imshow(np.where(ctx.inside & (layers[key] == 0), 1.0, np.nan), cmap=ListedColormap([color]), alpha=0.4,
                  extent=ext, interpolation="nearest")
    for cid in topt["id"]:
        ax.contour((cand == cid).astype(float), levels=[0.5], colors="#1F3864", linewidths=1.8, extent=ext, origin="upper")
    return [(ext[0] + (r.centroid_col + 0.5) * cell, ext[3] - (r.centroid_row + 0.5) * cell) for r in topt.itertuples()]


def _number_labels(ax, topt, pts, min_dist, rank_column=None):
    for (x, y), (lx, ly), r in zip(pts, _place_labels(pts, min_dist), topt.itertuples()):
        lbl = (str(getattr(r, rank_column)) if rank_column else
               str(r.combined_rank) if hasattr(r, "combined_rank") else str(r.energy_rank))
        ax.annotate(lbl, xy=(x, y), xytext=(lx, ly), ha="center", va="center", fontsize=9, fontweight="bold", color="white",
                    bbox=dict(boxstyle="circle,pad=0.25", fc="#1F3864", ec="white"),
                    arrowprops=dict(arrowstyle="-", color="#1F3864", lw=1), zorder=9)


def save_ranked_map(path, ctx, cand, table, top=15):
    """Top candidate areas: state map with numbered outlines (combined rank), cluster zoom, and table."""
    cfg = ctx.cfg
    ext, cell = ctx.extent, cfg.cell_size_m
    topt = table.head(top)
    top = len(topt)
    if not top:
        return
    fig = plt.figure(figsize=(17, max(10, (top + 1) * 0.49 + 2)))
    ax = fig.add_axes([0.03, 0.06, 0.48, 0.86])
    pts = _draw_candidates(ax, ctx, cand, topt, 0.05)
    _number_labels(ax, topt, pts, 0.045 * (ext[1] - ext[0]))
    ax.set_title(f"Top {top} candidate areas, ranked by combined suitability & energy score", fontsize=12, fontweight="bold")

    # densest cluster of top areas -> zoom panel
    radius = 0.14 * (ext[1] - ext[0])
    near = [[j for j, q in enumerate(pts) if np.hypot(p[0] - q[0], p[1] - q[1]) <= radius] for p in pts]
    members = max(near, key=len)
    sub = topt.iloc[members]
    mask = np.isin(cand, list(sub["id"]))
    rr, cc = np.nonzero(mask)
    margin = max(6, int(0.35 * max(np.ptp(rr), np.ptp(cc), 10)))
    x0, x1 = ext[0] + max(cc.min() - margin, 0) * cell, ext[0] + min(cc.max() + margin + 1, cfg.shape[1]) * cell
    y1, y0 = ext[3] - max(rr.min() - margin, 0) * cell, ext[3] - min(rr.max() + margin + 1, cfg.shape[0]) * cell
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="red", lw=1.6))
    zx = fig.add_axes([0.55, 0.06, 0.43, 0.37])
    zpts = _draw_candidates(zx, ctx, cand, topt, 0.07)
    zx.set_xlim(x0, x1); zx.set_ylim(y0, y1)
    _geo_ticks(zx, ctx)
    inside_zoom = [(i, p) for i, p in enumerate(zpts) if x0 <= p[0] <= x1 and y0 <= p[1] <= y1]
    _number_labels(zx, topt.iloc[[i for i, _ in inside_zoom]], [p for _, p in inside_zoom], 0.06 * (x1 - x0))
    zx.set_title(f"Zoom on the densest cluster ({len(inside_zoom)} of the top {top}; red box on the state map)", fontsize=10, fontweight="bold")
    ax.legend(handles=[Patch(color="#f4a261", label="Candidate areas"), Patch(facecolor="none", edgecolor="#1F3864", label=f"Top {top} (outlined, numbered)"),
                       Patch(color=ELIGIBLE, label="Other eligible land")] + _exclusion_handles(ctx) + [
                       Patch(color="#1c4fd8", alpha=0.5, label="Power grid"), Patch(color=ROAD_COLOR, alpha=0.5, label="Main roads")] + _district_handle(ctx),
              loc="lower left", fontsize=8, frameon=True)

    tx = fig.add_axes([0.53, 0.54, 0.46, 0.42]); tx.axis("off")
    rows = [[str(r.combined_rank if hasattr(r, "combined_rank") else r.energy_rank),
             f"{r.area_ha:,.0f}", f"{r.capacity_mwp:,.0f}", f"{r.annual_energy_GWh:,.0f}",
             str(r.energy_rank), f"{r.mean_suitability_score:.2f}", str(r.suitability_rank),
             f"{r.mean_dist_grid_km:.1f}", f"{r.mean_dist_road_km:.1f}"]
            for r in topt.itertuples()]
    heads = ["Rank", "Area\nha", "MWp", "GWh\n/yr", "Energy\nrank", "Score", "Suit.\nrank", "Grid\nkm", "Road\nkm"]
    height = min(1, (top + 1) * 0.26 / (fig.get_figheight() * 0.42))
    tb = tx.table(cellText=rows, colLabels=heads, cellLoc="center", bbox=[0, 1-height, 1, height])
    tb.auto_set_font_size(False); tb.set_fontsize(8.0)
    for (r, c), cell_ in tb.get_celld().items():
        if r == 0:
            cell_.set_facecolor("#1F3864"); cell_.set_text_props(color="white", fontweight="bold")
    fig.text(0.53, 0.515, "Combined statewide ranks match candidate_areas.csv.\n"
             "Energy and suitability ranks are shown separately. All areas pass both hard filters.", fontsize=7.5, va="top")
    fig.savefig(path, dpi=170); plt.close(fig)



def save_district_candidates_map(path, ctx, cand, district_best):
    """Best qualifying site per primary district, numbered by shortlist position."""
    if district_best.empty:
        return
    fig = plt.figure(figsize=(17, max(9, (len(district_best) + 1) * 0.35 + 2)))
    ax = fig.add_axes([0.035, 0.07, 0.55, 0.85])
    pts = _draw_candidates(ax, ctx, cand, district_best, 0.05)
    _number_labels(ax, district_best, pts, 0.035 * (ctx.extent[1] - ctx.extent[0]),
                   rank_column="district_shortlist_rank")
    ax.set_title("Best candidate in each represented district", fontsize=13, fontweight="bold")
    ax.legend(handles=[Patch(color="#f4a261", label="Retained candidate areas"),
                       Patch(facecolor="none", edgecolor="#1F3864", label="District best (shortlist number)"),
                       Patch(color=ELIGIBLE, label="Other eligible land")] + _exclusion_handles(ctx) + [
                       Patch(color=GRID_COLOR, alpha=0.5, label="Power grid"),
                       Patch(color=ROAD_COLOR, alpha=0.5, label="Main roads")] + _district_handle(ctx),
              loc="lower left", fontsize=8, frameon=True)
    tx = fig.add_axes([0.60, 0.19, 0.39, 0.72])
    tx.axis("off")
    tx.set_title(f"{len(district_best)} represented districts", fontsize=12, fontweight="bold", pad=12)
    rows = [[str(r.district_shortlist_rank), r.primary_district, str(r.combined_rank), f"{r.area_ha:,.0f}",
             f"{r.capacity_mwp:,.0f}", f"{r.annual_energy_GWh:,.0f}"]
            for r in district_best.itertuples()]
    height = min(1, (len(rows) + 1) * 0.30 / (fig.get_figheight() * 0.72))
    tb = tx.table(cellText=rows, colLabels=["No.", "Primary district", "State rank", "Area (ha)", "MWp", "GWh/yr"],
                  colWidths=[0.10, 0.30, 0.15, 0.16, 0.13, 0.16], cellLoc="center", bbox=[0, 1-height, 1, height])
    tb.auto_set_font_size(False); tb.set_fontsize(9)
    for (r, _), cell_ in tb.get_celld().items():
        if r == 0:
            cell_.set_facecolor("#1F3864"); cell_.set_text_props(color="white", fontweight="bold")
    fig.text(0.60, 0.16, "Each site is assigned to the district containing the most mapped site cells.\n"
             "Cross-boundary sites are counted once. Districts without qualifying sites are omitted.\n"
             "Map numbers are shortlist positions; State rank is the original statewide rank.", fontsize=8, va="top")
    fig.savefig(path, dpi=170); plt.close(fig)


def save_exclusion_chart(path, breakdown, waterfall):
    """Left: area failing each rule. Right: how the eligible area changed between rule sets."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.3, 1]})
    rules = breakdown.iloc[1:-1]
    a1.barh(rules["rule"], rules["km2_failing_total"], color="#c0504d")
    for y, v in enumerate(rules["km2_failing_total"]):
        a1.text(v, y, f" {v:,.0f}", va="center", fontsize=9)
    a1.invert_yaxis(); a1.set_xlabel("Area failing the rule (km²). Rules overlap, so the bars do not add up.")
    a1.set_title(f"Land removed by each exclusion rule (state {breakdown.iloc[0].km2_failing_total:,.0f} km², "
                 f"eligible {breakdown.iloc[-1].km2_failing_total:,.0f} km²)", fontsize=10, fontweight="bold")
    a2.barh(waterfall["step"], waterfall["eligible_km2"], color="#4f81bd")
    for y, v in enumerate(waterfall["eligible_km2"]):
        a2.text(v, y, f" {v:,.0f} km²", va="center", fontsize=9)
    a2.invert_yaxis(); a2.set_xlim(0, waterfall["eligible_km2"].max() * 1.25); a2.set_xlabel("Eligible land (km²)")
    a2.set_title("Why the eligible area changed", fontsize=10, fontweight="bold")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def save_energy_validation(path, ctx, reference, ref_y, oof, best):
    """Out-of-fold PVGIS reference vs estimate, residuals, and where the reference points are."""
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
    lo, hi = ref_y.min() * 0.98, ref_y.max() * 1.02
    for name, color in (("Physics only", "#c0504d"), ("Physics x mean ratio", "#9bbb59"), (best, "#1F3864")):
        ax[0].scatter(ref_y, oof[name], s=10, alpha=0.6, color=color, label=name)
        ax[1].hist(oof[name] - ref_y, bins=30, alpha=0.55, color=color, label=name)
    ax[0].plot([lo, hi], [lo, hi], "k--", lw=1); ax[0].set_xlabel("PVGIS reference yield (kWh/kWp/year)")
    ax[0].set_ylabel("Estimated yield (kWh/kWp/year)"); ax[0].set_title("Estimate vs reference (spatial cross-validation)")
    ax[0].legend(fontsize=8)
    ax[1].axvline(0, color="k", lw=1); ax[1].set_xlabel("Estimate minus reference (kWh/kWp/year)"); ax[1].set_title("Residuals")
    _base(ax[2], ctx)
    sc = ax[2].scatter(ctx.extent[0] + (reference["raster_col"] + 0.5) * ctx.cfg.cell_size_m,
                       ctx.extent[3] - (reference["raster_row"] + 0.5) * ctx.cfg.cell_size_m, c=ref_y, s=14, cmap="viridis")
    fig.colorbar(sc, ax=ax[2], fraction=0.04).set_label("PVGIS yield (kWh/kWp/year)")
    ax[2].set_title(f"Reference points (n = {len(ref_y)})")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def save_district_chart(path, districts):
    d = districts.sort_values("eligible_km2")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 0.32 * len(d) + 2.5), sharey=True)
    a1.barh(d["district"], d["eligible_km2"], color="#9bbb59"); a1.set_xlabel("Eligible land (km²)")
    a2.barh(d["district"], d["candidate_energy_GWh"], color="#e8590c"); a2.set_xlabel("Energy of candidate areas (GWh/year, theoretical)")
    a1.set_title("Eligible land by district", fontsize=11, fontweight="bold"); a2.set_title("Candidate-area energy by district", fontsize=11, fontweight="bold")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


# ---------------------------------------------------------------- index feature (run_indices.py)
def _stretch(values, ctx):
    lo, hi = np.percentile(values[ctx.inside], [1, 99])
    return (float(lo), float(hi)) if hi > lo else (float(lo), float(lo) + 1e-9)


def save_index_map(path, ctx, values, title, label, cmap):
    """An index (0-1) on every cell of the state. Colours are stretched between the 1st and 99th percentile."""
    lo, hi = _stretch(values, ctx)
    _continuous_map(path, ctx, values, cmap, f"{label} (0-1, colours stretched to the 1st-99th percentile)", title, lo, hi)


def save_priority_map(path, ctx, eligible, priority, title, area_label):
    """Eligible land for a use case, with its best areas in orange and the excluded land in grey."""
    use = SimpleNamespace(**{**vars(ctx), "allowed": eligible})
    fig, ax = plt.subplots(figsize=(10, 8))
    _base(ax, use)
    ax.imshow(np.where(priority, 1.0, np.nan), cmap=ListedColormap(["#e8590c"]), extent=ctx.extent, interpolation="nearest")
    handles = [Patch(color="#e8590c", label=area_label), Patch(color=ELIGIBLE, label="Other eligible land for this use"),
               Patch(color=GREY, label="Not eligible for this use")] + _infrastructure(ax, ctx, 0.4) + _district_handle(ctx)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=3, fontsize=8, frameon=False)
    ax.set_title(title, fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)


def save_indices_overview(path, ctx, items):
    """2 x 2 overview of up to four indices: items = [(title, values, cmap), ...]."""
    rows = (len(items) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(15, 6 * rows + 0.8), squeeze=False)
    for ax, (title, values, cmap) in zip(axes.ravel(), items):
        _base(ax, ctx, show_eligible=False, labels=False, blank_excluded=True)
        lo, hi = _stretch(values, ctx)
        im = ax.imshow(np.where(ctx.inside, values, np.nan), cmap=cmap, vmin=lo, vmax=hi, extent=ctx.extent, interpolation="nearest")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        ax.set_title(title, fontsize=11, fontweight="bold"); ax.set_xticks([]); ax.set_yticks([])
    for ax in axes.ravel()[len(items):]:
        ax.axis("off")
    fig.suptitle("Solar indices (0 = worst, 1 = best; colours stretched to the 1st-99th percentile)", fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)
