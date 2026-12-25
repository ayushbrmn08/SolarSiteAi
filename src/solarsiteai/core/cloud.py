"""Resolve radiation consistently, without treating cloud frequency as transmission.

All-sky GHI already accounts for clouds. Explicit clear-sky correction requires
a separate clear-sky radiation grid and a transmission factor (raster or an
explicit scalar). EarthEnv cloud frequency is diagnostic, not an energy loss.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Radiation:
    mode: str
    effective: np.ndarray
    clear_sky: Optional[np.ndarray] = None
    factor: Optional[np.ndarray] = None


def _grid(layers, name, shape=None):
    if name not in layers:
        raise ValueError(f"Missing {name}.tif; it is required by the selected radiation mode.")
    arr = np.asarray(layers[name], dtype=float)
    if shape is not None and arr.shape != shape:
        raise ValueError(f"Raster {name}.tif has shape {arr.shape}, expected {shape}.")
    return arr


def fraction_grid(layers, name, shape=None):
    """Invalid percentages, fill values and non-finite cells become NaN."""
    a = _grid(layers, name, shape)
    return np.where(np.isfinite(a) & (a >= 0) & (a <= 1), a, np.nan)


def cloud_frequency(layers):
    """Historical fraction of cloudy observations; None if unavailable."""
    if "cloud_frequency" not in layers:
        return None
    return fraction_grid(layers, "cloud_frequency", np.shape(layers["ghi"]))


def resolve_radiation(layers, cfg=None):
    """Single source of effective annual radiation H for every pipeline stage."""
    mode = getattr(cfg, "radiation_mode", "all_sky")
    scalar = float(getattr(cfg, "cloud_cover_factor", 1.0))
    if not np.isfinite(scalar) or not 0 <= scalar <= 1:
        raise ValueError("cloud_cover_factor must be a finite transmission factor within [0, 1].")
    ghi = _grid(layers, "ghi")
    if mode == "all_sky":
        if scalar != 1.0:
            raise ValueError("All-sky GHI already accounts for clouds. Set cloud_cover_factor=1 or choose clear_sky mode.")
        # Even if a factor file is present, it is NEVER applied implicitly.
        return Radiation(mode, np.where(np.isfinite(ghi) & (ghi >= 0), ghi, np.nan))
    if mode != "clear_sky":
        raise ValueError(f"Unknown radiation_mode: {mode!r}. Choose all_sky or clear_sky.")
    clear = _grid(layers, "ghi_clear_sky", ghi.shape)
    clear = np.where(np.isfinite(clear) & (clear >= 0), clear, np.nan)
    if "cloud_factor" in layers:
        if scalar != 1.0:
            raise ValueError("Choose either a spatial cloud_factor.tif or a scalar cloud_cover_factor, not both.")
        factor = fraction_grid(layers, "cloud_factor", ghi.shape)
    elif scalar != 1.0:
        factor = np.full(ghi.shape, scalar, dtype=float)
    else:
        raise ValueError("Clear-sky mode requires cloud_factor.tif or an explicitly justified scalar cloud_cover_factor < 1. Cloud frequency is not a transmission factor.")
    return Radiation(mode, clear * factor, clear, factor)


def effective_radiation(layers, cfg=None):
    return resolve_radiation(layers, cfg).effective


def diagnostics(layers, cfg, scopes):
    """Descriptive cloud statistics by land stage; no eligibility effects."""
    rad = resolve_radiation(layers, cfg)
    freq = cloud_frequency(layers)
    rows = []
    for name, scope in scopes.items():
        scope = np.asarray(scope, dtype=bool)
        n = int(scope.sum())
        valid_h = scope & np.isfinite(rad.effective)
        row = dict(scope=name, radiation_mode=rad.mode, total_cells=n,
                   mean_effective_ghi_kwh_m2=float(rad.effective[valid_h].mean()) if valid_h.any() else np.nan)
        if freq is not None:
            good = scope & np.isfinite(freq)
            paired = good & np.isfinite(rad.effective)
            v = freq[good]
            row.update(cloud_valid_cells=int(good.sum()),
                       cloud_missing_cells=n-int(good.sum()),
                       mean_cloud_frequency_pct=100*float(v.mean()) if v.size else np.nan,
                       minimum_cloud_frequency_pct=100*float(v.min()) if v.size else np.nan,
                       maximum_cloud_frequency_pct=100*float(v.max()) if v.size else np.nan,
                       pearson_cloud_vs_effective_ghi=float(np.corrcoef(freq[paired], rad.effective[paired])[0,1])
                       if paired.sum()>1 and np.std(freq[paired])>0 and np.std(rad.effective[paired])>0 else np.nan)
        if rad.factor is not None:
            paired = scope & np.isfinite(rad.effective)
            row.update(mean_transmission_factor=float(rad.factor[paired].mean()) if paired.any() else np.nan,
                       mean_clear_sky_ghi_kwh_m2=float(rad.clear_sky[paired].mean()) if paired.any() else np.nan,
                       mean_cloud_radiation_loss_kwh_m2=float((rad.clear_sky-rad.effective)[paired].mean()) if paired.any() else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)
