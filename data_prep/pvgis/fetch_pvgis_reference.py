"""Build real_data/pv_reference.csv: PV yield at sample points from PVGIS (EU Joint Research Centre).

PVGIS is a validated PV simulation tool that uses satellite irradiance and temperature data. It is used here as a
reference to correct the simple physics estimate. It is a SIMULATION, not measured plant output.

Usage (from the project root, needs internet and rasterio):
    python data_prep/fetch_pvgis_reference.py

Output columns: raster_row, raster_col, lat, lon, reference_kwh_per_kwp  (annual yield of 1 kWp, optimal tilt).
Resumable: points already in the file are skipped. Not tested against the live service here: if requests fail,
check the PVGIS API documentation (re.jrc.ec.europa.eu) for the current URL and parameters.
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
from solarsiteai.core import data
from config import Config

API = "https://re.jrc.ec.europa.eu/api/v5_2/PVcalc"
RAD_DATABASE = "PVGIS-ERA5"     # global coverage; change if you prefer another PVGIS database
LOSS_PERCENT = 14               # system losses assumed by PVGIS; keep consistent with the report


def fetch_yield(lat, lon):
    query = urllib.parse.urlencode({"lat": round(lat, 4), "lon": round(lon, 4), "peakpower": 1, "loss": LOSS_PERCENT,
                                    "optimalangles": 1, "raddatabase": RAD_DATABASE, "outputformat": "json"})
    with urllib.request.urlopen(f"{API}?{query}", timeout=60) as resp:
        result = json.load(resp)
    return float(result["outputs"]["totals"]["fixed"]["E_y"])


def main():
    cfg = Config()
    layers = data.load_real_layers(cfg)
    allowed = data.exclusion_mask(layers, cfg) & (layers["inside"] >= 0.5)
    out_path = os.path.join(cfg.data_dir, cfg.pv_reference_file)

    rng = np.random.default_rng(cfg.seed)
    rows, cols = np.nonzero(allowed)
    pick = rng.choice(len(rows), size=min(cfg.n_reference_points, len(rows)), replace=False)
    points = pd.DataFrame({"raster_row": rows[pick], "raster_col": cols[pick]})

    with rasterio.open(os.path.join(cfg.data_dir, "ghi.tif")) as src:
        xy = [src.xy(r, c) for r, c in zip(points.raster_row, points.raster_col)]
        lon, lat = transform(src.crs, "EPSG:4326", [x for x, _ in xy], [y for _, y in xy])
    points["lat"], points["lon"] = lat, lon

    done = pd.read_csv(out_path) if os.path.exists(out_path) else pd.DataFrame(columns=list(points.columns) + ["reference_kwh_per_kwp"])
    seen = set(zip(done.raster_row, done.raster_col))
    results = done.to_dict("records")
    todo = [p for p in points.to_dict("records") if (p["raster_row"], p["raster_col"]) not in seen]
    print(f"{len(done)} points already saved, {len(todo)} to fetch")

    for i, p in enumerate(todo, 1):
        try:
            p["reference_kwh_per_kwp"] = fetch_yield(p["lat"], p["lon"])
            results.append(p)
        except Exception as err:                       # keep going; re-run later to fill the gaps
            print(f"  point {i} failed ({err})")
        if i % 25 == 0:
            pd.DataFrame(results).to_csv(out_path, index=False)
            print(f"  {i}/{len(todo)} fetched")
        time.sleep(0.2)                                # stay well below the PVGIS rate limit
    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"Saved {len(results)} reference points to {out_path}")


if __name__ == "__main__":
    main()
