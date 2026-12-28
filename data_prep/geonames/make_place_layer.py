"""Export the GeoNames populated-place subset around the analysis raster.

Install the optional data-preparation dependency: pip install geonamescache==3.0.2
Run from project root: python data_prep/geonames/make_place_layer.py
GeoNames data: https://www.geonames.org/export/ (CC BY).
"""
import argparse
import importlib.metadata
import json
from pathlib import Path

import rasterio
from rasterio.warp import transform_bounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("real_data"))
    args = parser.parse_args()
    import geonamescache

    with rasterio.open(args.data_dir / "ghi.tif") as src:
        b = src.bounds
        pad = 50_000  # metres; keep nearby towns beyond the state boundary
        if src.crs is None or not src.crs.is_projected:
            raise ValueError("ghi.tif must use the project's projected metric CRS")
        west, south, east, north = transform_bounds(
            src.crs, "EPSG:4326", b.left-pad, b.bottom-pad, b.right+pad, b.top+pad,
            densify_pts=21)
    cities = geonamescache.GeonamesCache(min_city_population=1000).get_cities()
    version = importlib.metadata.version("geonamescache")
    features = []
    for record in cities.values():
        x, y = record["longitude"], record["latitude"]
        if record["countrycode"] != "IN" or not (west <= x <= east and south <= y <= north):
            continue
        features.append({"type": "Feature",
                         "geometry": {"type": "Point", "coordinates": [x, y]},
                         "properties": {k: record[k] for k in
                                        ("geonameid", "name", "population", "countrycode", "admin1code") }
                                       | {"source": "GeoNames", "cache_version": version}})
    features.sort(key=lambda f: f["properties"]["geonameid"])
    if not features:
        raise RuntimeError("No populated places found; check raster location")
    output = args.data_dir / "places_context.geojson"
    output.write_text(json.dumps({"type": "FeatureCollection", "features": features},
                                 ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(features)} GeoNames populated places to {output} (geonamescache {version})")


if __name__ == "__main__":
    main()
