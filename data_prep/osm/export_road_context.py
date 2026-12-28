"""Optional named-road vector layer for district map annotation (not scoring).

Run from project root: python data_prep/osm/export_road_context.py
Requires network access to Overpass. Uses the existing tiled download helper,
caches and retries. Never changes dist_road.tif or dist_grid.tif.
OpenStreetMap contributors: https://www.openstreetmap.org/copyright (ODbL).
"""
from pathlib import Path
import argparse

import geopandas as gpd
import pandas as pd
import rasterio

from make_distance_layers import query_bounds_wgs84, tiles, fetch_tile, TILE_DEG, BUFFER_KM, QUERIES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("real_data"))
    args = parser.parse_args()
    with rasterio.open(args.data_dir / "ghi.tif") as src:
        bounds = query_bounds_wgs84(src, BUFFER_KM)
    frames = []
    for i, poly in enumerate(tiles(*bounds, TILE_DEG), 1):
        gdf = fetch_tile(poly, QUERIES["dist_road"])
        if gdf is None or gdf.empty:
            continue
        gdf = gdf[gdf.geometry.geom_type.isin(["LineString", "MultiLineString"])].copy()
        if gdf.empty:
            continue
        for col in ("highway", "name", "ref"):
            if col not in gdf:
                gdf[col] = None
            gdf[col] = gdf[col].map(lambda value: str(value) if isinstance(value, (list, tuple)) else value)
        # OSMnx feature IDs allow tile overlap to be removed.
        frames.append(gdf[["highway", "name", "ref", "geometry"]].to_crs("EPSG:4326"))
        print(f"Tile {i}: {len(gdf)} road features")
    if not frames:
        raise RuntimeError("No road line features returned; existing road raster is unchanged")
    roads = gpd.GeoDataFrame(pd.concat(frames), geometry="geometry", crs="EPSG:4326")
    roads = roads.loc[~roads.index.duplicated(keep="first")].reset_index(drop=True)
    roads["source"] = "OpenStreetMap"
    output = args.data_dir / "roads_context.geojson"
    roads.to_file(output, driver="GeoJSON")
    print(f"Saved {len(roads)} OSM road features to {output}")


if __name__ == "__main__":
    main()
