"""Context layers are reporting-only and distances have explicit semantics."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from config import Config
from solarsiteai.analysis import district_context as D


def test_road_statistics_and_missing_data():
    d = np.array([[1, 1, 2], [1, 2, 0]])
    el = np.array([[True, True, True], [False, True, True]])
    road = np.array([[0.0, 6.0, np.nan], [2.0, 4.0, -1.0]])
    original_d, original_el, original_road = d.copy(), el.copy(), road.copy()
    summary = pd.DataFrame({"district_id": [1, 2, 0], "eligible_cells": [2, 2, 1]})
    stats = D.road_summary(summary, d, el, road)
    assert stats.eligible_cells_with_road_distance.tolist() == [2, 1, 0]
    assert stats.eligible_cells_within_5km_main_road.tolist() == [1, 1, 0]
    assert stats.eligible_pct_within_5km_main_road.iloc[:2].tolist() == [50, 100]
    assert np.isnan(stats.eligible_pct_within_5km_main_road.iloc[2])
    assert stats.median_road_distance_km.iloc[0] == 3.0
    assert list(summary.columns) == ["district_id", "eligible_cells"]
    np.testing.assert_array_equal(d, original_d)
    np.testing.assert_array_equal(el, original_el)
    np.testing.assert_array_equal(road, original_road)


def test_cell_context_and_nearest_place(tmp_path):
    cfg = Config(data_dir=str(tmp_path), shape=(2, 3), extent=(0, 0, 3000, 2000),
                 cell_size_m=1000, crs="EPSG:32645")
    cells = pd.DataFrame({"raster_row": [0, 1], "raster_col": [0, 2],
                          "retained_candidate_id": [7, 0], "suitability_score": [0.9, 0.8]})
    road = np.array([[0., 4., 1.], [2., 3., 5.]])
    assert D.load_context(cfg) == (None, None)
    without = D.enrich_cells(cells, road, None, cfg)
    assert without.main_road_grid_distance_km.tolist() == [0., 5.]
    assert without.nearest_mapped_place.isna().all()
    places = gpd.GeoDataFrame({"name": ["Test Alpha", "Test Beta"], "geonameid": [1, 2]},
                              geometry=[Point(500, 1500), Point(2500, 1000)], crs=cfg.crs)
    # GeoJSON stored in WGS84 and projected back into the analysis CRS.
    places.to_crs("EPSG:4326").to_file(tmp_path / "places_context.geojson", driver="GeoJSON")
    loaded, roads = D.load_context(cfg)
    assert roads is None and len(loaded) == 2
    with_places = D.enrich_cells(cells, road, loaded, cfg)
    assert with_places.nearest_mapped_place.tolist() == ["Test Alpha", "Test Beta"]
    assert with_places.nearest_mapped_place_id.tolist() == ["1", "2"]
    np.testing.assert_allclose(with_places.nearest_mapped_place_distance_km, [0., 0.5], atol=0.001)
    pd.testing.assert_frame_equal(with_places[cells.columns], cells)


def test_optional_road_vectors(tmp_path):
    from shapely.geometry import LineString
    cfg = Config(data_dir=str(tmp_path), shape=(2, 3), extent=(0, 0, 3000, 2000),
                 cell_size_m=1000, crs="EPSG:32645")
    roads = gpd.GeoDataFrame(
        {"name": ["Synthetic main road", "Synthetic minor road"],
         "ref": ["Test-1", None], "highway": ["primary", "residential"]},
        geometry=[LineString([(0, 1500), (3000, 1500)]),
                  LineString([(0, 500), (3000, 500)])], crs=cfg.crs)
    roads.to_crs("EPSG:4326").to_file(tmp_path / "roads_context.geojson", driver="GeoJSON")
    places, context = D.load_context(cfg)
    assert places is None
    assert len(context) == 1
    assert context.iloc[0]["ref"] == "Test-1"
    from types import SimpleNamespace
    import matplotlib.pyplot as plt
    from solarsiteai.visualization.district_eligibility import _draw_context
    fig, ax = plt.subplots()
    handles = _draw_context(ax, SimpleNamespace(cfg=cfg), (0, 3000, 0, 2000), None, context)
    assert any(h.get_label() == "Primary road" for h in handles)
    assert any(t.get_text() == "Test-1" for t in ax.texts)
    plt.close(fig)


if __name__ == "__main__":
    from tempfile import TemporaryDirectory
    test_road_statistics_and_missing_data()
    with TemporaryDirectory() as tmp:
        test_cell_context_and_nearest_place(Path(tmp))
    with TemporaryDirectory() as tmp:
        test_optional_road_vectors(Path(tmp))
    print("All district context tests passed.")
