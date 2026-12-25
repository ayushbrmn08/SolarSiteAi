# Bundled input and run verification

The distribution includes all eleven required raster layers, the optional cloud-frequency raster attributed to EarthEnv, the supplied simulation-reference CSV attributed to PVGIS and the district GeoJSON in `real_data/`. The original fourteen input files are unchanged copies of the uploaded sources. Three additional aligned GeoTIFFs were generated from the supplied ERA5 monthly NetCDF (`ghi_clear_sky.tif`, `cloud_factor.tif`, `ghi_era5_all_sky.tif`, the latter for cross-checking only). Git ignores the entire `real_data/` and `outputs/` directories. The output directories are automatically created at runtime; no placeholder files are needed. Existing generated results are retained in the local distribution ZIP for result comparison, not version control. The duplicate AHP matrix and expert form were already included in their existing locations. The unused elevation raster and plant CSV are not required by this version and are not bundled.

## Input checks

- All fifteen GeoTIFFs share a 380-row by 481-column grid, EPSG:32645 (WGS 84 / UTM 45N), and 1,000 m square cells. The affine transforms are identical: upper left (120000, 2809000), bottom right (601000, 2429000).
- All eleven required layers contain finite values for each of the 80,019 cells inside the supplied study mask. LULC codes are 0–4; protected and inside masks are binary; flood values are 0–1.
- The cloud-frequency raster is aligned and already scaled to 0–1. It is finite for all 80,019 study cells: minimum 37.95%, maximum 55.78%, mean 46.52%. It is bundled unchanged and does not modify all-sky energy, exclusion, or ranking.
- The paired ERA5 input contains 120 monthly records (2015–2024) and two downward shortwave radiation variables (MODA/avgad). The 0.25° source grid fully covers the study grid. Both annual mean fields were day-weighted and reprojected bilinearly. Valid transmission factors across the 80,019 cells range from 0.7800 to 0.8394; mean 0.8071. Re-running the conversion against the original supplied NetCDF reproduces all three bundled raster arrays exactly. The recovered paired all-sky GHI agrees with the independently exported paired all-sky raster to within 0.00025 kWh/m²/year (float32 round-off).
- The supplied simulation-reference CSV has 300 unique samples, with positive yields, no missing values, valid row/column indices, and coordinates matching the raster cell centres. All samples lie inside the study mask, across 64 spatial cross-validation blocks. Only 56 lie on land passing the current Stage 1 exclusions; the model calibrates yield with all 300 samples.
- The GeoJSON covers districts across India. Rasterization assigns every inside cell, but 19 adjacent district polygons intersect the study boundary in small fringe areas, in addition to the 24 main Jharkhand districts. District results should be interpreted with this boundary mismatch in mind. The input geometry was not modified.
- These are structural and numerical checks, not independent verification of dataset provenance. All 12 originally supplied GeoTIFFs have only AREA_OR_POINT metadata; they lack source identifiers, units, acquisition dates and processing history. The three derived ERA5 rasters have documented source, period, method and units, verified against the supplied ECMWF NetCDF. The PV reference CSV lacks original API responses, request parameters/version and date. The district dataset is attributable to geoBoundaries gbOpen India ADM2 (2021) by matching feature IDs, including all 735 local records having the boundary-ID prefix 76128533; the exact downloaded geometry version remains unverified. The official API reports 736 administrative units; the supplied file has 735 features. See reference D14 and its provenance note. The exact flood-risk definition and economic-proxy source are also missing. See the [source and provenance register](references/sources.md) for the evidence available for each layer. Do not cite intended raster sources as confirmed local-file provenance until the original export records are recovered.

## Run verification

The validation environment provided GDAL rather than Rasterio and did not have XGBoost installed. The real-data pipeline was exercised with GDAL-derived raster arrays, district rasterization and coordinate transformations; the project's analytical calculations and output writers were used without changing their algorithms. The Gradient Boosting model was evaluated in the documented XGBoost fallback branch. The normal distribution continues to use Rasterio when installed, and may select a different energy model when XGBoost is available.

The bundled maps, tables and reports were regenerated for the all-sky and explicit clear-sky runs using the updated slope (10°), grid-distance (40 km) and NDVI (0.65) thresholds with the cloud diagnostic layer, with optional suitability and candidate-ranking ML disabled. All energy figures are theoretical full-build-out potential rather than forecasts. The comparison with the supplied reference attributed to PVGIS is simulation-based calibration, not independent validation against metered generation. The supplied 300-point CSV supports spatial cross-validation. Small or invalid reference sets can fall back to physics-only or constant-ratio calibration. Explicit clear-sky mode was tested with synthetic and supplied real paired inputs. The explicit-mode results are separated under `clear_sky/` subdirectories; all-sky results remain preserved. The raw NetCDF was converted locally, not through the failed hourly GEE tasks.

## Reproduce locally

From the project root:

```bash
pip install -r requirements.txt
python run_pipeline.py --tables
python run_pipeline.py --tables --radiation-mode clear_sky
python run_indices.py --tables
```

The bundled analysis can be regenerated; results may vary slightly across dependency versions or if a different model is available. To untrack previously committed runtime inputs or generated outputs, use `git rm -r --cached --ignore-unmatch real_data/ outputs/` and commit the change along with the updated `.gitignore`. This leaves the actual local files intact. 
