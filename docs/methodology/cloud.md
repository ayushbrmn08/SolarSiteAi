# Radiation and cloud-cover methodology

## Default: all-sky GHI (bundled)

The original supplied `real_data/ghi.tif` is treated as all-sky GHI. The intended source is ERA5-Land, 2015–2024, which includes cloud effects. The supplied file lacks metadata to independently establish source or period. It is the effective radiation H (kWh/m²/year). No second cloud loss is applied. The existing temperature treatment, land-use capacity norm, PR = 0.86, PVGIS calibration, exclusion rules, AHP weights and ranking are retained.

EarthEnv Global Cloud Frequency v1.0 uses twice-daily MODIS cloud observations from 2000–2014. Its annual climatology is a *frequency*, not the percentage of incoming solar energy lost. The native integer values 0–10,000 correspond to 0–100% cloudy observations (values above 10,000 are fill). The supplied file, `real_data/cloud_frequency.tif`, attributed to EarthEnv without embedded source metadata, is already normalized to 0–1, aligned with the analysis grid and ready for use. The loader accepts fractions and masks invalid values instead of guessing units. Missing cloud observations do not disqualify cells. The dataset is diagnostic only: clouds can transmit diffuse radiation, and the historical periods differ.

The pipeline generates `cloud_frequency_map.png`, `effective_radiation_map.png`, `cloud_diagnostics.csv` (with --tables), and candidate-level cloud-frequency and coverage columns. The diagnostics compare cloud frequency and effective GHI descriptively across the study region, usable cells, eligible cells, and candidate cells. Correlation does not establish causation.

## Optional: explicit clear-sky correction

Use paired, same-period, same-source annual global horizontal radiation fields (all-sky and clear-sky). Define

`F_cloud = H_all_sky_paired / H_clear_sky_paired`

and calculate `H = H_clear_sky * F_cloud`. This multiplier represents irradiation transmission relative to a cloud-free modeled atmosphere; it is not 1 minus cloud frequency. The annual ratio is computed from summed radiation, not the unweighted average of point-in-time ratios. When using a matched pair, the result reconstructs that pair's all-sky radiation, rather than providing new independent energy measurements. A different radiation source may change results; ERA5 native resolution is about 28 km.

1. The supplied CDS NetCDF contains 120 consecutive monthly averaged ERA5 records from Jan 2015 to Dec 2024, on a 25 × 31 regular 0.25° grid (82–89.5°E, 20.5–26.5°N). Its ERA5 MODA / `avgad` variables `ssrd` and `ssrdc` are mean daily accumulated solar radiation in J/m². Multiply each month by its actual number of days, sum all 120 months, divide by 10 years and 3.6 million J/kWh. Reproject both annual fields onto the reference `ghi.tif` grid with bilinear resampling, then compute the paired all-sky/clear-sky ratio. The converter verifies complete calendar coverage, expected units, values, target georeferencing and the valid transmission range.

   To recreate the bundled inputs, download the two variables from [CDS ERA5 monthly averaged single-level data](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-monthly-means?tab=download), product type Monthly averaged reanalysis, 2015–2024, all months, 00:00, area [26.5, 82, 20.5, 89.5] (north, west, south, east), NetCDF. With GDAL Python bindings and NumPy installed:

   ```bash
   python data_prep/era5/convert_cds_radiation.py era5_monthly.nc real_data/ghi.tif real_data
   ```

   The original NetCDF is retained separately as the user-provided preparation source; only the required processed rasters and optional paired all-sky cross-check are distributed in the project. The hourly GEE script `data_prep/earth_engine/export_clear_sky_radiation.js` is an alternative, not the source of the bundled rasters.
2. The generated `ghi_clear_sky.tif` (kWh/m²/year) and `cloud_factor.tif` (0–1 fraction) are already in `real_data/`, retaining the original `ghi.tif`. `ghi_era5_all_sky.tif` is an optional export for cross-checking, not an input requirement.
3. Run `python run_pipeline.py --tables --radiation-mode clear_sky`. A justified scalar less than 1 in `config.py` may be used instead of the factor raster for a sensitivity scenario, not as an observed cloud-loss estimate. Do not supply both.
4. Inspect the separate clear-sky results, including effective radiation, transmission factor, and radiation-loss maps. Stage 1 requires valid effective H, and Stage 2 applies its independent minimum-radiation cutoff to the same H. AHP, ML energy calibration, energy scenarios, candidate ranking, and optional standalone indices also use H without applying a second factor.

An optional cloud map export is provided in `data_prep/earth_engine/export_cloud_frequency.js`, which performs the native scale conversion and uses the existing grid transform. The GEE scripts remain alternative preprocessing tools; the actual clear-sky inputs were generated locally from monthly CDS data after the hourly GEE approach encountered failures.

Both default and explicit modes were exercised with real inputs and generated separate maps, tables and reports. The explicit-mode validation used GDAL rather than Rasterio in the validation environment, and the random forest calibration against the supplied simulation-reference CSV had the lowest spatial-CV RMSE (8.129 kWh/kWp/year). This is simulation-based calibration, not independent metered generation validation; the supplied reference CSV contains no PVGIS request logs or acquisition metadata.

## Attribution

See [data sources and references](../references/sources.md) for the EarthEnv study, source metadata, community catalog, and licensing. EarthEnv data is CC BY-NC 4.0, separate from the project code's MIT license.

### Transmission-map visualisation

The transmission-factor map uses the finite study-area factor range, rounded outward to the nearest 0.001, for its colour scale (a constant or unavailable field falls back to 0–1). In the bundled case study the actual factors range from approximately 0.7800 to 0.8394, so the displayed range is 0.779–0.840. This local stretch improves spatial contrast while retaining the original dimensionless factor values. It is not a normalization of the scientific data and does not modify any radiation, energy, suitability or ranking calculations. ERA5's native 0.25-degree resolution and ten-year average limit the physical spatial detail; the finer analysis grid is a resampling.
