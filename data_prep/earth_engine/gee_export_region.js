// Google Earth Engine script (paste into code.earthengine.google.com, then press Run and start the Export tasks).
// Exports GeoTIFF layers for ONE study region on a common grid, matching the layer names used by the Python pipeline.
// NOT included (prepare offline): dist_road, dist_grid (from OpenStreetMap).
// The income layer uses a nighttime-light proxy here; an alternative may be prepared offline from separately sourced data.

var SCALE = 1000;            // metres per cell. Start at 1000 (about 380 x 400 cells). 100 is very heavy for the Python models.
var CRS = 'EPSG:32645';      // metric CRS for your region: UTM zone EPSG:326xx (north) or 327xx (south). 32645 = UTM 45N (Jharkhand)
var COUNTRY = 'India';       // FAO GAUL country name (ADM0_NAME)
var REGION = 'Jharkhand';    // FAO GAUL first-level region name (ADM1_NAME). Change both to study another place
var FOLDER = REGION.toLowerCase().replace(/ /g, '_') + '_layers';

// ---- Study area
var jh = ee.FeatureCollection('FAO/GAUL/2015/level1')
           .filter(ee.Filter.eq('ADM0_NAME', COUNTRY)).filter(ee.Filter.eq('ADM1_NAME', REGION));
// To use your own boundary instead, upload a shapefile as an asset and replace the line above with ee.FeatureCollection('users/<you>/<asset>').
var region = jh.geometry().bounds();
Map.centerObject(jh, 7); Map.addLayer(jh, {}, REGION);

// ---- Solar and climate (ERA5-Land, about 11 km nominal Earth Engine pixel size; intended period 2015-2024)
var era = ee.ImageCollection('ECMWF/ERA5_LAND/MONTHLY_AGGR').filterDate('2015-01-01', '2025-01-01');
var ghi = era.select('surface_solar_radiation_downwards_sum').sum().divide(10).divide(3.6e6).rename('ghi');   // kWh/m2/year
var temp = era.select('temperature_2m').mean().subtract(273.15).rename('temp');                                 // deg C

// ---- Terrain (SRTM 30 m)
var srtm = ee.Image('USGS/SRTMGL1_003');
var elevation = srtm.rename('elevation');                       // metres
var slope = ee.Terrain.slope(srtm).rename('slope');            // degrees

// ---- Land cover (ESA WorldCover 2021) remapped to the pipeline's codes:
// 0 water, 1 forest, 2 barren/grass/shrub, 3 cropland, 4 built-up
var wc = ee.Image('ESA/WorldCover/v200/2021').select('Map');
var lulc = wc.remap([10,20,30,40,50,60,70,80,90,95,100], [1,2,2,3,4,2,2,0,0,1,2]).rename('lulc');

// ---- Vegetation (Sentinel-2 NDVI, intended median of 2024; scene-level cloud filter only)
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region).filterDate('2024-01-01', '2025-01-01')
          .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20));
var ndvi = s2.map(function (i) { return i.normalizedDifference(['B8', 'B4']); }).median().rename('ndvi');

// ---- Flood hazard: JRC / GloFAS global river flood hazard maps v2.1, 100-year return period (90 m).
// 'flood' = share of each grid cell (0-1) where the 100-year flood depth exceeds 0.5 m. Intended output definition; not proof of the supplied flood raster provenance.
var fhCollection = ee.ImageCollection('JRC/CEMS_GLOFAS/FloodHazard/v2_1').select('RP100_depth');
var fhProjection = ee.Image(fhCollection.first()).projection();
var flooded = fhCollection.mosaic().gt(0.5).unmask(0).setDefaultProjection(fhProjection);
var flood = flooded.reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 4096}).rename('flood');

// ---- Protected areas (WDPA): 1 inside, 0 outside
var wdpa = ee.FeatureCollection('WCMC/WDPA/current/polygons').filterBounds(region);
var protectedArea = ee.Image(0).byte().paint(wdpa, 1).rename('protected');

// ---- Socioeconomic proxy: night-time lights (VIIRS). Brightness is an indirect economic-activity proxy, not actual income or access.
// Log-scaled to 0-1 so that bright cities do not swamp the rest of the map. Layer name stays 'income' for the pipeline.
var lights = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMCFG').filterDate('2024-01-01', '2025-01-01')
              .select('avg_rad').mean();
var income = lights.max(0).add(1).log().unitScale(0, Math.log(61)).clamp(0, 1).rename('income');

// ---- Study-area mask (1 inside the region boundary)
var inside = ee.Image(0).byte().paint(jh, 1).rename('inside');

// ---- Export every layer on the same grid (same region, CRS and scale)
var layers = {ghi: ghi, temp: temp, elevation: elevation, slope: slope, lulc: lulc, ndvi: ndvi,
              flood: flood, protected: protectedArea, income: income, inside: inside};
Object.keys(layers).forEach(function (name) {
  Export.image.toDrive({
    image: layers[name].toFloat(), description: name, folder: FOLDER, fileNamePrefix: name,
    region: region, crs: CRS, scale: SCALE, maxPixels: 1e10, fileFormat: 'GeoTIFF'
  });
});
