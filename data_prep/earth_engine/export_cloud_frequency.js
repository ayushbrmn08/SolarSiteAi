// EarthEnv MODIS mean annual cloud frequency, 2000–2014.
// Wilson & Jetz (2016), doi:10.1371/journal.pbio.1002415.
// Community asset: https://gee-community-catalog.org/projects/gcc/
// Dataset metadata: https://www.earthenv.org/metadata/Cloud_DataDescription.pdf
// Source dataset licensed CC BY-NC 4.0; this is a diagnostic, not transmission.
var crs = 'EPSG:32645';
var region = ee.Geometry.Rectangle([120000, 2429000, 601000, 2809000],
                                  ee.Projection(crs), false);
var raw = ee.Image('projects/sat-io/open-datasets/gcc/MODCF_meanannual').select(0);
var frequency = raw.updateMask(raw.gte(0).and(raw.lte(10000)))
                   .divide(10000).rename('cloud_frequency');
Map.centerObject(region, 8);
Map.addLayer(frequency.clip(region), {min: 0, max: 1, palette: ['white','lightblue','blue']}, 'Cloud frequency');
Export.image.toDrive({
  image: frequency.toFloat(), description: 'cloud_frequency',
  folder: 'SolarSiteAI', fileNamePrefix: 'cloud_frequency',
  region: region, crs: crs, crsTransform: [1000,0,120000,0,-1000,2809000],
  maxPixels: 1e10, fileFormat: 'GeoTIFF'
});
