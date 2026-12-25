// Optional paired ERA5 radiation export for explicit clear_sky mode.
// https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_HOURLY
// The native grid is ~28 km; 1 km output is grid alignment, not new resolution.
// Large ten-year hourly tasks may need yearly exports and offline aggregation.
var crs = 'EPSG:32645';
var region = ee.Geometry.Rectangle([120000, 2429000, 601000, 2809000],
                                  ee.Projection(crs), false);
var start = ee.Date('2015-01-01');
var hourly = ee.ImageCollection('ECMWF/ERA5/HOURLY').select(
  ['surface_solar_radiation_downwards','surface_solar_radiation_downward_clear_sky'],
  ['all_sky','clear_sky']);
var months = ee.ImageCollection.fromImages(ee.List.sequence(0,119).map(function(i){
  var a=start.advance(i,'month'), b=a.advance(1,'month');
  // ERA5 hourly accumulated flux represents the interval ending at timestamp.
  return hourly.filterDate(a.advance(1,'hour'), b.advance(1,'hour')).sum();
}));
var annual=months.sum().divide(10).divide(3.6e6);
var clear=annual.select('clear_sky');
var all=annual.select('all_sky');
var ratio=all.divide(clear).updateMask(clear.gt(0)).rename('cloud_factor');
// Investigate unexpected ratios; do not silently clip them.
function exportRaster(img,name) {
  Export.image.toDrive({image:img.toFloat(), description:name, folder:'SolarSiteAI',
    fileNamePrefix:name, region:region, crs:crs,
    crsTransform:[1000,0,120000,0,-1000,2809000], maxPixels:1e10, fileFormat:'GeoTIFF'});
}
exportRaster(clear,'ghi_clear_sky');
exportRaster(all,'ghi_era5_all_sky'); // Optional cross-check, not required in the Python pipeline.
exportRaster(ratio,'cloud_factor');
