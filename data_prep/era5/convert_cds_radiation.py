"""Convert ERA5 MODA daily accumulation climatology to aligned SolarSiteAI inputs."""
import argparse, calendar, datetime, json
from pathlib import Path
from osgeo import gdal, osr
import numpy as np

def convert(source, reference, output):
    gdal.UseExceptions()
    ds = gdal.OpenEx(str(source), gdal.OF_MULTIDIM_RASTER)
    root = ds.GetRootGroup()
    names = root.GetMDArrayNames()
    assert {'ssrd','ssrdc','valid_time','latitude','longitude'}.issubset(names), names
    history = ds.GetMetadataItem('history') or ''
    # In the supplied CDS file, GRIB stepType avgad means average daily accumulation.
    raw_time = root.OpenMDArray('valid_time')
    assert raw_time.GetUnit() == 'seconds since 1970-01-01', raw_time.GetUnit()
    time = [datetime.datetime.fromtimestamp(int(t), datetime.timezone.utc) for t in raw_time.ReadAsArray()]
    months = [(t.year, t.month) for t in time]
    years = sorted(set(t.year for t in time))
    assert years == list(range(min(years), max(years)+1)), 'Nonconsecutive years'
    assert months == [(y,m) for y in years for m in range(1,13)], 'Missing, duplicated, or unordered months'
    days = np.array([calendar.monthrange(y,m)[1] for y,m in months],dtype=np.float64)
    lat = root.OpenMDArray('latitude').ReadAsArray()
    lon = root.OpenMDArray('longitude').ReadAsArray()
    assert np.allclose(np.diff(lat),-.25) and np.allclose(np.diff(lon),.25)
    annual={}
    for name in ('ssrd','ssrdc'):
        a=root.OpenMDArray(name)
        assert a.GetUnit()=='J m**-2' and a.GetAttribute('GRIB_stepType').Read()=='avgad'
        assert [i.GetName() for i in a.GetDimensions()]==['valid_time','latitude','longitude']
        data = a.ReadAsArray().astype(np.float64)
        assert data.shape == (len(time), len(lat), len(lon))
        assert np.isfinite(data).all() and (data>=0).all() and (data<1e9).all(), 'Invalid monthly radiation'
        annual[name] = np.sum(data*days[:,None,None],axis=0)/(len(years)*3.6e6)
    template = gdal.Open(str(reference))
    assert template.GetSpatialRef().GetAuthorityCode(None)=='32645'
    gt=template.GetGeoTransform()
    width,height = template.RasterXSize,template.RasterYSize
    assert (width,height)==(481,380) and gt==(120000.0,1000.0,0.0,2809000.0,0.0,-1000.0)
    src_srs = osr.SpatialReference(); src_srs.ImportFromEPSG(4326)
    def align(data):
        mem=gdal.GetDriverByName('MEM').Create('',len(lon),len(lat),1,gdal.GDT_Float64)
        mem.SetProjection(src_srs.ExportToWkt())
        mem.SetGeoTransform((float(lon[0])-.125,.25,0,float(lat[0])+.125,0,-.25))
        mem.GetRasterBand(1).WriteArray(data)
        target=gdal.GetDriverByName('MEM').Create('',width,height,1,gdal.GDT_Float64)
        target.SetProjection(template.GetProjection()); target.SetGeoTransform(gt)
        target.GetRasterBand(1).SetNoDataValue(-9999)
        target.GetRasterBand(1).Fill(-9999)
        gdal.ReprojectImage(mem,target,mem.GetProjection(),target.GetProjection(),gdal.GRA_Bilinear)
        out=target.ReadAsArray()
        assert np.isfinite(out).all() and (out>0).all(), 'Reprojected grid has missing/nonpositive radiation'
        return out
    allsky,clearsky=align(annual['ssrd']),align(annual['ssrdc'])
    factor=allsky/clearsky
    assert (factor>=0).all() and (factor<=1).all(), 'Unexpected transmission factor; investigate before export'
    output.mkdir(parents=True,exist_ok=True)
    arrays={'ghi_clear_sky':clearsky,'cloud_factor':factor,'ghi_era5_all_sky':allsky}
    units={'ghi_clear_sky':'kWh/m2/year','cloud_factor':'1','ghi_era5_all_sky':'kWh/m2/year'}
    for name,a in arrays.items():
        f=output/(name+'.tif')
        out=gdal.GetDriverByName('GTiff').Create(str(f),width,height,1,gdal.GDT_Float32,options=['COMPRESS=LZW','PREDICTOR=3'])
        out.SetGeoTransform(gt);out.SetProjection(template.GetProjection())
        out.SetMetadata({'SOURCE':'ECMWF ERA5 monthly averaged reanalysis (MODA, avgad)','PERIOD':f'{min(years)}-{max(years)}','METHOD':'Calendar-day weighted annual mean; bilinear reprojection of paired annual irradiance then all-sky/clear-sky ratio','NATIVE_GRID':'0.25 degree','UNIT':units[name]})
        band=out.GetRasterBand(1);band.SetNoDataValue(-9999.);band.SetUnitType(units[name]);band.SetDescription(name);band.WriteArray(a.astype(np.float32));band.FlushCache()
        out=None
        check=gdal.Open(str(f))
        assert check.GetGeoTransform()==gt and check.GetSpatialRef().IsSame(template.GetSpatialRef())
        assert (check.RasterYSize,check.RasterXSize)==(height,width)
        assert np.allclose(check.ReadAsArray(),a,rtol=1e-7,atol=1e-7)
    print(f'{len(time)} complete monthly records, {min(years)}–{max(years)}, {int(days.sum())} days')
    print(f'Source grid: {len(lat)}×{len(lon)}, spacing 0.25°; target {height}×{width}, EPSG:32645')
    return arrays

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path);p.add_argument('reference',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    convert(a.source,a.reference,a.output)
