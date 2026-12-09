"""Step 5 - Copernicus EEA-10 (10 m, EPSG:3035, a DSM like GLO-30) onto each site's GEM-15 grid.

eea10_15.tif / eea10_30.tif: area-weighted AVERAGE of the 10 m cells per 15 / 30 m cell (GDAL warp
'average'), i.e. the same aggregation as the lidar reference; no bilinear smoothing.
Heights stay EGM2008; the constant datum offset is removed by the stable-ground debias in 10_prepare.py.
python 05_eea10_grid.py [sites]   (after 01 or 02/03, which write site.json)
"""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import json
import sys
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
from config import SITES, GRIDS, EEA10


def run(name):
    m = json.loads((GRIDS / name / "site.json").read_text())
    xmin, ymin, xmax, ymax = m["bbox"]
    with rasterio.open(EEA10 / name / "eea10_dem.tif") as s:
        z = s.read(1).astype("float32"); z[z == s.nodata] = np.nan
        for res in (15, 30):
            W, H = int(round((xmax - xmin) / res)), int(round((ymax - ymin) / res))
            o = np.full((H, W), np.nan, "float32"); t = from_origin(xmin, ymax, res, res)
            reproject(z, o, src_transform=s.transform, src_crs=s.crs, src_nodata=np.nan, dst_transform=t,
                      dst_crs=m["crs"], dst_nodata=np.nan, resampling=Resampling.average)
            prof = dict(driver="GTiff", width=W, height=H, count=1, dtype="float32", crs=m["crs"], transform=t,
                        nodata=np.nan, compress="deflate")
            with rasterio.open(GRIDS / name / f"eea10_{res}.tif", "w", **prof) as d:
                d.write(o, 1); d.descriptions = ("eea10_dsm_egm2008",)
            print(f"  {name} eea10_{res}.tif {o.shape} nan {np.isnan(o).mean():.4f} z {np.nanmin(o):.1f}-{np.nanmax(o):.1f}")


if __name__ == "__main__":
    for n in (sys.argv[1:] or list(SITES)):
        run(n)
