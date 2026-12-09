"""Step 4 - Copernicus DEM EEA-10 (10 m, LAEA EPSG:3035) cropped to every site (+1 km).

Per site: STAC search on the Copernicus Data Space (collection cop-dem-eea-10-laea-tif), keep the LAEA tiles and the
newest release per tile, read only the site window from S3 (/vsis3) and mosaic if the site spans tiles.
Native grid, no resampling. Output: raw/eea10/<site>/eea10_dem.tif + items.json (tiles and releases used).
EEA-10 is available to eligible users only (Copernicus contributing-mission licence): it is not redistributed here.
Needs your own Copernicus Data Space account and S3 keys, read from ~/.aws/credentials (profile "cdse"); none are included here.
python 04_eea10_download.py   (after 01 / 02 / 03, which write each site.json)
"""
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("AWS_PROFILE", "cdse")
os.environ.update(AWS_S3_ENDPOINT="eodata.dataspace.copernicus.eu", AWS_VIRTUAL_HOSTING="FALSE",
                  GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif")

import numpy as np
import rasterio
from pyproj import Transformer
from pystac_client import Client
from rasterio.merge import merge

from config import EEA10, GRIDS, SITE_LIST

STAC_URL, COLLECTION = "https://stac.dataspace.copernicus.eu/v1", "cop-dem-eea-10-laea-tif"
BUF = 1000.0


def box_to(crs_from, b, crs_to, n=50):
    t = Transformer.from_crs(crs_from, crs_to, always_xy=True)
    xs = np.r_[np.linspace(b[0], b[2], n), np.full(n, b[2]), np.linspace(b[2], b[0], n), np.full(n, b[0])]
    ys = np.r_[np.full(n, b[1]), np.linspace(b[1], b[3], n), np.full(n, b[3]), np.linspace(b[3], b[1], n)]
    X, Y = t.transform(xs, ys)
    return min(X), min(Y), max(X), max(Y)


def search(bbox_ll):
    for k in range(6):
        try:
            return list(Client.open(STAC_URL).search(collections=[COLLECTION], bbox=bbox_ll, max_items=500).items())
        except Exception as e:  # noqa: BLE001  (HTTP 429 happens)
            print("  STAC retry", k, e); time.sleep(20)
    raise RuntimeError("STAC search failed")


def main():
    for name in SITE_LIST:
        m = json.loads((GRIDS / name / "site.json").read_text()); crs, b = m["crs"], m["bbox"]
        best = {}
        for it in search(list(box_to(crs, b, "EPSG:4326"))):
            href = it.assets["data"].href
            fn = Path(href).name
            if "ETRS89LAEA" not in fn:
                continue
            rel = it.properties.get("processing:version", "").split("-")[-1]
            if fn not in best or rel > best[fn][0]:
                best[fn] = (rel, href.replace("s3://eodata/", "/vsis3/eodata/").replace("s3://EODATA/", "/vsis3/eodata/"))
        x0, y0, x1, y1 = box_to(crs, b, "EPSG:3035")
        bb = (np.floor((x0 - BUF) / 10) * 10, np.floor((y0 - BUF) / 10) * 10,
              np.ceil((x1 + BUF) / 10) * 10, np.ceil((y1 + BUF) / 10) * 10)
        srcs, used = [], []
        for fn, (rel, p) in sorted(best.items()):
            s = rasterio.open(p)
            # tiles carry an "ETRS89-extended / LAEA Europe" WKT: same parameters as EPSG:3035
            w = s.crs.to_wkt().replace(" ", "")
            assert all(k in w for k in ('Lambert_Azimuthal_Equal_Area', '"latitude_of_center",52]',
                                        '"longitude_of_center",10]', '"false_easting",4321000]',
                                        '"false_northing",3210000]', 'GRS1980')) and abs(s.res[0] - 10) < 1e-9, (fn, s.crs, s.res)
            tb = s.bounds
            if tb.left < bb[2] and tb.right > bb[0] and tb.bottom < bb[3] and tb.top > bb[1]:
                srcs.append(s); used.append(dict(file=fn, release=rel, href=p))
        print(name, "tiles", [u["file"] for u in used])
        arr, tr = merge(srcs, bounds=bb, res=10, nodata=-32767.0)
        prof = srcs[0].profile.copy()
        prof.update(driver="GTiff", crs=rasterio.crs.CRS.from_epsg(3035), height=arr.shape[1], width=arr.shape[2], transform=tr,
                    nodata=-32767.0, compress="deflate", predictor=3, tiled=True, blockxsize=256, blockysize=256, count=1)
        d = EEA10 / name; d.mkdir(parents=True, exist_ok=True)
        with rasterio.open(d / "eea10_dem.tif", "w", **prof) as dst:
            dst.write(arr[:1])
        (d / "items.json").write_text(json.dumps(dict(site_crs=crs, site_bbox=b, bbox_3035=bb, tiles=used), indent=1))
        for s in srcs:
            s.close()


if __name__ == "__main__":
    main()
