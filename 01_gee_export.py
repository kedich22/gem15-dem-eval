"""Step 1 (Google Earth Engine) - everything that lives in Earth Engine, on GEM-15's native grid.

Per site, writes to grids/<site>/ :
  site.json                 crs and box of the site
  gem15_<version>.tif       GEM-15 dsm, dsm_std, dsm_p5, dsm_p50, dsm_p95, dtm (15 m, native, no resampling)
  wc15.tif / wc30.tif       ESA WorldCover v200, mode-aggregated
  glo30.tif / fabdem.tif    Copernicus GLO-30 and FABDEM, bilinear onto the 30 m grid (the only resampling)
  NL sites only: ref5.tif / ref15.tif / ref30.tif   AHN4 0.5 m mean-aggregated in EE; bands dtm, dtm_frac, dsm, hiobj_frac
Files that exist are skipped, so a second GEM-15 version only adds gem15_<version>.tif.
Uses ee.data.computePixels on the high-volume endpoint (one request per raster; AHN in 2 km chunks).
EE_PROJECT=<your cloud project> GEM_VERSION=v1_1 python 01_gee_export.py [sites]
"""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import json, sys, time
import ee
from pyproj import Transformer
from config import SITES, GRIDS, EE_PROJECT, GEM15_ASSET, GEM_VERSION, gem_path

ee.Initialize(project=EE_PROJECT or None, opt_url="https://earthengine-highvolume.googleapis.com")


def site_bbox(s):
    if "bbox" in s:
        return list(s["bbox"])
    t = Transformer.from_crs("EPSG:4326", s["crs"], always_xy=True)
    cx, cy = t.transform(*s["center_lonlat"])
    h = s["size"] / 2
    sn = lambda v: round(v / 30) * 30
    return [sn(cx - h), sn(cy - h), sn(cx + h), sn(cy + h)]


def fetch(img, crs, bbox, res, path):
    if path.exists():
        print("  skip", path.name); return
    xmin, ymin, xmax, ymax = bbox
    w, h = int(round((xmax - xmin) / res)), int(round((ymax - ymin) / res))
    req = dict(expression=img.toFloat(), fileFormat="GEO_TIFF",
               grid=dict(dimensions=dict(width=w, height=h), crsCode=crs,
                         affineTransform=dict(scaleX=res, shearX=0, translateX=xmin, shearY=0, scaleY=-res, translateY=ymax)))
    for attempt in range(4):
        try:
            t0 = time.time()
            data = ee.data.computePixels(req)
            path.write_bytes(data)
            print(f"  {path.name}: {w}x{h} px, {len(data)/1e6:.1f} MB, {time.time()-t0:.0f}s")
            return
        except Exception as e:  # noqa: BLE001
            print("  retry", attempt, str(e)[:200]); time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"failed {path}")


def fetch_tiled(img, crs, bbox, res, path, chunk=1980):
    """AHN 0.5 m reduceResolution has a per-request pixel limit -> fetch in chunks and mosaic."""
    if path.exists():
        print("  skip", path.name); return
    import numpy as np, rasterio
    from rasterio.transform import from_origin
    xmin, ymin, xmax, ymax = bbox
    W, H = int(round((xmax - xmin) / res)), int(round((ymax - ymin) / res))
    tmp = path.parent / "_chunks"; tmp.mkdir(exist_ok=True)
    out = None
    for x0 in range(int(xmin), int(xmax), chunk):
        for y0 in range(int(ymin), int(ymax), chunk):
            cb = (x0, y0, min(x0 + chunk, xmax), min(y0 + chunk, ymax))
            p = tmp / f"{path.stem}_{x0}_{y0}.tif"
            fetch(img, crs, cb, res, p)
            with rasterio.open(p) as r:
                a = r.read()
                if out is None:
                    out = np.full((a.shape[0], H, W), np.nan, "float32"); prof = r.profile
                c0, r0 = int(round((x0 - xmin) / res)), int(round((ymax - cb[3]) / res))
                out[:, r0:r0 + a.shape[1], c0:c0 + a.shape[2]] = a
    prof.update(width=W, height=H, transform=from_origin(xmin, ymax, res, res), dtype="float32", compress="deflate", nodata=np.nan)
    with rasterio.open(path, "w", **prof) as w:
        w.write(out)
    print("  mosaicked", path.name, out.shape)


def gem15_for(region, crs, prefix):
    asset = GEM15_ASSET[GEM_VERSION]
    col = ee.ImageCollection(asset).filterBounds(region)
    ids = [i for i in col.aggregate_array("system:index").getInfo() if i.startswith(prefix)]
    first = ee.Image(f"{asset}/{ids[0]}")
    proj = first.select("dtm").projection().getInfo()
    assert proj["crs"] == crs, (ids, proj["crs"])
    print("  GEM-15 tiles:", ids)
    img = ee.ImageCollection([ee.Image(f"{asset}/{i}") for i in ids]).mosaic()
    img = img.setDefaultProjection(first.select("dtm").projection())
    return img.select(["dsm", "dsm_std", "dsm_percentile_5", "dsm_percentile_50", "dsm_percentile_95", "dtm"],
                      ["dsm", "dsm_std", "dsm_p5", "dsm_p50", "dsm_p95", "dtm"])


def ahn_agg(crs, res):
    ahn = ee.ImageCollection("AHN/AHN4").first()
    dtm, dsm = ahn.select("dtm"), ahn.select("dsm")
    valid = dtm.mask().gt(0).unmask(0).rename("dtm_frac")
    # high objects: dsm - dtm > 2 m, or dsm present where the dtm is a hole (AHN cuts buildings out)
    hi = dsm.subtract(dtm).gt(2).unmask(0).Or(dsm.mask().gt(0).And(dtm.mask().eq(0))).unmask(0).rename("hiobj_frac")
    stack = dtm.rename("dtm").addBands(valid).addBands(dsm.rename("dsm")).addBands(hi.toFloat())
    stack = stack.setDefaultProjection(ahn.select("dtm").projection())
    n = int((res / 0.5) ** 2)
    return stack.reduceResolution(ee.Reducer.mean(), bestEffort=False, maxPixels=max(n + 64, 64)).reproject(crs=crs, scale=res)


def dem30(asset, band, region):
    col = ee.ImageCollection(asset).filterBounds(region).select(band)
    proj = col.first().projection()
    return col.mosaic().setDefaultProjection(proj).resample("bilinear").rename("z")


def worldcover(crs, res):
    wc = ee.ImageCollection("ESA/WorldCover/v200").first()
    return wc.reduceResolution(ee.Reducer.mode(), maxPixels=64).reproject(crs=crs, scale=res).rename("wc")


def main(only=None):
    for name, s in SITES.items():
        if only and name not in only:
            continue
        crs, bbox = s["crs"], site_bbox(s)
        d = GRIDS / name; d.mkdir(parents=True, exist_ok=True)
        (d / "site.json").write_text(json.dumps(dict(crs=crs, bbox=bbox, ref=s["ref"])))
        print(name, crs, bbox)
        region = ee.Geometry.Rectangle(bbox, ee.Projection(crs), False)
        fetch(gem15_for(region, crs, s["tiles_prefix"]), crs, bbox, 15, gem_path(name))
        fetch(worldcover(crs, 15), crs, bbox, 15, d / "wc15.tif")
        fetch(worldcover(crs, 30), crs, bbox, 30, d / "wc30.tif")
        fetch(dem30("COPERNICUS/DEM/GLO30", "DEM", region), crs, bbox, 30, d / "glo30.tif")
        fetch(dem30("projects/sat-io/open-datasets/FABDEM", "b1", region), crs, bbox, 30, d / "fabdem.tif")
        if s["ref"] == "AHN4":
            for res in (15, 30, 5):
                fetch_tiled(ahn_agg(crs, res), crs, bbox, res, d / f"ref{res}.tif")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
