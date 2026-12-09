"""Step 3 - Belgian lidar (Flanders DHM II 1 m, EPSG:31370; Wallonia 2021-22 0.5 m, EPSG:3812) onto the
GEM-15 UTM31 grid, same bands as the AHN4 export: dtm, dtm_frac, dsm, hiobj_frac.

The lidar grids do not nest in UTM, so each 5 m cell is the area-weighted AVERAGE of the source cells it
covers (GDAL warp 'average' on source chunks; BD72 -> WGS84 by PROJ's default, ~0.2 m), then exact
frac-weighted block means to 15 and 30 m. hiobj = dsm - dtm > 2 m (or dsm present where dtm is not),
computed at the source resolution as for AHN.
python 03_lidar_belgium.py [BE_Flanders BE_Wallonia]
"""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import json
import sys
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.windows import from_bounds
from config import SITES, GRIDS, BE_LIDAR

CHUNK = 200          # 5 m cells per chunk side (1 km)


def site_grid(name):
    xmin, ymin, xmax, ymax = SITES[name]["bbox"]
    W, H = int(round((xmax - xmin) / 5)), int(round((ymax - ymin) / 5))
    return xmin, ymax, W, H


def run(name):
    d = GRIDS / name; d.mkdir(parents=True, exist_ok=True)
    s = SITES[name]; crs = s["crs"]
    (d / "site.json").write_text(json.dumps(dict(crs=crs, bbox=list(s["bbox"]), ref=s["ref"])))
    x0, y0, W, H = site_grid(name)
    acc = {k: np.zeros((H, W)) for k in ("dtm", "dtm_w", "dsm", "dsm_w", "hi", "hi_w", "frac")}
    srcs = [(rasterio.open(a), rasterio.open(b)) for a, b in zip(BE_LIDAR[name]["dtm"], BE_LIDAR[name]["dsm"])]
    for st, ss in srcs:
        assert st.transform == ss.transform and st.shape == ss.shape and st.crs == ss.crs
    for r0 in range(0, H, CHUNK):
        for c0 in range(0, W, CHUNK):
            h, w = min(CHUNK, H - r0), min(CHUNK, W - c0)
            tt = from_origin(x0 + c0 * 5, y0 - r0 * 5, 5, 5)
            tb = (x0 + c0 * 5, y0 - (r0 + h) * 5, x0 + (c0 + w) * 5, y0 - r0 * 5)
            for st, ss in srcs:
                sb = transform_bounds(crs, st.crs, *tb, densify_pts=21)
                sb = (sb[0] - 10, sb[1] - 10, sb[2] + 10, sb[3] + 10)
                if sb[2] <= st.bounds.left or sb[0] >= st.bounds.right or sb[3] <= st.bounds.bottom or sb[1] >= st.bounds.top:
                    continue
                win = from_bounds(*sb, st.transform).round_offsets().round_lengths()
                zt = st.read(1, window=win, boundless=True, fill_value=st.nodata).astype("float32")
                zs = ss.read(1, window=win, boundless=True, fill_value=ss.nodata).astype("float32")
                vt = (zt != st.nodata) & np.isfinite(zt) & (zt > -1000)
                vs = (zs != ss.nodata) & np.isfinite(zs) & (zs > -1000)
                hi = np.where(vs, ((zs - zt > 2) & vt) | ~vt, np.nan).astype("float32")
                swt = st.window_transform(win)
                out = {}
                for k, a, nd in (("dtm", np.where(vt, zt, np.nan), np.nan), ("dsm", np.where(vs, zs, np.nan), np.nan),
                                 ("hi", hi, np.nan), ("vt", vt.astype("float32"), None),
                                 ("vs", vs.astype("float32"), None)):
                    o = np.full((h, w), np.nan, "float32")
                    reproject(a, o, src_transform=swt, src_crs=st.crs, src_nodata=nd, dst_transform=tt,
                              dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.average)
                    out[k] = o
                ft, fs = np.nan_to_num(out["vt"]), np.nan_to_num(out["vs"])
                sl = (slice(r0, r0 + h), slice(c0, c0 + w))
                for k, f in (("dtm", ft), ("dsm", fs), ("hi", fs)):
                    ok = np.isfinite(out[k]) & (f > 0)
                    acc[k][sl] += np.where(ok, out[k] * f, 0); acc[k + "_w"][sl] += np.where(ok, f, 0)
                acc["frac"][sl] += ft
        print(f"  {name} row {r0}/{H}", flush=True)
    dtm5 = np.where(acc["dtm_w"] > 0, acc["dtm"] / np.maximum(acc["dtm_w"], 1e-9), np.nan)
    dsm5 = np.where(acc["dsm_w"] > 0, acc["dsm"] / np.maximum(acc["dsm_w"], 1e-9), np.nan)
    hi5 = np.where(acc["hi_w"] > 0, acc["hi"] / np.maximum(acc["hi_w"], 1e-9), np.nan)
    frac5 = np.clip(acc["frac"], 0, 1)
    wt5, ws5 = acc["dtm_w"], acc["dsm_w"]

    def agg(f):
        Hf, Wf = H // f, W // f
        bs = lambda a: a[:Hf * f, :Wf * f].reshape(Hf, f, Wf, f).sum((1, 3))
        wt, ws = bs(wt5), bs(ws5)
        dtm = np.where(wt > 0, bs(np.nan_to_num(dtm5) * wt5) / np.maximum(wt, 1e-9), np.nan)
        dsm = np.where(ws > 0, bs(np.nan_to_num(dsm5) * ws5) / np.maximum(ws, 1e-9), np.nan)
        hi = np.where(ws > 0, bs(np.nan_to_num(hi5) * ws5) / np.maximum(ws, 1e-9), np.nan)
        return dtm, bs(frac5) / f / f, dsm, hi

    for res, f in ((5, 1), (15, 3), (30, 6)):
        dtm, frac, dsm, hi = (dtm5, frac5, dsm5, hi5) if f == 1 else agg(f)
        prof = dict(driver="GTiff", width=dtm.shape[1], height=dtm.shape[0], count=4, dtype="float32", crs=crs,
                    transform=from_origin(x0, y0, res, res), nodata=np.nan, compress="deflate")
        with rasterio.open(d / f"ref{res}.tif", "w", **prof) as o:
            for i, a in enumerate((dtm, frac, dsm, hi), 1):
                o.write(a.astype("float32"), i)
            o.descriptions = ("dtm", "dtm_frac", "dsm", "hiobj_frac")
        print(f"  ref{res}.tif {dtm.shape} dtm {np.nanmin(dtm):.1f}-{np.nanmax(dtm):.1f} valid(frac>0.95) "
              f"{np.mean(frac > 0.95):.3f} hiobj>0.1 {np.nanmean(hi > 0.1):.3f}")


if __name__ == "__main__":
    for n in (sys.argv[1:] or ["BE_Flanders", "BE_Wallonia"]):
        print(n); run(n)
