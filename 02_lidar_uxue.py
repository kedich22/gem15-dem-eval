"""Step 2 - Uxue lidar: PNOA-LiDAR 0.5 m DTM block-averaged onto the site grids.

The 0.5 m grid (ETRS89 / UTM 30N) nests exactly in GEM-15's 15 m grid (WGS84 / UTM 30N; datum difference < 1 m,
absorbed by the co-registration check in 10), so 4 x 4, 10 x 10, 30 x 30 and 60 x 60 block means are exact.
Writes grids/ES_Uxue/ref2.tif (dtm; transect orientation in 12), ref5/15/30.tif (dtm, dtm_frac = share of valid
0.5 m cells). No lidar DSM is available here.
python 02_lidar_uxue.py
"""
import json
import numpy as np
import rasterio
from rasterio.transform import from_origin
from config import GRIDS, UXUE_DTM, SITES

site = SITES["ES_Uxue"]
xmin, ymin, xmax, ymax = site["bbox"]
d = GRIDS / "ES_Uxue"; d.mkdir(parents=True, exist_ok=True)
(d / "site.json").write_text(json.dumps(dict(crs=site["crs"], bbox=list(site["bbox"]), ref=site["ref"])))


def write(path, bands, res, names):
    prof = dict(driver="GTiff", width=bands[0].shape[1], height=bands[0].shape[0], count=len(bands), dtype="float32",
                crs="EPSG:32630", transform=from_origin(xmin, ymax, res, res), nodata=np.nan, compress="deflate")
    with rasterio.open(path, "w", **prof) as w:
        for i, b in enumerate(bands, 1):
            w.write(b.astype("float32"), i)
        w.descriptions = names
    print(path.name, bands[0].shape)


with rasterio.open(UXUE_DTM) as src:
    t = src.transform
    c0 = (xmin - t.c) / t.a; r0 = (t.f - ymax) / -t.e
    assert abs(c0 - round(c0)) < 1e-6 and abs(r0 - round(r0)) < 1e-6, (c0, r0)
    c0, r0 = int(round(c0)), int(round(r0))
    nod = src.nodata
    W15, H15 = int((xmax - xmin) / 15), int((ymax - ymin) / 15)
    S5 = np.zeros((H15 * 3, W15 * 3)); N5 = np.zeros_like(S5)
    W2, H2 = int((xmax - xmin) / 2), int((ymax - ymin) / 2)
    z2 = np.full((H2, W2), np.nan, "float32")
    for i in range(H15):          # one 15 m row (30 lidar rows) at a time
        a = src.read(1, window=((r0 + i * 30, r0 + (i + 1) * 30), (c0, c0 + W15 * 30))).astype("float64")
        v = (a != nod) & np.isfinite(a) & (a > -1000)
        a = np.where(v, a, 0.0)
        S5[i * 3:(i + 1) * 3] = a.reshape(3, 10, W15 * 3, 10).sum((1, 3)); N5[i * 3:(i + 1) * 3] = v.reshape(3, 10, W15 * 3, 10).sum((1, 3))
    for i in range(0, H2, 250):   # 2 m grid: 4 x 4 mean, >= 12 of 16 cells valid
        h = min(250, H2 - i)
        a = src.read(1, window=((r0 + i * 4, r0 + (i + h) * 4), (c0, c0 + W2 * 4))).astype("float64")
        v = (a != nod) & (a > -1000)
        s = np.where(v, a, 0).reshape(h, 4, W2, 4).sum((1, 3)); n = v.reshape(h, 4, W2, 4).sum((1, 3))
        z2[i:i + h] = np.where(n >= 12, s / np.maximum(n, 1), np.nan)

S15 = S5.reshape(H15, 3, W15, 3).sum((1, 3)); N15 = N5.reshape(H15, 3, W15, 3).sum((1, 3))
H30, W30 = H15 // 2, W15 // 2
S30 = S15[:H30 * 2, :W30 * 2].reshape(H30, 2, W30, 2).sum((1, 3)); N30 = N15[:H30 * 2, :W30 * 2].reshape(H30, 2, W30, 2).sum((1, 3))
for S, N, npx, res in ((S5, N5, 100, 5), (S15, N15, 900, 15), (S30, N30, 3600, 30)):
    write(d / f"ref{res}.tif", [np.where(N > 0, S / np.maximum(N, 1), np.nan), N / npx], res, ("dtm", "dtm_frac"))
write(d / "ref2.tif", [z2], 2, ("dtm",))
