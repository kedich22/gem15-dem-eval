"""Step 12 - terrace risers at Uxue: how much of the real step does each DEM keep? (after 10)

Input: manually mapped terrace risers (lines) at Uxue; lines >= 20 m are used.
Transects: one every ~100 m along each line (>= 1 per line), perpendicular to it, oriented downslope with the 2 m lidar,
profile +-40 m sampled every 0.5 m; transects within 60 m of the box edge are skipped.
Window: +-w with w = min(20 m, half the distance to the nearest other mapped line along the transect, up- or downslope);
w < 6 m is dropped (risers too dense to separate).
Step: least-squares fit z = a + b*d + s*[d > 0] on 2 m <= |d| <= w (the riser face itself is skipped); step = -s, so a
positive step is a drop downslope. Fitting slope and step together keeps hillside curvature out of the step.
Riser = lidar 0.5 m step >= 0.5 m with a clean fit (|step| / RMS residual >= 2).
Share of the true step kept = DEM step / lidar 0.5 m step; per subset (all risers; risers >= 30 m apart, i.e. w >= 15 m)
the median with a 2 km block bootstrap 95 % CI (1000 draws). "lidar 15 m / 30 m" = the lidar averaged to that grid:
the best any DEM of that resolution could do.
Outputs (results/<version>/ES_Uxue/): risers_transects.csv (+ .gpkg), risers_true_step.csv
python 12_risers.py
"""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from shapely.geometry import LineString
from scipy import ndimage as ndi
from config import GRIDS, OUT, UXUE_DTM, UXUE_LINES, SITES

SITE = "ES_Uxue"; od = OUT / SITE
xmin, ymin, xmax, ymax = SITES[SITE]["bbox"]
HALF, STEP_D, EVERY = 40.0, 0.5, 100.0
WMAX, WMIN, FACE = 20.0, 6.0, 2.0
DEMS = {  # name: (array in prep.npz, res); None = the 0.5 m lidar itself
    "lidar 0.5 m": None, "lidar 15 m": ("ref15", 15), "lidar 30 m": ("ref30", 30),
    "GEM-15 @15": ("gem15d", 15), "EEA-10 @15": ("eea15d", 15),
    "GEM-15 @30": ("gem30d", 30), "EEA-10 @30": ("eea30d", 30), "FABDEM @30": ("fab30d", 30), "GLO-30 @30": ("glo30d", 30)}
SUBSETS = {"all risers": lambda T: T.riser, "risers >= 30 m apart (window >= 15 m)": lambda T: T.riser & (T.window >= 15)}


def sample(arr, res, xs, ys):
    return ndi.map_coordinates(arr, [(ymax - ys) / res - 0.5, (xs - xmin) / res - 0.5], order=1, mode="constant", cval=np.nan)


def lidar05(src, xs, ys):
    t = src.transform
    c = (xs - t.c) / t.a - 0.5; r = (t.f - ys) / -t.e - 0.5
    r0, c0 = int(np.floor(r.min())) - 2, int(np.floor(c.min())) - 2
    a = src.read(1, window=((r0, int(np.ceil(r.max())) + 3), (c0, int(np.ceil(c.max())) + 3)),
                 boundless=True, fill_value=src.nodata).astype("float64")
    a[(a == src.nodata) | (a < -1000)] = np.nan
    return ndi.map_coordinates(a, [r - r0, c - c0], order=1, mode="constant", cval=np.nan)


def joint_step(d, z, w):
    sel = (np.abs(d) >= FACE) & (np.abs(d) <= w) & np.isfinite(z)
    if sel.sum() < 8 or (d[sel] > 0).sum() < 3 or (d[sel] < 0).sum() < 3:
        return np.nan, np.nan
    X = np.c_[np.ones(sel.sum()), d[sel], d[sel] > 0]
    co, *_ = np.linalg.lstsq(X, z[sel], rcond=None)
    rms = np.sqrt(np.mean((z[sel] - X @ co) ** 2))
    return -co[2], rms


def share_true_step(T, cols, seed):
    """Median share of the true 0.5 m step per subset and DEM, 2 km block bootstrap CI."""
    rng = np.random.default_rng(seed)
    T = T.assign(block2=(T.x // 2000).astype(int).astype(str) + "_" + (T.y // 2000).astype(int).astype(str))
    out = []
    for sub, fn in SUBSETS.items():
        g = T[fn(T)].reset_index(drop=True); b = g.block2.values; ub = np.unique(b)
        ix = {k: np.flatnonzero(b == k) for k in ub}
        draws = [np.concatenate([ix[k] for k in rng.choice(ub, len(ub))]) for _ in range(1000)]
        for c in cols:
            v = (g[f"step_{c}"] / g["step_lidar 0.5 m"]).values
            bs = [np.nanmedian(v[i]) for i in draws]; lo, hi = np.percentile(bs, [2.5, 97.5])
            out.append(dict(subset=sub, dem=c, share_true_median=np.nanmedian(v), lo=lo, hi=hi,
                            step_median_m=np.nanmedian(g[f"step_{c}"]), n=len(g), n_blocks=len(ub)))
    return pd.DataFrame(out)


def transects():
    A = np.load(od / "prep.npz")
    with rasterio.open(GRIDS / SITE / "ref2.tif") as r:
        z2 = r.read(1).astype("float64")
    L = gpd.read_file(UXUE_LINES).set_crs(25830, allow_override=True)   # EPSG:25830 ~ site grid 32630 (< 1 m)
    L = L[L.length >= 20].reset_index(drop=True)
    sidx = L.sindex
    d = np.arange(-HALF, HALF + 1e-9, STEP_D)
    rows, geoms = [], []
    src = rasterio.open(UXUE_DTM)
    for li, g in enumerate(L.geometry):
        n = max(1, int(round(g.length / EVERY)))
        for k in range(n):
            s = (k + 0.5) * g.length / n
            p = g.interpolate(s); a, b = g.interpolate(max(s - 3, 0)), g.interpolate(min(s + 3, g.length))
            tx, ty = b.x - a.x, b.y - a.y; nn = np.hypot(tx, ty)
            if nn == 0:
                continue
            nx, ny = -ty / nn, tx / nn
            zz = sample(z2, 2, np.array([p.x + 10 * nx, p.x - 10 * nx]), np.array([p.y + 10 * ny, p.y - 10 * ny]))
            if not np.isfinite(zz).all():
                continue
            if zz[0] > zz[1]:
                nx, ny = -nx, -ny                       # d > 0 = downslope
            if not (xmin + 60 < p.x < xmax - 60 and ymin + 60 < p.y < ymax - 60):
                continue
            ray = LineString([(p.x - HALF * nx, p.y - HALF * ny), (p.x + HALF * nx, p.y + HALF * ny)])
            up = down = HALF                            # nearest other mapped line along the transect
            for j in sidx.query(ray, predicate="intersects"):
                if j == li:
                    continue
                it = ray.intersection(L.geometry[j])
                for q in getattr(it, "geoms", [it]):
                    if q.is_empty:
                        continue
                    pos = (q.x - p.x) * nx + (q.y - p.y) * ny
                    if pos > 0.5:
                        down = min(down, pos)
                    elif pos < -0.5:
                        up = min(up, -pos)
            w = min(WMAX, 0.5 * min(up, down))
            xs, ys = p.x + d * nx, p.y + d * ny
            rec = dict(line=li, x=p.x, y=p.y, nx=nx, ny=ny, spacing_up=up, spacing_down=down, window=w)
            for nm, v in DEMS.items():
                z = lidar05(src, xs, ys) if v is None else sample(A[v[0]], v[1], xs, ys)
                st, rms = joint_step(d, z, w) if w >= WMIN else (np.nan, np.nan)
                rec[f"step_{nm}"] = st
                if nm == "lidar 0.5 m":
                    rec["clean_lidar05"] = abs(st) / max(rms, 1e-6) if np.isfinite(st) else np.nan
            rows.append(rec); geoms.append(LineString([(xs[0], ys[0]), (xs[-1], ys[-1])]))
    T = pd.DataFrame(rows)
    T["riser"] = (T["step_lidar 0.5 m"] >= 0.5) & (T.clean_lidar05 >= 2) & (T.window >= WMIN)
    T.to_csv(od / "risers_transects.csv", index=False)
    gpd.GeoDataFrame(T, geometry=geoms, crs="EPSG:32630").to_file(od / "risers_transects.gpkg")
    print(f"mapped lines >= 20 m: {len(L)}, transects {len(T)}, clean risers {T.riser.sum()}, "
          f">= 30 m apart {(T.riser & (T.window >= 15)).sum()}")
    return T


def main():
    T = transects()
    R = share_true_step(T, [c for c in DEMS if c != "lidar 0.5 m"], seed=3)
    R.to_csv(od / "risers_true_step.csv", index=False)
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
