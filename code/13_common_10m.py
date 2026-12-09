"""Step 13 - all DEMs on a common 10 m grid (EEA-10's native resolution), judged against the lidar averaged to 10 m
(after 10 and 12).

Grids (per site; 10 m nests in the 30 m-snapped boxes):
  lidar 10 m = exact 2 x 2 mean of the 5 m lidar (dtm, frac, dsm where present)
  EEA-10     = native 10 m tiles reprojected (GDAL 'average', ~1:1), with EEA-10 @15's offset and shift from 10
  GEM-15     = bilinear from its 15 m grid (debiased); FABDEM, GLO-30 = bilinear from their 30 m grids (debiased)
  land cover, masks, stable ground: the 15 m cell containing the 10 m centre.
Interpolation adds no information, so a coarser DEM is judged on what it really carries at 10 m.
Measures as in 11 (E, S, K, G) and, at Uxue, the share of the true riser step kept (transects and windows of 12).
CIs: 2 km block bootstrap, 1000 draws, paired across DEMs.
Outputs (results/<version>/): metrics_10m.csv, metric_diffs_10m.csv, ES_Uxue/risers_true_step_10m.csv
python 13_common_10m.py
"""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import importlib
import json
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
from scipy import ndimage as ndi
import common as C
from config import OUT, GRIDS, EEA10, SITE_LIST, SLOPE_EDGES, SLOPE_LABELS

R12 = importlib.import_module("12_risers")
BLOCK, NDRAW = 2000, 1000
rng = np.random.default_rng(21)
DEM = {"GEM-15": "gem10", "EEA-10": "eea10", "FABDEM": "fab10", "GLO-30": "glo10"}


def up_bilinear(a, f, shape):
    """Bilinear interpolation of a grid with cell size f x 10 m onto the 10 m grid (cell centres)."""
    H, W = shape
    r = (np.arange(H) + 0.5) / f - 0.5; c = (np.arange(W) + 0.5) / f - 0.5
    rr, cc = np.meshgrid(r, c, indexing="ij")
    ok = np.isfinite(a)
    v = ndi.map_coordinates(np.where(ok, a, 0.0), [rr, cc], order=1, mode="nearest")
    w = ndi.map_coordinates(ok.astype(float), [rr, cc], order=1, mode="nearest")
    return np.where(w > 0.99, v / np.maximum(w, 1e-9), np.nan)


def up_nearest(a, f, shape):
    H, W = shape
    ri = np.minimum(((np.arange(H) + 0.5) / f).astype(int), a.shape[0] - 1)
    ci = np.minimum(((np.arange(W) + 0.5) / f).astype(int), a.shape[1] - 1)
    return a[np.ix_(ri, ci)]


def build(site):
    m = C.site_meta(site); xmin, ymin, xmax, ymax = m["bbox"]
    A = np.load(OUT / site / "prep.npz"); P = json.loads((OUT / site / "prep.json").read_text())
    b5 = C.read(GRIDS / site / "ref5.tif")[0]
    H, W = int(round((ymax - ymin) / 10)), int(round((xmax - xmin) / 10))
    G = {"ref10": C.block_mean(b5[0], 2)[:H, :W], "frac10": C.block_mean(b5[1], 2)[:H, :W]}
    if b5.shape[0] >= 3:
        G["ref_dsm10"] = C.block_mean(b5[2], 2)[:H, :W]
    shape = G["ref10"].shape
    with rasterio.open(EEA10 / site / "eea10_dem.tif") as s:
        z = s.read(1).astype("float32"); z[z == s.nodata] = np.nan
        o = np.full(shape, np.nan, "float32")
        reproject(z, o, src_transform=s.transform, src_crs=s.crs, src_nodata=np.nan, dst_transform=from_origin(xmin, ymax, 10, 10),
                  dst_crs=m["crs"], dst_nodata=np.nan, resampling=Resampling.average)
    e = P["dem"]["EEA10@15"]
    o = o.astype("float64")
    if e.get("shift_applied"):          # the shift found on the 15 m grid, in 10 m pixels
        o = C.apply_shift(o, e["coreg"]["dx"] * 1.5, e["coreg"]["dy"] * 1.5)
    G["raw_eea10"] = o; G["eea10"] = o - e["offset"]
    G["gem10"] = up_bilinear(A["gem15d"], 1.5, shape); G["raw_gem_dsm10"] = up_bilinear(A["raw_gem_dsm15"], 1.5, shape)
    G["fab10"] = up_bilinear(A["fab30d"], 3, shape); G["glo10"] = up_bilinear(A["glo30d"], 3, shape)
    G["raw_glo10"] = up_bilinear(A["raw_glo30d"], 3, shape)
    G["wc10"] = up_nearest(A["wc15"], 1.5, shape)
    G["mask10"] = up_nearest(A["mask15"], 1.5, shape) & (G["frac10"] > 0.95) & np.isfinite(G["ref10"])
    if "mask_dsm15" in A:
        G["mask_dsm10"] = up_nearest(A["mask_dsm15"], 1.5, shape) & (G["frac10"] > 0.95)
    G["stable10"] = up_nearest(A["stable15"], 1.5, shape)
    G["slope_ref10"] = C.slope_deg(G["ref10"], 10)
    return G


def metrics(site, G):
    bid = C.block_ids(G["ref10"].shape, 10, BLOCK); blocks = np.unique(bid[G["mask10"]])
    Wd = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)), size=NDRAW).astype(np.float32)
    wc, st, mk = G["wc10"], G["stable10"], G["mask10"]
    rows, diffs = [], []

    def run(measure, cls, errs, masks):
        r, d = C.run_set(site, measure, cls, errs, masks, {k: bid for k in errs}, blocks, Wd, dict(grid="10 m"))
        rows.extend(r); diffs.extend(d)

    elev = {f"{d} @10": G[k] - G["ref10"] for d, k in DEM.items()}
    CLS = {"stable ground": st, "crop": wc == 40, "grass": wc == 30, "tree": wc == 10,
           "open land (crop+grass)": np.isin(wc, [30, 40]), "all land": np.ones_like(st, bool)}
    for cls, cm in CLS.items():
        run("E elevation vs lidar DTM", cls, elev, {k: mk & cm for k in elev})
    sl = G["slope_ref10"]
    for i, lab in enumerate(SLOPE_LABELS):
        cm = np.isin(wc, [30, 40]) & (sl >= SLOPE_EDGES[i]) & (sl < SLOPE_EDGES[i + 1])
        run("K elevation by slope class, open land", lab, elev, {k: mk & cm for k in elev})
    if "ref_dsm10" in G and "mask_dsm10" in G:
        errs = {}
        for d, k in (("GEM-15", "raw_gem_dsm10"), ("EEA-10", "raw_eea10"), ("GLO-30", "raw_glo10")):
            off = float(np.nanmedian((G[k] - G["ref_dsm10"])[st & np.isfinite(G[k]) & np.isfinite(G["ref_dsm10"])]))
            errs[f"{d} @10"] = G[k] - off - G["ref_dsm10"]
        for cls, cm in (("all land", np.ones_like(st, bool)), ("crop", wc == 40), ("grass", wc == 30), ("tree", wc == 10), ("built", wc == 50)):
            run("S surface vs lidar DSM", cls, errs, {k: G["mask_dsm10"] & cm for k in errs})
    interior = ndi.binary_erosion(mk, iterations=1) & np.isin(wc, [30, 40])
    errs = {f"{d} @10": C.slope_deg(G[k], 10) - sl for d, k in DEM.items()}
    run("G slope vs lidar slope (deg)", "open land (crop+grass)", errs, {k: interior for k in errs})
    for i, lab in enumerate(SLOPE_LABELS):
        cm = interior & (sl >= SLOPE_EDGES[i]) & (sl < SLOPE_EDGES[i + 1])
        run("G slope error by slope class (deg)", lab, errs, {k: cm for k in errs})
    return rows, diffs


def uxue_risers(G):
    """Share of the true 0.5 m riser step kept on the 10 m grid (same transects and windows as 12)."""
    xmin, ymin, xmax, ymax = C.site_meta("ES_Uxue")["bbox"]
    R = pd.read_csv(OUT / "ES_Uxue" / "risers_transects.csv"); R = R[R.riser].reset_index(drop=True)
    d = np.arange(-R12.HALF, R12.HALF + 1e-9, R12.STEP_D)
    samp = lambda a, xs, ys: ndi.map_coordinates(a, [(ymax - ys) / 10 - 0.5, (xs - xmin) / 10 - 0.5], order=1, mode="constant", cval=np.nan)
    arrs = {"lidar 10 m": G["ref10"], **{f"{k} @10": G[v] for k, v in DEM.items()}}
    for i, r in R.iterrows():
        xs, ys = r.x + d * r.nx, r.y + d * r.ny
        for nm, a in arrs.items():
            R.loc[i, f"step_{nm}"] = R12.joint_step(d, samp(a, xs, ys), r.window)[0]
    out = R12.share_true_step(R, list(arrs), seed=4)
    out.to_csv(OUT / "ES_Uxue" / "risers_true_step_10m.csv", index=False)
    print(out.round(3).to_string(index=False))


def main():
    rows, diffs = [], []
    for s in SITE_LIST:
        G = build(s)
        r, d = metrics(s, G); rows += r; diffs += d
        if s == "ES_Uxue":
            uxue_risers(G)
        print(s, "done", flush=True)
    M = pd.DataFrame(rows); M.to_csv(OUT / "metrics_10m.csv", index=False)
    pd.DataFrame(diffs).to_csv(OUT / "metric_diffs_10m.csv", index=False)
    pd.set_option("display.width", 250)
    t = M[(M.measure == "E elevation vs lidar DTM") & (M.cls == "open land (crop+grass)")]
    print(t.pivot(index="dem", columns="site", values="nmad").round(2))


if __name__ == "__main__":
    main()
