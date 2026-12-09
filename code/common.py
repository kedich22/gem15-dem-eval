"""Shared helpers: loading a site's aligned grids, masks, debiasing, co-registration, slope, and the block bootstrap."""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import json
import numpy as np
import rasterio
from scipy import ndimage as ndi
from config import GRIDS, gem_path, UNRELIABLE


# ----------------------------------------------------------------------------- io
def read(path):
    with rasterio.open(path) as r:
        a = r.read().astype("float64")
        a[~np.isfinite(a) | (a < -1000)] = np.nan
        return a, r.transform, r.crs


def block_mean(a, f):
    """Exact f x f block mean (NaN-aware, needs >= half of the cells valid)."""
    H, W = a.shape[0] // f, a.shape[1] // f
    b = a[:H * f, :W * f].reshape(H, f, W, f)
    n = np.isfinite(b).sum((1, 3))
    with np.errstate(invalid="ignore"):
        m = np.nanmean(b, (1, 3)) if n.any() else np.full((H, W), np.nan)
    return np.where(n >= (f * f) / 2, m, np.nan)


def site_meta(name):
    return json.loads((GRIDS / name / "site.json").read_text())


def load_site(name):
    d = GRIDS / name
    meta = site_meta(name)
    S = dict(name=name, meta=meta, crs=meta["crs"], bbox=meta["bbox"])
    g, t15, _ = read(gem_path(name))
    keys = ["dsm", "dsm_std", "dsm_p5", "dsm_p50", "dsm_p95", "dtm"]
    S["gem"] = {k: g[i] for i, k in enumerate(keys)}
    r15, _, _ = read(d / "ref15.tif"); r30, t30, _ = read(d / "ref30.tif"); r5, t5, _ = read(d / "ref5.tif")
    S["t15"], S["t30"], S["t5"] = t15, t30, t5
    S["ref15"], S["frac15"] = r15[0], r15[1]
    S["ref30"], S["frac30"] = r30[0], r30[1]
    S["ref5"], S["frac5"] = r5[0], r5[1]
    S["ref_dsm15"] = r15[2] if r15.shape[0] > 2 else None     # no lidar DSM at Uxue
    S["ref_dsm30"] = r30[2] if r30.shape[0] > 2 else None
    S["hiobj15"] = r15[3] if r15.shape[0] > 3 else None
    S["hiobj30"] = r30[3] if r30.shape[0] > 3 else None
    S["glo30"] = read(d / "glo30.tif")[0][0]
    S["fab30"] = read(d / "fabdem.tif")[0][0]
    S["eea15"] = read(d / "eea10_15.tif")[0][0]
    S["eea30"] = read(d / "eea10_30.tif")[0][0]
    S["wc15"] = read(d / "wc15.tif")[0][0]
    S["wc30"] = read(d / "wc30.tif")[0][0]
    H30, W30 = S["ref30"].shape
    S["gem30"] = block_mean(S["gem"]["dtm"], 2)[:H30, :W30]      # GEM-15 on the 30 m grid: exact 2 x 2 mean
    return S


# ------------------------------------------------------------------- derivatives
def slope_deg(z, res):
    """Slope (deg) from Zevenbergen & Thorne (1987) first derivatives on a 3 x 3 window."""
    zp = np.pad(z, 1, mode="edge")
    p = (zp[1:-1, 2:] - zp[1:-1, :-2]) / (2 * res)
    q = (zp[:-2, 1:-1] - zp[2:, 1:-1]) / (2 * res)
    return np.degrees(np.arctan(np.sqrt(p * p + q * q)))


# ------------------------------------------------------------------------- masks
def site_masks(S, res):
    """valid / water / building / stable masks on the 15 or 30 m grid."""
    ref = S[f"ref{res}"]; frac = S[f"frac{res}"]; wc = S[f"wc{res}"]; hi = S[f"hiobj{res}"]
    slope = slope_deg(ref, res)
    valid = np.isfinite(ref) & (frac > 0.95)
    water = wc == 80
    if hi is not None:   # lidar DSM available: buildings = built class with > 10 % high objects
        building = (wc == 50) & (hi > 0.10)
        stable = np.isin(wc, [50, 60]) & (slope < 2) & (hi < 0.05)
    else:                # Uxue: no lidar DSM -> drop the whole built class
        building = wc == 50
        stable = (wc == 60) & (slope < 2)
    stable &= valid & ~water
    return dict(valid=valid, water=water, building=building, stable=stable, slope=slope)


def stable_fallback(S, res, M):
    """Stable ground = flat built/bare ground; with < 200 such cells (Uxue), flat smooth crop/grass ground."""
    if M["stable"].sum() >= 200:
        return M["stable"], "built/bare, slope<2"
    ref = S[f"ref{res}"]
    rough = ndi.generic_filter(np.nan_to_num(ref), np.std, size=3)
    fb = M["valid"] & np.isin(S[f"wc{res}"], [30, 40]) & (M["slope"] < 2) & (rough < 0.3)
    return fb, "FALLBACK crop/grass, slope<2, 3x3 std<0.3 m"


def change_mask(S, offset_gem):
    """Real change since the lidar: |GEM-15 dsm - lidar dsm| > 5 m outside trees (buildings, earthworks)."""
    if S["ref_dsm15"] is None:
        return np.zeros_like(S["ref15"], bool)
    dd = (S["gem"]["dsm"] - offset_gem) - S["ref_dsm15"]
    return (np.abs(dd) > 5) & (S["wc15"] != 10)


# ---------------------------------------------------------------- debias / coreg
def nmad(x):
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if x.size else np.nan


def debias(dem, ref, stable):
    d = (dem - ref)[stable & np.isfinite(dem)]
    return float(np.median(d)), int(d.size)


def coreg_shift(dem, ref, mask, step=0.25, rng=1.0):
    """Grid search of a (dx, dy) shift in pixels minimising the RMSE of (shifted dem - ref - median)."""
    best = (np.inf, 0.0, 0.0)
    base = None
    sh = np.arange(-rng, rng + 1e-9, step)
    zf = np.where(np.isfinite(dem), dem, np.nanmean(dem))
    for dy in sh:
        for dx in sh:
            z = ndi.shift(zf, (dy, dx), order=1, mode="nearest")
            e = (z - ref)[mask]
            e = e - np.median(e)
            rm = float(np.sqrt(np.mean(e * e)))
            if dx == 0 and dy == 0:
                base = rm
            if rm < best[0]:
                best = (rm, dx, dy)
    return dict(dx=best[1], dy=best[2], rmse_best=best[0], rmse_noshift=base)


def apply_shift(dem, dx, dy):
    m = np.isfinite(dem)
    z = ndi.shift(np.where(m, dem, np.nanmean(dem)), (dy, dx), order=1, mode="nearest")
    mm = ndi.shift(m.astype(float), (dy, dx), order=1, mode="constant") > 0.99
    return np.where(mm, z, np.nan)


# ----------------------------------------------------------- spatial block bootstrap
# Quantiles come from per-block error histograms (0.005 m / 0.005 deg bins, errors clipped at +-30), so one
# bootstrap draw is one matrix product; every DEM is evaluated on the same draws (paired CIs).
W_BIN, L_MAX = 0.005, 30.0
EDGES = np.arange(-L_MAX, L_MAX + W_BIN / 2, W_BIN); NBIN = len(EDGES) - 1; Z0 = NBIN // 2      # bin Z0 starts at 0


def block_ids(shape, res, block):
    r, c = np.indices(shape)
    return (r * res // block) * 1000 + (c * res // block)


def block_hist(err, mask, bid, blocks):
    """(n_blocks x NBIN) histogram of err inside mask, rows ordered as `blocks`."""
    ok = mask & np.isfinite(err)
    e = np.clip(err[ok], -L_MAX + 1e-9, L_MAX - 1e-9)
    b = np.searchsorted(blocks, bid[ok]); keep = (b < len(blocks)) & (blocks[np.minimum(b, len(blocks) - 1)] == bid[ok])
    k = np.floor((e[keep] + L_MAX) / W_BIN).astype(np.int64)
    return np.bincount(b[keep] * NBIN + k, minlength=len(blocks) * NBIN).reshape(len(blocks), NBIN).astype(np.float32)


def stats_from_hist(Hd):
    """Hd: (n x NBIN) summed histograms -> dict of arrays (n,): n_px, median, nmad (1.4826 MAD), le90 (90th pct |e|)."""
    cdf = np.cumsum(Hd, axis=1, dtype=np.float64); N = cdf[:, -1]
    out = dict(n_px=N, median=np.full(len(N), np.nan), nmad=np.full(len(N), np.nan), le90=np.full(len(N), np.nan))
    j = np.arange(NBIN)
    for i in range(len(N)):
        if N[i] < 50:
            continue
        c = cdf[i]
        k = int(np.searchsorted(c, N[i] / 2))
        out["median"][i] = EDGES[k] + W_BIN / 2
        hi = c[np.minimum(k + j, NBIN - 1)]; lo = np.where(k - j - 1 >= 0, c[np.maximum(k - j - 1, 0)], 0.0)
        t = int(np.argmax(hi - lo >= N[i] / 2)); out["nmad"][i] = 1.4826 * (t + 0.5) * W_BIN
        hi = c[np.minimum(Z0 + j, NBIN - 1)]; lo = np.where(Z0 - j - 1 >= 0, c[np.maximum(Z0 - j - 1, 0)], 0.0)
        t = int(np.argmax(hi - lo >= 0.9 * N[i])); out["le90"][i] = (t + 1) * W_BIN
    return out


def run_set(site, measure, cls, errs, masks, bids, blocks, Wd, extra=None):
    """errs / masks / bids: dict dem -> array. Wd: (n_draws x n_blocks) block weights.
    Returns metric rows (value + 95 % CI) and paired difference rows for every pair of DEMs."""
    rows, diffs, draws = [], [], {}
    for dem, e in errs.items():
        H = block_hist(e, masks[dem], bids[dem], blocks)
        full = stats_from_hist(H.sum(0, keepdims=True))
        bs = stats_from_hist(Wd @ H)
        draws[dem] = bs
        r = dict(site=site, measure=measure, cls=cls, dem=dem, n_px=int(full["n_px"][0]),
                 n_blocks=int((H.sum(1) > 0).sum()), less_reliable=site in UNRELIABLE, **(extra or {}))
        for m in ("median", "nmad", "le90"):
            r[m] = float(full[m][0])
            r[m + "_lo"], r[m + "_hi"] = np.nanpercentile(bs[m], [2.5, 97.5]) if np.isfinite(bs[m]).any() else (np.nan, np.nan)
        rows.append(r)
    for a in draws:
        for b in draws:
            if a >= b:
                continue
            for m in ("nmad", "le90", "median"):
                dd = draws[a][m] - draws[b][m]
                if not np.isfinite(dd).any():
                    continue
                lo, hi = np.nanpercentile(dd, [2.5, 97.5])
                diffs.append(dict(site=site, measure=measure, cls=cls, metric=m, dem_a=a, dem_b=b,
                                  diff_a_minus_b=float(np.nanmedian(dd)), lo=lo, hi=hi,
                                  significant=bool(lo > 0 or hi < 0), **(extra or {})))
    return rows, diffs
