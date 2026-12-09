"""Step 14 - is GEM-15's bare-earth step (DSM - DTM, "height removed") real on farmland? Parcel test (after 10).

GEM-15 ships a surface (DSM) and a bare-earth terrain model (DTM). On a field, DSM - DTM is the height GEM-15 says it
removed (crop). If that height is real, fields where more is removed than on their neighbours should have a higher DSM
(relative to the true ground) and an unchanged DTM; if it is spurious, the DSM is on the ground and the DTM is pushed
below it.
Per parcel (2023 parcels, interior = 15 m inward buffer, >= 4 valid 15 m cells, parcel >= 0.5 ha):
  removal = median(GEM dsm - GEM dtm),  e_dsm = median(GEM dsm - lidar),  e_dtm = median(GEM dtm - lidar DTM)
  lidar for e_dsm: the lidar DSM (NL, BE; flown leaf-off / outside the main crop season), the lidar DTM at Uxue (no DSM)
Parcels: NL BRP and BE AGPA / SIGEC arable + grassland ("Bouwland", "Grasland"); Uxue SIGPAC arable land (TA).
Local anomalies: each parcel minus the median of the parcels within 500 m (self excluded, >= 3 neighbours) - this
removes GEM-15's km-scale error and the datum.
Test: OLS slope of the e_dsm anomaly and of the e_dtm anomaly on the removal anomaly.
  real removal: DSM ~ +1, DTM ~ 0;   spurious removal: DSM ~ 0, DTM ~ -1.
95 % CIs from a 1 km spatial block bootstrap of parcel centroids (2000 draws); Theil-Sen slopes and a subset without
large anomalies (|e_dsm anomaly| and |removal anomaly| < 1.5 m) as robustness checks.
Caveat (v1.1): GEM-15 v1.1's DSM is recomputed from its DTM, so the two are not independent there.
Outputs (results/<version>/): bare_earth_test.csv, <site>/parcels_2023.csv
python 14_bare_earth_test.py
"""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
import pandas as pd
import geopandas as gpd
from rasterio import features
from rasterio.transform import from_origin
from scipy import stats as ss
import common as C
from config import OUT, GRIDS, SITE_LIST

NB, BLOCK = 2000, 1000.0
SIGPAC_ARABLE = ["TA"]


def anomalies(pp, by=None):
    out = []
    for _, g in (pp.groupby(by) if by else [(None, pp)]):
        g = g.copy(); xy = g[["cx", "cy"]].values
        dm = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
        nb = (dm <= 500) & (dm > 0)
        for col in ("removal", "e_dsm", "e_dtm"):
            v = g[col].values
            g[col + "_anom"] = [v[i] - np.median(v[nb[i]]) if nb[i].sum() >= 3 else np.nan for i in range(len(g))]
        out.append(g)
    return pd.concat(out)


def parcel_table(site):
    A = np.load(OUT / site / "prep.npz"); xmin, ymin, xmax, ymax = C.site_meta(site)["bbox"]
    if site == "ES_Uxue":
        P = gpd.read_file(GRIDS / site / "sigpac.gpkg")
        P = P[P.area >= 5000].reset_index(drop=True)
        P["group"] = np.where(P.use.isin(SIGPAC_ARABLE), "arable", "other")
        ref_surface = A["ref15"]
    else:
        P = gpd.read_file(GRIDS / site / "parcels_2023.gpkg")
        P = P[P.category.isin(["Bouwland", "Grasland"])].reset_index(drop=True)
        P["group"] = "arable + grass"
        ref_surface = A["ref_dsm15"]
    lab = features.rasterize(((g, i + 1) for i, g in enumerate(P.geometry.buffer(-15)) if not g.is_empty),
                             out_shape=A["ref15"].shape, transform=from_origin(xmin, ymax, 15, 15), fill=0, dtype="int32")
    rem = A["gem_dsm"] - A["gem15d"]; e_dsm = A["gem_dsm"] - ref_surface; e_dtm = A["gem15d"] - A["ref15"]
    ok = A["mask15"] & np.isfinite(rem) & np.isfinite(e_dsm) & np.isfinite(e_dtm)
    lab = np.where(ok, lab, 0); idx = np.flatnonzero(lab)
    df = pd.DataFrame(dict(pid=lab.ravel()[idx] - 1, removal=rem.ravel()[idx], e_dsm=e_dsm.ravel()[idx], e_dtm=e_dtm.ravel()[idx]))
    pp = df.groupby("pid").agg(n_px=("removal", "size"), removal=("removal", "median"), e_dsm=("e_dsm", "median"),
                               e_dtm=("e_dtm", "median")).reset_index()
    pp = pp[pp.n_px >= 4].reset_index(drop=True)
    pp["group"] = P.group.values[pp.pid]
    if "gewas" in P:
        pp["crop"] = P.gewas.values[pp.pid]
    else:
        pp["use"] = P.use.values[pp.pid]
    c = P.geometry.centroid; pp["cx"] = c.x.values[pp.pid]; pp["cy"] = c.y.values[pp.pid]
    pp = anomalies(pp, by="group" if site == "ES_Uxue" else None)
    pp["block"] = np.floor(pp.cx / BLOCK).astype(int).astype(str) + "_" + np.floor(pp.cy / BLOCK).astype(int).astype(str)
    pp.to_csv(OUT / site / "parcels_2023.csv", index=False)
    if site == "ES_Uxue":
        pp = pp[pp.group == "arable"]
    return pp.dropna(subset=["removal_anom", "e_dsm_anom", "e_dtm_anom"]).reset_index(drop=True)


def block_ci(g, stat, rng):
    groups = [np.asarray(v) for _, v in sorted(g.groupby("block").indices.items())]
    draws = [stat(g.iloc[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])]) for _ in range(NB)]
    return np.nanpercentile(draws, [2.5, 97.5])


def main():
    rows = []
    for k, site in enumerate(SITE_LIST):
        rng = np.random.default_rng(70 + k)
        g = parcel_table(site)
        for subset, h in (("all parcels", g),
                          ("|anomalies| < 1.5 m", g[(g.e_dsm_anom.abs() < 1.5) & (g.removal_anom.abs() < 1.5)].reset_index(drop=True))):
            for y, what in (("e_dsm_anom", "DSM"), ("e_dtm_anom", "DTM")):
                f = lambda x, y=y: np.polyfit(x.removal_anom.values, x[y].values, 1)[0]
                lo, hi = block_ci(h, f, rng) if subset == "all parcels" else (np.nan, np.nan)
                rows.append(dict(site=site, parcels="SIGPAC arable" if site == "ES_Uxue" else "2023 arable + grassland",
                                 subset=subset, what=what, n_parcels=len(h), n_blocks=h.block.nunique(), slope=f(h),
                                 blockci_lo=lo, blockci_hi=hi, theilsen=ss.theilslopes(h[y].values, h.removal_anom.values)[0],
                                 median_removal_m=float(np.median(h.removal))))
        print(site, "parcels", len(g), flush=True)
    R = pd.DataFrame(rows); R.to_csv(OUT / "bare_earth_test.csv", index=False)
    pd.set_option("display.width", 250)
    print(R[R.subset == "all parcels"].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
