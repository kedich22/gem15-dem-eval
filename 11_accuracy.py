"""Step 11 - accuracy against the lidar on each DEM's own grid, with spatial block bootstrap 95 % CIs (after 10).

Relative accuracy: every DEM after the stable-ground offset of 10; the removed offsets are in offsets.csv.
Measures (per site x DEM x land-cover class):
  E  elevation vs lidar DTM : median error, NMAD (1.4826 x median absolute deviation), LE90 (90th percentile of |error|)
  S  surface vs lidar DSM   : the same for the surface models (GEM-15 dsm, EEA-10, GLO-30), each debiased on stable
                              ground against the lidar DSM; no lidar DSM at Uxue
  K  elevation by lidar slope class, open land (WorldCover crop + grass)
  G  slope vs lidar slope on the same grid, open land, interior cells (deg); also by slope class
Grids: GEM-15 and EEA-10 at 15 m ("@15"); GEM-15, EEA-10, FABDEM, GLO-30 at 30 m ("@30").
Bootstrap: the site is cut into 2 x 2 km blocks (errors are correlated beyond 1 km); 1000 draws resample blocks with
replacement, every DEM on the same draw (paired CIs for differences). Sensitivity: 1 km blocks for open-land elevation.
Outputs (results/<version>/): metrics.csv, metric_diffs.csv, offsets.csv, block_sensitivity.csv
python 11_accuracy.py
"""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import json
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
import common as C
from config import OUT, SITE_LIST, SLOPE_EDGES, SLOPE_LABELS

NDRAW, SEED = 1000, 11
DEM15 = {"GEM-15": "gem15d", "EEA-10": "eea15d"}
DEM30 = {"GEM-15": "gem30d", "EEA-10": "eea30d", "FABDEM": "fab30d", "GLO-30": "glo30d"}
DSM15 = {"GEM-15": "raw_gem_dsm15", "EEA-10": "raw_eea15d"}
DSM30 = {"GEM-15": "raw_gem_dsm30", "EEA-10": "raw_eea30d", "GLO-30": "raw_glo30d"}
OPEN = "open land (crop+grass)"


def main():
    rng = np.random.default_rng(SEED)
    rows, diffs, offs, sens = [], [], [], []
    for s in SITE_LIST:
        A = np.load(OUT / s / "prep.npz"); P = json.loads((OUT / s / "prep.json").read_text())
        H30, W30 = A["ref30"].shape
        for k, v in P["dem"].items():
            offs.append(dict(site=s, dem=k, offset_removed_m=v["offset"], n_stable_px15=P["n_stable15"],
                             stable_source=P["stable_source"], shift_applied=v.get("shift_applied", False)))
        st15 = A["stable15"]; st30 = C.block_mean(st15.astype(float), 2)[:H30, :W30] > 0.99
        for block in (2000, 1000):          # 2 km = main CIs, 1 km = sensitivity
            b15 = C.block_ids(A["ref15"].shape, 15, block); b30 = C.block_ids(A["ref30"].shape, 30, block)
            blocks = np.unique(b30[A["mask30"]])
            # multinomial block resampling, shared by every DEM and measure of this site
            Wd = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)), size=NDRAW).astype(np.float32)
            g = {"15": (b15, A["mask15"], A["wc15"], st15), "30": (b30, A["mask30"], A["wc30"], st30)}

            def elev_set(cls_fn, cls, measure="E elevation vs lidar DTM"):
                errs, masks, bids = {}, {}, {}
                for dems, gr in ((DEM15, "15"), (DEM30, "30")):
                    bid, mk, wc, st = g[gr]
                    for d, key in dems.items():
                        nm = f"{d} @{gr}"
                        errs[nm] = A[key] - A[f"ref{gr}"]
                        masks[nm] = mk & cls_fn(wc, st, gr); bids[nm] = bid
                return C.run_set(s, measure, cls, errs, masks, bids, blocks, Wd)

            CLS = {"stable ground": lambda wc, st, gr: st, "crop": lambda wc, st, gr: wc == 40,
                   "grass": lambda wc, st, gr: wc == 30, "tree": lambda wc, st, gr: wc == 10,
                   OPEN: lambda wc, st, gr: np.isin(wc, [30, 40]), "all land": lambda wc, st, gr: np.ones_like(st, bool)}
            if block == 1000:
                r, _ = elev_set(CLS[OPEN], OPEN)
                sens += [dict(x, block_m=1000) for x in r]
                continue
            for cls, fn in CLS.items():
                r, d = elev_set(fn, cls); rows += r; diffs += d
                if cls == OPEN:
                    sens += [dict(x, block_m=2000) for x in r]
            for i, lab in enumerate(SLOPE_LABELS):      # K: elevation by lidar slope class, open land
                fn = lambda wc, st, gr, i=i: (np.isin(wc, [30, 40]) & (A[f"slope_ref{gr}"] >= SLOPE_EDGES[i])
                                              & (A[f"slope_ref{gr}"] < SLOPE_EDGES[i + 1]))
                r, d = elev_set(fn, lab, measure="K elevation by slope class, open land"); rows += r; diffs += d
            if "ref_dsm15" in A:                         # S: surface vs lidar DSM
                for cls, cfn in (("all land", lambda wc: np.ones_like(wc, bool)), ("crop", lambda wc: wc == 40),
                                 ("grass", lambda wc: wc == 30), ("tree", lambda wc: wc == 10), ("built", lambda wc: wc == 50)):
                    errs, masks, bids = {}, {}, {}
                    for dems, gr in ((DSM15, "15"), (DSM30, "30")):
                        bid, mk, wc, st = g[gr]
                        for d, key in dems.items():
                            z, ref = A[key], A[f"ref_dsm{gr}"]
                            stg = st15 if gr == "15" else st30
                            off = float(np.nanmedian((z - ref)[stg & np.isfinite(z) & np.isfinite(ref)]))
                            nm = f"{d} @{gr}"
                            errs[nm] = z - off - ref; masks[nm] = A[f"mask_dsm{gr}"] & cfn(wc); bids[nm] = bid
                    r, d = C.run_set(s, "S surface vs lidar DSM", cls, errs, masks, bids, blocks, Wd); rows += r; diffs += d
            errs, masks, bids, sl_ref = {}, {}, {}, {}  # G: slope vs lidar slope, open land, interior cells
            for dems, gr in ((DEM15, "15"), (DEM30, "30")):
                bid, mk, wc, st = g[gr]; res = int(gr)
                sr = C.slope_deg(A[f"ref{gr}"], res)
                interior = ndi.binary_erosion(mk, iterations=1)
                for d, key in dems.items():
                    nm = f"{d} @{gr}"
                    errs[nm] = C.slope_deg(A[key], res) - sr; masks[nm] = interior & np.isin(wc, [30, 40])
                    bids[nm] = bid; sl_ref[nm] = sr
            r, d = C.run_set(s, "G slope vs lidar slope (deg)", OPEN, errs, masks, bids, blocks, Wd); rows += r; diffs += d
            for i, lab in enumerate(SLOPE_LABELS):
                mk2 = {k: masks[k] & (sl_ref[k] >= SLOPE_EDGES[i]) & (sl_ref[k] < SLOPE_EDGES[i + 1]) for k in masks}
                r, d = C.run_set(s, "G slope error by slope class (deg)", lab, errs, mk2, bids, blocks, Wd); rows += r; diffs += d
        print(s, "done", flush=True)
    M = pd.DataFrame(rows)
    M.to_csv(OUT / "metrics.csv", index=False); pd.DataFrame(diffs).to_csv(OUT / "metric_diffs.csv", index=False)
    pd.DataFrame(offs).to_csv(OUT / "offsets.csv", index=False)
    pd.DataFrame(sens).to_csv(OUT / "block_sensitivity.csv", index=False)
    pd.set_option("display.width", 250)
    m = M[(M.cls == OPEN) & (M.measure == "E elevation vs lidar DTM")]
    print(m.pivot(index="dem", columns="site", values="nmad").round(2))


if __name__ == "__main__":
    main()
