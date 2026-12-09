"""Step 10 - put every DEM on a common footing against the lidar: masks, stable-ground debiasing, co-registration.

For each site (results/<version>/<site>/prep.npz + prep.json):
  DEMs   GEM-15 dtm @15 (native) and @30 (exact 2 x 2 mean), EEA-10 @15 and @30 (area-averaged 10 m), FABDEM @30,
         GLO-30 @30; lidar DTM area-averaged to the same grids (ref15, ref30).
  Masks  valid = lidar cover > 95 % of the cell; drop water (WorldCover), buildings (built class with > 10 % high
         objects in the lidar DSM; whole built class where there is no lidar DSM) and real change (|GEM-15 dsm -
         lidar dsm| > 5 m outside trees).
  Debias relative accuracy: each DEM minus its median offset to the lidar on STABLE GROUND (flat, < 2 deg, built/bare
         ground without high objects; at Uxue, with < 200 such cells, flat smooth crop/grass). All DEMs use the same
         15 m stable cells (30 m errors upsampled 2 x 2); GEM-15 @30 inherits GEM-15 @15's offset. This removes datum
         differences (EGM96 / EGM2008 / national heights) and any constant bias.
  Coreg  grid search of a horizontal shift (+-1 px, 0.25 px steps) on sloping (> 1 deg) non-tree land; applied only if
         > 0.25 px and it lowers the RMSE by > 1 %. (In this study GEM-15 was never shifted; EEA-10 and GLO-30 at
         Flevoland were.)
Surface models (GEM-15 dsm, EEA-10, GLO-30) are also stored without debiasing (raw_*) for the DSM-vs-DSM comparison.
python 10_prepare.py [sites]
"""
import os, sys, json
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
import common as C
from config import OUT, SITE_LIST

DEMS = {"GEM15@15": ("gem15d", 15), "GEM15@30": ("gem30d", 30), "FABDEM@30": ("fab30d", 30), "GLO30@30": ("glo30d", 30),
        "EEA10@15": ("eea15d", 15), "EEA10@30": ("eea30d", 30)}


def prepare(S, od):
    P = dict(site=S["name"]); arr = {}
    M = {r: C.site_masks(S, r) for r in (15, 30)}
    st15, src15 = C.stable_fallback(S, 15, M[15])
    P["stable_source"] = src15; P["n_stable15"] = int(st15.sum())
    H15, W15 = S["ref15"].shape
    H30, W30 = S["ref30"].shape

    def up2(a):                     # 30 m grid -> 15 m grid (2 x 2 copies), padded with NaN if the 15 m grid is odd
        b = np.repeat(np.repeat(a, 2, 0), 2, 1)
        b = np.pad(b, ((0, max(H15 - b.shape[0], 0)), (0, max(W15 - b.shape[1], 0))), constant_values=np.nan)
        return b[:H15, :W15]

    def offset(z, r):
        if r == 15:
            return C.debias(z, S["ref15"], st15)
        d15 = up2(z - S["ref30"])[st15]; d15 = d15[np.isfinite(d15)]
        return float(np.median(d15)), int(d15.size)

    raw = {"GEM15@15": (S["gem"]["dtm"], 15), "GEM15@30": (S["gem30"], 30), "FABDEM@30": (S["fab30"], 30),
           "GLO30@30": (S["glo30"], 30), "EEA10@15": (S["eea15"], 15), "EEA10@30": (S["eea30"], 30)}
    P["dem"] = {}
    for k in DEMS:
        z, r = raw[k]                                   # read here: a GEM-15 shift updates raw["GEM15@30"]
        ref = S[f"ref{r}"]
        good = M[r]["valid"] & ~M[r]["water"] & ~M[r]["building"]
        off, n = offset(z, r)
        if k == "GEM15@30":
            off = P["dem"]["GEM15@15"]["offset"]
        info = dict(raw_bias_mean_all=float(np.nanmean((z - ref)[good])), offset=off, n_stable=n)
        if k != "GEM15@30":                             # GEM15@30 inherits GEM15@15's shift
            cm = good & (S[f"wc{r}"] != 10) & (M[r]["slope"] > 1) & np.isfinite(z)
            sh = C.coreg_shift(z - off, ref, cm)
            apply = max(abs(sh["dx"]), abs(sh["dy"])) > 0.25 and sh["rmse_best"] < 0.99 * sh["rmse_noshift"]
            info.update(coreg=sh, shift_applied=bool(apply))
            if apply:
                z = C.apply_shift(z, sh["dx"], sh["dy"])
                if k == "GEM15@15":
                    S["gem"] = {b: C.apply_shift(v, sh["dx"], sh["dy"]) for b, v in S["gem"].items()}
                    S["gem30"] = C.block_mean(S["gem"]["dtm"], 2)[:H30, :W30]
                    raw["GEM15@30"] = (S["gem30"], 30)
                off, n = offset(z, r)
                info.update(offset=off, n_stable=n)
        P["dem"][k] = info
        arr[DEMS[k][0]] = z - off
        arr["raw_" + DEMS[k][0]] = z                    # co-registered, not debiased
    goff = P["dem"]["GEM15@15"]["offset"]
    arr["stable15"] = st15
    ch15 = C.change_mask(S, goff)
    ch30 = C.block_mean(ch15.astype(float), 2)[:H30, :W30] > 0
    P["change_px15"] = int(ch15.sum())
    for r, ch in ((15, ch15), (30, ch30)):
        arr[f"mask{r}"] = M[r]["valid"] & ~M[r]["water"] & ~M[r]["building"] & ~ch
        arr[f"slope_ref{r}"] = M[r]["slope"]
        arr[f"ref{r}"] = S[f"ref{r}"]; arr[f"wc{r}"] = S[f"wc{r}"]
    arr["gem_dsm"] = S["gem"]["dsm"] - goff             # GEM-15 dsm with the dtm's offset (same product)
    arr["ref5"], arr["frac5"] = S["ref5"], S["frac5"]
    arr["gem_offset"] = goff
    arr["raw_gem_dsm15"] = S["gem"]["dsm"]; arr["raw_gem_dsm30"] = C.block_mean(S["gem"]["dsm"], 2)[:H30, :W30]
    if S["ref_dsm15"] is not None:
        arr["ref_dsm15"] = S["ref_dsm15"]; arr["ref_dsm30"] = S["ref_dsm30"]
        # DSM-vs-DSM mask: buildings kept (all are surface models); water and change dropped
        arr["mask_dsm15"] = M[15]["valid"] & ~M[15]["water"] & ~ch15
        arr["mask_dsm30"] = M[30]["valid"] & ~M[30]["water"] & ~ch30
    np.savez_compressed(od / "prep.npz", **arr)
    (od / "prep.json").write_text(json.dumps(P, indent=1, default=float))
    return P


def main(sites):
    for name in sites:
        od = OUT / name; od.mkdir(parents=True, exist_ok=True)
        P = prepare(C.load_site(name), od)
        print(name, P["stable_source"], P["n_stable15"], {k: (round(v["offset"], 2), v.get("shift_applied")) for k, v in P["dem"].items()},
              flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or SITE_LIST)
