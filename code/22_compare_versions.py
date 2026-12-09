"""GEM-15 v1 vs v1.1 summary figures (after 10-14 for both versions). Output: results/compare/
  V1_scorecard   NMAD (2 km block-bootstrap 95 % CI) of GEM-15 v1 and v1.1 next to EEA-10, FABDEM, GLO-30, native grids:
                 a elevation vs lidar DTM, open land; b surface vs lidar DSM, cropland; c slope vs lidar slope, open land.
                 The other DEMs are taken from the v1.1 run (identical inputs).
  V2_parcel_test     parcel test (14), v1 vs v1.1: DSM and DTM change per 1 m removed, all fields.
  V2_example_fields  the two F6 fields, v1 and v1.1 profiles vs the lidar ground.
  compare_table.csv  all numbers shown.
python 22_compare_versions.py
"""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ["GEM_VERSION"] = "v1_1"
import importlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import style as S
from style import COL, FS, MUTED, SLATE, GRID, CM, MINUS, C_V1, title
from config import OUT_OF, COMPARE, SITE_LIST as SITES

F6 = importlib.import_module("21_fig_bare_earth")
C_V11 = COL["GEM-15"]
TREES = [("v1", OUT_OF["v1"]), ("v1.1", OUT_OF["v1_1"])]
OTHERS = [("EEA-10 @15", "EEA-10", COL["EEA-10"]), ("FABDEM @30", "FABDEM", COL["FABDEM"]), ("GLO-30 @30", "GLO-30", COL["GLO-30"])]
PANELS = [("E elevation vs lidar DTM", "open land (crop+grass)", "Elevation vs lidar DTM, open land", "NMAD (m)", True),
          ("S surface vs lidar DSM", "crop", "Surface vs lidar DSM, cropland (surface models only)", "NMAD (m)", False),
          ("G slope vs lidar slope (deg)", "open land (crop+grass)", "Slope vs lidar slope, open land", "NMAD (°)", True)]
HEAD_V1 = "GEM-15 v1.1 closes the gap: elevation and slope on par with the other DEMs"
HEAD_V2A = "Bare-earth step on all fields: v1 pushed bare ground below the lidar,\nv1.1 no longer does"
HEAD_V2B = "Two example fields: v1 lowered the bare Wallonia field, v1.1 keeps it on the ground"


def pick(M, measure, cls, site, dem):
    q = M[(M.measure == measure) & (M.site == site) & (M.dem == dem) & (M.cls == cls)]
    return None if q.empty else q.iloc[0]


def v1_scorecard(rows):
    M1, M2 = (pd.read_csv(root / "metrics.csv") for _, root in TREES)
    fig = plt.figure(figsize=(S.W_CM * CM, 18.0 * CM), layout="constrained")
    gs0 = fig.add_gridspec(4, 1, height_ratios=[0.07, 1, 1, 1])
    lax = fig.add_subplot(gs0[0]); lax.axis("off")
    axs = [fig.add_subplot(gs0[k]) for k in (1, 2, 3)]
    x = np.arange(len(SITES))
    series = [("GEM-15 v1", M1, "GEM-15 @15", C_V1, "o", True), ("GEM-15 v1.1", M2, "GEM-15 @15", C_V11, "o", False)] + \
             [(lab, M2, dem, c, "s", False) for dem, lab, c in OTHERS]
    off = np.linspace(-0.27, 0.27, len(series))
    for j, (ax, (meas, cls, ttl, ylab, with_fab)) in enumerate(zip(axs, PANELS)):
        for k, (lab, M, dem, c, mk, hollow) in enumerate(series):
            if lab == "FABDEM" and not with_fab:
                continue
            for i, s in enumerate(SITES):
                r = pick(M, meas, cls, s, dem)
                if r is None or not np.isfinite(r.nmad):
                    continue
                ax.plot([x[i] + off[k]] * 2, [r.nmad_lo, r.nmad_hi], color=c, lw=1.1, solid_capstyle="butt")
                ax.plot(x[i] + off[k], r.nmad, mk, color=c, ms=5 if "GEM" in lab else 3.8,
                        mfc="white" if hollow else c, mew=1.3 if hollow else 0.8, ls="none")
                rows.append(dict(figure="V1", measure=meas, cls=cls, site=s, dem=lab, nmad=r.nmad, lo=r.nmad_lo, hi=r.nmad_hi, n_px=r.n_px))
        ax.set_xticks(x); ax.set_xticklabels([S.SHORT[s] for s in SITES])
        ax.set_ylim(0, None); ax.set_ylabel(ylab)
        ax.yaxis.grid(True, color=GRID, lw=0.4); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        title(ax, "abc"[j], ttl)
    h = [Line2D([], [], marker="o", color=C_V1, mfc="white", mew=1.3, ls="none", ms=5, label="GEM-15 v1"),
         Line2D([], [], marker="o", color=C_V11, ls="none", ms=5, label="GEM-15 v1.1")] + \
        [Line2D([], [], marker="s", color=c, ls="none", ms=3.8, label=lab) for _, lab, c in OTHERS]
    lax.legend(handles=h, loc="center", ncol=5, frameon=False, handletextpad=0.3, columnspacing=1.2)
    S.head(fig, HEAD_V1)
    S.note(fig, "Native grids. No lidar DSM at Uxue. " + S.FOOT_FLANDERS + "\nBars: 95 % CI (2 km block bootstrap).")
    S.save(fig, COMPARE, "V1_scorecard")


def v2_parcel_test(rows):
    R = {tag: pd.read_csv(root / "bare_earth_test.csv").query("subset == 'all parcels'").set_index(["site", "what"]) for tag, root in TREES}
    fig = plt.figure(figsize=(S.W_CM * CM, 8.6 * CM), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[0.1, 1.0])
    lax = fig.add_subplot(gs[0, :]); lax.axis("off")
    x = np.arange(len(SITES))
    for j, (what, ttl, expect) in enumerate((("DSM", "Surface (DSM) per 1 m removed", 1.0), ("DTM", "Terrain (DTM) per 1 m removed", 0.0))):
        ax = fig.add_subplot(gs[1, j])
        for tag, c, hollow, dx in (("v1", C_V1, True, -0.15), ("v1.1", C_V11, False, 0.15)):
            for i, s in enumerate(SITES):
                r = R[tag].loc[(s, what)]
                ax.plot([x[i] + dx] * 2, [r.blockci_lo, r.blockci_hi], color=c, lw=1.2)
                ax.plot(x[i] + dx, r.slope, "o", color=c, mfc="white" if hollow else c, mew=1.3, ms=5)
                ax.plot(x[i] + dx, r.theilsen, "D", color=c, mfc="none", ms=3.5, mew=0.8)
                rows.append(dict(figure="V2", measure=f"{what} change per 1 m removed", site=s, dem=f"GEM-15 {tag}",
                                 ols=r.slope, lo=r.blockci_lo, hi=r.blockci_hi, theilsen=r.theilsen, n_parcels=r.n_parcels))
        ax.hlines(expect, -0.5, len(SITES) - 0.45, color=SLATE, lw=0.9, ls=(0, (3, 2)))
        ax.hlines(0 if expect else -1, -0.5, len(SITES) - 0.45, color=MUTED, lw=0.6, ls=":")
        ax.text(len(SITES) - 0.4, expect, "real\ncrop", fontsize=FS, color=SLATE, ha="left", va="center", linespacing=1.0)
        ax.text(len(SITES) - 0.4, 0 if expect else -1, "nothing\nthere", fontsize=FS, color=MUTED, ha="left", va="center",
                linespacing=1.0)
        ax.set_xticks(x); ax.set_xticklabels([S.SHORT[s] for s in SITES], rotation=30, ha="right")
        ax.set_ylim(-1.45, 1.3); ax.set_xlim(-0.5, len(SITES) + 0.55)
        ax.yaxis.grid(True, color=GRID, lw=0.4); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if j == 0:
            ax.set_ylabel("change per 1 m removed\n(vs parcels within 500 m, m)")
        title(ax, "ab"[j], ttl)
    h = [Line2D([], [], marker="o", color=C_V1, mfc="white", mew=1.3, ls="none", ms=5, label="GEM-15 v1"),
         Line2D([], [], marker="o", color=C_V11, ls="none", ms=5, label="GEM-15 v1.1"),
         Line2D([], [], marker="D", color=MUTED, mfc="none", ls="none", ms=3.5, label="robust fit (Theil–Sen)")]
    lax.legend(handles=h, loc="center", ncol=3, frameon=False, handletextpad=0.4, columnspacing=1.2)
    S.head(fig, HEAD_V2A)
    S.note(fig, "Each parcel vs parcels within 500 m (2023 parcels; Uxue: arable). Bars: 95 % CI (1 km block bootstrap).\n"
           + S.FOOT_FLANDERS)
    S.save(fig, COMPARE, "V2_parcel_test")


def v2_example_fields(rows):
    fig = plt.figure(figsize=(S.W_CM * CM, 11.5 * CM), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[0.12, 1.0, 1.0])
    lax = fig.add_subplot(gs[0, :]); lax.axis("off")
    for j, (s, i, ax_, ttl, flab) in enumerate(F6.CASES):
        D = F6.field_data(s)                            # parcels are version independent
        for r_, (tag, root) in enumerate(TREES):
            A = np.load(root / s / "prep.npz")
            p = F6.profile(D, A, i, ax_)
            ap = fig.add_subplot(gs[1 + r_, j])
            xi = p["x"][p["ins"]]
            ap.axvspan(xi.min() - 7.5, xi.max() + 7.5, color="#DBEAFE", lw=0, zorder=0)
            ap.axhline(0, color=COL["lidar"], lw=2.0, zorder=3)
            c = C_V1 if tag == "v1" else C_V11
            ap.plot(p["x"], p["dsm"] - p["ref"], color=c, lw=1.2, ls=(0, (3, 1.6)), zorder=4)
            ap.plot(p["x"], p["dtm"] - p["ref"], color=c, lw=1.8, zorder=5)
            ap.set_ylim(-3.0, 2.2); ap.set_yticks([-2, -1, 0, 1, 2])
            ap.set_yticklabels(["0" if v == 0 else f"{v:+d}".replace("-", MINUS) for v in (-2, -1, 0, 1, 2)])
            ap.set_xlim(p["x"][0], p["x"][-1]); ap.set_xticks([])
            ap.yaxis.grid(True, color=GRID, lw=0.4); ap.set_axisbelow(True)
            for sp in ("top", "right"):
                ap.spines[sp].set_visible(False)
            if j == 0:
                ap.set_ylabel("above lidar ground (m)")
            ap.text(0.02, 0.04, f"surface {S.fmt(p['d_dsm'])} m, terrain {S.fmt(p['d_dtm'])} m", transform=ap.transAxes,
                    fontsize=FS, va="bottom", ha="left", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2), zorder=6)
            title(ap, "abcd"[2 * r_ + j], f"{ttl.split(':')[0]}, {flab}: GEM-15 {tag}")
            rows.append(dict(figure="V2 fields", measure="example field profile", site=s, dem=f"GEM-15 {tag}",
                             dsm_minus_lidar=p["d_dsm"], dtm_minus_lidar=p["d_dtm"], removed=p["rem"]))
    h = [Line2D([], [], color=COL["lidar"], lw=2.0, label="lidar ground"),
         Line2D([], [], color=MUTED, lw=1.2, ls=(0, (3, 1.6)), label="GEM-15 surface"),
         Line2D([], [], color=MUTED, lw=1.8, label="GEM-15 terrain"),
         Line2D([], [], color=C_V1, lw=1.8, label="v1"), Line2D([], [], color=C_V11, lw=1.8, label="v1.1")]
    lax.legend(handles=h, loc="center", ncol=5, frameon=False, handletextpad=0.4, columnspacing=1.2)
    S.head(fig, HEAD_V2B)
    S.note(fig, "The two fields of F6 (blue band = field). GEM-15 lines matched to the lidar outside the field.")
    S.save(fig, COMPARE, "V2_example_fields")


def main():
    rows = []
    v1_scorecard(rows)
    v2_parcel_test(rows)
    v2_example_fields(rows)
    pd.DataFrame(rows).to_csv(COMPARE / "compare_table.csv", index=False)


if __name__ == "__main__":
    main()
