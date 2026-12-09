"""F6 - GEM-15's bare-earth step on two example fields, against the lidar ground (after 10 and 14).

  a  Flevoland, a 2023 winter-wheat field;  b  Wallonia, an arable field.
Top: GEM-15 DSM - DTM ("height removed") around the field (field outlined, profile A-B; trees masked).
Bottom: GEM-15 DSM and DTM minus the lidar ground (15 m average) along the profile; both GEM-15 lines are shifted by one
constant per profile (median DSM - lidar outside the field), so only the local shape is compared.
Field choice (fixed for both versions): a parcel crossed by a full row with >= 300 m of tree-free neighbours on each
side and v1 removal typical of the site. Footnote: the parcel test of 14 over all fields.
Output: results/<version>/figures/F6_bare_earth_step.png
GEM_VERSION=v1_1 python 21_fig_bare_earth.py
"""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
import pandas as pd
import geopandas as gpd
from rasterio import features
from rasterio.transform import from_origin
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import common as C
import style as S
from style import SLATE, MUTED, GRID, CM, MINUS, fmt
from config import OUT, GRIDS, GEM_VERSION, VERSION_LABEL

FS, FS_S = 9.5, 9.0
C_GEM, C_LID, C_SEL = S.COL["GEM-15"], S.COL["lidar"], "#2563EB"
PAD = 20                 # profile extends 20 cells (300 m) beyond the field on each side
HALF = 750               # map half-width (m)
# (site, parcel index in field_data()["P"], profile axis, panel title, field label)
CASES = [("NL_Flat", 881, "row", "Flevoland: winter wheat field", "winter wheat"),
         ("BE_Wallonia", 2510, "row", "Wallonia: arable field", "arable field")]
TITLE = {"v1": "GEM-15’s bare-earth step: crop removed in one field,\nbare ground lowered in another",
         "v1_1": "GEM-15 v1.1 on the same two fields: the terrain is\nno longer pushed below the ground"}


def field_data(site):
    """2023 arable + grassland parcels rasterised on the 15 m grid, GEM-15 DSM - DTM on them (trees masked)."""
    A = np.load(OUT / site / "prep.npz")
    xmin, ymin, xmax, ymax = C.site_meta(site)["bbox"]
    P = gpd.read_file(GRIDS / site / "parcels_2023.gpkg")
    P = P[P.category.isin(["Bouwland", "Grasland"])].reset_index(drop=True)
    lab = features.rasterize(((g, i + 1) for i, g in enumerate(P.geometry)), out_shape=A["ref15"].shape,
                             transform=from_origin(xmin, ymax, 15, 15), fill=0, dtype="int32")
    tree = A["wc15"] == 10
    g = A["gem_dsm"] - A["gem15d"]
    g = np.where((lab > 0) & A["mask15"] & ~tree & np.isfinite(g), g, np.nan)
    return dict(A=A, g=g, tree=tree, P=P, lab=lab, ext=(xmin, xmax, ymin, ymax), x0=xmin, y1=ymax)


def profile(D, A, i, ax_):
    lab = D["lab"]
    rr, cc = np.nonzero(lab == i + 1)
    if ax_ == "row":
        r0 = int(np.median(rr)); inp = np.nonzero(lab[r0] == i + 1)[0]
        idx = np.arange(inp.min() - PAD, inp.max() + PAD + 1); sl = (np.full(idx.size, r0), idx)
    else:
        c0 = int(np.median(cc)); inp = np.nonzero(lab[:, c0] == i + 1)[0]
        idx = np.arange(inp.min() - PAD, inp.max() + PAD + 1); sl = (idx, np.full(idx.size, c0))
    ref, dsm, dtm = A["ref15"][sl], A["gem_dsm"][sl], A["gem15d"][sl]
    ins = lab[sl] == i + 1
    sh = np.median((dsm - ref)[~ins])
    x = (np.arange(idx.size) - PAD) * 15.0
    xs = D["x0"] + (sl[1] + 0.5) * 15; ys = D["y1"] - (sl[0] + 0.5) * 15
    return dict(x=x, ref=ref, dsm=dsm - sh, dtm=dtm - sh, ins=ins, xs=xs, ys=ys,
                d_dsm=np.median((dsm - sh - ref)[ins]), d_dtm=np.median((dtm - sh - ref)[ins]), rem=np.median((dsm - dtm)[ins]))


def footnote_all_fields():
    t = pd.read_csv(OUT / "bare_earth_test.csv"); t = t[t.subset == "all parcels"]
    s, d = t[t.what == "DSM"].slope, t[t.what == "DTM"].slope
    return (f"All fields (5 sites), per 1 m removed: surface {fmt(s.min())} to {fmt(s.max())} m, "
            f"terrain {fmt(d.min())} to {fmt(d.max())} m.")


def panel_msg(p):
    dt = p["d_dtm"]
    tr = f"terrain: {fmt(dt)} m, too low" if dt < -0.5 else f"terrain: {fmt(dt)} m, too high" if dt > 0.5 else f"terrain: {fmt(dt)} m"
    return f"height removed: {p['rem']:.1f} m\nsurface: {fmt(p['d_dsm'])} m\n{tr}"


def main():
    W = 16.2
    left, gap, right = 1.6, 0.9, 0.15
    pw = (W - left - gap - right) / 2
    foot, leg_p, xlab = 1.0, 0.55, 1.0
    h_prof = 4.8
    y_prof = foot + leg_p + xlab
    y_map = y_prof + h_prof + 1.75
    h_map = pw
    H = y_map + h_map + 0.55 + 1.55
    fig = plt.figure(figsize=(W * CM, H * CM))
    fig.text(0.5, (H - 0.45) / H, TITLE[GEM_VERSION], fontsize=11.5, fontweight="bold", va="top", ha="center", linespacing=1.1)
    fig.text(1 - 0.1 / W, (H - 0.05) / H, VERSION_LABEL[GEM_VERSION], ha="right", va="top", fontsize=FS_S, color=C_GEM, fontweight="bold")
    for k, (s, i, ax_, title, flab) in enumerate(CASES):
        D = field_data(s); A = D["A"]
        p = profile(D, A, i, ax_)
        x0 = left + k * (pw + gap)
        am = fig.add_axes([x0 / W, y_map / H, pw / W, h_map / H])
        cx, cy = np.mean(p["xs"][p["ins"]]), np.mean(p["ys"][p["ins"]])
        lim = (cx - HALF, cx + HALF, cy - HALF, cy + HALF)
        am.imshow(np.where(D["tree"], 1, np.nan), extent=D["ext"], cmap=ListedColormap([S.TREE]), interpolation="nearest")
        im = am.imshow(D["g"], extent=D["ext"], cmap="magma_r", vmin=0, vmax=1.5, interpolation="nearest")
        D["P"].cx[lim[0] - 200:lim[1] + 200, lim[2] - 200:lim[3] + 200].boundary.plot(ax=am, color="#64748B", lw=0.3)
        D["P"].iloc[[i]].boundary.plot(ax=am, color=C_SEL, lw=1.6)
        am.plot(p["xs"], p["ys"], color=C_SEL, lw=1.0, ls=(0, (3, 1.5)))
        for j, t in ((0, "A"), (-1, "B")):
            am.text(p["xs"][j], p["ys"][j], t, color=C_SEL, fontsize=FS_S - 1, fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="circle,pad=0.12", fc="white", ec=C_SEL, lw=0.8))
        am.set_xlim(lim[:2]); am.set_ylim(lim[2:]); am.set_xticks([]); am.set_yticks([]); am.set_aspect("equal")
        for sp in am.spines.values():
            sp.set_color(MUTED); sp.set_linewidth(0.6)
        am.annotate(f"{'ab'[k]}  {title}", (0, 1), xytext=(0, 4), xycoords="axes fraction", textcoords="offset points",
                    fontsize=FS + 0.5, fontweight="bold", va="bottom")
        bx, by = lim[0] + 90, lim[2] + 90
        am.add_patch(plt.Rectangle((bx - 40, by - 50), 580, 190, fc="white", ec="none", alpha=0.85, zorder=5))
        am.plot([bx, bx + 500], [by, by], color=SLATE, lw=2, zorder=6)
        am.text(bx + 250, by + 25, "500 m", ha="center", va="bottom", fontsize=FS_S, zorder=6)
        ap = fig.add_axes([x0 / W, y_prof / H, pw / W, h_prof / H])
        xi = p["x"][p["ins"]]
        ap.axvspan(xi.min() - 7.5, xi.max() + 7.5, color="#DBEAFE", lw=0, zorder=0)
        ap.axhline(0, color=C_LID, lw=2.2, zorder=3)
        ap.plot(p["x"], p["dsm"] - p["ref"], color=C_GEM, lw=1.3, ls=(0, (3, 1.6)), zorder=4)
        ap.plot(p["x"], p["dtm"] - p["ref"], color=C_GEM, lw=1.9, zorder=5)
        ap.set_ylim(-3.6, 1.9)
        yt = [-2, -1, 0, 1]
        ap.set_yticks(yt); ap.set_yticklabels(["0" if v == 0 else fmt(v) for v in yt])
        ap.text(xi.mean(), 1.85, flab, ha="center", va="top", fontsize=FS_S, color="#1D4ED8")
        ap.set_xlim(p["x"][0], p["x"][-1])
        ap.set_xticks([p["x"][0], p["x"][-1]]); ap.set_xticklabels(["A", "B"], color=C_SEL, fontweight="bold")
        ap.set_xlabel(f"profile, {p['x'][-1] - p['x'][0]:.0f} m", fontsize=FS_S, labelpad=0)
        if k == 0:
            ap.set_ylabel("height above lidar ground (m)", fontsize=FS_S)
        ap.tick_params(labelsize=FS_S, width=0.5, length=2.5)
        for sp in ("top", "right"):
            ap.spines[sp].set_visible(False)
        ap.yaxis.grid(True, color=GRID, lw=0.4); ap.set_axisbelow(True)
        ap.text(0.03, 0.04, panel_msg(p), transform=ap.transAxes, fontsize=FS_S, color=SLATE, va="bottom", ha="left",
                linespacing=1.15, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5), zorder=6)
        print(s, f"removed {p['rem']:.2f}  dsm-lidar {p['d_dsm']:+.2f}  dtm-lidar {p['d_dtm']:+.2f}")
    cax = fig.add_axes([left / W, (y_map - 0.65) / H, pw * 0.92 / W, 0.2 / H])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="max")
    cb.set_ticks([0, 0.5, 1, 1.5])
    cb.set_label(f"height removed: GEM-15 DSM {MINUS} DTM (m)", fontsize=FS_S, labelpad=1)
    cb.ax.tick_params(labelsize=FS_S, width=0.5, length=2); cb.outline.set_linewidth(0.5)
    hm = [Patch(fc=S.TREE, label="trees (masked)"), Line2D([], [], color=C_SEL, lw=1.6, label="example field"),
          Line2D([], [], color=C_SEL, lw=1.0, ls=(0, (3, 1.5)), label="profile A–B")]
    fig.legend(handles=hm, loc="upper left", bbox_to_anchor=((left + pw + gap) / W, (y_map - 0.3) / H), ncol=1,
               frameon=False, fontsize=FS_S, handlelength=1.5, handletextpad=0.5, labelspacing=0.2, borderaxespad=0)
    hp = [Line2D([], [], color=C_LID, lw=2.2, label="lidar ground"),
          Line2D([], [], color=C_GEM, lw=1.3, ls=(0, (3, 1.6)), label="GEM-15 surface (DSM)"),
          Line2D([], [], color=C_GEM, lw=1.9, label="GEM-15 terrain (DTM)")]
    fig.legend(handles=hp, loc="lower left", bbox_to_anchor=(left / W, (foot + 0.05) / H), ncol=3, frameon=False,
               fontsize=FS_S, handlelength=1.8, columnspacing=1.4, handletextpad=0.4, borderaxespad=0)
    fig.text(0.1 / W, 0.1 / H, "GEM-15 lines matched to the lidar outside the field.\n" + footnote_all_fields(),
             color=MUTED, va="bottom", linespacing=1.25, **S.ITALIC)
    fig.text(1 - 0.1 / W, 0.1 / H, S.AUTHOR, ha="right", va="bottom", fontsize=FS_S, color=MUTED)
    S.save(fig, OUT / "figures", "F6_bare_earth_step", tight=False)


if __name__ == "__main__":
    main()
