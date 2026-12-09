"""Figures F1-F5 for one GEM-15 version (after 11-14). Output: results/<version>/figures/
  F1 sites: lidar hillshade of the five study boxes, locator maps, data source / terrain / sample sizes
  F2 NMAD vs lidar DTM (open land) and vs lidar DSM (cropland), native grids, 2 km block-bootstrap 95 % CIs
  F2b the same on the common 10 m grid (13)
  F3 elevation NMAD by lidar slope class (open land), one panel per site
  F4 slope accuracy: NMAD of the slope error (deg), native grids and all at 30 m
  F5 terrace risers: share of the true 0.5 m lidar step kept (12, 13) + one example profile
Titles state the answer, so they are written per version (TITLES).
GEM_VERSION=v1_1 python 20_figures.py [f1 f2 f2b f3 f4 f5]
"""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import sys
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import ndimage as ndi
import common as C
import style as S
from style import COL, FS, MUTED, SLATE, GRID, CM, W_CM, ROWNAME, title
from config import OUT, UXUE_DTM, UXUE_LINES, GISCO, SITE_LIST as SITES, UNRELIABLE, GEM_VERSION, VERSION_LABEL

FIG = OUT / "figures"
TITLES = {
    "v1": dict(f2="Typical elevation error: GEM-15 ~1 m at every site, the other DEMs 0.2–0.5 m",
               f2b="All DEMs on a common 10 m grid: GEM-15 ~1 m, the other DEMs 0.1–0.6 m",
               f3="Error grows with slope; GEM-15 is highest in every slope class",
               f4="Slope: GEM-15 has the largest slope error at every site, also at 30 m",
               f5="Terrace risers: lost at 30 m; at 10–15 m GEM-15 ≈ EEA-10 (~12 %)"),
    "v1_1": dict(f2="Elevation: GEM-15 v1.1 0.1–0.4 m, on par with the other DEMs",
                 f2b="Common 10 m grid: GEM-15 v1.1 0.1–0.4 m, on par with the other DEMs",
                 f3="Error grows with slope; GEM-15 v1.1 is lowest or tied in most classes",
                 f4="Slope: at 30 m, GEM-15 v1.1 is the most accurate or tied at every site",
                 f5="Terrace risers: lost at 30 m; at 10–15 m EEA-10 keeps most, GEM-15 v1.1 ~6 %"),
}[GEM_VERSION]
TAG = VERSION_LABEL[GEM_VERSION]
CI_NOTE = "Bars: 95 % CI (2 km block bootstrap)."
FL_NOTE = "* Flanders: lidar from 2014–15, less reliable (hollow)."
NATIVE = [("GEM-15 @15", "GEM-15 (15 m)", COL["GEM-15"]), ("EEA-10 @15", "EEA-10 (at 15 m)", COL["EEA-10"]),
          ("FABDEM @30", "FABDEM (30 m)", COL["FABDEM"]), ("GLO-30 @30", "GLO-30 (30 m)", COL["GLO-30"])]
GRID30 = [("GEM-15 @30", "GEM-15", COL["GEM-15"]), ("EEA-10 @30", "EEA-10", COL["EEA-10"]),
          ("FABDEM @30", "FABDEM", COL["FABDEM"]), ("GLO-30 @30", "GLO-30", COL["GLO-30"])]
GRID10 = [("GEM-15 @10", "GEM-15", COL["GEM-15"]), ("EEA-10 @10", "EEA-10", COL["EEA-10"]),
          ("FABDEM @10", "FABDEM", COL["FABDEM"]), ("GLO-30 @10", "GLO-30", COL["GLO-30"])]
OPEN = "open land (crop+grass)"
SUB30 = "risers >= 30 m apart (window >= 15 m)"


def save(fig, name):
    S.save(fig, FIG, name)


def head(fig, text):
    S.head(fig, text, tag=TAG)


def dotplot(ax, M, measure, cls, dems, xlabel, xmax=None, missing=None):
    """Sites as rows, DEMs as dots with 95 % CI whiskers; hollow markers for the less reliable site."""
    n = len(dems); off = np.linspace(0.27, -0.27, n)
    for i, s in enumerate(SITES):
        y0 = len(SITES) - 1 - i
        if i % 2 == 0:
            ax.axhspan(y0 - 0.45, y0 + 0.45, color="#F1F5F9", zorder=0, lw=0)
        q = M[(M.site == s) & (M.measure == measure) & (M.cls == cls)]
        if not len(q):
            ax.text(0.02, y0, missing or "no data", transform=ax.get_yaxis_transform(), va="center",
                    color=MUTED, **S.ITALIC)
            continue
        for j, (key, lab, c) in enumerate(dems):
            r = q[q.dem == key]
            if not len(r):
                continue
            r = r.iloc[0]; y = y0 + off[j]
            ax.plot([r.nmad_lo, r.nmad_hi], [y, y], color=c, lw=1.6, solid_capstyle="butt", zorder=2)
            ax.plot(r.nmad, y, "o", ms=5.5, mfc="white" if s in UNRELIABLE else c, mec=c, mew=1.4, zorder=3)
    ax.set_yticks(range(len(SITES))); ax.set_yticklabels([ROWNAME[s] for s in SITES][::-1])
    ax.set_ylim(-0.6, len(SITES) - 0.4); ax.set_xlim(0, xmax); ax.set_xlabel(xlabel)
    ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)


def two_panels(width_ratios=(1, 1)):
    fig = plt.figure(figsize=(W_CM * CM, 10.8 * CM), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[0.06, 1], width_ratios=list(width_ratios))
    lax = fig.add_subplot(gs[0, :]); lax.set_axis_off()
    a0 = fig.add_subplot(gs[1, 0]); a1 = fig.add_subplot(gs[1, 1], sharey=a0)
    plt.setp(a1.get_yticklabels(), visible=False)
    return fig, (a0, a1), lax


def legend_dems(lax, fig, dems):
    h = [Line2D([], [], color=c, marker="o", ms=5.5, lw=1.6) for _, _, c in dems]
    lax.legend(h, [l for _, l, _ in dems], loc="center", ncol=4, frameon=False, handlelength=1.6, columnspacing=1.0, borderaxespad=0)
    S.note(fig, f"{FL_NOTE}  {CI_NOTE}")


# ---------------------------------------------------------------- F1 sites
def f1():
    ve = {"NL_Flat": 10, "NL_Limburg": 1.5, "ES_Uxue": 1.5, "BE_Flanders": 3, "BE_Wallonia": 1.5}
    pt_ = pd.read_csv(OUT / "bare_earth_test.csv")
    n_par = {s: int(pt_[(pt_.site == s) & (pt_.what == "DSM") & (pt_.subset == "all parcels")].n_parcels.iloc[0]) for s in SITES}
    n_lines = len(gpd.read_file(UXUE_LINES))
    cn = gpd.read_file(GISCO, columns=["CNTR_ID", "geometry"]).to_crs(3035)
    cn = cn[cn.CNTR_ID.isin(["NL", "BE", "DE", "FR", "LU", "ES", "PT", "AD", "GB", "CH", "IT", "AT"])]
    cn["geometry"] = cn.geometry.simplify(400)
    src = {"NL_Flat": "AHN4 lidar, 2020–22", "NL_Limburg": "AHN4 lidar, 2020–22", "ES_Uxue": "PNOA-LiDAR, 2024",
           "BE_Flanders": "DHM Vlaanderen II, 2014–15", "BE_Wallonia": "Wallonia lidar, 2021–22"}
    focus = {"NL_Flat": "NL", "NL_Limburg": "NL", "ES_Uxue": "ES", "BE_Flanders": "BE", "BE_Wallonia": "BE"}
    fig = plt.figure(figsize=(W_CM * CM, 14.6 * CM), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.01, w_pad=0.02, hspace=0.0, wspace=0.03)
    gs = fig.add_gridspec(2, 3)
    sizes = []
    for i, s in enumerate(SITES):
        A = np.load(OUT / s / "prep.npz"); M = C.site_meta(s); xmin, ymin, xmax, ymax = M["bbox"]
        sizes += [(xmax - xmin) / 1000, (ymax - ymin) / 1000]
        ax = fig.add_subplot(gs[i // 3, i % 3])
        ax.imshow(S.hillshade(A["ref5"], 5, ve[s]), extent=(xmin, xmax, ymin, ymax), cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
        L = max(xmax - xmin, ymax - ymin) / 2; cx_, cy_ = (xmin + xmax) / 2, (ymin + ymax) / 2
        ax.set_xlim(cx_ - L, cx_ + L); ax.set_ylim(cy_ - L, cy_ + L)     # same square frame for every site
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(COL["GEM-15"]); sp.set_linewidth(1.4)
        title(ax, "", S.SITE_NAME[s])
        S.scalebar(ax, 2000, "2 km")
        foc = focus[s]
        ins = ax.inset_axes([0.64, 0.64, 0.34, 0.34] if foc == "ES" else [0.55, 0.55, 0.43, 0.43])
        pt = gpd.GeoSeries(gpd.points_from_xy([np.mean([xmin, xmax])], [np.mean([ymin, ymax])]), crs=M["crs"]).to_crs(3035).iloc[0]
        r, cx, cy = {"ES": (560e3, 3.2e6, 2.0e6), "NL": (172e3, 3.995e6, 3.232e6), "BE": (150e3, 3.92e6, 3.07e6)}[foc]
        cn.plot(ax=ins, color="#E2E8F0", edgecolor="white", lw=0.3)
        cn[cn.CNTR_ID == foc].plot(ax=ins, color="#94A3B8", edgecolor="white", lw=0.3)
        ins.plot(pt.x, pt.y, "s", ms=4.5, mfc=COL["GEM-15"], mec=SLATE, mew=0.6)
        ins.set_xlim(cx - r, cx + r); ins.set_ylim(cy - r, cy + r)
        ins.set_xticks([]); ins.set_yticks([]); ins.set_facecolor("white")
        for sp in ins.spines.values():
            sp.set_color(MUTED); sp.set_linewidth(0.5)
        sl = A["slope_ref15"][A["mask15"]]; zz = A["ref15"][A["mask15"]]
        n_txt = (f"{n_par[s]:,} parcels · {n_lines:,} risers" if s == "ES_Uxue" else f"{n_par[s]:,} parcels (2023)")
        relief = np.nanpercentile(zz, 99) - np.nanpercentile(zz, 1)
        lines = [src[s], f"median slope {np.nanmedian(sl):.1f}°, relief {relief:.0f} m", n_txt]
        ax.set_xlabel("\n".join(lines), fontsize=FS, linespacing=1.2, labelpad=3)
    ax = fig.add_subplot(gs[1, 2])                  # sixth cell: where the five boxes are
    cn.plot(ax=ax, color="#E2E8F0", edgecolor="white", lw=0.4)
    for s in SITES:
        M = C.site_meta(s); b = M["bbox"]
        p = gpd.GeoSeries(gpd.points_from_xy([(b[0] + b[2]) / 2], [(b[1] + b[3]) / 2]), crs=M["crs"]).to_crs(3035).iloc[0]
        ax.plot(p.x, p.y, "s", ms=5, mfc=COL["GEM-15"], mec=SLATE, mew=0.6)
        dx, ha = (60e3, "left") if s in ("NL_Flat", "BE_Flanders", "ES_Uxue") else (-60e3, "right")
        dy = {"NL_Flat": 0, "NL_Limburg": 40e3, "BE_Flanders": -10e3, "BE_Wallonia": -55e3, "ES_Uxue": 0}[s]
        ax.text(p.x + dx, p.y + dy, S.SHORT[s].rstrip("*"), fontsize=FS, ha=ha, va="center", color=SLATE)
    ax.set_xlim(2.95e6, 4.45e6); ax.set_ylim(1.95e6, 3.45e6)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    for sp in ax.spines.values():
        sp.set_color(MUTED); sp.set_linewidth(0.5)
    title(ax, "", "Where the boxes are")
    ax.set_xlabel(f"orange square = {np.floor(min(sizes)):.0f}–{np.ceil(max(sizes)):.0f} km study box", fontsize=FS, color=MUTED, labelpad=3)
    S.head(fig, "Five test sites: a flat polder, three loess and ridge landscapes, terraced hills")
    save(fig, "F1_sites")


# ---------------------------------------------------------------- F2-F4
def f2(grid="native"):
    M = pd.read_csv(OUT / ("metrics.csv" if grid == "native" else "metrics_10m.csv"))
    dt = NATIVE if grid == "native" else GRID10
    ds = ([("GEM-15 @15", "GEM-15 DSM (15 m)", COL["GEM-15"]), ("EEA-10 @15", "EEA-10 (at 15 m)", COL["EEA-10"]),
           ("GLO-30 @30", "GLO-30 (30 m)", COL["GLO-30"])] if grid == "native" else
          [("GEM-15 @10", "GEM-15 DSM", COL["GEM-15"]), ("EEA-10 @10", "EEA-10", COL["EEA-10"]), ("GLO-30 @10", "GLO-30", COL["GLO-30"])])
    fig, axs, lax = two_panels((1.25, 1))
    dotplot(axs[0], M, "E elevation vs lidar DTM", OPEN, dt, "NMAD (m)", 1.9)
    title(axs[0], "a", "Terrain: DEM vs lidar DTM, open land")
    dotplot(axs[1], M, "S surface vs lidar DSM", "crop", ds, "NMAD (m)", 1.9, missing="no lidar DSM")
    title(axs[1], "b", "Surface: vs lidar DSM, cropland")
    legend_dems(lax, fig, dt)
    head(fig, TITLES["f2" if grid == "native" else "f2b"])
    save(fig, "F2_scorecard" if grid == "native" else "F2b_scorecard_10m")


F3_SITES = [s for s in SITES if s != "NL_Flat"]    # Flevoland: flat polder, cells > 2 deg are dikes and canal banks
F3_LABS = ["0-2", "2-5", "5-10", "10-20", ">20"]
F3_MIN = 500                                      # slope classes with fewer open-land cells are not shown


def f3_layout(height=11.5):
    """2 x 2 site panels, fixed margins; the legend goes in the strip below (f3_legend)."""
    fig = plt.figure(figsize=(W_CM * CM, height * CM))
    axs = fig.subplots(2, 2, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.875, bottom=0.19, wspace=0.08, hspace=0.42)
    return fig, axs.ravel()


def f3_legend(fig, handles, labels, ncol):
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.53, 0.075), ncol=ncol, frameon=False,
               handlelength=1.6, columnspacing=1.2)


def f3_series(ax, q, c, hollow=False, ci=True):
    """One DEM in one site panel: NMAD by slope class (classes with >= F3_MIN cells), shaded 95 % CI."""
    q = q.set_index("cls").reindex(F3_LABS)
    ok = ((q.n_px >= F3_MIN) & np.isfinite(q.nmad)).values
    xa = np.arange(len(F3_LABS))
    if ci and not hollow:
        ax.fill_between(xa[ok], q.nmad_lo.values[ok], q.nmad_hi.values[ok], color=c, alpha=0.13, lw=0)
    ax.plot(xa[ok], q.nmad.values[ok], "-", color=c, lw=1.2 if hollow else 1.6, marker="o", ms=4 if hollow else 3.5,
            mfc="white" if hollow else c, mew=1.3, zorder=4 if hollow else 3)


def f3_axes(ax, s, k, ymax):
    ax.set_xticks(range(len(F3_LABS))); ax.set_xticklabels([l.replace("-", "–") for l in F3_LABS])
    ax.set_ylim(0, ymax); ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    title(ax, "", ROWNAME[s])
    if s in UNRELIABLE:
        ax.title.set_color(MUTED)
    if k % 2 == 0:
        ax.set_ylabel("NMAD (m)")
    if k >= 2:
        ax.set_xlabel("lidar slope class (°)")


def f3():
    M = pd.read_csv(OUT / "metrics.csv"); M = M[M.measure == "K elevation by slope class, open land"]
    fig, axs = f3_layout()
    for k, s in enumerate(F3_SITES):
        for key, lab, c in NATIVE:
            f3_series(axs[k], M[(M.site == s) & (M.dem == key)], c)
        f3_axes(axs[k], s, k, 2.0)
    f3_legend(fig, [Line2D([], [], color=c, marker="o", ms=4, lw=1.6) for _, _, c in NATIVE], [l for _, l, _ in NATIVE], 4)
    head(fig, TITLES["f3"])
    S.note(fig, "Open land (crop + grass); shading: 95 % CI; slope classes with < 500 cells not shown.\n"
                "Flevoland (flat polder) omitted.  " + S.FOOT_FLANDERS)
    save(fig, "F3_error_by_slope")


def f4():
    M = pd.read_csv(OUT / "metrics.csv")
    fig, axs, lax = two_panels()
    dotplot(axs[0], M, "G slope vs lidar slope (deg)", OPEN, NATIVE, "NMAD of slope error (°)", 2.0)
    title(axs[0], "a", "Each DEM at its own resolution")
    dotplot(axs[1], M, "G slope vs lidar slope (deg)", OPEN, GRID30, "NMAD of slope error (°)", 2.0)
    title(axs[1], "b", "All at 30 m")
    legend_dems(lax, fig, NATIVE)
    head(fig, TITLES["f4"])
    save(fig, "F4_slope")


# ---------------------------------------------------------------- F5 terraces
def riser_profile(A):
    """The cleanest isolated riser (full 20 m window, 1.5-3 m step): profile of the 0.5 m lidar and the hillside fit."""
    T = pd.read_csv(OUT / "ES_Uxue" / "risers_transects.csv")
    c = T[T.riser & (T.window >= 19.9) & (T["step_lidar 0.5 m"].between(1.5, 3))]
    r = c.sort_values("clean_lidar05", ascending=False).iloc[0]
    xmin, ymin, xmax, ymax = C.site_meta("ES_Uxue")["bbox"]
    d = np.arange(-30, 30.01, 0.5); xs, ys = r.x + d * r.nx, r.y + d * r.ny
    samp = lambda a, res: ndi.map_coordinates(a, [(ymax - ys) / res - 0.5, (xs - xmin) / res - 0.5], order=1, mode="constant", cval=np.nan)
    with rasterio.open(UXUE_DTM) as s:
        t = s.transform; cc = (xs - t.c) / t.a - 0.5; rr = (t.f - ys) / -t.e - 0.5
        r0, c0 = int(rr.min()) - 2, int(cc.min()) - 2
        a = s.read(1, window=((r0, int(rr.max()) + 3), (c0, int(cc.max()) + 3)), boundless=True, fill_value=s.nodata).astype(float)
        a[(a == s.nodata) | (a < -1000)] = np.nan
        z05 = ndi.map_coordinates(a, [rr - r0, cc - c0], order=1, mode="constant", cval=np.nan)
    f = (np.abs(d) >= 2) & (np.abs(d) <= r.window) & np.isfinite(z05)
    co = np.linalg.lstsq(np.c_[np.ones(f.sum()), d[f], d[f] > 0], z05[f], rcond=None)[0]
    base = co[0] + co[1] * d                                   # lidar 0.5 m hillside (slope of the joint fit)
    up = (d >= -r.window) & (d <= -2)
    rel = lambda z: z - base - np.nanmean(z[up] - z05[up])     # each line minus the hillside, matched on the upslope side
    return r, d, z05, samp, rel


def bars_true_step(ax, groups):
    x = 0; ticks = []
    for gname, items in groups:
        x0 = x
        for q, key, c, kind in items:
            r = q.loc[key]; v = r.share_true_median * 100
            if kind == "lidar":
                ax.bar(x, v, 0.8, color="white", edgecolor=c, hatch="////", lw=1.0)
            elif kind == "hollow":
                ax.bar(x, v, 0.8, color="white", edgecolor=c, lw=1.6)
            else:
                ax.bar(x, v, 0.8, color=c, edgecolor=c, lw=1.0)
            ax.errorbar(x, v, yerr=[[v - r.lo * 100], [r.hi * 100 - v]], fmt="none", ecolor=SLATE, elinewidth=0.9, capsize=2)
            ax.text(x, r.hi * 100 + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=FS)
            x += 1
        ticks.append(((x0 + x - 1) / 2, gname)); x += 0.8
    ax.set_xticks([t for t, _ in ticks]); ax.set_xticklabels([g for _, g in ticks]); ax.tick_params(axis="x", length=0)
    ax.set_ylabel("share of the true riser step kept (%)")
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def true_step_tables(root):
    t15 = pd.read_csv(root / "ES_Uxue" / "risers_true_step.csv"); t10 = pd.read_csv(root / "ES_Uxue" / "risers_true_step_10m.csv")
    return t15[t15.subset == SUB30].set_index("dem"), t10[t10.subset == SUB30].set_index("dem")


def f5():
    q, q10 = true_step_tables(OUT)
    fig = plt.figure(figsize=(W_CM * CM, 9.6 * CM), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1])
    ax = fig.add_subplot(gs[0])
    it = lambda qq, res, dems: [(qq, f"lidar {res} m", COL["lidar_agg"], "lidar")] + [(qq, f"{d} @{res}", COL[d], "fill") for d in dems]
    bars_true_step(ax, [("10 m grid", it(q10, 10, ["GEM-15", "EEA-10", "FABDEM", "GLO-30"])),
                        ("15 m grid", it(q, 15, ["GEM-15", "EEA-10"])),
                        ("30 m grid", it(q, 30, ["GEM-15", "EEA-10", "FABDEM", "GLO-30"]))])
    ax.set_ylim(0, 60)
    n = int(q.n.iloc[0])
    h = [plt.Rectangle((0, 0), 1, 1, fc="white", ec=COL["lidar_agg"], hatch="////")] + \
        [plt.Rectangle((0, 0), 1, 1, fc=COL[k]) for k in ("GEM-15", "EEA-10", "FABDEM", "GLO-30")]
    ax.legend(h, ["lidar averaged (best possible)", "GEM-15", "EEA-10", "FABDEM", "GLO-30"], frameon=False, loc="upper right",
              fontsize=FS, handlelength=1.2)
    title(ax, "a", f"{n:,} mapped risers ≥ 30 m apart")
    A = np.load(OUT / "ES_Uxue" / "prep.npz")
    r, d, z05, samp, rel = riser_profile(A)
    axp = fig.add_subplot(gs[1])
    for lab, z, c_, lw, ls in (("lidar 0.5 m", z05, COL["lidar"], 1.0, "-"), ("lidar 15 m", samp(A["ref15"], 15), COL["lidar_agg"], 1.4, (0, (3, 1.6))),
                               ("GEM-15", samp(A["gem15d"], 15), COL["GEM-15"], 1.7, "-"), ("EEA-10", samp(A["eea15d"], 15), COL["EEA-10"], 1.5, "-"),
                               ("FABDEM", samp(A["fab30d"], 30), COL["FABDEM"], 1.5, "-"), ("GLO-30", samp(A["glo30d"], 30), COL["GLO-30"], 1.5, "-")):
        axp.plot(d, rel(z), color=c_, lw=lw, ls=ls, label=lab, zorder=5 if lab == "lidar 0.5 m" else 3)
    riser_axes(axp, r)
    title(axp, "b", f"A {r['step_lidar 0.5 m']:.1f} m riser becomes a ramp")
    head(fig, TITLES["f5"])
    S.note(fig, "Hatched: the lidar itself averaged to that grid (best possible).  " + CI_NOTE)
    save(fig, "F5_terraces")


def riser_axes(axp, r):
    axp.axvspan(-r.window, r.window, color="#F1F5F9", zorder=0, lw=0)
    axp.axvline(0, color=GRID, lw=0.6)
    axp.set_xlim(-22, 22); axp.set_xlabel("distance across the riser (m)"); axp.set_ylabel("height relative to the hillside (m)")
    for sp in ("top", "right"):
        axp.spines[sp].set_visible(False)
    axp.legend(frameon=False, fontsize=FS, loc="lower left", handlelength=1.1, borderaxespad=0.1, handletextpad=0.4)


if __name__ == "__main__":
    for w in sys.argv[1:] or ["f1", "f2", "f2b", "f3", "f4", "f5"]:
        f2("10m") if w == "f2b" else globals()[w]()
