"""F2, F2b, F3, F4, F5 with GEM-15 v1 and v1.1 in the same figure (after 10-14 for both versions).
GEM-15 v1.1 = filled orange (as in 20); GEM-15 v1 = hollow, light orange; the other DEMs come from the v1.1 run
(identical inputs). Flanders is flagged by a grey row label with * (hollow markers mean v1 here).
Output: results/compare/*_v1_vs_v1.1.png
python 23_overlay_versions.py [f2 f2b f3 f4 f5]
"""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ["GEM_VERSION"] = "v1_1"
import sys
import importlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import style as S
from style import COL, FS, MUTED, GRID, CM, W_CM, ROWNAME, C_V1, title
from config import OUT_OF, COMPARE, SITE_LIST as SITES, UNRELIABLE

F = importlib.import_module("20_figures")
C_V11 = COL["GEM-15"]
V1, V11 = "v1", "v1.1"
ROOT = {V1: OUT_OF["v1"], V11: OUT_OF["v1_1"]}
FOOT = "v1: hollow, v1.1: filled."
HEAD = {
    "f2": "GEM-15 v1.1 cuts its terrain error from ~1 m to 0.1–0.4 m",
    "f2b": "Common 10 m grid: GEM-15 terrain error drops from ~1 m (v1) to 0.1–0.4 m (v1.1)",
    "f3": "GEM-15 v1.1 is far below v1 in every slope class, now on par with the other DEMs",
    "f4": "Slope: from the largest error (v1) to the most accurate or tied (v1.1)",
    "f5": "Terrace risers: v1.1 is smoother than v1 and keeps about half as much of the step",
}


def head(fig, text):
    S.head(fig, text, tag="GEM-15 v1 vs v1.1")


def footnote(fig, extra="", flanders=True):
    S.note(fig, FOOT + (" " + S.FOOT_FLANDERS if flanders else "") + ("\n" + extra if extra else ""))


def save(fig, name):
    S.save(fig, COMPARE, f"{name}_v1_vs_v1.1")


def series(keys):
    """(version, dem key, label, colour, hollow): v1 first, then v1.1 and the others (from the v1.1 run)."""
    gem = [k for k, _, _ in keys if k.startswith("GEM")][0]
    return [(V1, gem, "GEM-15 v1", C_V1, True)] + [(V11, k, lab.replace("GEM-15", "GEM-15 v1.1"), c, False) for k, lab, c in keys]


def load(fn):
    return {v: pd.read_csv(ROOT[v] / fn) for v in (V1, V11)}


def dotplot(ax, Ms, measure, cls, ser, xlabel, xmax):
    off = np.linspace(0.3, -0.3, len(ser))
    for i, s in enumerate(SITES):
        y0 = len(SITES) - 1 - i
        if i % 2 == 0:
            ax.axhspan(y0 - 0.45, y0 + 0.45, color="#F1F5F9", zorder=0, lw=0)
        any_ = False
        for j, (ver, key, lab, c, hollow) in enumerate(ser):
            M = Ms[ver]
            r = M[(M.site == s) & (M.measure == measure) & (M.cls == cls) & (M.dem == key)]
            if not len(r) or not np.isfinite(r.iloc[0]["nmad"]):
                continue
            r = r.iloc[0]; y = y0 + off[j]; any_ = True
            ax.plot([r.nmad_lo, r.nmad_hi], [y, y], color=c, lw=1.4, solid_capstyle="butt", zorder=2)
            ax.plot(r.nmad, y, "o", ms=5.2, mfc="white" if hollow else c, mec=c, mew=1.5, zorder=3)
        if not any_:
            ax.text(0.02, y0, "no lidar DSM", transform=ax.get_yaxis_transform(), va="center", color=MUTED, **S.ITALIC)
    ax.set_yticks(range(len(SITES))); ax.set_yticklabels([ROWNAME[s] for s in SITES][::-1])
    for t, s in zip(ax.get_yticklabels(), SITES[::-1]):
        if s in UNRELIABLE:
            t.set_color(MUTED)
    ax.set_ylim(-0.6, len(SITES) - 0.4); ax.set_xlim(0, xmax); ax.set_xlabel(xlabel)
    ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)


def legend(lax, ser, ncol=3):
    h = [Line2D([], [], color=c, marker="o", ms=5.2, lw=1.4, mfc="white" if hol else c, mew=1.5) for _, _, _, c, hol in ser]
    lax.legend(h, [l for _, _, l, _, _ in ser], loc="center", ncol=ncol, frameon=False, handlelength=1.5,
               columnspacing=0.9, borderaxespad=0, handletextpad=0.4)


def two_panels(width_ratios=(1, 1), h_cm=12.0):
    fig = plt.figure(figsize=(W_CM * CM, h_cm * CM), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[0.11, 1], width_ratios=list(width_ratios))
    lax = fig.add_subplot(gs[0, :]); lax.set_axis_off()
    a0 = fig.add_subplot(gs[1, 0]); a1 = fig.add_subplot(gs[1, 1], sharey=a0)
    plt.setp(a1.get_yticklabels(), visible=False)
    return fig, (a0, a1), lax


def f2(grid="native"):
    Ms = load("metrics.csv" if grid == "native" else "metrics_10m.csv")
    dt = F.NATIVE if grid == "native" else F.GRID10
    ds = [(k, l.replace("GEM-15", "GEM-15 DSM") if k.startswith("GEM") else l, c) for k, l, c in dt if not k.startswith("FABDEM")]
    fig, axs, lax = two_panels((1.25, 1))
    dotplot(axs[0], Ms, "E elevation vs lidar DTM", F.OPEN, series(dt), "NMAD (m)", 1.9)
    title(axs[0], "a", "Terrain: DEM vs lidar DTM, open land")
    dotplot(axs[1], Ms, "S surface vs lidar DSM", "crop", series(ds), "NMAD (m)", 1.9)
    title(axs[1], "b", "Surface: vs lidar DSM, cropland")
    legend(lax, series(dt))
    head(fig, HEAD["f2" if grid == "native" else "f2b"])
    footnote(fig, "Bars: 95 % CI (2 km block bootstrap).")
    save(fig, "F2_scorecard" if grid == "native" else "F2b_scorecard_10m")


def f3():
    Ms = {v: d[d.measure == "K elevation by slope class, open land"] for v, d in load("metrics.csv").items()}
    ser = series(F.NATIVE)
    fig, axs = F.f3_layout()
    for k, s in enumerate(F.F3_SITES):
        for ver, key, lab, c, hollow in ser:
            M = Ms[ver]
            F.f3_series(axs[k], M[(M.site == s) & (M.dem == key)], c, hollow=hollow)
        F.f3_axes(axs[k], s, k, 2.0)
    F.f3_legend(fig, [Line2D([], [], color=c, marker="o", ms=4, lw=1.6, mfc="white" if h else c, mew=1.3) for _, _, _, c, h in ser],
                [l for _, _, l, _, _ in ser], 3)
    head(fig, HEAD["f3"])
    S.note(fig, FOOT + "  Open land (crop + grass); shading: 95 % CI (v1.1 and others);\nslope classes with < 500 cells "
                "not shown; Flevoland (flat polder) omitted.  " + S.FOOT_FLANDERS)
    save(fig, "F3_error_by_slope")


def f4():
    Ms = load("metrics.csv")
    fig, axs, lax = two_panels()
    m = "G slope vs lidar slope (deg)"
    dotplot(axs[0], Ms, m, F.OPEN, series(F.NATIVE), "NMAD of slope error (°)", 2.0)
    title(axs[0], "a", "Each DEM at its own resolution")
    dotplot(axs[1], Ms, m, F.OPEN, series(F.GRID30), "NMAD of slope error (°)", 2.0)
    title(axs[1], "b", "All at 30 m")
    legend(lax, series(F.NATIVE))
    head(fig, HEAD["f4"])
    footnote(fig, "Bars: 95 % CI (2 km block bootstrap).")
    save(fig, "F4_slope")


def f5():
    q = {v: F.true_step_tables(ROOT[v]) for v in (V1, V11)}
    fig = plt.figure(figsize=(W_CM * CM, 10.0 * CM), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1])
    ax = fig.add_subplot(gs[0])

    def it(g, res, others):
        return [(q[V11][g], f"lidar {res} m", COL["lidar_agg"], "lidar"), (q[V1][g], f"GEM-15 @{res}", C_V1, "hollow"),
                (q[V11][g], f"GEM-15 @{res}", C_V11, "fill")] + [(q[V11][g], f"{o} @{res}", COL[o], "fill") for o in others]
    F.bars_true_step(ax, [("10 m grid", it(1, 10, ["EEA-10", "FABDEM", "GLO-30"])), ("15 m grid", it(0, 15, ["EEA-10"])),
                          ("30 m grid", it(0, 30, ["EEA-10", "FABDEM", "GLO-30"]))])
    ax.set_ylim(0, 82); ax.set_yticks(range(0, 61, 10))
    h = [plt.Rectangle((0, 0), 1, 1, fc="white", ec=COL["lidar_agg"], hatch="////"),
         plt.Rectangle((0, 0), 1, 1, fc="white", ec=C_V1, lw=1.6), plt.Rectangle((0, 0), 1, 1, fc=C_V11)] + \
        [plt.Rectangle((0, 0), 1, 1, fc=COL[k]) for k in ("EEA-10", "FABDEM", "GLO-30")]
    ax.legend(h, ["lidar averaged (best possible)", "GEM-15 v1", "GEM-15 v1.1", "EEA-10", "FABDEM", "GLO-30"],
              frameon=False, loc="upper right", fontsize=FS, handlelength=1.2, ncol=2, columnspacing=0.8)
    title(ax, "a", f"{int(q[V11][0].n.iloc[0]):,} mapped risers ≥ 30 m apart")
    A1 = np.load(ROOT[V1] / "ES_Uxue" / "prep.npz"); A2 = np.load(ROOT[V11] / "ES_Uxue" / "prep.npz")
    r, d, z05, samp, rel = F.riser_profile(A2)
    axp = fig.add_subplot(gs[1])
    for lab, z, c_, lw, ls in (("lidar 0.5 m", z05, COL["lidar"], 1.0, "-"), ("lidar 15 m", samp(A2["ref15"], 15), COL["lidar_agg"], 1.4, (0, (3, 1.6))),
                               ("GEM-15 v1", samp(A1["gem15d"], 15), C_V1, 1.7, "-"), ("GEM-15 v1.1", samp(A2["gem15d"], 15), C_V11, 1.7, "-"),
                               ("EEA-10", samp(A2["eea15d"], 15), COL["EEA-10"], 1.3, "-"), ("GLO-30", samp(A2["glo30d"], 30), COL["GLO-30"], 1.3, "-")):
        axp.plot(d, rel(z), color=c_, lw=lw, ls=ls, label=lab, zorder=5 if lab == "lidar 0.5 m" else 3)
    F.riser_axes(axp, r)
    title(axp, "b", f"A {r['step_lidar 0.5 m']:.1f} m riser, v1 vs v1.1")
    head(fig, HEAD["f5"])
    footnote(fig, "Hatched: the lidar averaged to that grid (best possible). Bars: 95 % CI (2 km block bootstrap).", flanders=False)
    save(fig, "F5_terraces")


if __name__ == "__main__":
    for w in sys.argv[1:] or ["f2", "f2b", "f3", "f4", "f5"]:
        f2("10m") if w == "f2b" else globals()[w]()
