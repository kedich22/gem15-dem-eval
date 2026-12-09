"""Figure style shared by 20-23: 16 cm wide, fonts >= 9 pt, PNG 300 dpi; fixed DEM colours (colour-blind safe Dark2)."""
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LightSource
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

# Inter if installed (falls back to Arial / DejaVu Sans)
for d in (Path(r"C:\Windows\Fonts"), Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft/Windows/Fonts",
          Path.home() / ".fonts", Path.home() / ".local/share/fonts", Path("/usr/share/fonts"), Path.home() / "Library/Fonts"):
    if d.is_dir():
        for f in list(d.glob("Inter*.tt[fc]")) + list(d.glob("**/Inter*.tt[fc]"))[:20]:
            try:
                fm.fontManager.addfont(str(f))
            except Exception:  # noqa: BLE001
                pass

SLATE, MUTED, GRID = "#0F172A", "#475569", "#CBD5E1"
FS, FS_T, FS_HEAD = 9.0, 10.0, 11.5
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Inter", "Arial", "DejaVu Sans"],
                     "font.size": FS, "axes.titlesize": FS_T, "axes.labelsize": FS, "xtick.labelsize": FS,
                     "ytick.labelsize": FS, "legend.fontsize": FS, "text.color": SLATE, "axes.edgecolor": MUTED,
                     "axes.labelcolor": SLATE, "xtick.color": SLATE, "ytick.color": SLATE, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "svg.fonttype": "none"})
COL = {"lidar": "#333333", "lidar_agg": "#888888", "GEM-15": "#d95f02", "FABDEM": "#7570b3", "GLO-30": "#1b9e77",
       "EEA-10": "#e6ab02"}
C_V1 = "#8c510a"            # GEM-15 v1 in the version comparisons (hollow, dark brown: apart from EEA-10 yellow); v1.1 = COL["GEM-15"]
TREE = "#4C9A5A"
W_CM = 16.0
CM = 1 / 2.54
NB, MINUS = chr(0xA0), chr(0x2212)
AUTHOR = "Andrei Kedich"
SITE_NAME = {"NL_Flat": "Flevoland (NL)", "NL_Limburg": "Zuid-Limburg (NL)", "ES_Uxue": "Uxue, Navarra (ES)",
             "BE_Flanders": "Haspengouw, Flanders (BE)", "BE_Wallonia": "Condroz, Wallonia (BE)"}
ROWNAME = {"NL_Flat": "Flevoland (NL)", "NL_Limburg": "Zuid-Limburg (NL)", "ES_Uxue": "Uxue (ES)",
           "BE_Flanders": "Flanders (BE)*", "BE_Wallonia": "Wallonia (BE)"}
SHORT = {"NL_Flat": "Flevoland", "NL_Limburg": "Zuid-Limburg", "ES_Uxue": "Uxue", "BE_Flanders": "Flanders*",
         "BE_Wallonia": "Wallonia"}
FOOT_FLANDERS = "* Flanders: lidar from 2014–15, less reliable."


# Regular-weight italic: matplotlib may pick a bold italic file when several Inter files are installed.
_IT = next((f.fname for f in fm.fontManager.ttflist
            if f.name.startswith("Inter") and f.style == "italic" and f.weight == 400), None)
ITALIC = dict(fontproperties=fm.FontProperties(fname=_IT, size=FS)) if _IT else dict(fontsize=FS, style="italic")


def credit(fig, fs=FS):
    """Author at the bottom right, under the note if there is one."""
    y = -0.01
    notes = [t for t in fig.texts if t.get_gid() == "note"]
    if notes:
        fig.canvas.draw()                              # run the layout, then put the note under everything else
        r = fig.canvas.get_renderer()
        for t in notes:
            t.set_visible(False)
        y0 = fig.get_tightbbox(r).y0 / fig.get_figheight()
        for t in notes:
            t.set_visible(True); t.set_y(min(t.get_position()[1], y0 - 0.01))
        bottom = min(t.get_window_extent(r).y0 for t in notes)
        y = fig.transFigure.inverted().transform((0, bottom))[1] - 0.005
    fig.text(1.0, y, AUTHOR, ha="right", va="top", fontsize=fs, color=MUTED)


def save(fig, folder, name, tight=True):
    folder.mkdir(parents=True, exist_ok=True)
    if tight:
        credit(fig)
        fig.savefig(folder / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    else:
        fig.savefig(folder / f"{name}.png", dpi=300)
    plt.close(fig)
    print("written", folder / f"{name}.png")


def title(ax, letter, text):
    ax.set_title(f"{letter}{NB}{NB}{text}" if letter else text, loc="left", fontsize=FS_T, fontweight="bold", pad=4)


def head(fig, text, tag=None, tag_color=COL["GEM-15"]):
    """Figure title (states the answer, centred) and an optional version tag at the top right."""
    if tag:
        fig.text(1.0, 1.0, tag, ha="right", va="bottom", fontsize=FS, color=tag_color, fontweight="bold", transform=fig.transFigure)
    fig.suptitle(text, x=0.5, ha="center", fontsize=FS_HEAD, fontweight="bold")


def note(fig, text, y=-0.01):
    """Short note below the figure: italic, muted."""
    fig.text(0.0, y, text, color=MUTED, ha="left", va="top", linespacing=1.25, gid="note", **ITALIC)


def fmt(v, nd=1):
    return "0.0" if abs(v) < 0.5 * 10 ** -nd else f"{v:+.{nd}f}".replace("-", MINUS)


def scalebar(ax, length, label, loc="lower left"):
    sb = AnchoredSizeBar(ax.transData, length, label, loc=loc, pad=0.3, borderpad=0.4, sep=2, size_vertical=0, color=SLATE,
                         frameon=True, label_top=True, fontproperties=fm.FontProperties(size=FS))
    sb.size_bar.get_children()[0].set_linewidth(2)
    sb.patch.set(boxstyle="round,pad=0.2", facecolor="white", edgecolor=MUTED, linewidth=0.5, alpha=0.9)
    ax.add_artist(sb)


def hillshade(z, res, ve=1.0):
    zf = np.where(np.isfinite(z), z, np.nanmean(z))
    hs = LightSource(azdeg=315, altdeg=45).hillshade(zf, vert_exag=ve, dx=res, dy=res)
    return np.where(np.isfinite(z), hs, np.nan)
