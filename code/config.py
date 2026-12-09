"""Shared configuration: sites, paths, GEM-15 version.

Data layout (root = $GEM15_DATA, default data/ at the repo root):
  raw/                      downloads (see README, "Data")
  grids/<site>/             every DEM and the lidar on the site's grid (shared by both GEM-15 versions),
                            except GEM-15 itself: gem15_v1.tif, gem15_v1_1.tif
  results/<version>/        tables and figures per GEM-15 version (v1, v1_1); results/compare/ for v1 vs v1.1
Select the GEM-15 version with $GEM_VERSION (v1 or v1_1, default v1_1).

All analysis grids are GEM-15's native UTM grid (15 m), with a 30 m grid of the same origin (2 x 2 GEM-15 cells)
for GLO-30 / FABDEM, and a 5 m lidar grid (3 x 3 per GEM-15 cell). Site boxes are snapped to 30 m so the grids nest.
"""
import os
from pathlib import Path

GEM_VERSION = os.environ.get("GEM_VERSION", "v1_1")
assert GEM_VERSION in ("v1", "v1_1"), GEM_VERSION
VERSION_LABEL = {"v1": "GEM-15 v1", "v1_1": "GEM-15 v1.1"}

DATA = Path(os.environ.get("GEM15_DATA", Path(__file__).resolve().parent.parent / "data"))
RAW = Path(os.environ.get("GEM15_RAW", DATA / "raw"))
GRIDS = DATA / "grids"
RESULTS = DATA / "results"
OUT = RESULTS / GEM_VERSION               # this version's results
OUT_OF = {v: RESULTS / v for v in ("v1", "v1_1")}
COMPARE = RESULTS / "compare"             # v1 vs v1.1 figures
for p in (GRIDS, OUT):
    p.mkdir(parents=True, exist_ok=True)


def gem_path(site, version=GEM_VERSION):
    return GRIDS / site / f"gem15_{version}.tif"


# Earth Engine (01_gee_export.py only)
EE_PROJECT = os.environ.get("EE_PROJECT", "")
GEM15_ASSET = {v: f"projects/climate-and-sustainability/assets/gem-15_{v}" for v in ("v1", "v1_1")}

# Local inputs (see README for sources). Override with environment variables if stored elsewhere.
UXUE_DTM = Path(os.environ.get("GEM15_UXUE_DTM", RAW / "pnoa" / "UXUE_dem_0p5m_ETRS89_UTM30N.tif"))
UXUE_LINES = Path(os.environ.get("GEM15_UXUE_LINES", RAW / "uxue_terraces" / "Uxue_terraces.shp"))
BRP_2023 = RAW / "brp" / "brpgewaspercelen_definitief_2023.gpkg"
SIGPAC = RAW / "sigpac" / "es_nc.parquet"
BE_LIDAR = {
    "BE_Flanders": dict(
        dtm=[RAW / "flanders" / "dhm" / f"DHMVIIDTMRAS1m_{k}_LB72" / "GeoTIFF" / f"DHMVIIDTMRAS1m_{k}.tif" for k in ("k33", "k34")],
        dsm=[RAW / "flanders" / "dhm" / f"DHMVIIDSMRAS1m_{k}_LB72" / "GeoTIFF" / f"DHMVIIDSMRAS1m_{k}.tif" for k in ("k33", "k34")]),
    "BE_Wallonia": dict(
        dtm=[RAW / "wallonia" / "dem" / "MNT" / "RELIEF_WALLONIE_MNT_50CM_2021_2022.tif"],
        dsm=[RAW / "wallonia" / "dem" / "MNS" / "RELIEF_WALLONIE_MNS_50CM_2021_2022.tif"]),
}
BE_PARCELS_2023 = {"BE_Flanders": RAW / "flanders" / "parcels" / "2023" / "parcels.gpkg",
                   "BE_Wallonia": RAW / "wallonia" / "parcels" / "2023" / "parcels.gpkg"}
EEA10 = RAW / "eea10"     # <site>/eea10_dem.tif (04_eea10_download.py): EPSG:3035, EGM2008 heights, a DSM
GISCO = Path(os.environ.get("GEM15_GISCO", RAW / "gisco" / "CNTR_RG_01M_2020_3035.gpkg"))   # F1 locator maps only

SITE_LIST = ["NL_Flat", "NL_Limburg", "ES_Uxue", "BE_Flanders", "BE_Wallonia"]
# Site boxes in the GEM-15 tile CRS (xmin, ymin, xmax, ymax), multiples of 30 m.
SITES = {
    "NL_Flat": dict(          # Flevoland, arable polder east of Dronten; AHN4 (2020-22)
        crs="EPSG:32631", center_lonlat=(5.74, 52.52), size=10_000, ref="AHN4", tiles_prefix="gem-15_w5"),
    "NL_Limburg": dict(       # Zuid-Limburg loess: Gulpen - Wittem - Eys plateaus and dry valleys; AHN4
        crs="EPSG:32631", center_lonlat=(5.88, 50.81), size=10_000, ref="AHN4", tiles_prefix="gem-15_w5"),
    "ES_Uxue": dict(          # Navarra, terraced hills; PNOA-LiDAR 0.5 m DTM (2024); box = lidar extent on the 30 m grid
        crs="EPSG:32630", bbox=(616800, 4696050, 630570, 4711890), ref="PNOA", tiles_prefix="gem-15_wm2"),
    "BE_Flanders": dict(      # Haspengouw loess (Tongeren-Riemst); DHM Vlaanderen II 1 m, flown Mar 2014/2015
        crs="EPSG:32631", bbox=(667170, 5627430, 680670, 5640930), ref="DHMV2", tiles_prefix="gem-15_w5"),
    "BE_Wallonia": dict(      # Condroz (Havelange); Relief Wallonie 50 cm 2021-22
        crs="EPSG:32631", bbox=(652200, 5577090, 665700, 5590590), ref="WAL2122", tiles_prefix="gem-15_w5"),
}
UNRELIABLE = {"BE_Flanders"}   # lidar flown 8-10 years before GEM-15's imagery

WC_NAMES = {10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built",
            60: "bare", 70: "snow", 80: "water", 90: "wetland", 95: "mangrove", 100: "moss"}
SLOPE_EDGES = [0, 2, 5, 10, 20, 90]
SLOPE_LABELS = ["0-2", "2-5", "5-10", "10-20", ">20"]
