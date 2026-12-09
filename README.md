# GEM-15 against lidar: an independent check of v1 and v1.1

How good is **GEM-15**, Google's 15 m near-global elevation model
([Earth Engine dataset: v1](https://developers.google.com/earth-engine/datasets/catalog/projects_climate-and-sustainability_assets_gem-15_v1),
[v1.1](https://developers.google.com/earth-engine/datasets/catalog/projects_climate-and-sustainability_assets_gem-15_v1_1);
[preprint: Batchu et al. 2026](https://eartharxiv.org/repository/view/16034/)), for terrain work at field scale? This repository compares
GEM-15 (v1 and v1.1) and three public DEMs with airborne lidar at five sites in the Netherlands, Belgium and Spain.

The DEMs compared:
- GEM-15 surface (DSM) and bare-earth terrain (DTM);
- Copernicus DEM EEA-10 (10 m) and GLO-30 (30 m);
- FABDEM (30 m, GLO-30 with trees and buildings removed).

Three questions:
1. **Elevation and slope.** How large is the error against the lidar ground, on open land and by slope class?
2. **Terrace risers.** How much of a real 0.5–3 m terrace step does each DEM keep?
3. **GEM-15's bare-earth step.** On farmland, is the height GEM-15 removes between its DSM and DTM real crop, or does
   it push bare ground below the true surface?

Author: Andrei Kedich (KU Leuven).

## Main results

Error is measured as NMAD (1.4826 × median absolute deviation) after removing each DEM's constant offset on stable
ground. The bars and bands are 95 % spatial block-bootstrap intervals. Hollow = GEM-15 v1, filled = v1.1.

**Elevation and slope.** v1 was about 1 m off everywhere. v1.1 is at 0.1–0.4 m on open land, on par with the other
DEMs.

![Scorecard](figures/V1_scorecard.png)

**Error by slope.** Error grows with slope for every DEM. v1.1 is lowest or tied in most slope classes.

![Error by slope class](figures/F3_error_by_slope_v1_vs_v1.1.png)

**Terrace risers.** At 30 m every DEM loses the risers. At 15 m GEM-15 v1 kept 13 % of a real step, v1.1 6 % and
EEA-10 8 %, against 23 % for the lidar itself averaged to 15 m. v1.1 is smoother than v1.

![Terrace risers](figures/F5_terraces_v1_vs_v1.1.png)

**Bare-earth step on farmland.** v1's terrain model pushed bare fields below the true ground: up to 1 m lower for
every 1 m of "crop" it removed. v1.1 keeps the terrain on the ground and puts the removed height into the surface model.

![Parcel test](figures/V2_parcel_test.png)

![Two example fields](figures/V2_example_fields.png)

The same two fields as maps of the height GEM-15 removed:
[v1](figures/F6_bare_earth_step_v1.png), [v1.1](figures/F6_bare_earth_step_v1.1.png). The scripts also draw every
figure for each version separately.

## Sites and reference data

![Study sites](figures/F1_sites.png)

| Site | Landscape | Box | Lidar reference |
|---|---|---|---|
| Flevoland (NL) | flat clay polder, arable | 10 km | [AHN4](https://www.ahn.nl/) 0.5 m DTM/DSM, 2020–22 (from Earth Engine `AHN/AHN4`) |
| Zuid-Limburg (NL) | loess plateaus, dry valleys | 10 km | AHN4, as above |
| Uxue, Navarra (ES) | terraced hills, arable and vineyards | 14 × 16 km | [PNOA-LiDAR](https://centrodedescargas.cnig.es/) 0.5 m DTM, Jul–Sep 2024 (no DSM) |
| Haspengouw, Flanders (BE) | loess plateau, orchards | 13.5 km | [DHM Vlaanderen II](https://www.vlaanderen.be/datavindplaats) 1 m DTM/DSM, Mar 2014–15 * |
| Condroz, Wallonia (BE) | ridges and valleys, woodland | 13.5 km | [Relief de la Wallonie](https://geoportail.wallonie.be/) 0.5 m MNT/MNS, 2021–22 |

\* Flanders' lidar is 8–10 years older than GEM-15's imagery, so its results are marked as less reliable (hollow
markers).

**Terraces.** At Uxue, Prof. Josu Narbarte (Public University of Navarre, UPNA) mapped 2,168 terrace risers
(280 km) by hand on the lidar. These lines are unpublished and are not distributed here. They were filtered as follows:

| Step | Kept |
|---|---|
| Mapped riser lines | 2,168 |
| Lines ≥ 20 m long | 2,152 |
| Transects across them (one per ~100 m of line, > 60 m inside the site box) | 3,129 |
| Room to fit the step: next mapped riser ≥ 12 m away | 2,215 |
| Real step in the 0.5 m lidar (≥ 0.5 m, clean fit) | 1,150 risers |
| Risers ≥ 30 m from the next one (2 GEM-15 cells) | 534 risers |

The 1,150 risers have a median lidar step of 1.5 m (interquartile range 1.1–2.1 m).

## Data used

No data are included in this repository; the table lists the sources. Every input is public, except EEA-10
(eligible users only) and the terrace lines.

| Data | Where | Used in |
|---|---|---|
| GEM-15 v1 and v1.1 | Earth Engine `projects/climate-and-sustainability/assets/gem-15_v1`, `…/gem-15_v1_1` | 01 |
| Copernicus GLO-30 | Earth Engine `COPERNICUS/DEM/GLO30`; [Copernicus DEM](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM) | 01 |
| FABDEM v1-2 | Earth Engine `projects/sat-io/open-datasets/FABDEM`; [doi:10.5523/bris.s5hqmjcdj8yo2ibzi9b4ew3sn](https://doi.org/10.5523/bris.s5hqmjcdj8yo2ibzi9b4ew3sn) | 01 |
| Copernicus EEA-10 | Copernicus Data Space Ecosystem, collection `cop-dem-eea-10-laea-tif` (eligible users only) | 04 |
| ESA WorldCover 2021 v200 | Earth Engine `ESA/WorldCover/v200` | 01 |
| AHN4 | Earth Engine `AHN/AHN4` | 01 |
| PNOA-LiDAR DTM 0.5 m | [CNIG download centre](https://centrodedescargas.cnig.es/) | 02 |
| DHM Vlaanderen II, Relief de la Wallonie | Flemish and Walloon geoportals (links above) | 03 |
| Crop parcels 2023, NL | [BRP gewaspercelen (PDOK)](https://www.pdok.nl/) | 06 |
| Crop parcels 2023, BE | Flanders Landbouwgebruikspercelen; Wallonia SIGEC parcelles agricoles | 06 |
| SIGPAC Navarra | [fiboa es_nc GeoParquet](https://data.source.coop/fiboa/es-nc/es_nc.parquet) | 06 |

## Method in brief

- **Grids.** Everything is compared on GEM-15's native 15 m UTM grid and on a nested 30 m grid. The lidar is
  area-averaged onto each grid; only GLO-30 and FABDEM are resampled (bilinear, at 30 m). A common 10 m grid
  (script 13) repeats the test at EEA-10's resolution.
- **Masks.** Cells must have > 95 % lidar cover. Water, buildings and real change (|GEM-15 DSM − lidar DSM| > 5 m
  outside trees) are removed.
- **Debiasing.** Each DEM's median offset to the lidar on stable ground (flat built or bare cells; at Uxue, flat smooth
  crop and grass) is subtracted. The same cells are used for every DEM, so datum differences drop out. Co-registration
  is checked by a ±1 pixel grid search; a shift is applied only if it is > 0.25 px and lowers the RMSE by > 1 %.
  GEM-15 never needed one.
- **Accuracy.** Median, NMAD and LE90 for each site, DEM and land-cover class, plus slope error (Zevenbergen–Thorne).
  CIs come from 1000 draws of 2 km blocks, paired across DEMs.
- **Risers.** Least-squares fit z = a + b·d + s·[d > 0] across each transect, skipping ±2 m around the riser face.
  The share kept is DEM step / lidar 0.5 m step, reported as the median with a block CI.
- **Bare-earth test.** For each 2023 parcel, take the median GEM-15 DSM − DTM ("height removed") and the median DSM and
  DTM error against the lidar. Each is expressed relative to the parcels within 500 m. The DSM and DTM anomalies are then
  regressed on the removal anomaly, with a 1 km block CI and a Theil–Sen check.
  - If the removed height is real crop, the DSM rises by 1 m per 1 m removed and the DTM by 0 m.
  - If it is spurious, the DSM rises by 0 m and the DTM drops by 1 m.

## Code

All scripts are in [code/](code/).

| Step | Script | What it does |
|---|---|---|
| Data | `01_gee_export.py` | GEM-15, GLO-30, FABDEM, WorldCover and AHN4 from Earth Engine, on GEM-15's grid for each site |
| | `02_lidar_uxue.py`, `03_lidar_belgium.py` | Spanish and Belgian lidar, area-averaged onto the same grids |
| | `04_eea10_download.py`, `05_eea10_grid.py` | EEA-10 from the Copernicus Data Space (own account needed), onto the same grids |
| | `06_parcels.py` | 2023 crop parcels clipped to the sites |
| Analysis | `10_prepare.py` | masks, stable-ground debiasing, co-registration check |
| | `11_accuracy.py` | elevation, surface and slope accuracy with block-bootstrap CIs |
| | `12_risers.py` | terrace riser transects and the share of the true step kept |
| | `13_common_10m.py` | the same tests with all DEMs on a common 10 m grid |
| | `14_bare_earth_test.py` | parcel test of GEM-15's bare-earth step |
| Figures | `20_figures.py`, `21_fig_bare_earth.py` | F1–F6 for one GEM-15 version |
| | `22_compare_versions.py`, `23_overlay_versions.py` | v1 vs v1.1 figures |

Shared settings (sites, paths, GEM-15 version) are in [config.py](code/config.py), helpers in [common.py](code/common.py). 

## Caveats

- **Flanders.** The lidar was flown in 2014–15, so land change since then inflates every DEM's error there.
- **Uxue.** There is no lidar DSM, and stable ground falls back to flat smooth cropland and grassland.
- **Scope.** The test targets farmland: five agricultural landscapes in western Europe, from a flat polder to terraced
  hills.

## Licence

Code: MIT. Figures: CC BY 4.0. See [LICENSE](LICENSE).
