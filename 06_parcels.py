"""Step 6 - 2023 agricultural parcels clipped to the site boxes (>= 0.5 ha), one layout for all sites.

  NL   BRP gewaspercelen 2023 (definitief, PDOK)        -> grids/<site>/parcels_2023.gpkg
  BE   Flanders Landbouwgebruikspercelen (AGPA) 2023,
       Wallonia SIGEC parcelles agricoles 2023           -> grids/<site>/parcels_2023.gpkg
  ES   SIGPAC recintos for Navarra (fiboa es_nc GeoParquet; land use, not crop) -> grids/ES_Uxue/sigpac.gpkg
Columns (NL / BE): category (Bouwland = arable / Grasland = grassland / Overig = other), gewas (crop name),
winter (winter wheat or winter barley).
python 06_parcels.py   (after 01 / 02 / 03, which write each site.json)
"""
import json
import geopandas as gpd
import pyogrio
from pyproj import Transformer
from shapely.geometry import box
from config import BRP_2023, BE_PARCELS_2023, SIGPAC, GRIDS

# Flanders: maincropgroup_title -> category
FL_OTHER = {"Fruit en Noten", "Houtachtige gewassen", "Landbouwinfrastructuur", "Water"}
FL_WINTER = {"Wintertarwe", "Wintergerst"}
# Wallonia: CROP_ID (EU LPIS class) -> category; temporary grass (62/63) counted as Grasland, as in the BRP
WA_GRASS_ID = {"pasturesAndMeadows", "roughGrazing", "permanentGrasslandNotUsed"}
WA_GRASS_CODE = {"62", "63"}
WA_OTHER_ID = {"fallowLand", "permanentCropsForHumanConsumption", "otherPermanentCrop", "nurseries", "otherArableCrops"}
WA_WINTER = {"311", "321"}
NL_WINTER = {"Tarwe, winter-", "Gerst, winter-"}


def meta(site):
    return json.loads((GRIDS / site / "site.json").read_text())


def netherlands(site):
    m = meta(site); xmin, ymin, xmax, ymax = m["bbox"]
    layer = pyogrio.list_layers(BRP_2023)[0][0]
    t = Transformer.from_crs(m["crs"], "EPSG:28992", always_xy=True)
    xs, ys = t.transform([xmin, xmin, xmax, xmax], [ymin, ymax, ymin, ymax])
    g = gpd.read_file(BRP_2023, layer=layer, bbox=(min(xs) - 100, min(ys) - 100, max(xs) + 100, max(ys) + 100)).to_crs(m["crs"])
    g = g[g.intersects(box(xmin, ymin, xmax, ymax))]
    g = g[g.geometry.area >= 5000].reset_index(drop=True)
    return g.assign(winter=g.gewas.isin(NL_WINTER))[["category", "gewas", "winter", "geometry"]]


def flanders(g):
    grp = g.maincropgroup_title.fillna("")
    cat = grp.map(lambda x: "Grasland" if x == "Grasland" else ("Overig" if x in FL_OTHER or x == "" else "Bouwland"))
    cat[g.maincrop_title.fillna("").str.contains("hoogstam")] = "Overig"
    return g.assign(category=cat, gewas=g.maincrop_title, winter=g.maincrop_title.isin(FL_WINTER))


def wallonia(g):
    code = g.crop_code.astype(str)
    cat = g.CROP_ID.map(lambda x: "Grasland" if x in WA_GRASS_ID else ("Overig" if x in WA_OTHER_ID else "Bouwland"))
    cat[code.isin(WA_GRASS_CODE)] = "Grasland"
    return g.assign(category=cat, gewas=g.crop_name, winter=code.isin(WA_WINTER))


def belgium(site, fn):
    m = meta(site)
    g = fn(gpd.read_file(BE_PARCELS_2023[site]).to_crs(m["crs"]))
    g = g[g.intersects(box(*m["bbox"])) & (g.geometry.area >= 5000)].reset_index(drop=True)
    return g[["category", "gewas", "winter", "geometry"]]


def spain():
    m = meta("ES_Uxue"); xmin, ymin, xmax, ymax = m["bbox"]
    g = gpd.read_parquet(SIGPAC, bbox=(xmin, ymin, xmax, ymax))
    g = g[g.intersects(box(xmin, ymin, xmax, ymax))].to_crs(m["crs"])
    g["use"] = g["crop:code"]; g["use_name"] = g["crop:name"]
    return g[["id", "use", "use_name", "determination_datetime", "geometry"]]


def main():
    for site in ("NL_Flat", "NL_Limburg"):
        g = netherlands(site); g.to_file(GRIDS / site / "parcels_2023.gpkg", driver="GPKG")
        print(site, len(g), g.category.value_counts().to_dict())
    for site, fn in (("BE_Flanders", flanders), ("BE_Wallonia", wallonia)):
        g = belgium(site, fn); g.to_file(GRIDS / site / "parcels_2023.gpkg", driver="GPKG")
        print(site, len(g), g.category.value_counts().to_dict())
    g = spain(); g.to_file(GRIDS / "ES_Uxue" / "sigpac.gpkg", driver="GPKG")
    print("ES_Uxue SIGPAC recintos", len(g))


if __name__ == "__main__":
    main()
