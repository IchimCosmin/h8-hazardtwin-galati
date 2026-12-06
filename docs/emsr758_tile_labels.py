"""Tile labels for the Galați event (14.09.2024) from the Copernicus EMS EMSR758 vector packages.

    python docs/emsr758_tile_labels.py <folder with the unzipped AOI03 FEP and DEL packages> docs/galati/emsr758_tiles.csv

EMSR758 mapped water only in AOI03 Pechea: a First Estimate Product (FEP) from the Sentinel-1 pass
of 2024-09-14 04:22 UTC and a delineation (DEL) from PAZ (X-band SAR) of 2024-09-15 15:59 UTC.
For AOIs Cudalbi, Jorăști and Liești the delineation was "not produced because of remote sensing
limitations". Packages: https://rapidmapping.emergency.copernicus.eu/backend/EMSR758/AOI03/
(FEP_PRODUCT/EMSR758_AOI03_FEP_PRODUCT_v1.zip, DEL_PRODUCT/EMSR758_AOI03_DEL_PRODUCT_v1.zip).

Output, one row per 5-km tile of the Galați grid: share of the tile inside the AOI and the
flooded area (km²) in FEP and in DEL. Needs geopandas.
"""
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from h8twin.galati import EPSG, TILE_M, make_grid  # noqa: E402

src, out = Path(sys.argv[1]), sys.argv[2]
grid = make_grid()
t = grid.tiles()
t["geometry"] = [box(grid.x0 + c * TILE_M, grid.y0 - (r + 1) * TILE_M, grid.x0 + (c + 1) * TILE_M, grid.y0 - r * TILE_M)
                 for r, c in zip(t.row, t.col)]
g = gpd.GeoDataFrame(t, geometry="geometry", crs=EPSG)


def layer(kind, name):
    p = next(src.rglob(f"EMSR758_AOI03_{kind}_PRODUCT_{name}_v1.shp"))
    return gpd.read_file(p).to_crs(EPSG).union_all()


aoi = layer("FEP", "areaOfInterestA")
g["aoi_frac"] = g.geometry.intersection(aoi).area / TILE_M ** 2
for kind in ("FEP", "DEL"):
    g[f"{kind.lower()}_km2"] = g.geometry.intersection(layer(kind, "observedEventA")).area / 1e6
g.drop(columns="geometry").round(4).to_csv(out, index=False)
print(g[g.aoi_frac > 0][["tile", "place", "aoi_frac", "fep_km2", "del_km2"]].round(3).to_string(index=False))
