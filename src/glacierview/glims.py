"""The GLIMS glacier inventory: which glaciers to study, and where they are.

`select_glaciers` turns the full inventory into the ~18k glaciers the project
pulls imagery for; `add_bounding_boxes` adds the region each Earth Engine
request is clipped to; `add_region_rollup` buckets GLIMS's many regional
centres into the five regions the analysis reports.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely
from shapely import affinity
from shapely.geometry.base import BaseGeometry

from glacierview import config
from glacierview.log import get_logger

logger = get_logger(__name__)

#: Outlines drawn before this are too old to pair with the Landsat archive's
#: well-covered years.
MIN_OUTLINE_DATE = pd.Timestamp("2005-01-01")
#: A judgement call to keep typical glaciers: nothing tiny, nothing unusually large.
AREA_RANGE_KM2 = (1, 50)
#: Regional centres to leave out: RGI, GlobGlacier and NSIDC are catch-alls whose
#: outlines duplicate or overlap the others; Svalbard and the Antarctic Peninsula
#: are ordinary regional centres.
EXCLUDED_REGIONS = (
    "Svalbard, Jan Mayen, and Bouvet",
    "Various (GlobGlacier)",
    "Randolph Glacier Inventory; Umbrella RC for merging the RGI into GLIMS",
    "Antarctic Peninsula",
    "Various (NSIDC)",
)
#: Regions the paper's training and inference SQL left out (``geog_area != 'Canada'``). GLIMS's
#: "Canada" centre holds only high-Arctic glaciers (80.6-83.1 N, Ellesmere Island), too far
#: north for NASADEM. The SQL includes them since 2026-12-08, when DEMs north of 60 N are filled
#: from Copernicus GLO-30; this only reproduces the paper's figures.
PAPER_EXCLUDED_REGIONS = ("Canada",)
#: How much to pad a glacier's envelope, so the scene shows its surroundings.
BBOX_SCALE = 1.1

#: GLIMS ``geog_area`` -> the analysis region. ("Caucausus" is the spelling the
#: Athena tables and SQL use; keep it.)
REGION_ROLLUP = {
    "Himalaya (India, Nepal, Bhutan)": "Asia",
    "China": "Asia",
    "Northern Cordillera": "North America",
    "Canada": "North America",
    "Argentina": "South America",
    "Asia": "Asia",
    "Alaska": "North America",
    "Caucausus Region": "Caucausus",
    "Norway": "Europe",
    "Swiss Alps": "Europe",
    "Cordillera Blanca, Peru": "South America",
    "Austrian Alps": "Europe",
    "Italy": "Europe",
    "Mongolia": "Asia",
    "Chile": "South America",
    "New Zealand": "Oceania",
    "Siberian Mountains": "Asia",
    "Central Asia": "Asia",
    "Prince William Sound": "North America",
    "Iran": "Caucausus",
    "Olympic Peninsula": "North America",
    "Russian Glaciers (exact boundaries of RC to be defined)": "Asia",
    "Chilean glaciers, between -18 and -56 degrees latitude": "South America",
    "Turkey": "Asia",
    "Coropuna, Peru": "South America",
    "Northern Siberia": "Asia",
}


def read_inventory(path: Path | None = None) -> gpd.GeoDataFrame:
    """The full GLIMS polygon inventory."""
    return gpd.read_file(path or config.glims_inventory_path())


def read_selection(path: Path | None = None) -> gpd.GeoDataFrame:
    """The selected glaciers written by `write_selection` (notebook 01)."""
    return gpd.read_file(path or config.glims_selection_path())


def recent_regional_outlines(inventory: pd.DataFrame) -> pd.DataFrame:
    """The outlines drawn after `MIN_OUTLINE_DATE` outside `EXCLUDED_REGIONS`, any size.

    The paper's selection before its area filter; a glacier may still have several outlines.
    """
    outline_date = pd.to_datetime(inventory["src_date"].str.split("T").str[0])
    steps = {
        f"outlined after {MIN_OUTLINE_DATE:%Y-%m-%d}": outline_date > MIN_OUTLINE_DATE,
        "not a catch-all region": ~inventory["geog_area"].isin(EXCLUDED_REGIONS),
    }
    logger.info("%d glaciers in the inventory", inventory["glac_id"].nunique())
    selected = inventory
    for label, keep in steps.items():
        selected = selected[keep.loc[selected.index]]
        logger.info("%d %s", selected["glac_id"].nunique(), label)
    return selected


def _repair(geometry: BaseGeometry) -> BaseGeometry:
    """A valid version of a GLIMS outline, covering what rasterising the original covers.

    About 2,500 recent outlines self-intersect. The "structure" method keeps
    each ring's interior as drawn; the default "linework" method can fill holes
    (nunataks) or drop lobes, changing some masks by over 50%. A dozen outlines
    have a hole larger than their shell, which "structure" empties; those fall
    back to "linework", keeping its polygons only.
    """
    if geometry.is_valid:
        return geometry
    repaired = shapely.make_valid(geometry, method="structure", keep_collapsed=False)
    if not repaired.is_empty:
        return repaired
    linework = shapely.make_valid(geometry)
    if linework.geom_type != "GeometryCollection":
        return linework
    polygons = [g for g in linework.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
    return shapely.union_all(polygons)


def latest_outlines(outlines: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Each glacier's latest outline, whole: one row per ``glac_id``.

    GLIMS can draw one analysis as several polygons, each a row with the same
    ``anlys_id`` and the analysis's total ``db_area``; they are merged into one
    geometry first, so no glacier is reduced to one of its pieces. The analysis
    kept is the one with the latest ``src_date``, then the latest
    ``anlys_time`` (same-date resubmissions), then the highest ``anlys_id``.
    Pass ``glac_bound`` rows only. Invalid (self-intersecting) polygons are
    repaired with `_repair`. A missing ``anlys_time`` or
    ``anlys_id`` counts as the oldest, and rows without ``anlys_id`` are never merged.
    """
    outlines = outlines.assign(geometry=outlines.geometry.map(_repair))
    pieces = outlines.duplicated(["glac_id", "anlys_id"], keep=False) & outlines["anlys_id"].notna()
    merged = outlines[pieces].dissolve(["glac_id", "anlys_id"], aggfunc="first", as_index=False)
    logger.info("merged %d pieces into %d outlines", pieces.sum(), len(merged))
    whole = pd.concat([outlines[~pieces], merged[outlines.columns]], ignore_index=True)
    order = whole.assign(
        _src=pd.to_datetime(whole["src_date"].str.split("T").str[0]),
        _anlys=pd.to_datetime(whole["anlys_time"].str.split("T").str[0], errors="coerce"),
    ).sort_values(["_src", "_anlys", "anlys_id"], kind="stable", na_position="first")
    latest = order.drop_duplicates("glac_id", keep="last")
    return gpd.GeoDataFrame(latest[outlines.columns], crs=outlines.crs)


def select_glaciers(inventory: pd.DataFrame) -> pd.DataFrame:
    """Narrow the inventory to recent, typical, regionally-specific glaciers.

    Keeps outlines drawn after `MIN_OUTLINE_DATE` outside `EXCLUDED_REGIONS`,
    and of those only glacier boundaries (``line_type == "glac_bound"``, not
    lakes, debris cover or rock). Each glacier is represented by its latest
    outline (`latest_outlines`), and kept if that outline's area is strictly
    inside `AREA_RANGE_KM2`. An older outline never stands in for a latest one
    outside the range.
    """
    selected = recent_regional_outlines(inventory)
    selected = selected[selected["line_type"] == "glac_bound"]
    logger.info("%d with a glacier boundary", selected["glac_id"].nunique())
    latest = latest_outlines(selected)
    low, high = AREA_RANGE_KM2
    latest = latest[latest["db_area"].between(low, high, inclusive="neither")]
    logger.info("%d whose latest outline is %s-%s km^2", len(latest), low, high)
    return latest.reset_index(drop=True)


def bounding_box(geometry: BaseGeometry, scale: float = BBOX_SCALE) -> list[tuple[float, float]]:
    """The geometry's envelope, scaled about its centre, as (lon, lat) corners."""
    envelope = affinity.scale(geometry.envelope, xfact=scale, yfact=scale)
    return [(float(x), float(y)) for x, y in envelope.exterior.coords]


def add_bounding_boxes(glaciers: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Add ``bboxes``: each glacier's padded envelope, stored as a string.

    A string because shapefiles cannot hold lists. Coordinates are plain
    floats: numpy 2's ``np.float64(...)`` repr makes the string overflow the
    shapefile's 254-character field limit, which truncates it.
    """
    return glaciers.assign(bboxes=[str(bounding_box(g)) for g in glaciers.geometry])


def parse_bounding_box(text: str) -> list[tuple[float, float]]:
    """Read a ``bboxes`` string back. Accepts the old ``np.float64(...)`` form."""
    return ast.literal_eval(re.sub(r"np\.float64\(([^)]*)\)", r"\1", text))


def add_region_rollup(glaciers: pd.DataFrame) -> pd.DataFrame:
    """Add ``geog_area_rollup``, the region each glacier is reported under."""
    return glaciers.assign(geog_area_rollup=glaciers["geog_area"].map(REGION_ROLLUP))


def write_selection(glaciers: gpd.GeoDataFrame, path: Path | None = None) -> Path:
    path = path or config.glims_selection_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    glaciers.to_file(path)
    logger.info("wrote %d glaciers to %s", len(glaciers), path)
    return path


def write_athena_table(glaciers: pd.DataFrame, path: Path | None = None) -> Path:
    """Write the selection as the Parquet file behind the Athena ``glims_18k`` table.

    Geometry is dropped (it does not survive the conversion), and integer
    columns are widened to int64 so the Parquet schema matches the table's,
    whatever width the shapefile reader picked.
    """
    path = path or config.GLIMS_PARQUET
    table = pd.DataFrame(glaciers.drop(columns="geometry", errors="ignore"))
    ints = table.select_dtypes("integer").columns
    table = table.astype(dict.fromkeys(ints, "int64"))
    table.to_parquet(path)
    logger.info("wrote %d glaciers to %s", len(table), path)
    return path
