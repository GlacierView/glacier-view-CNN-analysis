"""Turn a landing zone into the flat tables behind the Athena database.

Four tables, one row per scene, all keyed on ``file_name``:

* `parse_pull_log` — what the pull logged (CRS, cloud cover, quality).
* `scan_scenes` — file attributes (date, satellite, size) and image
  attributes (shape, bounds, EPSG, zero/no-data/negative pixel counts).
* `read_ee_metadata` — Earth Engine's own per-scene metadata, flattened.

`scan_qa` adds a fifth: how much of each scene's box, and of the glacier, its
QA band flags as cloud or snow. It is new (December 2026) and isn't an Athena
table yet; join it on ``file_name``.

The scene catalogue (`CATALOGUE_COLUMNS`) replaces all of these for new pulls:
one row per candidate scene, written by `earthengine.EePull.catalogue` before
anything is downloaded, and chosen from with DuckDB (`glacierview.selection`).
`catalogue_from_files` builds the same table for scenes already on disk.

The SQL in ``sql/`` filters on these to choose training and inference scenes.
Athena reads the CSVs by column position, so column order is part of the
contract: keep the ``*_COLUMNS`` lists stable.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.features import rasterize
from tqdm import tqdm

from glacierview import bands, rasters
from glacierview.log import get_logger

logger = get_logger(__name__)

FILE_ATTRIBUTE_COLUMNS = ["file_name", "src_date", "landsat", "file size in bytes"]
IMAGE_ATTRIBUTE_COLUMNS = [
    "file_name", "height_in_pixels", "width_in_pixels", "left_bound", "right_bound",
    "top_bound", "bottom_bound", "num_of_bands", "epsg_code", "no_data_val",
    "pixel_width_res", "pixel_height_res", "zero_pixel_count", "no_data_pixel_count",
    "negative_pixel_count",
]
#: From `scan_qa`. Fractions are of the pixels that hold data; ``cloudy`` is any
#: of `bands.QA_CLOUDY_BITS`. The ``glacier_`` columns cover the GLIMS outline
#: only, and are blank when no outline was given.
QA_ATTRIBUTE_COLUMNS = [
    "file_name", "valid_pixels", "cloudy_fraction", "cloud_fraction", "cloud_shadow_fraction",
    "cirrus_fraction", "snow_fraction", "glacier_pixels", "glacier_cloudy_fraction",
    "glacier_snow_fraction",
]
#: Earth Engine properties, in table order. Each column is the lower-cased
#: property name; properties a satellite does not report are left blank.
EE_PROPERTIES = [
    "algorithm_source_surface_reflectance", "algorithm_source_surface_temperature",
    "cloud_cover", "cloud_cover_land", "collection_category", "data_source_air_temperature",
    "data_source_elevation", "data_source_ozone", "data_source_pressure",
    "data_source_reanalysis", "data_source_water_vapor", "date_product_generated",
    "earth_sun_distance", "geometric_rmse_model", "geometric_rmse_model_x",
    "geometric_rmse_model_y", "ground_control_points_model", "ground_control_points_version",
    "l1_date_product_generated", "l1_landsat_product_id", "l1_processing_level",
    "l1_processing_software_version", "landsat_product_id", "landsat_scene_id",
    "processing_level", "processing_software_version", "scene_center_time", "sensor_id",
    "spacecraft_id", "sun_azimuth", "sun_elevation", "wrs_path", "wrs_row", "image_quality",
    "image_quality_oli", "image_quality_tirs", "temperature_maximum_band_st_b6",
    "temperature_minimum_band_st_b6", "ephemeris_type",
    "data_source_tirs_stray_light_correction", "geometric_rmse_verify",
    "ground_control_points_verify", "roll_angle", "target_wrs_path", "target_wrs_row",
    "temperature_maximum_band_st_b10", "temperature_minimum_band_st_b10", "tirs_ssm_model",
]


def glacier_ids(landsat_dir: Path) -> list[str]:
    """The per-glacier directories under a landing zone's ``landsat/``."""
    dirs = (p for p in Path(landsat_dir).iterdir() if p.is_dir())
    return sorted(p.name for p in dirs if not p.name.startswith("."))


def parse_pull_log(path: Path) -> pd.DataFrame:
    """One row per logged scene, from a pull log written by `EePull`.

    Lines look like ``<date> <time>,<ms>:INFO:GLIMSID:<id>; CRS:EPSG:<code>;
    CLOUD_COVER:<x>; CLOUD_COVER_LAND:<x>; SCENE_CENTER_TIME:<hh:mm:ss>;
    IMAGE_QUALITY[_OLI]:<x>; ...`` — so the fields are found by position.
    """
    log = pd.read_csv(path, sep=";", header=None, dtype=str)

    def value(column: int) -> pd.Series:
        return log[column].str.split(":", n=1).str[1]

    stamp, rest = log[0].str.split(",", n=1).str[0], log[0].str.split(",", n=1).str[1]
    return pd.DataFrame({
        "ee_pull_date": stamp,
        "glims_id": rest.str.split(":").str[3],
        "espg_crs": log[1].str.split(":").str[2],
        "cloud_cover": value(2),
        "cloud_cover_land": value(3),
        "scene_center_time": value(4),
        "image_quality": value(5),
    })


def _image_attributes(path: Path) -> list | None:
    """One `IMAGE_ATTRIBUTE_COLUMNS` row, or None if the raster cannot be read."""
    with rasterio.open(path) as src:
        try:
            raster = src.read()
        except RasterioIOError:  # a few exported tifs are truncated
            return None
        return [
            path.name, src.height, src.width, src.bounds.left, src.bounds.right,
            src.bounds.top, src.bounds.bottom, src.count, src.crs.to_epsg(), src.nodata,
            src.res[0], src.res[1], np.sum(raster == 0), np.sum(raster == src.nodata),
            np.sum(raster < 0),
        ]


def scan_scenes(landsat_dir: Path, glims_ids: Iterable[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """File and image attributes for every scene of the given glaciers.

    Every pixel is read, so over a full landing zone this is slow and
    disk-bound. Unreadable rasters keep their file row but get no image row.
    """
    files, images = [], []
    for glims_id in tqdm(list(glims_ids)):
        for path in sorted((Path(landsat_dir) / glims_id).glob("*.tif")):
            _, src_date, landsat, *_ = path.stem.split("_")
            files.append([path.name, src_date, landsat, path.stat().st_size])
            if (row := _image_attributes(path)) is not None:
                images.append(row)
    return (pd.DataFrame(files, columns=FILE_ATTRIBUTE_COLUMNS),
            pd.DataFrame(images, columns=IMAGE_ATTRIBUTE_COLUMNS))


def _qa_attributes(path: Path, outline=None) -> list | None:
    """One `QA_ATTRIBUTE_COLUMNS` row, or None if the raster cannot be read.

    Args:
        outline: the glacier's GLIMS outline, a shapely geometry in EPSG:4326.
    """
    satellite = path.name.split("_")[2].lower()
    with rasterio.open(path) as src:
        index = bands.band_positions(satellite, src.count)["qa_pixel"]
        try:
            qa = src.read(index + 1)
        except RasterioIOError:
            return None
        glacier = None
        if outline is not None:
            shape = gpd.GeoSeries([outline], crs="EPSG:4326").to_crs(src.crs).iloc[0]
            glacier = rasterize([shape], out_shape=qa.shape, transform=src.transform,
                                fill=0, default_value=1, dtype="uint8").astype(bool)

    def bit(name: str) -> np.ndarray:
        return (qa & (1 << bands.QA_BITS[name])) != 0

    valid = (qa > 0) & ~bit("fill")
    cloudy = np.zeros_like(valid)
    for name in bands.QA_CLOUDY_BITS:
        cloudy |= bit(name)

    def share(flags: np.ndarray, where: np.ndarray) -> float:
        n = where.sum()
        return float((flags & where).sum() / n) if n else np.nan

    row = [path.name, int(valid.sum()), share(cloudy, valid), share(bit("cloud"), valid),
           share(bit("cloud_shadow"), valid), share(bit("cirrus"), valid),
           share(bit("snow"), valid)]
    if glacier is None:
        return [*row, np.nan, np.nan, np.nan]
    inside = valid & glacier
    return [*row, int(inside.sum()), share(cloudy, inside), share(bit("snow"), inside)]


def scan_qa(landsat_dir: Path, glims_ids: Iterable[str], outlines=None) -> pd.DataFrame:
    """`QA_ATTRIBUTE_COLUMNS` for every scene of the given glaciers.

    Reads only each file's QA_PIXEL band, so it is much faster than
    `scan_scenes`. It works on files from any pull, since every layout keeps
    QA_PIXEL.

    Args:
        outlines: ``{glims_id: geometry}`` in EPSG:4326, such as
            ``glims.read_selection().set_index("glac_id").geometry``, for the
            ``glacier_`` columns.

    The cloud and snow flags are Landsat's own (CFMask), which often mistake
    snow for cloud over ice. Check them against the imagery before filtering on them.
    """
    rows = []
    for glims_id in tqdm(list(glims_ids)):
        outline = None if outlines is None else outlines.get(glims_id)
        for path in sorted((Path(landsat_dir) / glims_id).glob("*.tif")):
            if (row := _qa_attributes(path, outline)) is not None:
                rows.append(row)
    return pd.DataFrame(rows, columns=QA_ATTRIBUTE_COLUMNS)


def read_metadata_list(path: Path) -> list[dict]:
    """The ``getInfo()`` dicts `EePull` saved as a one-column CSV of reprs."""
    saved = pd.read_csv(path, index_col=0)
    return [] if saved.empty else [ast.literal_eval(text) for text in saved.iloc[:, 0]]


def _flatten(record: dict, glims_id: str, include_version: bool) -> dict:
    # ids look like LANDSAT/LC08/C02/T1_L2/LC08_195028_20130411
    id_parts = record["id"].split("_")
    satellite, date = f"L{int(id_parts[1][-2:])}", id_parts[-1]
    src_date = f"{date[:4]}-{date[4:6]}-{date[6:]}"
    props = record["properties"]
    row = {"file_name": f"{glims_id}_{src_date}_{satellite}_C02_T1_L2_SR.tif"}
    if include_version:
        row["version"] = str(record["version"])
    row |= {"src_date": src_date, "ee_identifier": record["id"], "glims_id": glims_id}
    row |= {name: props.get(name.upper(), "") for name in EE_PROPERTIES}
    return row


def read_ee_metadata(
    landsat_dir: Path, glims_ids: Iterable[str], *, include_version: bool = False
) -> pd.DataFrame:
    """Earth Engine's metadata for every scene, one row per ``file_name``.

    Two different scenes (adjacent WRS rows, same date) can share a file name,
    because the name has no path/row. Pulls before December 2026 saved both,
    and the first record is kept (the file on disk may be the other scene).
    Later pulls save one scene per date, so nothing is dropped.
    ``include_version`` adds the column the training table carries and the
    inference table does not.
    """
    rows = []
    for glims_id in tqdm(list(glims_ids)):
        for path in sorted((Path(landsat_dir) / glims_id / "meta_data").glob("metadata_list_*")):
            rows += [_flatten(r, glims_id, include_version) for r in read_metadata_list(path)]
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    deduped = table.drop_duplicates("file_name").sort_values("file_name", ignore_index=True)
    logger.info("%d scenes (%d duplicate records dropped)", len(deduped), len(table) - len(deduped))
    return deduped


# --------------------------------------------------------------------------- #
# The scene catalogue
# --------------------------------------------------------------------------- #

#: One row per candidate scene, with its pandas type. `earthengine.EePull.catalogue`
#: writes it before anything is downloaded, and `catalogue_from_files` writes
#: the same for scenes already on disk. ``sql/select_scenes.sql`` chooses from
#: it (`selection.select_scenes`).
#:
#: ``box_`` columns cover the glacier's bounding box, ``glacier_`` its GLIMS
#: outline. ``coverage`` is the share inside the scene's footprint; ``valid`` the
#: share holding data, so Landsat 7's scan-line gaps count against it; ``cloudy``
#: the share of valid pixels that QA_PIXEL flags as cloud or cirrus
#: (`bands.QA_CLOUDY_BITS`). Null where there is nothing to measure.
#: ``file_name`` is the name the scene has on disk and in a cube; two
#: candidates share it when the glacier sits in the overlap of two WRS rows.
CATALOGUE_COLUMNS = {
    "file_name": "string", "glims_id": "string", "date": "datetime64[ns]",
    "satellite": "string", "ee_id": "string", "wrs_path": "Int64", "wrs_row": "Int64",
    "epsg": "Int64", "cloud_cover": "Float64", "cloud_cover_land": "Float64",
    "image_quality": "Int64", "sun_elevation": "Float64", "scene_center_time": "string",
    "box_coverage": "Float64", "box_valid": "Float64", "box_cloudy": "Float64",
    "glacier_valid": "Float64", "glacier_cloudy": "Float64",
    #: "earthengine" or "files".
    "source": "string",
}
_FRACTIONS = ("box_coverage", "box_valid", "box_cloudy", "glacier_valid", "glacier_cloudy")


def catalogue_frame(rows: Iterable[dict]) -> pd.DataFrame:
    """Rows as a catalogue table, in `CATALOGUE_COLUMNS`' order and types."""
    frame = pd.DataFrame(list(rows), columns=list(CATALOGUE_COLUMNS))
    for column in _FRACTIONS:
        # Earth Engine can't set null, so it writes -1 for "nothing to measure".
        values = pd.to_numeric(frame[column], errors="coerce")
        frame[column] = values.where(values >= 0)
    return frame.astype(CATALOGUE_COLUMNS)


def catalogue_record(glims_id: str, info: dict, stats: dict, source: str) -> dict:
    """One catalogue row from an Earth Engine ``getInfo()`` dict and the scene's fractions.

    ``stats`` has the `CATALOGUE_COLUMNS` fractions. The file name, date and
    satellite come from the image id, as `read_ee_metadata` derives them.
    """
    row = _flatten(info, glims_id, include_version=False)
    props = info.get("properties", {})
    quality = props.get("IMAGE_QUALITY", props.get("IMAGE_QUALITY_OLI"))
    crs = (info.get("bands") or [{}])[0].get("crs", "")
    return {
        "file_name": row["file_name"], "glims_id": glims_id, "date": row["src_date"],
        "satellite": row["file_name"].split("_")[2], "ee_id": info["id"],
        "wrs_path": props.get("WRS_PATH"), "wrs_row": props.get("WRS_ROW"),
        "epsg": int(crs.split(":")[1]) if crs.startswith("EPSG:") else None,
        "cloud_cover": props.get("CLOUD_COVER"), "cloud_cover_land": props.get("CLOUD_COVER_LAND"),
        "image_quality": quality, "sun_elevation": props.get("SUN_ELEVATION"),
        "scene_center_time": props.get("SCENE_CENTER_TIME"),
        **{k: stats.get(k) for k in _FRACTIONS}, "source": source,
    }


def qa_fractions(qa: np.ndarray, glacier: np.ndarray | None = None) -> dict:
    """The catalogue's fractions from a QA_PIXEL band on the glacier's grid.

    ``qa`` is 0 outside the scene's footprint. ``glacier`` is the GLIMS outline
    on the same grid (`training.rasterize_outline`), or None.
    """
    inside = qa > 0
    valid = inside & ((qa & (1 << bands.QA_BITS["fill"])) == 0)
    cloudy = np.zeros_like(valid)
    for name in bands.QA_CLOUDY_BITS:
        cloudy |= (qa & (1 << bands.QA_BITS[name])) != 0

    def share(flags, where) -> float | None:
        n = where.sum()
        return float((flags & where).sum() / n) if n else None

    everywhere = np.ones_like(valid)
    out = {"box_coverage": share(inside, everywhere), "box_valid": share(valid, everywhere),
           "box_cloudy": share(cloudy, valid), "glacier_valid": None, "glacier_cloudy": None}
    if glacier is not None:
        glacier = glacier.astype(bool)
        out["glacier_valid"] = share(valid, glacier)
        out["glacier_cloudy"] = share(cloudy, valid & glacier)
    return out


def _record_from_table(file_name: str, row: dict, fractions: dict) -> dict:
    """A catalogue row from a `read_ee_metadata` row (Earth Engine's properties, lower-cased)."""
    quality = row.get("image_quality")
    if quality is None or pd.isna(quality):
        quality = row.get("image_quality_oli")
    return {
        "file_name": file_name, "glims_id": row["glims_id"], "date": row["src_date"],
        "satellite": file_name.split("_")[2], "ee_id": row["ee_identifier"],
        "wrs_path": row.get("wrs_path"), "wrs_row": row.get("wrs_row"), "epsg": None,
        "cloud_cover": row.get("cloud_cover"), "cloud_cover_land": row.get("cloud_cover_land"),
        "image_quality": quality, "sun_elevation": row.get("sun_elevation"),
        "scene_center_time": row.get("scene_center_time"), **fractions, "source": "files",
    }


def catalogue_from_files(
    landsat_dir: Path, dem_dir: Path, glims_ids: Iterable[str], outlines=None,
    ee_metadata: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """A catalogue (`CATALOGUE_COLUMNS`) of the scenes already on disk.

    Earth Engine's metadata comes from each glacier's ``meta_data/metadata_list_*``,
    or else from ``ee_metadata``; the fractions are measured from each file's
    QA_PIXEL band on the glacier's reference grid, as `EePull.catalogue`
    measures them in Earth Engine. Files with no metadata keep the blanks, and
    `selection.select_scenes` then drops them. For pulls before December 2026,
    a date two scenes shared may have the other scene's metadata.

    Args:
        outlines: ``{glims_id: geometry}`` in EPSG:4326, for the ``glacier_`` columns.
        ee_metadata: a `read_ee_metadata` table (such as ``ee_metadata_250.csv``),
            for folders without their metadata lists.
    """
    table = {} if ee_metadata is None else ee_metadata.set_index("file_name").to_dict("index")
    from glacierview.preprocess import band_indexes, satellite_of
    from glacierview.training.build import rasterize_outline

    rows = []
    for glims_id in tqdm(list(glims_ids)):
        folder, dem = Path(landsat_dir) / glims_id, Path(dem_dir) / f"{glims_id}_NASADEM.tif"
        if not dem.exists():
            logger.warning("%s: no DEM, so no grid; skipped", glims_id)
            continue
        grid = rasters.reference_grid(dem)
        outline = None if outlines is None else outlines.get(glims_id)
        glacier = None if outline is None else rasterize_outline(grid, outline)
        records = {}
        for path in sorted((folder / "meta_data").glob("metadata_list_*")):
            for record in read_metadata_list(path):
                records.setdefault(_flatten(record, glims_id, False)["file_name"], record)
        for path in sorted(folder.glob("*.tif")):
            index = band_indexes(satellite_of(path.name), ["qa_pixel"], rasters.band_count(path))
            qa = np.nan_to_num(rasters.read_scene(path, index, grid)[..., 0], nan=0)
            fractions = qa_fractions(qa.astype(np.uint16), glacier)
            if path.name in records:
                rows.append(catalogue_record(glims_id, records[path.name], fractions, "files"))
            elif path.name in table:
                rows.append(_record_from_table(path.name, table[path.name], fractions))
            else:
                _, date, satellite, *_ = path.name.split("_")
                rows.append({"file_name": path.name, "glims_id": glims_id, "date": date,
                             "satellite": satellite, **fractions, "source": "files"})
    return catalogue_frame(rows)
