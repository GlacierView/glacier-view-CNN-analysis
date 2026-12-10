"""Download Landsat scenes and DEMs from Google Earth Engine.

Each scene is written as ``<glims_id>_<date>_<L5|L7|L8|L9>_C02_T1_L2_SR.tif``
(the name is load-bearing downstream), and its metadata is collected into
``meta_data/metadata_list_l{5,7,8,9}`` beside it. One line per downloaded
scene goes to the pull log, which `glacierview.metadata.parse_pull_log` reads
back. Its format is positional, so change both together.

How `EePull.pull_glacier` pulls one glacier:

1. One query per satellite lists the candidate scenes with their metadata, a
   page at a time, instead of one request per scene. Earth Engine annotates
   each candidate with how much of the bounding box its footprint covers
   (`COVERAGE`) and the share of the box its QA band flags as cloud or cirrus
   (`BOX_CLOUDY`).
2. A satellite passes over a glacier at most once a day, but the glacier can
   sit in the overlap of two consecutive scenes from that pass. Those scenes
   would share a filename, so only one is kept: the one covering more of the
   box, then the less cloudy (`choose_scenes`). Pulls before December 2026
   kept both, and the second overwrote the first on disk while the metadata
   kept the first.
3. Each kept scene downloads to a temporary file. It must open, read in full
   and have the expected band count before it is renamed into place and
   logged. Failures are retried with backoff and then reported, never
   dropped silently.
4. Scenes already on disk are skipped, so an interrupted pull picks up where
   it stopped. Once every satellite finishes cleanly, ``meta_data/complete.json``
   is written, and a glacier whose marker covers the requested dates is
   skipped outright. A folder from an older pull has no marker, so its
   same-day dates (step 2) are downloaded again: the file there may be the
   wrong scene.

`EePull.pull_glaciers` runs several glaciers at once. Connect with `initialize`
rather than ``ee.Initialize``: it uses Earth Engine's high-volume endpoint,
which is the one meant for many parallel downloads.

**Catalogue, select, fetch** (December 2026) downloads only what will be used,
already on the glacier's reference grid:

1. `EePull.catalogue` lists every candidate scene with Earth Engine's metadata
   and its fractions over the bounding box and the GLIMS outline: covered,
   holding data, flagged cloudy. One Parquet file per glacier
   (`metadata.CATALOGUE_COLUMNS`). No pixels are downloaded.
2. `selection.select_scenes` chooses from it with DuckDB
   (``sql/select_scenes.sql``): one scene per file name, low-snow months,
   little cloud over the glacier, few gaps.
3. `EePull.fetch_glaciers` downloads just those scenes, on the reference grid
   (`ee.data.computePixels`), into one cube per glacier (`glacierview.cube`):
   the six model bands and QA_PIXEL, uint16. It needs the glacier's DEM, which
   defines the grid.

The per-scene pull above was the first ~13% of the work: only 69,595 of the
507,654 chips it downloaded for inference passed the quality filter.
"""

from __future__ import annotations

import io
import json
import logging
import random
import time
import zipfile
from collections import defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import ee
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
import requests
from shapely import force_2d
from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry
from tqdm import tqdm

from glacierview import bands, config, rasters
from glacierview.cube import CUBE_BANDS, Cube, CubeWriter, same_grid
from glacierview.log import get_logger
from glacierview.metadata import (
    catalogue_frame,
    catalogue_record,
    read_metadata_list,
)

logger = get_logger(__name__)

#: Satellite token -> (Earth Engine collection, quality property). Landsat 8
#: and 9 report image quality per sensor, so the OLI score stands in.
COLLECTIONS = {
    "L5": ("LANDSAT/LT05/C02/T1_L2", "IMAGE_QUALITY"),
    "L7": ("LANDSAT/LE07/C02/T1_L2", "IMAGE_QUALITY"),
    "L8": ("LANDSAT/LC08/C02/T1_L2", "IMAGE_QUALITY_OLI"),
    "L9": ("LANDSAT/LC09/C02/T1_L2", "IMAGE_QUALITY_OLI"),
}
DEM_IMAGE = "NASA/NASADEM_HGT/001"
#: Fills whatever NASADEM leaves empty, chiefly everything north of 60°N,
#: which NASADEM doesn't cover. Heights differ from NASADEM's by about a metre
#: (different geoids), which the per-raster DEM stretch makes irrelevant.
DEM_FALLBACK = "COPERNICUS/DEM/GLO30_2024_1"
#: Scene-level filters applied server-side. The cloud cut-off matches the training
#: query's ``cloud_cover <= 5``; the inference queries still use ``< 5``, so a
#: scene at exactly 5 is pulled by notebook 05 and then dropped. It was 10
#: until December 2026. Notebook 05b catalogues with its own, looser cut-off.
MAX_CLOUD_COVER = 5
REQUIRED_QUALITY = 9
SCALE_M = 30
#: Pull-log line format; `parse_pull_log` depends on it.
LOG_FORMAT = "%(asctime)s:%(levelname)s:%(message)s"
#: "full" exports every band (19); "compact" only `bands.COMPACT_BANDS` (8).
LAYOUTS = ("full", "compact")
#: Properties `_annotate` sets on each candidate scene: the catalogue's
#: fractions (`metadata.CATALOGUE_COLUMNS`), -1 where there is nothing to measure.
COVERAGE = "GV_BOX_COVERAGE"
BOX_CLOUDY = "GV_BOX_CLOUDY_FRACTION"
BOX_VALID = "GV_BOX_VALID_FRACTION"
GLACIER_CLOUDY = "GV_GLACIER_CLOUDY_FRACTION"
GLACIER_VALID = "GV_GLACIER_VALID_FRACTION"
#: Outlines are simplified to about 10 m before they go to Earth Engine.
OUTLINE_TOLERANCE_DEG = 1e-4
#: Scenes `EePull.fetch_glacier` downloads at once, per glacier.
SCENE_WORKERS = 4
#: Written into each catalogue file's Parquet metadata.
CATALOGUE_KEY = b"glacierview"
#: Written once a glacier's pull finishes cleanly; see the module docstring.
COMPLETE_MARKER = "complete.json"
#: Written when this module starts a glacier, so `is_old_pull` can tell its
#: folders from those of pulls before December 2026.
STARTED_MARKER = "started.json"
PULL_VERSION = 2
HIGH_VOLUME_URL = "https://earthengine-highvolume.googleapis.com"
#: Candidates fetched per request.
PAGE_SIZE = 200
RETRIES = 5
TIMEOUT_S = 300

BoundingBox = Sequence[tuple[float, float]]


class DownloadError(RuntimeError):
    """A download that still failed after `RETRIES` attempts."""


def initialize(project: str, high_volume: bool = True) -> None:
    """Connect to Earth Engine; call ``ee.Authenticate()`` first."""
    ee.Initialize(project=project, opt_url=HIGH_VOLUME_URL if high_volume else None)


def scene_filename(glims_id: str, date: str, satellite: str) -> str:
    return f"{glims_id}_{date}_{satellite}_C02_T1_L2_SR.tif"


def scene_date(info: dict) -> str:
    """``YYYY-MM-DD`` from an image id such as ``.../LC08_195028_20130411``.

    `glacierview.metadata` derives file names from the id the same way, so a
    file and its metadata row always agree.
    """
    stamp = info["id"].rsplit("_", 1)[-1]
    return f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"


def choose_scenes(infos: Iterable[dict]) -> tuple[dict[str, dict], dict[str, int]]:
    """Keep one scene per date: the one covering most of the box, then the least cloudy.

    Returns ``{date: info}`` and ``{date: candidate count}``.
    """
    by_date: dict[str, list[dict]] = defaultdict(list)
    for info in infos:
        by_date[scene_date(info)].append(info)

    def rank(info: dict) -> tuple:
        props = info["properties"]
        # Coverage is rounded so that tiny geometry differences don't outrank cloud.
        return (-round(props.get(COVERAGE, 0) or 0, 3), props.get("CLOUD_COVER", 100), info["id"])

    chosen = {date: min(group, key=rank) for date, group in by_date.items()}
    return chosen, {date: len(group) for date, group in by_date.items()}


def _log_line(glims_id: str, info: dict, satellite: str) -> str:
    props = info["properties"]
    fields = [
        f"GLIMSID:{glims_id}",
        f"CRS:{info['bands'][0]['crs']}",
        f"CLOUD_COVER:{props['CLOUD_COVER']}",
        f"CLOUD_COVER_LAND:{props['CLOUD_COVER_LAND']}",
        f"SCENE_CENTER_TIME:{props['SCENE_CENTER_TIME']}",
    ]
    if satellite in ("L8", "L9"):
        fields += [f"IMAGE_QUALITY_OLI:{props['IMAGE_QUALITY_OLI']}",
                   f"IMAGE_QUALITY_TIRS:{props['IMAGE_QUALITY_TIRS']}"]
    else:
        # The trailing separator keeps L5/L7 lines the same width as L8's.
        fields += [f"IMAGE_QUALITY:{props['IMAGE_QUALITY']}", ""]
    return "; ".join(fields).rstrip(" ")


def _annotate(image, region, outline=None):
    """Set the catalogue's fractions on one candidate, in Earth Engine.

    `COVERAGE`, `BOX_VALID` and `BOX_CLOUDY` over the bounding box, and with an
    outline `GLACIER_VALID` and `GLACIER_CLOUDY` over it. Valid means inside the
    footprint and not fill (Landsat 7's scan-line gaps are fill); cloudy is a
    share of the valid pixels. Measured as `metadata.qa_fractions` measures
    files on disk.
    """
    image = ee.Image(image)
    covered = image.geometry().intersection(region, ee.ErrorMargin(1)).area(1)
    qa = image.select("QA_PIXEL")
    cloudy_bits = sum(1 << bands.QA_BITS[b] for b in bands.QA_CLOUDY_BITS)
    valid = qa.gt(0).And(qa.bitwiseAnd(1 << bands.QA_BITS["fill"]).eq(0))
    stats = ee.Image.cat(
        qa.bitwiseAnd(cloudy_bits).neq(0).updateMask(valid).rename("cloudy"),
        valid.unmask(0, False).rename("valid"),  # 0 outside the footprint, too
    )

    def fractions(geometry) -> list:
        means = stats.reduceRegion(
            reducer=ee.Reducer.mean(), geometry=geometry, scale=SCALE_M, bestEffort=True
        )
        # -1 where there is nothing to average, as null can't be set.
        return [ee.Algorithms.If(ee.Algorithms.IsEqual(means.get(b), None), -1, means.get(b))
                for b in ("cloudy", "valid")]

    box_cloudy, box_valid = fractions(region)
    props = {COVERAGE: covered.divide(region.area(1)), BOX_CLOUDY: box_cloudy,
             BOX_VALID: box_valid}
    if outline is not None:
        props[GLACIER_CLOUDY], props[GLACIER_VALID] = fractions(outline)
    return image.set(props)


def _ee_outline(outline: BaseGeometry | None):
    """An outline as an Earth Engine geometry: 2-D, simplified to about 10 m.

    GLIMS outlines carry a Z coordinate (always 0), and Earth Engine rejects
    GeoJSON positions with three values.
    """
    if outline is None:
        return None
    simple = force_2d(outline).simplify(OUTLINE_TOLERANCE_DEG, preserve_topology=True)
    return ee.Geometry(json.loads(json.dumps(mapping(simple))))  # tuples -> lists


def _band_names(satellite: str, layout: str) -> list[str]:
    if layout == "compact":
        return list(bands.COMPACT_BANDS)
    return list(bands.landsat_bands[satellite.lower()])


def _written_by_this_module(path: Path) -> bool:
    """Files this module writes name their bands; older pulls' files don't."""
    with rasterio.open(path) as src:
        return any(src.descriptions)


def _with_retries(attempt, what: str):
    """``attempt()``, retried with backoff; raises `DownloadError` after `RETRIES` failures."""
    error: Exception | None = None
    for n in range(RETRIES):
        try:
            return attempt()
        except Exception as exc:  # Earth Engine quota errors, timeouts, bad payloads
            error = exc
            if n < RETRIES - 1:
                time.sleep(min(5 * 2**n, 120) * (1 + random.random() / 2))
    raise DownloadError(f"{what}: {error}")


def fetch_scene(ee_id: str, satellite: str, grid: rasters.Grid,
                band_names: tuple[str, ...] = CUBE_BANDS) -> np.ndarray:
    """One scene's bands on ``grid``, as (bands, H, W) uint16 DNs, 0 where missing.

    Earth Engine resamples onto the grid nearest-neighbour, as
    `rasters.read_scene` does; a scene in the grid's own UTM zone is copied
    pixel for pixel. Retried like `_download`.
    """
    ids = bands.ee_band_ids(satellite.lower(), list(band_names))
    image = ee.Image(ee_id).select(ids).unmask(0, False).toUint16()
    transform = grid.transform
    request = {
        "expression": image,
        "fileFormat": "NUMPY_NDARRAY",
        "bandIds": ids,
        "grid": {
            "dimensions": {"width": grid.shape[1], "height": grid.shape[0]},
            "affineTransform": {"scaleX": transform.a, "shearX": transform.b,
                                "translateX": transform.c, "shearY": transform.d,
                                "scaleY": transform.e, "translateY": transform.f},
            "crsCode": f"EPSG:{grid.crs.to_epsg()}",
        },
    }

    def attempt() -> np.ndarray:
        array = ee.data.computePixels(request)
        if array.shape != grid.shape:
            raise OSError(f"shape {array.shape}, expected {grid.shape}")
        return np.stack([array[b] for b in ids]).astype(np.uint16)

    return _with_retries(attempt, ee_id)


def _download(image, path: Path, region, band_names: list[str] | None = None) -> None:
    """Download `image` over `region` to `path`, checked, via a temporary file.

    The request matches what geemap's ``ee_export_image`` sent for earlier
    pulls, so the files are encoded the same way. With `band_names`, the file
    must have that many bands, and each band is given its name.

    Raises:
        DownloadError: after `RETRIES` failed attempts.
    """
    params = {"name": path.stem, "filePerBand": False, "scale": SCALE_M, "region": region}
    part = path.with_name(path.name + ".part")

    def attempt() -> None:
        try:
            url = image.getDownloadURL(params)
            response = requests.get(url, timeout=TIMEOUT_S)
            if response.status_code != 200:
                raise OSError(f"HTTP {response.status_code}: {response.text[:300]}")
            with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                (member,) = [n for n in archive.namelist() if n.endswith(".tif")]
                part.write_bytes(archive.read(member))
            with rasterio.open(part) as src:
                src.read()  # a truncated file fails here
                if band_names is not None and src.count != len(band_names):
                    raise OSError(f"{src.count} bands, expected {len(band_names)}")
            if band_names is not None:
                with rasterio.open(part, "r+") as dst:
                    for i, name in enumerate(band_names, start=1):
                        dst.set_band_description(i, name)
            part.replace(path)
        except Exception:
            part.unlink(missing_ok=True)
            raise

    _with_retries(attempt, path.name)


def read_marker(out_dir: Path | str) -> dict | None:
    path = Path(out_dir) / "meta_data" / COMPLETE_MARKER
    return json.loads(path.read_text()) if path.exists() else None


def is_old_pull(out_dir: Path | str) -> bool:
    """A folder from a pull before December 2026: scenes on disk, and no marker of this module's.

    Those folders can hold the wrong scene on dates two scenes shared, and can
    be missing scenes whose download failed silently. Pulling them again
    repairs both.
    """
    meta = Path(out_dir) / "meta_data"
    if not Path(out_dir).is_dir():
        return False
    return not ((meta / STARTED_MARKER).exists() or (meta / COMPLETE_MARKER).exists())


def is_complete(out_dir: Path | str, start: datetime, end: datetime, layout: str = "full") -> bool:
    """Whether a clean pull of this layout already covered ``start`` to ``end``."""
    marker = read_marker(out_dir)
    if marker is None or marker.get("layout") != layout:
        return False
    start = max(start, config.FIRST_VALID_DATE)
    return (datetime.fromisoformat(marker["start"]) <= start
            and datetime.fromisoformat(marker["end"]) >= end)


@dataclass(frozen=True)
class Job:
    """One glacier to pull or catalogue."""

    glims_id: str
    bounding_box: BoundingBox
    start: datetime
    end: datetime
    #: The per-scene pull's folder; `EePull.catalogue` doesn't use it.
    out_dir: Path | None = None
    #: The GLIMS outline in EPSG:4326, for the catalogue's ``glacier_`` columns.
    outline: BaseGeometry | None = None


@dataclass
class FetchResult:
    """`EePull.fetch_glacier`'s tally for one glacier."""

    glims_id: str
    wanted: int = 0
    fetched: int = 0
    existing: int = 0
    failed: list[str] = field(default_factory=list)
    error: str | None = None

    def row(self) -> dict:
        return {**vars(self), "failed": len(self.failed)}


@dataclass
class SatelliteResult:
    candidates: int = 0
    kept: int = 0
    downloaded: int = 0
    existing: int = 0
    failed: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class GlacierResult:
    glims_id: str
    satellites: dict[str, SatelliteResult] = field(default_factory=dict)
    #: True when a complete marker already covered the dates.
    skipped: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and all(
            s.error is None and not s.failed for s in self.satellites.values()
        )

    def rows(self) -> list[dict]:
        base = {"glims_id": self.glims_id, "skipped": self.skipped, "glacier_error": self.error}
        if not self.satellites:
            return [base]
        return [{**base, "satellite": sat, **{k: v for k, v in vars(r).items() if k != "failed"},
                 "failed": len(r.failed)} for sat, r in self.satellites.items()]


def problems(results: pd.DataFrame) -> pd.DataFrame:
    """Log a summary of `EePull.pull_glaciers` or `EePull.fetch_glaciers` results;
    return the rows that need a rerun."""
    if "fetched" in results:
        logger.info("%d scenes fetched, %d already in cubes", results["fetched"].sum(),
                    results["existing"].sum())
    else:
        logger.info(
            "%d scenes downloaded, %d already on disk; %d glaciers already complete",
            results["downloaded"].sum(), results["existing"].sum(),
            results.loc[results["skipped"], "glims_id"].nunique(),
        )
    bad = results["failed"].gt(0) | results["error"].notna()
    if "glacier_error" in results:
        bad |= results["glacier_error"].notna()
    return results[bad]


def read_catalogue_info(path: Path | str) -> dict | None:
    """What a catalogue file covers (dates, filters), from its Parquet metadata."""
    metadata = pq.read_schema(path).metadata or {}
    return json.loads(metadata[CATALOGUE_KEY]) if CATALOGUE_KEY in metadata else None


def _write_catalogue(frame: pd.DataFrame, path: Path, info: dict) -> None:
    table = pa.Table.from_pandas(frame, preserve_index=False)
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), CATALOGUE_KEY: json.dumps(info).encode()}
    )
    part = path.with_name(path.name + ".part")
    pq.write_table(table, part)
    part.replace(path)


class EePull:
    """One Earth Engine pull, logging every downloaded scene to ``<log_dir>/log_<name>.log``.

    Call ``ee.Authenticate()`` and `initialize` first.

    Args:
        layout: "full" (every band, as all earlier pulls) or "compact"
            (`bands.COMPACT_BANDS`). Keep one layout per data label.
        max_cloud_cover: the scene-level ``CLOUD_COVER`` cut-off, in percent.
        max_box_cloudy: if set, also drop scenes whose QA band flags more than
            this share of the bounding box as cloud or cirrus. Off by default:
            Landsat's cloud mask flags bright snow as cloud, about 10% of the
            box on clear Trient scenes, so check it on a sample first.
    """

    def __init__(
        self,
        log_dir: Path | str,
        name: str,
        layout: str = "full",
        max_cloud_cover: float = MAX_CLOUD_COVER,
        max_box_cloudy: float | None = None,
    ):
        if layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}, not {layout!r}")
        self.layout = layout
        self.max_cloud_cover = max_cloud_cover
        self.max_box_cloudy = max_box_cloudy
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = (log_dir / f"log_{name}.log").resolve()
        # A dedicated logger, so the pull log works whatever else has
        # configured logging (``basicConfig`` silently does nothing then).
        self.log = logging.getLogger(f"glacierview.earthengine.pull.{name}")
        self.log.setLevel(logging.INFO)
        self.log.propagate = False
        attached = {getattr(h, "baseFilename", None) for h in self.log.handlers}
        if str(self.log_path) not in attached:
            handler = logging.FileHandler(self.log_path)
            handler.setFormatter(logging.Formatter(LOG_FORMAT))
            self.log.addHandler(handler)

    # ----------------------------------------------------------------- scenes

    def candidates(self, satellite: str, region, start: datetime, end: datetime,
                   outline=None) -> list[dict]:
        """Every scene passing the scene-level filters, as ``getInfo()`` dicts.

        Each carries `_annotate`'s fractions; ``outline`` (an ``ee.Geometry``)
        adds the glacier's.
        """
        collection_id, quality = COLLECTIONS[satellite]
        scenes = (
            ee.ImageCollection(collection_id)
            .filterBounds(region)
            .filterDate(start, end)
            .filter(ee.Filter.lte("CLOUD_COVER", self.max_cloud_cover))
            .filter(ee.Filter.eq(quality, REQUIRED_QUALITY))
            .map(lambda image: _annotate(image, region, outline))
        )
        count = scenes.size().getInfo()
        infos: list[dict] = []
        for offset in range(0, count, PAGE_SIZE):
            infos += scenes.toList(PAGE_SIZE, offset).getInfo()
        return infos

    def export_landsat(
        self,
        satellite: str,
        glims_id: str,
        bounding_box: BoundingBox,
        start: datetime,
        end: datetime,
        out_dir: Path | str,
        redo_shared_dates: bool = True,
    ) -> SatelliteResult:
        """Download one satellite's scenes for one glacier. Never before `config.FIRST_VALID_DATE`.

        Args:
            redo_shared_dates: download dates with more than one candidate
                again even if a file exists, unless this module wrote it. An
                older pull may have kept the wrong one of the two scenes.

        Raises:
            Whatever the Earth Engine query raises. Download failures are
            reported in the result instead.
        """
        start = max(start, config.FIRST_VALID_DATE)
        region = ee.Geometry.Polygon(list(bounding_box))
        out_dir = Path(out_dir)
        (out_dir / "meta_data").mkdir(parents=True, exist_ok=True)

        infos = self.candidates(satellite, region, start, end)
        chosen, counts = choose_scenes(infos)
        if self.max_box_cloudy is not None:
            chosen = {d: i for d, i in chosen.items()
                      if i["properties"].get(BOX_CLOUDY, -1) <= self.max_box_cloudy}
        result = SatelliteResult(candidates=len(infos), kept=len(chosen))

        names = _band_names(satellite, self.layout)
        kept_records = []
        for date, info in sorted(chosen.items()):
            path = out_dir / scene_filename(glims_id, date, satellite)
            if path.exists() and path.stat().st_size > 0 and not (
                redo_shared_dates and counts[date] > 1 and not _written_by_this_module(path)
            ):
                result.existing += 1
                kept_records.append(info)
                continue
            image = ee.Image(info["id"])
            if self.layout == "compact":
                # int32 like the full export, so fill (0) and no-data stay distinct.
                image = image.select(bands.ee_band_ids(satellite.lower(), names)).toInt32()
            try:
                _download(image, path, region, names)
            except DownloadError as exc:
                result.failed.append(path.name)
                logger.warning("%s", exc)
                continue
            result.downloaded += 1
            kept_records.append(info)
            self.log.info(_log_line(glims_id, info, satellite))

        # One record per file on disk, so metadata and files always match. Records
        # from an earlier pull carry over for its files still on disk that this
        # pull didn't keep, such as the 2023 training pull's scenes, which predate
        # the cloud and quality filters.
        meta_path = out_dir / "meta_data" / f"metadata_list_{satellite.lower()}"
        names = {scene_filename(glims_id, scene_date(i), satellite) for i in kept_records}
        if meta_path.exists():
            for record in read_metadata_list(meta_path):
                name = scene_filename(glims_id, scene_date(record), satellite)
                if name not in names and (out_dir / name).exists():
                    kept_records.append(record)
                    names.add(name)
        pd.Series(kept_records, dtype=object).to_csv(meta_path)
        return result

    def pull_glacier(self, job: Job, skip_complete: bool = True) -> GlacierResult:
        """Every satellite for one glacier; marks the folder complete if all went cleanly."""
        result = GlacierResult(job.glims_id)
        if skip_complete and is_complete(job.out_dir, job.start, job.end, self.layout):
            result.skipped = True
            return result
        meta = Path(job.out_dir) / "meta_data"
        meta.mkdir(parents=True, exist_ok=True)
        if not (meta / STARTED_MARKER).exists():
            (meta / STARTED_MARKER).write_text(json.dumps({
                "pull_version": PULL_VERSION,
                "started": datetime.now().isoformat(timespec="seconds"),
            }))
        for satellite in COLLECTIONS:
            try:
                result.satellites[satellite] = self.export_landsat(
                    satellite, job.glims_id, job.bounding_box, job.start, job.end, job.out_dir
                )
            except Exception as exc:
                result.satellites[satellite] = SatelliteResult(error=str(exc)[:500])
                logger.warning("%s %s failed: %s", job.glims_id, satellite, exc)
        if result.ok:
            marker = {
                "pull_version": PULL_VERSION,
                "layout": self.layout,
                "start": max(job.start, config.FIRST_VALID_DATE).isoformat(),
                "end": job.end.isoformat(),
                "max_cloud_cover": self.max_cloud_cover,
                "max_box_cloudy": self.max_box_cloudy,
                "satellites": {s: vars(r) for s, r in result.satellites.items()},
                "finished": datetime.now().isoformat(timespec="seconds"),
            }
            (Path(job.out_dir) / "meta_data" / COMPLETE_MARKER).write_text(
                json.dumps(marker, indent=2)
            )
        return result

    def pull_glaciers(self, jobs: Iterable[Job], workers: int = 8) -> pd.DataFrame:
        """Pull glaciers `workers` at a time. One row per glacier and satellite.

        A glacier that raises is reported in ``glacier_error`` and the rest
        carry on. Rerun with the same jobs to retry whatever failed.
        """
        jobs = list(jobs)
        rows = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self.pull_glacier, job): job for job in jobs}
            for future in tqdm(as_completed(futures), total=len(futures)):
                job = futures[future]
                try:
                    rows += future.result().rows()
                except Exception as exc:
                    logger.warning("%s failed: %s", job.glims_id, exc)
                    rows += GlacierResult(job.glims_id, error=str(exc)[:500]).rows()
        return pd.DataFrame(rows)

    # ------------------------------------------------- catalogue, then fetch

    def catalogue_glacier(self, job: Job) -> pd.DataFrame:
        """Every candidate scene of one glacier, as catalogue rows. Nothing is downloaded.

        Both scenes of a shared date are kept; ``sql/select_scenes.sql`` picks one.
        """
        start = max(job.start, config.FIRST_VALID_DATE)
        region = ee.Geometry.Polygon(list(job.bounding_box))
        outline = _ee_outline(job.outline)
        rows = []
        for satellite in COLLECTIONS:
            for info in self.candidates(satellite, region, start, job.end, outline=outline):
                props = info["properties"]
                fractions = {
                    "box_coverage": props.get(COVERAGE), "box_valid": props.get(BOX_VALID),
                    "box_cloudy": props.get(BOX_CLOUDY),
                    "glacier_valid": props.get(GLACIER_VALID),
                    "glacier_cloudy": props.get(GLACIER_CLOUDY),
                }
                rows.append(catalogue_record(job.glims_id, info, fractions, "earthengine"))
        return catalogue_frame(rows)

    def catalogue(self, jobs: Iterable[Job], out_dir: Path | str, workers: int = 8,
                  refresh: bool = False) -> pd.DataFrame:
        """`catalogue_glacier` for many glaciers, `workers` at a time.

        Writes ``<out_dir>/<glims_id>.parquet`` per glacier (`config.catalogue_dir`).
        A glacier already catalogued for at least the job's dates, with the
        same filters, is skipped unless ``refresh``. Returns one row per glacier:
        ``glims_id``, ``scenes`` (candidates), ``skipped`` and ``error``.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        def one(job: Job) -> dict:
            path = out_dir / f"{job.glims_id}.parquet"
            info = {"start": max(job.start, config.FIRST_VALID_DATE).isoformat(),
                    "end": job.end.isoformat(), "max_cloud_cover": self.max_cloud_cover,
                    "required_quality": REQUIRED_QUALITY, "outline": job.outline is not None}
            if path.exists() and not refresh:
                old = read_catalogue_info(path) or {}
                if ({k: old.get(k) for k in info if k not in ("start", "end")}
                        == {k: info[k] for k in info if k not in ("start", "end")}
                        and old.get("start", "9") <= info["start"]
                        and old.get("end", "") >= info["end"]):
                    return {"glims_id": job.glims_id, "scenes": pq.read_metadata(path).num_rows,
                            "skipped": True, "error": None}
            try:
                frame = self.catalogue_glacier(job)
            except Exception as exc:
                logger.warning("%s catalogue failed: %s", job.glims_id, exc)
                return {"glims_id": job.glims_id, "scenes": 0, "skipped": False,
                        "error": str(exc)[:500]}
            info["created"] = datetime.now().isoformat(timespec="seconds")
            _write_catalogue(frame, path, info)
            return {"glims_id": job.glims_id, "scenes": len(frame), "skipped": False,
                    "error": None}

        jobs = list(jobs)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(one, job) for job in jobs]
            rows = [f.result() for f in tqdm(as_completed(futures), total=len(futures))]
        return pd.DataFrame(rows, columns=["glims_id", "scenes", "skipped", "error"])

    def fetch_glacier(self, glims_id: str, scenes: pd.DataFrame, grid: rasters.Grid,
                      out_path: Path | str, scene_workers: int = SCENE_WORKERS) -> FetchResult:
        """Download ``scenes`` onto ``grid`` into the glacier's cube at ``out_path``.

        ``scenes`` are `selection.select_scenes` rows (``file_name``, ``ee_id``,
        ``satellite``). Scenes already in the cube are skipped, so a rerun only
        fetches what failed or is new; adding to a finished cube reopens it.
        The cube is finished (renamed into place) even if some scenes failed;
        they are reported, and a rerun fetches them.
        """
        out_path = Path(out_path)
        scenes = scenes.drop_duplicates("file_name")
        result = FetchResult(glims_id, wanted=len(scenes))
        part = out_path.with_name(out_path.name + ".part")
        if out_path.exists() and not part.exists():
            with Cube(out_path) as existing:
                if not same_grid(existing.grid, grid):
                    raise ValueError(f"{out_path.name} is on another grid than the DEM's")
                if scenes["file_name"].isin(existing.file_names).all():
                    result.existing = len(scenes)
                    return result
        with CubeWriter(out_path, grid, glims_id) as writer:
            todo = scenes[~scenes["file_name"].isin(writer.file_names())]
            result.existing = len(scenes) - len(todo)
            with ThreadPoolExecutor(max_workers=scene_workers) as pool:
                futures = {pool.submit(fetch_scene, r.ee_id, r.satellite, grid): r
                           for r in todo.itertuples()}
                for future in as_completed(futures):
                    row = futures[future]
                    try:
                        dn = future.result()
                    except DownloadError as exc:
                        result.failed.append(row.file_name)
                        logger.warning("%s", exc)
                        continue
                    writer.append(row.file_name, dn, row.ee_id)  # h5py: this thread only
                    result.fetched += 1
            writer.finish()
        return result

    def fetch_glaciers(self, selection: pd.DataFrame, dem_dir: Path | str,
                       cube_dir: Path | str, workers: int = 8,
                       scene_workers: int = SCENE_WORKERS) -> pd.DataFrame:
        """`fetch_glacier` for every glacier in ``selection``, `workers` at a time.

        Each glacier's grid comes from its DEM in ``dem_dir`` (pull DEMs first),
        and its cube goes to ``<cube_dir>/<glims_id>.h5`` (`config.cube_path`).
        Returns one row per glacier; pass it to `problems`.
        """
        def one(glims_id: str, scenes: pd.DataFrame) -> dict:
            dem = Path(dem_dir) / f"{glims_id}_NASADEM.tif"
            if not dem.exists():
                return FetchResult(glims_id, wanted=len(scenes),
                                   error="no DEM, so no grid: pull it first").row()
            try:
                return self.fetch_glacier(glims_id, scenes, rasters.reference_grid(dem),
                                          Path(cube_dir) / f"{glims_id}.h5", scene_workers).row()
            except Exception as exc:
                logger.warning("%s fetch failed: %s", glims_id, exc)
                return FetchResult(glims_id, wanted=len(scenes), error=str(exc)[:500]).row()

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(one, g, s) for g, s in selection.groupby("glims_id")]
            rows = [f.result() for f in tqdm(as_completed(futures), total=len(futures))]
        return pd.DataFrame(rows, columns=list(FetchResult("").row()))

    # ------------------------------------------------------------------- DEMs

    def pull_dems(
        self, glaciers: Iterable[tuple[str, BoundingBox]], out_dir: Path | str, workers: int = 8
    ) -> pd.DataFrame:
        """`export_dem` for ``(glims_id, bounding_box)`` pairs, `workers` at a time.

        One row per glacier, with ``error`` set where it failed.
        """
        glaciers = list(glaciers)

        def one(glims_id: str, box: BoundingBox) -> dict:
            try:
                self.export_dem(glims_id, box, out_dir)
                return {"glims_id": glims_id, "error": None}
            except Exception as exc:
                logger.warning("%s DEM failed: %s", glims_id, exc)
                return {"glims_id": glims_id, "error": str(exc)[:500]}

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(one, g, box) for g, box in glaciers]
            rows = [f.result() for f in tqdm(as_completed(futures), total=len(futures))]
        return pd.DataFrame(rows, columns=["glims_id", "error"])

    def export_dem(self, glims_id: str, bounding_box: BoundingBox, out_dir: Path | str) -> Path:
        """Export the glacier's elevation over its bounding box, 30 m, EPSG:4326.

        NASADEM, with any pixel it leaves empty (everything north of 60°N)
        taken from `DEM_FALLBACK`.

        Raises:
            DownloadError: if the download keeps failing.
        """
        region = ee.Geometry.Polygon(list(bounding_box))
        out_path = Path(out_dir) / f"{glims_id}_NASADEM.tif"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        nasadem = ee.Image(DEM_IMAGE).select("elevation")
        covered = nasadem.mask().reduceRegion(
            reducer=ee.Reducer.mean(), geometry=region, scale=SCALE_M, bestEffort=True
        ).get("elevation").getInfo() or 0
        image = nasadem
        if covered < 1:
            fallback = (ee.ImageCollection(DEM_FALLBACK).filterBounds(region)
                        .select("DEM").mosaic().round().toInt16().rename("elevation"))
            # sameFootprint=False: NASADEM's footprint stops at 60N, and the
            # default keeps it, which leaves the north empty.
            image = nasadem.unmask(fallback, False)
            logger.info("%s: NASADEM covers %.0f%% of the box; filled from %s",
                        glims_id, 100 * covered, DEM_FALLBACK)
        _download(image.clip(region), out_path, region, ["elevation"])
        return out_path
