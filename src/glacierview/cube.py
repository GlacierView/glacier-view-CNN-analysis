"""One file per glacier holding every scene already on its reference grid.

The per-scene layout is a folder of GeoTIFFs, one per date, each on whatever
UTM grid Earth Engine returned, with 19 int32 bands of which the model uses 6.
Every reader then reprojects each file onto the glacier's reference grid
(`rasters.reference_grid`). A cube does that once, when the scene is written:

    <landing zone>/cubes/<glims_id>.h5   (`config.cube_path`)

    dn          uint16 (scene, band, y, x) on the reference grid; 0 where
                missing (fill, or outside the scene's footprint). One
                gzip-compressed chunk per scene.
    file_names  the name each scene has in the per-scene layout,
                ``<glims_id>_<date>_<L5|L7|L8|L9>_C02_T1_L2_SR.tif``. As there,
                the date and satellite are read from it.
    ee_ids      each scene's Earth Engine image id ("" if packed from a file
                that doesn't record it).
                Scenes are stored in the order written; `Cube` lists them
                sorted by file name, so by date.
    attrs       glims_id, band names, the grid (crs as WKT, transform, shape),
                format_version, and complete (False while being written).

Values are Collection 2 DNs, as in the per-scene files, so `bands.CUTOFFS_DN`
applies unchanged. `CUBE_BANDS` keeps the model's six bands and QA_PIXEL,
about a tenth of a full per-scene file before compression.

`earthengine.EePull.fetch_glacier` writes cubes straight from Earth Engine, and
`pack` builds one from a per-scene folder already on disk. `Cube` reads them;
`preprocess.prepare_glacier_stack` and `display.scene_true_colour` take a cube
wherever they take a scene folder.

A cube is written as ``<glims_id>.h5.part`` and renamed once complete, so a
reader never sees half a cube. An interrupted write resumes from the scenes
already in the ``.part``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from datetime import datetime
from pathlib import Path
from typing import BinaryIO

import h5py
import numpy as np
from rasterio.crs import CRS
from rasterio.transform import Affine

from glacierview import config, rasters
from glacierview.log import get_logger

logger = get_logger(__name__)

SUFFIX = ".h5"
FORMAT_VERSION = 1
#: The model's six bands, then QA_PIXEL for cloud and gap statistics.
CUBE_BANDS = (*config.COMMON_BANDS, "qa_pixel")
_STRINGS = h5py.string_dtype()


def is_cube(path: Path | str) -> bool:
    return Path(path).suffix == SUFFIX


def _text(value) -> str:
    return value.decode() if isinstance(value, bytes) else value


def _grid_attrs(grid: rasters.Grid) -> dict:
    return {"crs": grid.crs.to_wkt(), "transform": list(grid.transform)[:6],
            "shape": list(grid.shape)}


def _grid_from(attrs) -> rasters.Grid:
    return rasters.Grid(CRS.from_wkt(attrs["crs"]), Affine(*attrs["transform"]),
                        tuple(int(n) for n in attrs["shape"]))


def same_grid(a: rasters.Grid, b: rasters.Grid) -> bool:
    return (a.shape == b.shape and a.crs == b.crs
            and np.allclose(tuple(a.transform)[:6], tuple(b.transform)[:6]))


class Cube:
    """Read a cube. Use as a context manager, or call `close`.

    ``source`` is a path, or a file object opened for binary reading, such as
    ``fsspec.open("s3://bucket/G007026E45991N.h5", "rb")``. HDF5 then reads only
    the chunks it needs: each scene is one chunk.
    """

    def __init__(self, source: Path | str | BinaryIO):
        self.path = Path(source) if isinstance(source, (str, Path)) else None
        self._file = h5py.File(source, "r")
        attrs = self._file.attrs
        self.glims_id: str = attrs["glims_id"]
        self.bands: tuple[str, ...] = tuple(json.loads(attrs["bands"]))
        self.grid = _grid_from(json.loads(attrs["grid"]))
        self.complete = bool(attrs["complete"])
        stored = [_text(n) for n in self._file["file_names"][:]]
        ee_ids = dict(zip(stored, (_text(n) for n in self._file["ee_ids"][:]), strict=True))
        #: Sorted, so in date order, whatever order the scenes were written in.
        self.file_names: list[str] = sorted(stored)
        self.ee_ids: list[str] = [ee_ids[n] for n in self.file_names]
        self._index = {name: i for i, name in enumerate(stored)}

    def __enter__(self) -> Cube:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._file.close()

    def __len__(self) -> int:
        return len(self.file_names)

    def __contains__(self, file_name: str) -> bool:
        return file_name in self._index

    def read_dn(self, file_name: str, band_names: Sequence[str] | None = None) -> np.ndarray:
        """One scene's DNs, (bands, H, W) uint16, 0 where missing."""
        dn = self._file["dn"][self._index[file_name]]  # one chunk: every band
        if band_names is None:
            return dn
        return dn[[self.bands.index(b) for b in band_names]]

    def read(self, file_name: str, band_names: Sequence[str]) -> np.ndarray:
        """One scene's bands as float32 HWC, NaN where missing, as `rasters.read_scene` reads."""
        out = self.read_dn(file_name, band_names).astype(np.float32)
        out[out == 0] = np.nan
        return np.moveaxis(out, 0, -1)


class CubeWriter:
    """Write a cube scene by scene, resuming an interrupted ``.part``.

    Opening a finished cube moves it back to ``.part`` to add scenes to it.

    Use as a context manager; `finish` marks it complete and moves it into
    place. Leaving the block without `finish` keeps the ``.part`` to resume.
    """

    def __init__(self, path: Path | str, grid: rasters.Grid, glims_id: str,
                 bands: Sequence[str] = CUBE_BANDS):
        self.path = Path(path)
        self.part = self.path.with_name(self.path.name + ".part")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.grid, self.bands = grid, tuple(bands)
        if self.path.exists() and not self.part.exists():
            self.path.replace(self.part)  # adding to a finished cube
        self._file = self._open_part(glims_id)
        self._names = set(self.file_names())

    def _open_part(self, glims_id: str) -> h5py.File:
        if self.part.exists():
            try:
                f = h5py.File(self.part, "a")
                if (same_grid(_grid_from(json.loads(f.attrs["grid"])), self.grid)
                        and tuple(json.loads(f.attrs["bands"])) == self.bands):
                    return f
                f.close()
            except (OSError, KeyError):  # a crash mid-write can leave it unreadable
                pass
            logger.warning("%s: unusable partial cube; starting again", self.part.name)
            self.part.unlink()
        f = h5py.File(self.part, "w")
        height, width = self.grid.shape
        f.create_dataset("dn", shape=(0, len(self.bands), height, width),
                         maxshape=(None, len(self.bands), height, width), dtype="uint16",
                         chunks=(1, len(self.bands), height, width),
                         compression="gzip", compression_opts=4, shuffle=True)
        f.create_dataset("file_names", shape=(0,), maxshape=(None,), dtype=_STRINGS)
        f.create_dataset("ee_ids", shape=(0,), maxshape=(None,), dtype=_STRINGS)
        f.attrs.update({
            "glims_id": glims_id, "bands": json.dumps(self.bands),
            "grid": json.dumps(_grid_attrs(self.grid)), "format_version": FORMAT_VERSION,
            "complete": False, "created": datetime.now().isoformat(timespec="seconds"),
        })
        return f

    def __enter__(self) -> CubeWriter:
        return self

    def __exit__(self, *exc) -> None:
        if self._file.id.valid:
            self._file.close()

    def file_names(self) -> list[str]:
        return [_text(n) for n in self._file["file_names"][:]]

    def __contains__(self, file_name: str) -> bool:
        return file_name in self._names

    def append(self, file_name: str, dn: np.ndarray, ee_id: str = "") -> None:
        """Add one scene: (bands, H, W) DNs on the grid, 0 where missing."""
        expected = (len(self.bands), *self.grid.shape)
        if dn.shape != expected:
            raise ValueError(f"{file_name}: shape {dn.shape}, expected {expected}")
        if file_name in self._names:
            raise ValueError(f"{file_name} is already in {self.part.name}")
        n = len(self._names)
        for name, value in (("dn", dn.astype(np.uint16)), ("file_names", file_name),
                            ("ee_ids", ee_id)):
            self._file[name].resize(n + 1, axis=0)
            self._file[name][n] = value
        self._file.flush()
        self._names.add(file_name)

    def finish(self) -> Path:
        """Mark the cube complete and move it into place."""
        self._file.attrs["complete"] = True
        self._file.close()
        self.part.replace(self.path)
        return self.path


def pack(
    glacier_dir: Path | str,
    dem_path: Path | str,
    out_path: Path | str,
    file_names: Iterable[str] | None = None,
) -> Path:
    """Build a cube from a per-scene folder already on disk.

    Each scene is read onto the reference grid exactly as the current pipeline
    reads it (`rasters.read_scene`, nearest-neighbour), so a stack built from
    the cube equals one built from the folder.

    Args:
        file_names: only these scenes (e.g. a quality filter's); default all.
    """
    from glacierview.preprocess import band_indexes, satellite_of  # import cycle

    glacier_dir = Path(glacier_dir)
    grid = rasters.reference_grid(dem_path)
    names = (sorted(file_names) if file_names is not None
             else rasters.list_scenes(glacier_dir))
    with CubeWriter(out_path, grid, glacier_dir.name) as writer:
        for name in names:
            if name in writer:
                continue
            path = glacier_dir / name
            indexes = band_indexes(satellite_of(name), CUBE_BANDS, rasters.band_count(path))
            hwc = rasters.read_scene(path, indexes, grid)
            writer.append(name, np.moveaxis(np.nan_to_num(hwc, nan=0), -1, 0))
        return writer.finish()
