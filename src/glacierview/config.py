"""Paths and pipeline constants, resolved once here instead of per script.

Every path is derived from two roots, both overridable by environment variable
so nothing is hardcoded to one machine:

``GV_REPO_ROOT``
    The checkout. Defaults to the repository this file lives in.

``GV_DATA_ROOT``
    Where the imagery, DEMs and metadata live. Defaults to the historical
    in-repo location (``<repo>/src``), because that tree holds ~110 GB that
    predates this layout. Point it at an external disk, or at the committed
    sample, to work off either:

        export GV_DATA_ROOT=/Volumes/T7/GlacierView
        export GV_DATA_ROOT=data/sample/inference

``data_label`` selects which dataset under the landing zone to use. Two are
live; the others are pre-Collection-2 and should not be populated.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

# --------------------------------------------------------------------------- #
# Roots
# --------------------------------------------------------------------------- #

REPO_ROOT = Path(os.environ.get("GV_REPO_ROOT", Path(__file__).resolve().parents[2]))
DATA_ROOT = Path(os.environ.get("GV_DATA_ROOT", REPO_ROOT / "src")).resolve()

#: Committed reference data for the analysis notebook.
ANALYSIS_DIR = REPO_ROOT / "data" / "analysis"
#: The selected glaciers as a table: what the Athena ``glims_18k`` table reads.
GLIMS_PARQUET = REPO_ROOT / "data" / "glims_18k.parquet"
#: A 32-pair training fixture, committed so training can be smoke tested
#: without the full set.
SAMPLE_TRAINING_DIR = REPO_ROOT / "data" / "sample" / "training"
#: Every Trient scene plus one scene each for 100 more glaciers, laid out like
#: DATA_ROOT and committed so inference runs with no download:
#: ``GV_DATA_ROOT=<this> glacierview infer ...``.
SAMPLE_INFERENCE_ROOT = REPO_ROOT / "data" / "sample" / "inference"
#: Athena queries, run by hand against the glacier-view catalog.
SQL_DIR = REPO_ROOT / "sql"
#: Curated, committed project figures.
FIGURES_DIR = REPO_ROOT / "figures"

# --------------------------------------------------------------------------- #
# Dataset selection
# --------------------------------------------------------------------------- #

#: Full inference time series, 1984-present. Collection 2, Tier 1, Level 2.
INFERENCE_DATA_LABEL = "full_time_series_c02_t1_l2"
#: Scenes within +/-50 days of each glacier's GLIMS outline, used for training.
TRAINING_DATA_LABEL = "localized_time_series_for_training_c02_t1_l2"

DEFAULT_DATA_LABEL = os.environ.get("GV_DATA_LABEL", INFERENCE_DATA_LABEL)

#: The Google Cloud project Earth Engine bills and checks access against
#: (`earthengine.initialize`). Set ``GV_EE_PROJECT`` to use another one.
EE_PROJECT = os.environ.get("GV_EE_PROJECT", "glacierview")

#: No scene before this is pulled, queried or used. Landsat 5's blue band reads
#: about 45% low over snow from launch (March 1984) until November 1984: the
#: blue/green ratio over snow is 0.52-0.63 through August, recovers through
#: October, and is normal (~0.95-1.0) from early November, on every one of the
#: 16 glaciers checked across five regions. Landsat 5 is the only satellite with
#: earlier data, so one date covers everything.
FIRST_VALID_DATE = datetime(1984, 11, 1)

# --------------------------------------------------------------------------- #
# Model and preprocessing constants
# --------------------------------------------------------------------------- #

#: The resolution the model was trained on; inputs are resized to this.
MODEL_INPUT_DIM = (128, 128)
#: Probability above which a pixel counts as glacier.
PROB_THRESHOLD = 0.5
#: A Landsat pixel is 30 m x 30 m = 900 m^2 = 0.0009 km^2.
KM2_PER_PIXEL = 0.0009
#: Std. dev. of the Gaussian filter applied along the *time* axis, in frames,
#: by the current preprocessing.
TIME_SMOOTHING_SIGMA = 2
#: The sigma the published pipeline smoothed with. `--preprocessing published`
#: always uses it, so it reproduces the published numbers whatever
#: TIME_SMOOTHING_SIGMA is set to.
PUBLISHED_TIME_SMOOTHING_SIGMA = 20
#: Bands taken from every scene. `swir_2` is excluded deliberately — it was
#: dropped for quality; see glacierview.models.unet.
COMMON_BANDS = ("blue", "green", "red", "nir", "swir", "thermal")
#: Added to both sides of the index ratios to avoid dividing by zero.
INDEX_EPSILON = 1e-4
#: Mask value for pixels the loss skips: outside the target glacier but inside
#: another glacier's GLIMS outline (`training.build.mark_neighbours`). A tile
#: can't tell the target's ice from a neighbour's, so it isn't taught to.
MASK_IGNORE = 255


# --------------------------------------------------------------------------- #
# Derived paths
# --------------------------------------------------------------------------- #

def landing_zone(data_label: str | None = None, root: Path | None = None) -> Path:
    """Root of one dataset's downloaded imagery, DEMs and logs.

    ``root`` defaults to `DATA_ROOT`; pass `SAMPLE_INFERENCE_ROOT` to read the
    committed sample instead.
    """
    label = data_label or DEFAULT_DATA_LABEL
    return (root or DATA_ROOT) / "earth_engine" / "data" / "ee_landing_zone" / label


def landsat_dir(data_label: str | None = None, root: Path | None = None) -> Path:
    """Per-glacier scene directories: ``landsat/<glims_id>/*.tif``."""
    return landing_zone(data_label, root) / "landsat"


def glacier_dir(glims_id: str, data_label: str | None = None, root: Path | None = None) -> Path:
    """One glacier's scenes."""
    return landsat_dir(data_label, root) / glims_id


def cube_dir(data_label: str | None = None, root: Path | None = None) -> Path:
    """One file per glacier with every scene on its reference grid (`glacierview.cube`)."""
    return landing_zone(data_label, root) / "cubes"


def cube_path(glims_id: str, data_label: str | None = None, root: Path | None = None) -> Path:
    return cube_dir(data_label, root) / f"{glims_id}.h5"


def scene_source(glims_id: str, data_label: str | None = None, root: Path | None = None) -> Path:
    """A glacier's scenes for the current pipeline: its cube if there is one, else its folder."""
    path = cube_path(glims_id, data_label, root)
    return path if path.exists() else glacier_dir(glims_id, data_label, root)


def catalogue_dir(data_label: str | None = None, root: Path | None = None) -> Path:
    """Every candidate scene's metadata, one Parquet file per glacier (`EePull.catalogue`)."""
    return landing_zone(data_label, root) / "catalogue"


def dem_dir(data_label: str | None = None, root: Path | None = None) -> Path:
    """Flat directory of ``<glims_id>_NASADEM.tif``."""
    return landing_zone(data_label, root) / "dems"


def dem_path(glims_id: str, data_label: str | None = None, root: Path | None = None) -> Path:
    """One glacier's NASADEM. Static: reused for every date."""
    return dem_dir(data_label, root) / f"{glims_id}_NASADEM.tif"


def log_dir(data_label: str | None = None) -> Path:
    """Earth Engine download logs for one dataset."""
    return landing_zone(data_label) / "logs"


def processed_metadata_dir(data_label: str | None = None) -> Path:
    """Relationalised metadata CSVs, the basis of the Athena tables."""
    label = data_label or DEFAULT_DATA_LABEL
    return DATA_ROOT / "earth_engine" / "data" / "processed_metadata" / label


def filtered_inference_path(data_label: str | None = None) -> Path:
    """The quality filter: the saved Athena result of ``sql/inference_data_query.sql``.

    It lists the scenes (``file_name``) that pass the cloud, season and pixel
    checks. `glacierview infer` and `glacierview areas` use only those scenes
    when this file exists.
    """
    return processed_metadata_dir(data_label) / "filtered_inference_data.csv"


def glims_data_dir() -> Path:
    """GLIMS shapefiles and the derived sample CSVs."""
    return DATA_ROOT / "glims" / "data"


def glims_inventory_path() -> Path:
    """The source GLIMS polygons, 2021-09-14 snapshot (gitignored; from NSIDC)."""
    return glims_data_dir() / "glims_db_20210914" / "glims_polygons.shp"


def glims_selection_path() -> Path:
    """The ~18k selected glaciers with their bounding boxes (notebook 01)."""
    return glims_data_dir() / "training_samples" / "glims_18k_bb.shp"


def inference_sample_path(per_region: int = 250) -> Path:
    """Glaciers chosen for inference, ``per_region`` per region (Athena output)."""
    return glims_data_dir() / "inference_samples" / f"geog_area_rollup_{per_region}.csv"


def training_data_dir() -> Path:
    """Masks and the assembled image/mask pairs."""
    return DATA_ROOT / "segmentation" / "training" / "data"


def masks_dir() -> Path:
    """One GLIMS mask per glacier, on its reference grid (notebook 09)."""
    return training_data_dir() / "masks_reference_grid"


def training_set_dir() -> Path:
    """The model-ready training set, ``images/`` and ``masks/`` (notebook 10).

    It is built by the current preprocessing pipeline, and it is what
    `glacierview train` reads by default.
    """
    return training_data_dir() / "processed_training_data_reference_grid"


def native_training_set_dir() -> Path:
    """The training set at 30 m, for the tile model: ``images/`` and ``masks/`` (notebook 10).

    Each pair keeps its glacier's whole reference grid, unresized.
    `glacierview train --tiles` takes random 128x128 crops of it.
    """
    return training_data_dir() / "processed_training_data_native"


def neighbour_training_set_dir() -> Path:
    """`native_training_set_dir` with neighbouring glaciers marked `MASK_IGNORE` in the masks.

    ``images/`` links to the native set's; only ``masks/`` differ
    (scripts/build_neighbour_masks.py).
    """
    return training_data_dir() / "processed_training_data_native_neighbours"


def published_masks_dir() -> Path:
    """The published pipeline's masks, each drawn on one scene's grid.

    They don't fit the current pipeline, and they have no S3 copy. Kept separate
    so that rebuilding with notebook 09 can't overwrite them.
    """
    return training_data_dir() / "masks_staging_2"


def published_training_set_dir() -> Path:
    """The set the published checkpoint was trained on (``s3://training-images-t1-l2-sr``).

    To reproduce that training, pass it as ``--data-dir`` with
    ``TrainConfig.normalize`` on.
    """
    return training_data_dir() / "processed_training_data_summer_months"


def outputs_dir() -> Path:
    """Where inference writes GIFs, area CSVs and scratch frames."""
    return Path(os.environ.get("GV_OUTPUT_DIR", DATA_ROOT / "segmentation"))


def mpl_style() -> Path:
    """The shared matplotlib style, shipped as package data."""
    return Path(__file__).resolve().parent / "styles" / "ieee.mplstyle"
