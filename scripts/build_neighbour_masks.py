"""Mark neighbouring glaciers as "ignore" in the 30 m training masks.

The tile model sees a 128x128 tile (3.8 km) of a glacier's box. A GLIMS mask
labels only the target glacier, so the ice of any other glacier in the box is
labelled "not glacier", and a tile can't tell the two apart. On the test
split, tiles_v1 overestimated the largest glaciers' area by a median 38%;
dropping predicted ice more than 300 m from the target's outline brought its
Dice on them from 0.67 to 0.84.

This writes `config.neighbour_training_set_dir()`: ``masks/`` is each mask
of `config.native_training_set_dir()` with every non-glacier pixel inside
another glacier's GLIMS outline (``glac_bound``, any date) set to
`config.MASK_IGNORE`, which the loss skips (`training.build.mark_neighbours`).
``images/`` is a link to the native set's images. Outlines never become model
input.

usage: uv run python scripts/build_neighbour_masks.py
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import tifffile

from glacierview import config, glims
from glacierview import rasters as raster_io
from glacierview.log import configure, get_logger
from glacierview.training import mark_neighbours

logger = get_logger("build_neighbour_masks")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--overwrite", action="store_true", help="rebuild masks already written")
    args = parser.parse_args()
    configure()

    source, dest = config.native_training_set_dir(), config.neighbour_training_set_dir()
    (dest / "masks").mkdir(parents=True, exist_ok=True)
    images = dest / "images"
    if not images.exists():
        images.symlink_to(os.path.relpath(source / "images", dest))

    started = time.time()
    outlines = glims.read_inventory(columns=["glac_id", "line_type"],
                                    where="line_type = 'glac_bound'")  # where needs its column read
    outlines = outlines[outlines.geometry.notna() & ~outlines.geometry.is_empty]
    _ = outlines.sindex  # build it once, before the loop
    logger.info("%d GLIMS outlines read in %.0f s", len(outlines), time.time() - started)

    masks = sorted(p for p in (source / "masks").glob("*.tif") if not p.name.startswith("."))
    ignored, touched = [], 0
    for i, path in enumerate(masks, start=1):
        out = dest / "masks" / path.name
        if out.exists() and not args.overwrite:
            continue
        glims_id = path.stem.split("_")[0]
        label = tifffile.imread(path)
        label = label.reshape(label.shape[:2])
        grid = raster_io.reference_grid(config.dem_path(glims_id, config.TRAINING_DATA_LABEL))
        if grid.shape != label.shape:
            raise ValueError(f"{path.name} is {label.shape}, its reference grid {grid.shape}")
        marked = mark_neighbours(label, grid, outlines, glims_id)
        tifffile.imwrite(out, marked[..., np.newaxis].astype(np.uint8))
        share = float((marked == config.MASK_IGNORE).mean())
        ignored.append(share)
        touched += share > 0
        if i % 500 == 0:
            logger.info("[%d/%d] %.0f s", i, len(masks), time.time() - started)

    if ignored:
        logger.info("%d masks written; %d have neighbours; ignored share of the box: "
                    "median %.1f%%, mean %.1f%%, max %.1f%%", len(ignored), touched,
                    100 * np.median(ignored), 100 * np.mean(ignored), 100 * np.max(ignored))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
