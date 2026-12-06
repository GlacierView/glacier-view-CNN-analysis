"""Run the model at a fixed 30 m, on 128x128 tiles, instead of on a squeezed glacier.

The current pipeline resizes each glacier's whole reference grid to the
model's 128x128 input. One model pixel then covers anything from a fraction
of a Landsat pixel to many: 0.41 grid pixels for the median training glacier
(magnified), 10.9 for the Himalayan glacier in the comparison GIFs (squeezed).
The inference glaciers are the largest per region, so they are squeezed most.

Here the grid stays at 30 m (``preprocessing="tiles"``):

- **Training** takes one random 128x128 crop of each glacier's full-resolution
  pair per epoch (`training.TileDataset`), half the time centred on a glacier
  pixel. Grids smaller than a tile are mirrored out to one.
- **Inference** covers the grid with tiles overlapping by `OVERLAP` and
  blends their probabilities with weights that fall off towards each tile's
  edge (`predict_grid`), so seams don't show. Areas are counted straight on
  the 30 m grid.
- **Attribution.** A model trained with neighbouring glaciers ignored
  (`training.mark_neighbours`) calls their ice ice too, so its ice is shared out
  before it is counted: each pixel goes to the glacier whose GLIMS outline is
  nearest, and only the target's is kept (`attribute`).
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage

from glacierview import config

TILE = 128
#: Pixels shared by neighbouring tiles at inference.
OVERLAP = 32


def starts(length: int, tile: int = TILE, overlap: int = OVERLAP) -> list[int]:
    """Tile origins covering ``[0, length)``, the last flush with the end."""
    if length <= tile:
        return [0]
    step = tile - overlap
    return sorted({*range(0, length - tile, step), length - tile})


def pad_to_tile(array: np.ndarray, tile: int = TILE) -> np.ndarray:
    """Mirror a (..., H, W) array out to at least ``tile`` on each side, at the bottom and right."""
    h, w = array.shape[-2:]
    pad = [(0, 0)] * (array.ndim - 2) + [(0, max(0, tile - h)), (0, max(0, tile - w))]
    return np.pad(array, pad, mode="reflect") if any(p[1] for p in pad[-2:]) else array


def blend_weights(tile: int = TILE, overlap: int = OVERLAP) -> torch.Tensor:
    """(tile, tile) weights rising linearly over ``overlap`` pixels from each edge."""
    ramp = np.minimum(np.arange(tile) + 1, np.arange(tile)[::-1] + 1)
    ramp = np.minimum(ramp, overlap) / overlap
    return torch.from_numpy(np.outer(ramp, ramp).astype(np.float32))


@torch.no_grad()
def predict_series(model, inputs: torch.Tensor, device, tile: int = TILE,
                   overlap: int = OVERLAP, batch_size: int = 32) -> torch.Tensor:
    """Glacier probability for an (N, C, H, W) series at its own resolution, as (N, 1, H, W).

    Every scene is cut into the same tiles, and tiles from several scenes share
    a batch, so a glacier smaller than a tile still runs ``batch_size`` scenes
    at a time.
    """
    n, _, h, w = inputs.shape
    padded = torch.from_numpy(pad_to_tile(inputs.numpy(), tile))
    ph, pw = padded.shape[-2:]
    origins = [(y, x) for y in starts(ph, tile, overlap) for x in starts(pw, tile, overlap)]
    jobs = [(i, y, x) for i in range(n) for y, x in origins]
    weight = blend_weights(tile, overlap)
    total = torch.zeros(n, ph, pw)
    norm = torch.zeros(ph, pw)
    for y, x in origins:
        norm[y:y + tile, x:x + tile] += weight
    model.eval()
    for start in range(0, len(jobs), batch_size):
        batch = jobs[start:start + batch_size]
        tiles = torch.stack([padded[i, :, y:y + tile, x:x + tile] for i, y, x in batch])
        probs = torch.softmax(model(tiles.to(device=device, dtype=torch.float)), dim=1)[:, 1].cpu()
        for (i, y, x), prob in zip(batch, probs, strict=True):
            total[i, y:y + tile, x:x + tile] += prob * weight
    return (total / norm)[:, :h, :w].unsqueeze(1)


def predict_grid(model, image: torch.Tensor, device, **kwargs) -> torch.Tensor:
    """`predict_series` for one (C, H, W) image, as (H, W)."""
    return predict_series(model, image.unsqueeze(0), device, **kwargs)[0, 0]


def target_cell(outlines: np.ndarray, target: int = 1) -> np.ndarray:
    """The pixels nearer the target glacier's outline than any other glacier's.

    ``outlines`` labels the grid ``target`` inside the target's GLIMS outline,
    `config.MASK_IGNORE` inside any other glacier's and 0 elsewhere, as
    `training.mark_neighbours` writes it. Inside an outline a pixel is that
    glacier's; outside every outline it goes to the nearest. With no other
    glacier on the grid, the cell is the whole grid.
    """
    others = outlines == config.MASK_IGNORE
    if not others.any():
        return np.ones(outlines.shape, dtype=bool)
    _, (rows, cols) = ndimage.distance_transform_edt(outlines == 0, return_indices=True)
    return outlines[rows, cols] == target


def attribute(ice: np.ndarray, outlines: np.ndarray, target: int = 1) -> np.ndarray:
    """The target's share of ``ice`` (..., H, W): the ice in its `target_cell`."""
    return ice & target_cell(outlines, target)
