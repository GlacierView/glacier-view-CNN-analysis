"""Animate several models side by side over a glacier's time series.

Each frame is one quality-filtered scene. The top row shows the scene in true
colour with the GLIMS outline, then each model's mask on the same scene. The
bottom row plots every model's area series, with the current scene marked.

``--models`` picks from `PRESETS`; the default is the original model and v2.
Each runs on the preprocessing it was trained on:

    original   GlacierView/glacierview-unet                   published
    v2-first   GlacierView/glacierview-unet-v2 @ af4e662      current
    v2         GlacierView/glacierview-unet-v2 @ 8b6e44a      current
    tiles      experiments/tiles_v1/model.state_dict.pt       tiles
    tiles-v2   experiments/tiles_v2_neighbours/...            tiles, then attribution

The Hub ids are pinned to a commit, and a local checkpoint is identified by
its SHA-256, so a cache always matches the weights its label names.

"tiles" is the current pipeline kept at the reference grid's 30 m instead of
resized to 128x128 (`glacierview.tiles`). It reads the same scenes as
"current" and smooths them with the same sigma, and its areas are counted on
the same grid, so `--models v2 tiles` compares the two models and nothing else.
"tiles-v2" was trained with neighbouring glaciers ignored, so it calls their
ice ice too; before its areas are counted, each pixel goes to the glacier whose
GLIMS outline is nearest and only the target's is kept (`tiles.attribute`).

The current and published pipelines don't share a grid. "published" works on each scene's own
grid, so its mask is resized back to the scene and reprojected onto the
glacier's reference grid. That lets both masks be drawn over the same 30 m
true colour. Areas are measured as each pipeline measures them, before
any reprojection.

``--sigma`` sets the current pipeline's time smoothing, in scenes; the
default is the pipeline's (`config.TIME_SMOOTHING_SIGMA`). The published
pipeline always smooths with 20. Away from the default, the chart also shows
v2 at the default sigma as faint dots, for comparison.

Scenes come from the local landing zone (a glacier's scene folder, or its
cube if no model needs the published pipeline), from the committed sample for
Trient, or else from S3 (`s3_stage`, which deletes them afterwards). Each
glacier's results are cached next to its GIF, as ``<glims_id>.npz``, with
``_sigma<N>`` added away from the default sigma and the model keys added
away from the default models. A rerun only redraws, unless the cache was made
with other weights than the presets now name.

Usage, from the repo root (needs the AWS and Hugging Face logins that
scripts/run_inference_250.sh needs):

    uv run python scripts/compare_models_gif.py
    uv run python scripts/compare_models_gif.py --glims-ids G007026E45991N G072276E36720N
    uv run python scripts/compare_models_gif.py --sigma 20
    uv run python scripts/compare_models_gif.py --glims-ids G007026E45991N --sigma 20 \
        --models original v2-first v2
    uv run python scripts/compare_models_gif.py --glims-ids G007026E45991N --models v2 tiles
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch
import torchvision
from PIL import Image
from rasterio.warp import Resampling, reproject

from glacierview import config, display, glims, rasters, tiles
from glacierview.inference import s3_stage
from glacierview.inference.predict import (
    AREA_VARIANTS,
    areas_km2,
    dates_from_filenames,
    model_inputs,
    predict_probabilities,
    smooth_stack,
)
from glacierview.log import configure, get_logger
from glacierview.preprocess import prepare_glacier_stack, prepare_glacier_stack_published
from glacierview.training import mark_neighbours, rasterize_outline

logger = get_logger("compare_models_gif")

#: Checkpoints named by path are found here; set GV_REPO_ROOT to run from a worktree.
REPO = config.REPO_ROOT
OUT_DIR = config.outputs_dir() / "gifs/model_comparison"

#: Trient, then the longest record in each other region of the quality-filtered list.
DEFAULT_GLACIERS = [
    "G007026E45991N",  # Trient, Swiss Alps (committed sample)
    "G072276E36720N",  # Himalaya
    "G045335E42577N",  # Caucasus
    "G242731E52135N",  # Northern Cordillera
    "G290133E33763S",  # Argentina
]


@dataclass(frozen=True)
class Model:
    key: str
    checkpoint: str
    preprocessing: str
    colour: str
    label: str
    note: str
    #: Keep only the ice nearest the target's outline (`tiles.attribute`).
    attribute: bool = False


#: Colours are slots 1 to 4 of the dataviz reference palette, in its validated
#: order, and stay with the model whichever others are shown.
PRESETS = {m.key: m for m in [
    Model("original", "GlacierView/glacierview-unet", "published", "#f47230",
          "Original", "glacierview-unet"),
    Model("v2-first", "GlacierView/glacierview-unet-v2@af4e662ae965665e220137b2cec1eea4852e85da",
          "current", "#00b894", "v2, first", "50 epochs, af4e662"),
    Model("v2", "GlacierView/glacierview-unet-v2@8b6e44a054302fe603384632cb3f953c1b9e0451",
          "current", "#257de0", "v2", "+30 epochs, 8b6e44a"),
    Model("tiles", "experiments/tiles_v1/model.state_dict.pt",
          "tiles", "#f2a600", "Tiles", "30 m tiles, tiles_v1"),
    Model("tiles-v2", "experiments/tiles_v2_neighbours/model.state_dict.pt",
          "tiles", "#ee7fac", "Tiles v2", "neighbours ignored, tiles_v2", attribute=True),
]}
DEFAULT_MODELS = ("original", "v2")
#: How each panel names the pipeline its model ran on.
PIPELINE_LABELS = {
    "published": "published pipeline",
    "current": "current, 128x128",
    "tiles": "current, 30 m tiles",
}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SIGMA = "\N{GREEK SMALL LETTER SIGMA}"


def output_stem(glims_id: str, sigma: float, models: list[Model]) -> Path:
    """``<glims_id>``, plus ``_sigma<N>`` away from the pipeline's sigma and the
    model keys away from the default models."""
    stem = glims_id
    if sigma != config.TIME_SMOOTHING_SIGMA:
        stem += f"_sigma{sigma:g}"
    keys = tuple(m.key for m in models)
    if keys != DEFAULT_MODELS:
        stem += "_" + "_vs_".join(keys)
    return OUT_DIR / stem


def cache_path(glims_id: str, sigma: float, models: list[Model]) -> Path:
    return output_stem(glims_id, sigma, models).with_suffix(".npz")


def local_checkpoint(model: Model) -> Path | None:
    """The checkpoint file, for a model whose checkpoint is a path in the repo."""
    path = REPO / model.checkpoint
    return path if path.is_file() else None


@functools.cache
def checkpoint_id(model: Model) -> str:
    """What the cache records for a model's weights: the pinned Hub id, or a
    local file's path and SHA-256, since a training run rewrites its file."""
    path = local_checkpoint(model)
    if path is None:
        return model.checkpoint
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return f"{model.checkpoint}#sha256:{digest.hexdigest()[:16]}"


def cache_is_current(path: Path, models: list[Model]) -> bool:
    """True if ``path`` exists and was made with the weights each model names.

    Caches from before the checkpoints were recorded count as stale: their
    "v2" is whatever the Hub served then."""
    if not path.exists():
        return False
    with np.load(path) as data:
        return all(f"checkpoint_{m.key}" in data
                   and str(data[f"checkpoint_{m.key}"]) == checkpoint_id(m) for m in models)


def local_dirs(glims_id: str, cube_ok: bool) -> tuple[Path, Path] | None:
    """The glacier's scene directory (or, if ``cube_ok``, its cube) and DEM if
    already on disk, else None."""
    roots = (config.DATA_ROOT, config.SAMPLE_INFERENCE_ROOT)
    for root in roots:
        scenes = config.glacier_dir(glims_id, root=root)
        dem = config.dem_path(glims_id, root=root)
        if dem.exists() and len(list(scenes.glob("*.tif"))) > 1:
            return scenes, dem
    for root in roots if cube_ok else ():
        dem = config.dem_path(glims_id, root=root)
        if dem.exists() and config.cube_path(glims_id, root=root).exists():
            return config.cube_path(glims_id, root=root), dem
    return None


def neighbour_cell(glims_id: str, grid: rasters.Grid, outline) -> np.ndarray:
    """The pixels nearer the glacier's GLIMS outline than any other glacier's."""
    inventory = glims.read_inventory(columns=["glac_id", "line_type"],
                                     where="line_type = 'glac_bound'")
    inventory = inventory[inventory.geometry.notna() & ~inventory.geometry.is_empty]
    label = rasterize_outline(grid, outline)
    return tiles.target_cell(mark_neighbours(label, grid, inventory, glims_id))


def segment(glims_id: str, scenes: Path, dem: Path, models: list[Model], loaded: dict,
            device, sigma: float) -> None:
    """Run every model over one glacier and cache everything the frames need.

    Each pipeline's stack is built once and shared by the models that use it."""
    file_list = config.filtered_inference_path()
    probs, areas, extra = {}, {}, {}

    stack, names, grid = prepare_glacier_stack(scenes, dem, filtered_file_path=file_list)
    to_grid = torchvision.transforms.Resize(grid.shape, antialias=True)
    current = [m for m in models if m.preprocessing == "current"]
    for s in dict.fromkeys((sigma, config.TIME_SMOOTHING_SIGMA)):
        # Away from the default sigma, only v2 is also run at the default.
        todo = current if s == sigma else [m for m in current if m.key == "v2"]
        if not todo:
            continue
        smoothed = smooth_stack(stack, "current", sigma=s)
        inputs = model_inputs(smoothed, "current")
        del smoothed
        for m in todo:
            p = predict_probabilities(loaded[m.key], inputs, device)
            a = np.array(areas_km2(AREA_VARIANTS["binary"](p), [grid.shape] * len(names)))
            if s == sigma:
                areas[m.key] = a
                probs[m.key] = np.stack([to_grid(x)[0].numpy() for x in p])
            else:
                extra["areas_v2_default_sigma"] = a
        del inputs
    del stack

    tiled = [m for m in models if m.preprocessing == "tiles"]
    if tiled:
        stack, names_30m, grid_30m = prepare_glacier_stack(
            scenes, dem, filtered_file_path=file_list, dim=None
        )
        if names_30m != names or grid_30m.shape != grid.shape:
            raise RuntimeError(f"{glims_id}: the tiles pipeline read other scenes or another grid")
        smoothed = smooth_stack(stack, "tiles", sigma=sigma)
        del stack
        inputs = model_inputs(smoothed, "tiles")
        del smoothed
        selection = glims.read_selection().drop_duplicates("glac_id").set_index("glac_id")
        cell = None
        for m in tiled:
            p = predict_probabilities(loaded[m.key], inputs, device, preprocessing="tiles")
            if m.attribute:
                if cell is None:
                    cell = neighbour_cell(glims_id, grid, selection.geometry[glims_id])
                    extra["cell"] = cell.astype(np.uint8)
                p = p * torch.from_numpy(cell)
            sizes = [grid.shape] * len(names)
            areas[m.key] = np.array(areas_km2(AREA_VARIANTS["binary"](p), sizes))
            probs[m.key] = p[:, 0].numpy()
        del inputs

    published = [m for m in models if m.preprocessing == "published"]
    if published:
        stack, names_pub, sizes = prepare_glacier_stack_published(
            scenes, dem, filtered_file_path=file_list
        )
        if names_pub != names:
            raise RuntimeError(f"{glims_id}: the two pipelines read different scenes")
        smoothed = smooth_stack(stack, "published")
        del stack
        inputs = model_inputs(smoothed, "published")
        del smoothed
        for m in published:
            p = predict_probabilities(loaded[m.key], inputs, device)
            areas[m.key] = np.array(areas_km2(AREA_VARIANTS["binary"](p), sizes))
            probs[m.key] = np.stack([
                _published_on_grid(p[i], sizes[i], scenes / name, grid)
                for i, name in enumerate(names)
            ])
        del inputs

    rgb = [(display.scene_true_colour(scenes, name, grid) * 255).astype(np.uint8)
           for name in names]
    outline = glims.read_selection().set_index("glac_id").geometry
    outline = outline[~outline.index.duplicated()]
    np.savez_compressed(
        cache_path(glims_id, sigma, models),
        **extra,
        **{f"p_{k}": v.astype(np.float16) for k, v in probs.items()},
        **{f"areas_{k}": v for k, v in areas.items()},
        **{f"checkpoint_{m.key}": checkpoint_id(m) for m in models},
        sigma=sigma,
        rgb=np.stack(rgb),
        dates=np.array([d.strftime("%Y-%m-%d") for d in dates_from_filenames(names)]),
        file_names=np.array(names),
        glims_mask=rasterize_outline(grid, outline[glims_id]).astype(np.uint8),
    )
    logger.info("cached %s: %d scenes", glims_id, len(names))


def _published_on_grid(prob: torch.Tensor, size, scene: Path, grid: rasters.Grid) -> np.ndarray:
    """A published-pipeline prediction, back on its scene's grid, then on ``grid``."""
    native = torchvision.transforms.Resize(tuple(size), antialias=True)(prob)[0].numpy()
    out = np.full(grid.shape, np.nan, dtype=np.float32)
    with rasterio.open(scene) as src:
        if (src.height, src.width) != tuple(size):
            raise RuntimeError(f"{scene.name}: size {size} is not the file's")
        reproject(
            source=native.astype(np.float32), destination=out,
            src_transform=src.transform, src_crs=src.crs, src_nodata=np.nan,
            dst_transform=grid.transform, dst_crs=grid.crs, dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
    return np.nan_to_num(out)


def compose(glims_id: str, info: pd.Series, models: list[Model], sigma: float,
            max_frames: int, frame_ms: int, dpi: int) -> None:
    data = dict(np.load(cache_path(glims_id, sigma, models)))
    sigmas = {m.key: config.PUBLISHED_TIME_SMOOTHING_SIGMA if m.preprocessing == "published"
              else sigma for m in models}
    default = data.get("areas_v2_default_sigma")
    dates = pd.to_datetime(data["dates"])
    n = len(dates)
    stride = max(1, math.ceil(n / max_frames))
    frames_idx = list(range(0, n, stride))
    if frames_idx[-1] != n - 1:
        frames_idx.append(n - 1)

    height, width = data["glims_mask"].shape
    aspect = min(max(height / width, 0.6), 1.5)
    panel_w = 4.0
    cols = len(models) + 1
    fig_w, fig_h = cols * panel_w + 0.4, panel_w * aspect + 3.4
    glims_km2 = data["glims_mask"].sum() * config.KM2_PER_PIXEL
    areas = {m.key: data[f"areas_{m.key}"] for m in models}
    shown = [*areas.values(), *([] if default is None else [default])]
    lo = min(min(a.min() for a in shown), glims_km2)
    hi = max(max(a.max() for a in shown), glims_km2)
    pad = 0.08 * (hi - lo or 1)

    frames = []
    for i in frames_idx:
        fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor="white")
        spec = fig.add_gridspec(
            2, cols, height_ratios=[panel_w * aspect, 2.2], hspace=0.28, wspace=0.04,
            left=0.06, right=0.94, top=0.9, bottom=0.08,
        )
        fig.suptitle(
            f"{info['place']} · {glims_id}    {data['dates'][i]}  "
            f"{data['file_names'][i].split('_')[2]}    scene {i + 1} of {n}",
            fontsize=12, color=TEXT, fontweight="bold",
        )
        rgb = data["rgb"][i]

        ax = fig.add_subplot(spec[0, 0])
        ax.imshow(rgb, interpolation="bilinear")
        _outline(ax, data["glims_mask"], "white", dashed=True)
        _panel(ax, "Landsat true colour", "dashed: GLIMS outline")

        for col, m in enumerate(models, start=1):
            ax = fig.add_subplot(spec[0, col])
            ax.imshow(rgb, interpolation="bilinear")
            prob = data[f"p_{m.key}"][i].astype(np.float32)
            ax.contourf(prob, levels=[config.PROB_THRESHOLD, 1.01], colors=[m.colour], alpha=0.22)
            _outline(ax, prob, m.colour)
            if m.attribute and "cell" in data:
                # The edge of the share kept: ice beyond it is nearer another glacier.
                ax.contour(data["cell"], levels=[0.5], colors=["white"], linewidths=0.8,
                           linestyles=":", alpha=0.8)
            pipeline = PIPELINE_LABELS[m.preprocessing] + (", attributed" if m.attribute else "")
            _panel(ax, f"{m.label} ({m.note})",
                   f"{pipeline}, {SIGMA} = {sigmas[m.key]:g}    {areas[m.key][i]:.2f} km²")

        ax = fig.add_subplot(spec[1, :])
        ax.axhline(glims_km2, color=MUTED, linewidth=1, linestyle=(0, (4, 3)),
                   label="GLIMS outline")
        if default is not None:
            ax.scatter(dates, default, s=6, color=PRESETS["v2"].colour, alpha=0.35,
                       linewidths=0, label=f"v2, {SIGMA} = {config.TIME_SMOOTHING_SIGMA:g}")
        for m in models:
            ax.plot(dates, areas[m.key], color=m.colour, linewidth=1.5, marker="o",
                    markersize=2.5, label=f"{m.label}, {SIGMA} = {sigmas[m.key]:g}")
            ax.plot(dates[i], areas[m.key][i], marker="o", markersize=8, color=m.colour,
                    markeredgecolor="white", markeredgewidth=2, zorder=5)
        _end_labels(ax, [(areas[m.key][-1], m.colour) for m in models], dates[-1], hi - lo)
        ax.axvline(dates[i], color=MUTED, linewidth=1, zorder=0)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_ylabel("area (km²)", color=TEXT, fontsize=9)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.legend(loc="upper right", fontsize=8, frameon=False, ncol=len(models) + 2,
                  bbox_to_anchor=(1, 1.18), markerscale=1.5)

        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)

    out_path = output_stem(glims_id, sigma, models).with_suffix(".gif")
    frames = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    frames[0].save(
        out_path, save_all=True, append_images=frames[1:],
        duration=[frame_ms] * (len(frames) - 1) + [frame_ms * 10], loop=0, optimize=True,
    )
    logger.info("wrote %s: %d frames, %.1f MB", out_path, len(frames),
                out_path.stat().st_size / 1e6)


def _end_labels(ax, ends: list[tuple[float, str]], x, span: float) -> None:
    """Each series' last value at its line's end, with a dot in its colour.

    Labels closer than 8% of the axis are spread apart, keeping their mean
    where it was."""
    gap = 0.08 * (span or 1)
    order = sorted(range(len(ends)), key=lambda k: ends[k][0])
    placed = [ends[k][0] for k in order]
    for j in range(1, len(placed)):
        placed[j] = max(placed[j], placed[j - 1] + gap)
    shift = (sum(placed) - sum(ends[k][0] for k in order)) / len(placed)
    for k, y in zip(order, placed, strict=True):
        value, colour = ends[k]
        ax.annotate("\N{BLACK CIRCLE}", (x, y - shift), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=6, color=colour)
        ax.annotate(f"{value:.2f}", (x, y - shift), xytext=(12, 0),
                    textcoords="offset points", va="center", fontsize=8, color=TEXT)


def _outline(ax, array, colour, dashed=False) -> None:
    contour = ax.contour(array, levels=[0.5], colors=[colour], linewidths=1.6,
                         linestyles="--" if dashed else "-")
    contour.set_path_effects([pe.withStroke(linewidth=3, foreground="#191919", alpha=0.6)])


def _panel(ax, title: str, subtitle: str) -> None:
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.set_xlabel(subtitle, fontsize=9, color=TEXT, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--glims-ids", nargs="+", default=DEFAULT_GLACIERS)
    parser.add_argument("--device", help="cuda, mps or cpu; autodetected by default")
    parser.add_argument("--max-frames", type=int, default=100,
                        help="longer records show every Nth scene")
    parser.add_argument("--frame-ms", type=int, default=180)
    parser.add_argument("--dpi", type=int, default=80)
    parser.add_argument("--sigma", type=float, default=config.TIME_SMOOTHING_SIGMA,
                        help="the current pipeline's time smoothing in scenes "
                             "(default: the pipeline's)")
    parser.add_argument("--models", nargs="+", choices=list(PRESETS), default=DEFAULT_MODELS,
                        help="models to compare, in panel order")
    args = parser.parse_args()
    models = [PRESETS[k] for k in dict.fromkeys(args.models)]
    configure()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    file_list = config.filtered_inference_path()
    listed = pd.read_csv(file_list, usecols=["glims_id", "geog_area"])
    info = listed.drop_duplicates("glims_id").set_index("glims_id")

    todo = [g for g in args.glims_ids
            if not cache_is_current(cache_path(g, args.sigma, models), models)]
    if todo:
        from glacierview.models import load_checkpoint

        if args.device:
            device = torch.device(args.device)
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        loaded = {m.key: load_checkpoint(str(local_checkpoint(m) or m.checkpoint), device)
                  for m in models}

        for glims_id in todo:
            found = local_dirs(glims_id, cube_ok=all(m.preprocessing != "published"
                                                     for m in models))
            if found:
                segment(glims_id, *found, models, loaded, device, args.sigma)
                continue
            files = s3_stage.read_file_list(file_list)
            with s3_stage.staged([glims_id], files[files["glims_id"] == glims_id]) as staged:
                if glims_id not in staged.ready:
                    logger.error("could not download %s; skipping", glims_id)
                    continue
                segment(glims_id, config.glacier_dir(glims_id), config.dem_path(glims_id),
                        models, loaded, device, args.sigma)

    for glims_id in args.glims_ids:
        if not cache_path(glims_id, args.sigma, models).exists():
            continue
        place = info.loc[glims_id, "geog_area"].replace("Caucausus", "Caucasus")
        compose(glims_id, pd.Series({"place": place}), models, args.sigma,
                args.max_frames, args.frame_ms, args.dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
