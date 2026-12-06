"""Score whole-glacier models against the tile model at 30 m, on the same test glaciers.

Each test glacier's GLIMS mask at 30 m (from `config.native_training_set_dir`)
is the truth for every model:

- a whole-glacier model (v2) sees the glacier resized to 128x128 (the pair in
  `config.training_set_dir`, exactly what it was scored on in training), and
  its probabilities are resized back to the 30 m grid, as inference does;
- the tile model sees the 30 m pair, in tiles (`tiles.predict_grid`).

Reported per glacier: Dice at 30 m and the area error, for each model's ice
as predicted and after `tiles.attribute`, which keeps only the ice nearer the
target's GLIMS outline than any other glacier's (the outlines of
`config.neighbour_training_set_dir`). A model trained with neighbours ignored
needs it; the others are scored with it too, for comparison. Glaciers are
grouped by how much the 128x128 resize squeezes them (grid pixels per model
pixel): below 1 the whole-glacier model sees them magnified, above 1 squeezed.

usage: uv run python scripts/compare_tiles.py \\
           --model v2-first=experiments/reference_grid_v2/model.state_dict.pt \\
           --model v2=experiments/reference_grid_v2_continued/model.state_dict.pt \\
           --tiles tiles=experiments/tiles_v1/model.state_dict.pt \\
           --tiles tiles-v2=experiments/tiles_v2_neighbours/model.state_dict.pt --out results.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch
import torchvision

from glacierview import config, tiles
from glacierview.models import load_checkpoint
from glacierview.preprocess import add_spectral_indices
from glacierview.training import build_manifest

#: Grid pixels per model pixel at which the groups split.
SQUEEZE_BINS = [0, 0.5, 1, 4, np.inf]
#: Suffix of a model's scores after attribution.
ATTRIBUTED = "+nearest"


def dice(pred: np.ndarray, truth: np.ndarray) -> float:
    inter = np.logical_and(pred, truth).sum()
    total = pred.sum() + truth.sum()
    return float(2 * inter / total) if total else 1.0


def native_pair(img_rel: str, mask_rel: str) -> tuple[torch.Tensor, np.ndarray]:
    native = config.native_training_set_dir()
    image = tifffile.imread(native / img_rel)
    image = torch.from_numpy(np.moveaxis(image.reshape(image.shape[-3:]), -1, 0).astype(np.float32))
    mask = tifffile.imread(native / mask_rel)
    return add_spectral_indices(image.unsqueeze(0))[0], mask.reshape(mask.shape[:2]).astype(bool)


def resized_input(img_rel: str) -> torch.Tensor:
    image = tifffile.imread(config.training_set_dir() / img_rel)
    image = torch.from_numpy(np.moveaxis(image.reshape(image.shape[-3:]), -1, 0).astype(np.float32))
    return add_spectral_indices(image.unsqueeze(0))[0]


@torch.no_grad()
def whole_glacier_prob(model, image128: torch.Tensor, shape, device) -> np.ndarray:
    logits = model(image128.unsqueeze(0).to(device))
    prob = torch.softmax(logits, dim=1)[:, 1].cpu()
    return torchvision.transforms.Resize(tuple(shape), antialias=True)(prob)[0].numpy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", action="append", default=[],
                        help="NAME=CHECKPOINT of a whole-glacier (128x128) model")
    parser.add_argument("--tiles", action="append", default=[],
                        help="NAME=CHECKPOINT of a tile model")
    parser.add_argument("--split", choices=("test", "eval"), default="test")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--out", type=Path, help="per-glacier CSV")
    args = parser.parse_args()
    device = torch.device(args.device)

    _, holdout = build_manifest(config.native_training_set_dir(), test_size=0.1, seed=0)
    half = len(holdout) // 2
    rows = holdout[half:] if args.split == "test" else holdout[:half]
    published = set(pd.read_csv(config.processed_metadata_dir(config.TRAINING_DATA_LABEL)
                                / "filtered_training_data_summer_months_published.csv").glims_id)

    models = {}
    for spec, kind in [(m, "whole") for m in args.model] + [(t, "tiles") for t in args.tiles]:
        name, ckpt = spec.split("=", 1)
        models[name] = (kind, load_checkpoint(ckpt, device))

    records = []
    for row in rows.itertuples():
        image, truth = native_pair(row.img, row.mask)
        glims_id = Path(row.img).name.split("_")[0]
        record = {"glims_id": glims_id, "height": truth.shape[0], "width": truth.shape[1],
                  "squeeze": truth.size / (128 * 128),
                  "truth_km2": truth.sum() * config.KM2_PER_PIXEL,
                  "unseen": glims_id not in published}
        image128 = resized_input(row.img)
        outlines = tifffile.imread(config.neighbour_training_set_dir() / row.mask)
        cell = tiles.target_cell(outlines.reshape(truth.shape))
        for name, (kind, model) in models.items():
            if kind == "tiles":
                prob = tiles.predict_grid(model, image, device).numpy()
            else:
                prob = whole_glacier_prob(model, image128, truth.shape, device)
            pred = prob > config.PROB_THRESHOLD
            for key, ice in ((name, pred), (name + ATTRIBUTED, pred & cell)):
                record[f"dice_{key}"] = dice(ice, truth)
                record[f"area_err_{key}"] = (ice.sum() - truth.sum()) * config.KM2_PER_PIXEL
        records.append(record)
    frame = pd.DataFrame(records)
    if args.out:
        frame.to_csv(args.out, index=False)

    labels = ["< 0.5 (magnified >1.4x)", "0.5-1", "1-4", "> 4 (squeezed >2x)"]
    frame["group"] = pd.cut(frame["squeeze"], SQUEEZE_BINS, labels=labels)
    unseen = frame[frame["unseen"]]
    for title, suffix in (("as predicted", ""), ("after attribution", ATTRIBUTED)):
        names = [n + suffix for n in models]
        summary = frame.groupby("group", observed=True).agg(
            glaciers=("glims_id", "size"), **{n: (f"dice_{n}", "mean") for n in names})
        summary.loc["all"] = [len(frame), *[frame[f"dice_{n}"].mean() for n in names]]
        summary.loc["unseen by the published model"] = [
            len(unseen), *[unseen[f"dice_{n}"].mean() for n in names]]
        print(f"\nMean per-glacier Dice at 30 m, {args.split} split, {title}\n")
        print(summary.round(4).to_string())
        print("\nMedian area error / GLIMS area (signed)")
        for n in names:
            rel = (frame[f"area_err_{n}"] / frame["truth_km2"]).groupby(
                frame["group"], observed=True).median()
            print(f"  {n:20s}", "  ".join(f"{g}: {v:+.1%}" for g, v in rel.items()))
        rng = np.random.default_rng(0)
        base = names[0]
        for n in names[1:]:
            d = (frame[f"dice_{n}"] - frame[f"dice_{base}"]).to_numpy()
            boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            print(f"{n} - {base}: {d.mean():+.4f} Dice (95% {lo:+.4f} to {hi:+.4f}); "
                  f"better on {(d > 0.005).sum()}, worse on {(d < -0.005).sum()} of {len(d)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
