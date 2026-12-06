"""Training: building the set, dataset construction, losses, and the training loop."""

from glacierview.training.build import build_training_pair, mark_neighbours, rasterize_outline
from glacierview.training.dataset import GlacierDataset, TileDataset, build_manifest
from glacierview.training.trainer import TrainConfig, TrainResult, fit

__all__ = [
    "GlacierDataset", "TileDataset", "TrainConfig", "TrainResult", "build_manifest",
    "build_training_pair", "fit", "mark_neighbours", "rasterize_outline",
]
