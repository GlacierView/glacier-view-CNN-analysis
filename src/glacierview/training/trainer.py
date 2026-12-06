"""The training loop, as functions rather than module-level script body.

Two defects in the original loop are fixed here, and both change training
behaviour — the published checkpoint was produced *with* them:

1. ``optimizer.zero_grad()`` was never called, so gradients accumulated across
   every batch in an epoch instead of being applied per step. With Adam that
   is not a strategy, it is a bug.
2. Only the final batch's loss was recorded per epoch, so the loss curve was
   a single noisy sample rather than an epoch mean.

Reproducing the paper's numbers exactly therefore requires the old script;
see git history. New runs should use this.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from glacierview import config
from glacierview.log import get_logger
from glacierview.models import UNet, load_checkpoint
from glacierview.training.losses import (
    build_criterion,
    dice_score,
    jaccard_index,
    make_one_hot,
)

logger = get_logger(__name__)


@dataclass
class TrainConfig:
    """Hyperparameters. Defaults are the published recipe, not the old
    script's defaults — notably batch size 32 rather than 2."""

    epochs: int = 10
    learning_rate: float = 1e-5
    weight_decay: float = 1e-5
    batch_size: int = 32
    loss: str = "ce"
    freeze_encoder: bool = False
    unfreeze_after_epoch: int | None = None
    shuffle: bool = True
    augment: bool = True
    # Off: images are already scaled to [0, 1] by `build_training_pair`, as at
    # inference. The published model was trained with it on (inputs ~[0, 0.5]).
    normalize: bool = False
    seed: int | None = 0
    num_workers: int = 0
    #: Start from these weights instead of ImageNet's encoder: a local
    #: checkpoint or a Hugging Face repo id (anything `load_checkpoint` takes).
    #: The optimizer still starts fresh, so this continues a model, not a run;
    #: `fit(resume=True)` continues a run.
    init_weights: str | None = None
    #: Train on 128x128 crops of 30 m pairs (`TileDataset`) instead of whole
    #: glaciers resized to 128x128: the tile model (`glacierview.tiles`).
    tiles: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrainResult:
    epoch_losses: list[float] = field(default_factory=list)
    eval_losses: list[float] = field(default_factory=list)
    #: 0-based; None if no epoch beat the starting weights.
    best_epoch: int | None = None
    #: Eval loss of the `TrainConfig.init_weights` before any training.
    initial_eval_loss: float | None = None
    dice: float | None = None
    jaccard: float | None = None


def _prepare_targets(segs: torch.Tensor, loss_name: str, device) -> torch.Tensor:
    """Shape the mask for the chosen loss."""
    if loss_name == "dice":
        return make_one_hot(segs.long(), 2).to(device)
    return segs.squeeze(1).to(device).long()


def run_epoch(model, loader, criterion, optimizer, device, loss_name: str) -> float:
    """One training pass. Returns the mean batch loss."""
    model.train()
    total, batches = 0.0, 0
    for imgs, segs in tqdm(loader, leave=False):
        optimizer.zero_grad()          # the original never did this
        outputs = model(imgs.to(device))
        loss = criterion(outputs, _prepare_targets(segs, loss_name, device))
        loss.backward()
        optimizer.step()
        total += loss.item()
        batches += 1
    return total / max(batches, 1)


@torch.no_grad()
def evaluate_loss(model, loader, criterion, device, loss_name: str) -> float:
    """Mean loss over a held-out set, used to pick the best epoch."""
    model.eval()
    total, batches = 0.0, 0
    for imgs, segs in loader:
        outputs = model(imgs.to(device))
        total += criterion(outputs, _prepare_targets(segs, loss_name, device)).item()
        batches += 1
    return total / max(batches, 1)


@torch.no_grad()
def score(model, loader, device) -> tuple[float, float]:
    """Mean Dice and Jaccard over a loader.

    Plain accuracy is useless here: a glacier covering 5% of the frame scores
    95% by predicting no ice at all.
    """
    model.eval()
    dices, jaccards = [], []
    for imgs, segs in tqdm(loader, leave=False):
        logits = model(imgs.to(device))
        preds = (torch.softmax(logits, dim=1)[:, 1] > config.PROB_THRESHOLD).float()
        target = segs.to(device).squeeze(1)
        valid = target != config.MASK_IGNORE
        preds, target = preds * valid, torch.where(valid, target, 0)
        dices.append(dice_score(preds, target))
        jaccards.append(jaccard_index(preds, target))
    n = max(len(dices), 1)
    return sum(dices) / n, sum(jaccards) / n


#: Everything needed to continue a run exactly, rewritten after every epoch.
LAST_CHECKPOINT = "last.pt"
#: The best epoch's weights, rewritten whenever eval loss improves.
BEST_WEIGHTS = "model.state_dict.pt"


def _cpu_state(model) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _save_last(out_dir: Path, model, optimizer, epoch: int, best_loss: float,
               result: TrainResult, cfg: TrainConfig) -> None:
    """Write `LAST_CHECKPOINT` via a temporary file, so a crash mid-write leaves the old one."""
    tmp = out_dir / (LAST_CHECKPOINT + ".tmp")
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_loss": best_loss,
        "result": asdict(result),
        "config": cfg.as_dict(),
        "torch_rng": torch.get_rng_state(),
        "python_rng": random.getstate(),
    }, tmp)
    tmp.replace(out_dir / LAST_CHECKPOINT)


def fit(
    train_ds,
    eval_ds,
    test_ds,
    cfg: TrainConfig,
    device: torch.device,
    out_dir: Path,
    resume: bool = False,
) -> tuple[UNet, TrainResult]:
    """Train, tracking the eval set, and keep the best epoch's weights.

    Every epoch writes `LAST_CHECKPOINT` to ``out_dir``: weights, optimizer
    state, losses so far and random state. With ``resume=True`` the run in
    ``out_dir`` picks up after its last finished epoch and carries on to
    ``cfg.epochs`` in total, as if it had never stopped.
    """
    if cfg.seed is not None:
        torch.manual_seed(cfg.seed)
        random.seed(cfg.seed)

    loaders = {
        "train": DataLoader(train_ds, batch_size=cfg.batch_size,
                            shuffle=cfg.shuffle, num_workers=cfg.num_workers),
        "eval": DataLoader(eval_ds, batch_size=cfg.batch_size,
                           num_workers=cfg.num_workers),
        "test": DataLoader(test_ds, batch_size=cfg.batch_size,
                           num_workers=cfg.num_workers),
    }

    # No ImageNet download when the encoder is about to be overwritten.
    model = UNet(
        n_class=2, freeze_encoder=cfg.freeze_encoder,
        pretrained_encoder=cfg.init_weights is None and not resume,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    criterion = build_criterion(cfg.loss)

    out_dir.mkdir(parents=True, exist_ok=True)
    result = TrainResult()
    best_loss, best_state, start = float("inf"), None, 0

    if resume:
        last = torch.load(out_dir / LAST_CHECKPOINT, map_location="cpu", weights_only=False)
        changed = {k: (v, cfg.as_dict()[k]) for k, v in last["config"].items()
                   if k not in ("epochs", "init_weights") and cfg.as_dict().get(k) != v}
        if changed:
            logger.warning("resuming with different settings (was, now): %s", changed)
        model.load_state_dict(last["model"])
        optimizer.load_state_dict(last["optimizer"])
        result = TrainResult(**last["result"])
        best_loss, start = last["best_loss"], last["epoch"] + 1
        best_path = out_dir / BEST_WEIGHTS
        if best_path.exists():
            best_state = torch.load(best_path, map_location="cpu", weights_only=True)
        torch.set_rng_state(last["torch_rng"])
        random.setstate(last["python_rng"])
        logger.info("resuming %s after epoch %d (best eval loss %.4f)",
                    out_dir, start, best_loss)
    elif cfg.init_weights:
        model.load_state_dict(load_checkpoint(cfg.init_weights, "cpu").state_dict())
        # The starting weights are the bar to beat, so the run can't keep an
        # epoch that is worse than what it started from.
        best_loss = evaluate_loss(model, loaders["eval"], criterion, device, cfg.loss)
        result.initial_eval_loss = best_loss
        best_state = _cpu_state(model)
        torch.save(best_state, out_dir / BEST_WEIGHTS)
        logger.info("starting from %s (eval loss %.4f)", cfg.init_weights, best_loss)

    for epoch in range(start, cfg.epochs):
        if cfg.unfreeze_after_epoch is not None and epoch > cfg.unfreeze_after_epoch:
            for param in model.resnet.parameters():
                param.requires_grad = True

        train_loss = run_epoch(
            model, loaders["train"], criterion, optimizer, device, cfg.loss
        )
        eval_loss = evaluate_loss(model, loaders["eval"], criterion, device, cfg.loss)
        result.epoch_losses.append(train_loss)
        result.eval_losses.append(eval_loss)
        logger.info(
            "epoch %d/%d  train %.4f  eval %.4f", epoch + 1, cfg.epochs,
            train_loss, eval_loss,
        )

        # The published procedure keeps the epoch that minimises eval loss,
        # not whatever the last epoch happened to produce.
        if eval_loss < best_loss:
            best_loss, result.best_epoch = eval_loss, epoch
            best_state = _cpu_state(model)
            # Written as it improves, so a run that dies partway keeps its best epoch.
            torch.save(best_state, out_dir / BEST_WEIGHTS)
        (out_dir / "progress.json").write_text(json.dumps(asdict(result), indent=2))
        _save_last(out_dir, model, optimizer, epoch, best_loss, result, cfg)

    if best_state is not None:
        model.load_state_dict(best_state)
        if result.best_epoch is None:
            logger.info("no epoch beat the starting weights (eval loss %.4f); kept them",
                        best_loss)
        else:
            logger.info("restored epoch %d (eval loss %.4f)", result.best_epoch + 1, best_loss)

    result.dice, result.jaccard = score(model, loaders["test"], device)
    logger.info("test Dice %.4f  Jaccard %.4f", result.dice, result.jaccard)
    return model, result
