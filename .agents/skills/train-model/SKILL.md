# Train the model

## When to use

To retrain or fine-tune the segmentation U-Net.

## Workflow

```bash
uv run glacierview train --epochs 50 --out-dir experiments/run1
# smoke test on the committed 32-pair fixture
uv run glacierview train --data-dir data/sample/training --epochs 1 --batch-size 4 --device cpu \
  --out-dir /tmp/smoke
```

`--data-dir` defaults to `config.training_set_dir()` (the `images/` + `masks/` set notebook 10
builds with the current preprocessing; rebuild masks with notebook 09 first). The published
checkpoint's set is `config.published_training_set_dir()`; to reproduce that training, pass it as
`--data-dir` with `--normalize`. The committed fixture `data/sample/training` comes from the published
set, so it's only good for smoke tests. Each run writes `model.state_dict.pt` and `run.json` (config,
per-epoch losses, best epoch, test Dice and Jaccard) to `--out-dir`. The best weights so far and
`progress.json` are rewritten after every epoch, so a run that dies keeps its best epoch.
`experiments/` is gitignored.

To publish a run, `export_pretrained(<out-dir>/model.state_dict.pt, <dir>, preprocessing="current")`
writes safetensors and a `config.json` that says which `--preprocessing` the model needs; upload that
directory. `GlacierView/glacierview-unet-v2` was made this way (`docs/MODEL_MANIFEST.md`).

## Match the published recipe

The CLI defaults *are* the published recipe — learning rate 1e-5, batch
size 32, unfrozen encoder, cross-entropy, a 90/5/5 split, and the epoch that
minimises eval loss. The old script defaulted to batch size 2, had no eval
split, and kept whatever the last epoch produced.

Two bugs in the old loop are fixed, and both change training behaviour:
`optimizer.zero_grad()` was never called, so gradients accumulated across a
whole epoch; and only the last batch's loss was recorded. Reproducing the
paper's exact numbers therefore needs the old script from git history.

## Notes

- **How long to train.** The default `--epochs` is 10, which is too short for the fixed loop. The
  2026-12-03 run (8,787 pairs) took about 4 min per epoch on an M1 Pro (MPS), and with `--epochs 50`
  its best eval loss came at epoch 49 and was still falling. Use 50 or more, and check `best_epoch`
  in `run.json`: near the end means train longer. Another 30 epochs from those weights
  (`--init-weights`) gained only Dice +0.003, with eval loss flat after about 12, so about 60–70 in
  all is enough on this set. On a Mac, run long jobs under `caffeinate -is`.
- Training data on disk is 7-channel; NDSI and NDWI bring it to the 9 the
  model takes. The loader checks this per image and names the offending file.
- Two tif vintages exist: the current set reads back as `(1, 128, 128, 7)`,
  an older one as `(128, 128, 8)`. The loader normalises both to channel-first.
- The paper reports test Dice 0.92; the published checkpoint measured 0.868 on a re-drawn holdout
  with the old `+1` rescale (now off by default); `docs/MODEL_MANIFEST.md` gives glacier Dice 0.906
  without it. The paper's 0.92 is pixel accuracy, not glacier Dice. Full ablation trail in `.agents/references/paper.md`.

## References

- `.agents/context/model.md` — architecture and the checkpoint contract
- `docs/MODEL_MANIFEST.md` — what each existing checkpoint is
