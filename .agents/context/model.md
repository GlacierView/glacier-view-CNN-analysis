# Model contract

The published model is described in the project's IEEE paper
(`.agents/references/paper.md`). It is defined **once**, in `glacierview/models/unet.py`;
`infer.py`, `glacierview areas` and `glacierview train` all import `UNet` and `conv_block` from
there. It used to be copied into all three, which is how they drifted apart.

### The checkpoints take 9 input channels, not 10

Verified by inspecting the serialized tensors in both checkpoints (stem conv is
`Conv2d(9,64,7,7)` = 112,896 bytes; `c5` is `conv_block(41,16)` = 23,616 bytes — the 10-channel
variants would be 125,440 and 24,192 and appear in neither file):

```
0: NDWI   1: NDSI   2: blue   3: green   4: red   5: nir   6: swir   7: thermal   8: DEM
```

`swir_2` was **deliberately dropped for quality reasons** — the paper's channel figure says so
explicitly ("Remove SWIR2 because of quality"), and its caption reads "The 9 channels used in the
CNN." Three source files originally built 10 channels against these 9-channel checkpoints, so every
glacier failed; that is fixed, and the count is now derived from one constant:

| Source | Channels | |
|---|---|---|
| `glacierview.preprocess` `COMMON_BANDS` | 6 bands + DEM = 7 → +NDSI +NDWI = **9** | matches |
| training data on disk | 7-channel tifs (verified: `SamplesPerPixel: 7`) → **9** | matches |
| `glacierview.models.unet` `IN_CHANNELS` | **9** | the single declaration |

`infer.py`, `glacierview areas` and `glacierview train` each assert their built tensor equals `IN_CHANNELS`
before it reaches the first convolution, so a future mismatch fails loudly rather than inside a
bare `except`.

### Checkpoints are pickled modules referencing `__main__`

`torch.save(model)` saved the whole live object from a script, so the pickle references
`__main__.UNet` and `__main__.conv_block` (verified by reading the pickle's string table). To load a
checkpoint, those two names must exist in the **`__main__`** namespace — which is why `infer.py`
inlines a copy of the class, and why `glacierview areas`'s `from inference.cnn import UNet, conv_block`
works only because it is itself `__main__` when run as a script. Loading from a notebook or library
needs the same names injected first. Consequences:

- Edit `UNet`/`conv_block` and old checkpoints may stop loading.
- `torch.load("model")` is **cwd-relative** in both scripts and no file named `model` exists — copy
  or symlink a checkpoint first.
- Converting to a `state_dict` is what makes these portable. The production checkpoint has been
  converted and uploaded as safetensors to `GlacierView/glacierview-unet` on Hugging Face;
  `load_checkpoint` accepts that repo id (optionally `@v1-paper`) as well as a file path. The repo is
  private: loading needs `hf auth login` or `HF_TOKEN`. The model retrained for
  `--preprocessing current` is `GlacierView/glacierview-unet-v2` (same contract; its `config.json` adds
  `"preprocessing": "current"`). `load_checkpoint` also reads the `model.state_dict.pt` that
  `glacierview train` writes.

### Other invariants

- ResNet-50 stem replaced with a 9-channel `Conv2d`; ImageNet weights loaded for the rest; encoder
  output is 2048 channels at 4×4. Last two ResNet layers removed.
- Output: 2-class logits (glacier / background, complementary). Probability is
  `softmax(...)[:, 1]`, thresholded at 0.5.
- Area = `mask.sum() * 0.0009` km² (30 m × 30 m pixels), computed **after** resizing the prediction
  back to a 30 m grid: the glacier's reference grid (`--preprocessing current`), or each scene's own
  grid (`published`).
- NDSI/NDWI are computed from the band stack at `COMMON_BANDS` positions (`green=ch1`, `nir=ch3`,
  `swir=ch4`) then *prepended*, NDSI first and NDWI second — so NDWI lands at index 0
  (`preprocess.add_spectral_indices`). The published checkpoint was trained with
  `(a - b + eps) / (a + b + eps)` (`legacy=True`); the current pipeline uses `(a - b) / (a + b + eps)`.
- **Each model has its own pipeline.** The published checkpoint's inputs are reproduced only by
  `--preprocessing published`. The default, `current`, changes scaling, grid, fill handling and the
  index formula; on it the published checkpoint scores Dice 0.848 on the 100 sample glaciers, against
  0.870 with `published`. `GlacierView/glacierview-unet-v2`, retrained 2026-12-03 on a set rebuilt with
  notebooks 09–10, is the model for `current` (below).

### Two checkpoints exist

| File | Date | Size | Notes |
|---|---|---|---|
| `src/segmentation/unet_summer_model_unfrozen_100` | 2024-10-02 | 343,522,287 B | the production checkpoint; 9-channel |
| `src/segmentation/saved_models/model` | 2023-12-27 | 343,487,293 B | earlier, distinct SHA-256; also 9-channel |

`saved_models/` also holds 18 legacy Keras `.h5` files (2022–2023) whose names record the band
experiments (`bl_gr_re_ni_sw_th_de_v{0,1,2}.h5`, `re_ni_sw_de_v1.h5`, …). All of it is backed up to
`s3://segmentation-model-gv/checkpoints/`, with a `MANIFEST.md` recording channel counts, SHA-256s
and the training recipe. Bucket versioning there is still disabled, so an overwrite is unrecoverable.

### Retrained for `current` (2026-12-03, continued 2026-12-04)

`glacierview train --epochs 50` on the 8,787-pair reference-grid set (`config.training_set_dir()`),
chosen by the fixed `sql/training_data_query.sql`: best epoch 49 of 50. Then `--epochs 30
--init-weights` from those weights: best epoch 24, eval loss 0.2156 → 0.2074, with eval loss flat
from about epoch 12, so more epochs are unlikely to help. Weights:
`experiments/reference_grid_v2_continued/model.state_dict.pt` locally (gitignored), and
`GlacierView/glacierview-unet-v2` on Hugging Face (private, commit `8b6e44a`; the first v2 is
revision `af4e662`) with a model card. Glacier Dice on `current` inputs, against the published
checkpoint on the same inputs: 0.865 vs 0.852 on the 72 test images neither model trained on, and
0.890 vs 0.883 on the full 440-image test split (the first v2: 0.862 and 0.887). Details in
`docs/MODEL_MANIFEST.md`.

### Training recipe: the paper's description vs the `glacierview train` defaults

The Paper column is what the paper reports. The right-hand column is the current `glacierview train`
(`trainer.TrainConfig` and `cli.py`), not the deleted 2023 `train.py`.

| | Paper | `glacierview train` default |
|---|---|---|
| learning rate | 0.00001 | 0.00001 ✅ |
| batch size | 32 | 32 ✅ |
| encoder | unfrozen | `TrainConfig.freeze_encoder = False` ✅ |
| loss | cross-entropy | `TrainConfig.loss = "ce"` ✅ |
| threshold | 0.5 | 0.5 ✅ |
| optimizer | Adam | Adam ✅ |
| splits | 6,456 train / 359 eval / 359 test of 7,174 | 90/5/5: 6,453 train / 359 eval / 359 test of 7,171 (3 blank masks dropped) |
| model selection | min cross-entropy on the eval set | epoch with lowest eval loss ✅ |

Augmentation: vertical flip, horizontal flip, and 3×3 Gaussian blur (σ = 0.8), each applied
independently with p = 0.5. The paper says this grows the training set ~75%, to 11,298 images, but
the code augments on the fly and replaces each sample, so the set stays the same size
(`GlacierDataset.__len__` is `len(manifest)`). Reported test **Dice = 0.92** (see the note on this
metric below).

Ablations the paper records (its "Dice" figures are pixel accuracy, see below): 3,000 images without transfer learning 0.83 → with transfer learning
0.86 → adding NDSI/NDWI 0.88 → full dataset with cross-entropy **0.92** (Dice loss gave 0.90).
Frozen encoder 0.91 vs unfrozen 0.92. ResNet-50 beat ResNet-18 by 1–2%. Threshold sweep:
0.1 → 0.16, 0.4 → 0.923, **0.5 → 0.926**, 0.8 → 0.87.

**Updated method (2026-11-11): reading these Dice numbers.**
- **The paper's figures are pixel accuracy.** It scored with `torchmetrics.Dice(average='micro')`,
  which on binary masks equals pixel accuracy, so its numbers are not glacier-overlap Dice.
- **Score on inputs as inference builds them.** That means `GlacierDataset(normalize=False)`, now the
  default. The old `+1` rescale is what produced the 0.868.
- **Measured on the 359-image slice:** the published model has glacier Dice **0.906** and pixel
  accuracy 0.931. Both are upper bounds, since that slice likely overlaps training.
- **Source and reproduction:** `docs/MODEL_MANIFEST.md`, "Updated method"; reproduce with
  `scripts/score_checkpoint.py`.
