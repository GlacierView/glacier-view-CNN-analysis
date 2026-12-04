# Notebooks

Notebooks are thin drivers: each one sets a few parameters, calls the `glacierview` package, and
shows or writes the result. The logic lives in the package, where it can be imported, reused and
checked. Anything that runs the same way every time is a CLI command instead; see
`glacierview --help`.

They import the installed package, so run `uv sync` first and start Jupyter from anywhere:

```bash
uv run jupyter lab
```

Paths come from `glacierview.config` and are environment-overridable: start Jupyter with
`GV_DATA_ROOT` set to work off an external disk, or off the committed sample.

Each notebook opens with a header: its purpose, its inputs (files and non-code dependencies), its
outputs, and any manual step afterwards.

## `pipeline/`

Numbered because order matters: these produce the datasets everything else consumes. They stay
notebooks because each step runs rarely and is inspected as it goes.

| Notebook | What it does | Package code |
|---|---|---|
| `01_glims_select_glaciers.ipynb` | Filters GLIMS to 18,093 glaciers and adds the bounding boxes Earth Engine is queried with. | `glims` |
| `02_glims_to_parquet.ipynb` | Adds `geog_area_rollup`, drops geometry, writes `data/glims_18k.parquet` for Athena. | `glims` |
| `03_ee_pull_training.ipynb` | Downloads the scenes within ±50 days of each glacier's GLIMS outline, for training. | `earthengine` |
| `04_ee_pull_dems.ipynb` | Downloads one DEM per glacier (NASADEM, filled from Copernicus GLO-30 north of 60°N), for inference or training; re-pulls DEMs that are mostly empty. | `earthengine` |
| `05_ee_pull_time_series.ipynb` | Downloads the full 1984-present series (Landsat 5, 7, 8, 9) for the inference set; can repair older pulls. | `earthengine` |
| `05b_catalogue_select_fetch.ipynb` | The time series without the waste: catalogues every candidate scene in Earth Engine, chooses with DuckDB, and fetches only those, on each glacier's grid, into one cube per glacier. Can also pack folders already on disk. | `earthengine`, `selection`, `cube` |
| `06_metadata_training.ipynb` | Turns the training pull into the metadata CSVs, then picks the training scenes from them with DuckDB. | `metadata`, `selection` |
| `07_metadata_time_series.ipynb` | The same for the inference pull, plus a per-scene cloud and snow table from each file's QA band, the existing filter run with DuckDB, and optionally the new selection rules on the files on disk. | `metadata`, `selection` |
| `08_inventory_downloads.ipynb` | Lists what actually landed on disk. | — |
| `09_build_masks.ipynb` | Rasterises GLIMS outlines into masks, reprojected into each scene's CRS. | `training.build` |
| `10_build_training_set.ipynb` | Pairs scenes, DEMs and masks into the `images/` + `masks/` training set. | `training.build` |

The Earth Engine notebooks (03–05b) need an Earth Engine sign-in; the rest run offline on local data.
The SQL in `sql/` runs locally with DuckDB (`glacierview.selection`); uploading the CSVs for Athena
is optional.
All the pulls resume: scenes already on disk are skipped, and a glacier is skipped once its
`meta_data/complete.json` says it finished cleanly. Folders from pulls before December 2026 are
repaired by default (`REPAIR_OLD_PULLS = True`); set it to `False` to pull only new glaciers.

## `exploration/`

| Notebook | What it does |
|---|---|
| `glims_inventory.ipynb` | Region counts and maps for the selected, trained-on and inference glaciers. |
| `landsat_metadata.ipynb` | Where the cloud-cover, zero-pixel and pixel-count thresholds came from. |
| `band_distributions.ipynb` | Pixel-value distributions for all 19 bands of Landsat 5, 7 and 8, with suggested cut-offs. |
| `preprocessing_sandbox.ipynb` | Scenes raw, under the current per-scene normalisation, and scaled to the fixed cut-offs, band by band. |
| `scene_viewer.ipynb` | Every band of one scene as an image, true- and false-colour composites, a grid across glaciers and a time strip. Runs on the committed sample by default, showing only scenes that pass the quality filter (`USE_FILTER`). |
| `gif_smoothing.ipynb` | Segments a random glacier's time series, writes its GIF, and shows frames, pixel series and area series before and after time smoothing at several `SIGMA`s. Runs on the committed sample by default. |

`band_distributions` and `preprocessing_sandbox` take `USE_SAMPLE = True` to run on the committed
sample (`data/sample/inference`) instead of the full landing zone.

## `analysis/`

| Notebook | What it does |
|---|---|
| `regional_decline.ipynb` | The analysis behind the paper's regional results. Estimates each region's decline from the 1,085-glacier area series, as a bootstrapped log-linear trend and as a weighted mean of per-glacier slopes. Reads `data/analysis/`. |

It reproduces Table II only with observation-count weights and all 1,085 glaciers. Two quirks of the
original code are kept behind flags, but neither shaped the paper's table or histograms (with the
default flags the notebook does not reproduce the Europe row):
- **Two glaciers were dropped** (Trient and `G007045E45994N`) by a positional slice, giving 1,083
  glaciers; the paper's Europe value needs all 199 Europe glaciers.
- **The slope weights are inverted:** each glacier is weighted by the share of years *missing*, so
  glaciers with more data count less. This affected only the original bootstrap histograms;
  see `.agents/context/state.md`.

The original also computed each glacier's error against its GLIMS area but never used it to filter
anything; the rewrite keeps the error as a diagnostic. Oceania's 35 glaciers never reach inference (the SQL
filters remove them), so they are not in the area series.

## Not here any more

- `inspect_training_data.ipynb`: its inspection cells are now the end of notebook 10.
- `reprojection.ipynb`: one-off reprojection of an old, non-existent data layout.
- `glacier_segmentation-updated.ipynb`, `test_saved_model_*.ipynb`: training is
  `glacierview train`, single-glacier inference is `glacierview infer`.
- `get_s3_data.ipynb`: did what `aws s3 cp` does.

See git history for any of them.
