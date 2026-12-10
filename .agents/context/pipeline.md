# Pipeline

Data flows in one direction; each stage writes files that the next stage reads.

1. **GLIMS selection** — notebooks 01–02 (`glacierview.glims`) filter the GLIMS polygons to 18,093
   glaciers, add bounding boxes, roll `geog_area` up into continental buckets (`geog_area_rollup`),
   and write the shapefile plus `data/glims_18k.parquet` for Athena.
2. **Earth Engine pull** — notebooks 03–05 drive `glacierview.earthengine.EePull`, which downloads
   one GeoTIFF per scene date at 30 m scale from Landsat 5, 7, 8 and 9, plus a DEM per glacier
   (NASADEM, filled from Copernicus GLO-30 where NASADEM is empty, i.e. north of 60°N). Since
   December 2026 it keeps one scene per date (the one covering most of the box), checks every
   download, retries failures and reports them, resumes per scene, and runs glaciers in parallel.
   The module docstring has the details. `layout="compact"` writes 8-band files instead of 19; every
   reader handles both (`bands.band_positions`).
   The code today filters server-side on `CLOUD_COVER <= 5` (10 until 2026-12-08, so the September
   2024 inference pull holds 5–10% scenes the SQL drops) and `IMAGE_QUALITY == 9`
   (`IMAGE_QUALITY_OLI` for L8/L9), but those filters were added for the September 2024 inference pull.
   The **training** pull (2023, ±50 days of `src_date`) ran without them: of its 313,766 scenes,
   200,324 have cloud cover > 10 (up to 100) and 18,122 have quality < 9 (L5/L7 only). Cloud and
   quality are first enforced for training in the SQL (stage 4), so re-running notebook 03 with the
   current code would download a subset of the original scenes.
   Each kept scene's `getInfo()` JSON goes to `meta_data/metadata_list_l{5,7,8,9}` alongside the
   tifs, and a log line per downloaded scene goes to the run log.

   **Catalogue → select → fetch** (notebook 05b, December 2026) is the alternative for the time
   series, and downloads only what is used. The per-scene pull kept about 14% of what it fetched
   (69,595 of 507,654 inference chips pass the filter; 8,787 of 272,321 training files are used).
   `EePull.catalogue` writes one Parquet file per glacier (`config.catalogue_dir`) listing every
   candidate scene with Earth Engine's metadata and fractions measured in Earth Engine: box
   coverage, and over the box and the GLIMS outline the share holding data and the share QA_PIXEL
   flags as cloud or cirrus (`metadata.CATALOGUE_COLUMNS`). No pixels move. `selection.select_scenes`
   (`sql/select_scenes.sql`, DuckDB) chooses; `EePull.fetch_glaciers` downloads just those scenes
   with `ee.data.computePixels`, already on the glacier's reference grid (so it needs the DEM
   first), into one cube per glacier (`glacierview.cube`, `config.cube_dir`): the six model bands
   and QA_PIXEL, uint16, gzip. Trient's 1,748 scenes are 739 MB as files and 212 MB as a cube, and
   its stack reads in 3.6 s instead of 24.8 s, identically. `cube.pack` builds a cube from a
   per-scene folder already on disk. Tested offline with Earth Engine stubbed; not yet run live.
3. **Metadata relationalization** (per-scene pulls only; the catalogue replaces it) — notebooks 06
   (training) and 07 (inference) drive
   `glacierview.metadata`: parse the pull log, dedupe the EE metadata (in pulls before December 2026, two scenes from adjacent
   WRS rows on the same date share a file name, because `scene_filename` has no path/row: the first
   record is kept, though the file on disk may be the other scene), open each tif for image/file attributes, and write CSVs → S3 → AWS Glue → Athena
   (database `glacier-view` in us-west-1 — see "Athena / Glue" below). Before 2026-10-23 the log
   parser kept only the hour of `scene_center_time`; CSVs written earlier carry that truncated value.
4. **SQL filtering** — `sql/` queries pick which GLIMS IDs and which individual files are
   eligible. They were written for Athena, but DuckDB now runs them unchanged on the local CSVs
   (`selection.run_sql`; notebooks 06 and 07 end with it), so no upload, crawl or console is needed.
   Checked 2026-12-04: `training_data_query.sql` gives the same 8,787 files as the saved Athena
   result, the 250-glacier selection the same 1,024 glaciers, and `inference_data_query_250.sql`
   68,880 files over 1,024 glaciers (7 to 324 each, median 53), as its verified Athena run did. The
   only differences are in which metadata row is shown for file names with two (the shared-date
   problem), where neither engine orders the tie. `identify_inference_*` picks glaciers (N per `geog_area_rollup`);
   `training_data_query.sql` and `inference_data_query_250.sql` pick files (the older
   `inference_data_query.sql` is the 50-per-region vintage). Criteria: cloud cover < 5%,
   summer months only (May–Oct northern hemisphere, Nov–Apr southern), > 50,000 pixels,
   0 no-data pixels, < 10% zero pixels.
5. **Training-set build** — notebook 09 rasterizes GLIMS outlines into masks on each glacier's
   reference grid (`rasters.reference_grid`, 30 m UTM over the DEM's extent); notebook 10 puts each
   scene and DEM on the same grid and writes pairs into `config.training_set_dir()`
   (`images/` + `masks/`). Both call `glacierview.training.build`, which shares
   `glacierview.preprocess` with inference.
6. **Train** — `glacierview train`.
7. **Inference** — `glacierview infer` (single glacier, GIF + area plot) or
   `glacierview areas` (every glacier in the landing zone, area CSVs + GIFs). Both use only the
   scenes in `config.filtered_inference_path()` when it exists (`--filter-csv`, `--no-filter`), and
   `--preprocessing current|published` picks the pipeline (`glacierview.preprocess`). With
   `current`, a glacier with a cube is read from it (`config.scene_source`); `published` needs the
   per-scene folders.
8. **Analysis** — `notebooks/analysis/regional_decline.ipynb` estimates each region's decline from
   the area series in `data/analysis/`.

## Scene selection (`sql/select_scenes.sql`, checked on Trient 2026-12-04)

The old per-file filters date from the published pipeline and no longer fit the current one:
`percentage_zero_pixels < 0.1` dropped Landsat 7 after its 2003 scan-line failure (44,662 of the
52,059 such chips that passed everything else, and 2,073 of 2012's 2,337), though the current
pipeline fills gaps from nearby dates; `no_data_pixel_count = 0` removed nothing; `cloud_cover < 5`
judged the whole 185 km scene; `num_pixels > 50,000` measured the box, the same for every scene of a
glacier. `select_scenes.sql` keeps image quality 9 and 1984-11-01 on (no longer excluding Canada, since 2026-12-08), and replaces the
rest (`selection.SELECT_DEFAULTS`): under 5% of the glacier's valid pixels flagged cloudy, at least
70% of the glacier holding data, scene cloud under 50%, and July–October (January–April south)
instead of May–October.

Trient's committed sample holds scenes at every cloud cover (0–100%, 1,748 in all), so the rules
were tried there with v2, against the existing filter's 62 scenes. Raw (σ = 0) per-scene areas; trend by Theil–Sen:

| rule | scenes | years (of 37) | trend km²/decade | 95% CI width | scenes >10% off a ±1-yr running median |
|---|---|---|---|---|---|
| existing filter | 62 | 28 | −0.103 | 0.101 | 6% |
| new rules, May–Oct (`first_month=5`) | 307 | 37 | −0.105 | 0.052 | 4% |
| **new defaults (Jul–Oct)** | 232 | 37 | −0.109 | 0.049 | 4% |
| new, Jul–Sep | 191 | 37 | −0.101 | 0.050 | 3% |

- **Gaps are fine.** Landsat 7 scenes with scan-line gaps over the glacier look clean once drawn,
  and their areas sit with their neighbours'.
- **Scene cloud still matters.** QA_PIXEL misses cloud over snow and ice: of the scenes it passes at
  over 50% scene cloud, several have cloud or fresh snow on the glacier and read 6.2–6.4 km² against
  about 5.8. Against the ±2-year running median of the cleanest scenes, scenes with 10–70% scene
  cloud have median residuals of −0.03 to +0.01 km², and those over 70% +0.10. The cap is 50%
  rather than 70% because some 50–70% scenes still showed cloud on the glacier (1999-09-27 read
  6.42 km²).
- **May and June read high** at Trient: +0.25 and +0.15 km² median, 46% and 37% of scenes more
  than 5% high, from lingering snow. July–September are unbiased. So the season starts in July
  (decided 2026-12-04). That rests on one Alpine glacier: where the melt season differs (monsoon
  Himalaya, the tropics), check a few glaciers' scenes by month before trusting it.
- A 2% glacier-cloud cut-off gave a weaker trend (−0.04 to −0.06 km²/decade) and higher yearly
  medians (+0.03 to +0.09 km²). Why is unclear, so it isn't used.

`EePull.catalogue` must use a scene cloud cut-off at least as loose as the rule's
(`CATALOGUE_CLOUD_COVER = 100` in notebook 05b); on files already pulled (notebook 07's last cell)
the pull's 10% caps it.
