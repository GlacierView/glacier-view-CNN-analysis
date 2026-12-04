-- Which catalogued scenes to download for the time series.
--
-- DuckDB, not Athena: run it with glacierview.selection.select_scenes, which
-- reads the catalogue (one Parquet file per glacier, written by
-- EePull.catalogue or metadata.catalogue_from_files) and glims_18k, and fills
-- in the $parameters from selection.SELECT_DEFAULTS.
--
-- It replaces inference_data_query_250.sql's file filters for new pulls, and
-- runs before anything is downloaded. What changed, and why (checked on
-- Trient, 2026-12-04; see .agents/context/pipeline.md, "Scene selection"):
--
--   cloud_cover < 5 (the whole 185 km scene)
--       -> glacier_cloudy <= $max_glacier_cloudy: QA_PIXEL's cloud and
--          cirrus flags over the GLIMS outline. A scene can be cloudy
--          elsewhere and clear over the glacier, or the reverse.
--   percentage_zero_pixels < 0.1 (every band, the whole box)
--       -> glacier_valid >= $min_glacier_valid. The old cut-off dropped
--          nearly every Landsat 7 scene after its 2003 scan-line failure,
--          whose gaps the current pipeline fills from nearby dates.
--   no_data_pixel_count = 0
--       -> dropped: it never removed anything (fill is 0, not no-data).
--   num_pixels > 50,000
--       -> dropped: it measured the box, the same for every scene of a
--          glacier, so it chose glaciers, not scenes.
--
--   cloud_cover < 5 is kept as a looser cap, cloud_cover <= $max_cloud_cover:
--       Landsat's cloud mask misses cloud over snow and ice, so scenes that
--       are mostly cloud can pass the glacier test with cloud on the glacier.
--
--   May-Oct (Nov-Apr south)
--       -> $first_month to $last_month, counted for the northern hemisphere
--          and shifted six months in the south. The default 7-10 is Jul-Oct
--          north, Jan-Apr south: on Trient, May and June scenes read high
--          with lingering snow.
--
-- Kept: image quality 9, nothing before 1984-11-01, no Canada (DEM coverage).
--
-- A glacier in the overlap of two WRS rows has two candidates per date with
-- one file name; the one covering most of the box, then the least cloudy, is
-- kept, as EePull.choose_scenes does. Without an outline in the catalogue,
-- the box's fractions stand in for the glacier's.

with ranked as (
    select
        c.*
        , g.geog_area
        , g.geog_area_rollup
        , g.db_area
        , g.geog_area_rollup in ('South America', 'Oceania') as is_southern_hemisphere
        , month(c.date) as month_number
        -- the month counted from the hemisphere's winter: November in the south is May in the north
        , case
            when g.geog_area_rollup in ('South America', 'Oceania') then (month(c.date) + 5) % 12 + 1
            else month(c.date)
        end as season_month
        , row_number() over (
            partition by c.file_name
            order by round(c.box_coverage, 3) desc nulls last, c.cloud_cover, c.ee_id
        ) as rank_on_file_name
    from catalogue c
    join glims_18k g on c.glims_id = g.glac_id
)

select * exclude (rank_on_file_name)
from ranked
where
    rank_on_file_name = 1
    and date >= timestamp '1984-11-01' -- Landsat 5's blue band reads ~45% low before this (config.FIRST_VALID_DATE)
    and image_quality = 9
    and cloud_cover <= $max_cloud_cover
    and season_month between $first_month and $last_month
    and coalesce(glacier_cloudy, box_cloudy) <= $max_glacier_cloudy
    and coalesce(glacier_valid, box_valid) >= $min_glacier_valid
    and geog_area != 'Canada' -- excludes Ellesmere Island, too far north for NASADEM
order by glims_id, date, file_name
