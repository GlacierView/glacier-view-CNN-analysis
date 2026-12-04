"""Choose scenes with SQL run locally by DuckDB, in place of Athena.

The queries in ``sql/`` were written for Athena. Athena read the metadata CSVs
from S3 through the Glue catalog, after an upload and a crawl, and its results
were saved by hand from the console. DuckDB runs the same SQL on the same CSVs
where they are written, in seconds:

    from glacierview import selection
    chosen = selection.run_sql("inference_data_query_250.sql")

Each Athena table is a view over the file it was built from (`athena_tables`),
so the committed queries run unchanged. Checked on 2026-12-04 against the saved
Athena results; see ``.agents/context/pipeline.md``.

`select_scenes` is the selection for the scene catalogue that
`earthengine.EePull.catalogue` writes (``sql/select_scenes.sql``). The catalogue
holds Earth Engine's metadata and its own per-scene statistics, so scenes are
chosen before anything is downloaded.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import duckdb
import pandas as pd

from glacierview import config
from glacierview.log import get_logger

logger = get_logger(__name__)

#: The selection rules `select_scenes` applies, as the parameters of
#: ``sql/select_scenes.sql``. Chosen on Trient on 2026-12-04; see
#: ``.agents/context/pipeline.md`` ("Scene selection"). A catalogue holds only
#: scenes under the cloud cut-off it was made with (`EePull.max_cloud_cover`),
#: so make it with at least ``max_cloud_cover``.
SELECT_DEFAULTS = {
    # Share of the glacier's valid pixels QA_PIXEL flags as cloud or cirrus.
    "max_glacier_cloudy": 0.05,
    # Share of the glacier's pixels holding data. Landsat 7's scan-line gaps
    # take about a fifth; the time smoothing fills them from nearby dates.
    "min_glacier_valid": 0.7,
    # Scene-wide cloud cover, percent. Looser than the old 5, but QA_PIXEL
    # misses cloud over snow and ice: on Trient, areas read high above 70%,
    # and some 50-70% scenes still had cloud on the glacier.
    "max_cloud_cover": 50.0,
    # The low-snow months, as northern-hemisphere months (shifted six in the
    # south): July-October, January-April south. The old filter started in
    # May (November south); on Trient, May and June read high with snow.
    "first_month": 7,
    "last_month": 10,
}


def athena_tables() -> dict[str, Path]:
    """Each Athena table's name and the local file it was built from.

    Training vintage: ``ee_metadata``, ``file_attributes``, ``image_attributes``,
    ``processed_logs``, ``glims_18k``. Inference: the same with
    ``_full_time_series_250`` (and ``_full_time_series`` for the older
    50-per-region pull, whose CSVs are not usually on disk). Notebook 07's QA
    table is ``qa_attributes_full_time_series_250``.
    """
    train = config.processed_metadata_dir(config.TRAINING_DATA_LABEL)
    infer = config.processed_metadata_dir(config.INFERENCE_DATA_LABEL)
    tables: dict[str, Path] = {"glims_18k": config.GLIMS_PARQUET}
    for name in ("ee_metadata", "file_attributes", "image_attributes", "processed_logs"):
        tables[name] = train / f"{name}.csv"
        tables[f"{name}_full_time_series_250"] = infer / f"{name}_250.csv"
        tables[f"{name}_full_time_series"] = infer / f"{name}.csv"
    tables["qa_attributes_full_time_series_250"] = infer / "qa_attributes_250.csv"
    return tables


def connect(tables: Mapping[str, Path | str | pd.DataFrame] | None = None
            ) -> duckdb.DuckDBPyConnection:
    """An in-memory DuckDB with one view per table.

    Args:
        tables: ``{name: source}``, where a source is a CSV (header row), a
            Parquet file, a glob of Parquet files, or a DataFrame. Defaults to
            `athena_tables`. Files that don't exist are skipped, so a query
            naming one fails with DuckDB's "table does not exist".
    """
    con = duckdb.connect()
    for name, source in (athena_tables() if tables is None else tables).items():
        if isinstance(source, pd.DataFrame):
            con.register(name, source)
            continue
        source = str(source)
        if source.endswith(".parquet"):
            relation = con.read_parquet(source)
        elif Path(source).exists():
            # Sniff types from every row: some columns are blank for a whole satellite.
            relation = con.read_csv(source, header=True, sample_size=-1)
        else:
            logger.debug("no %s at %s; not registered", name, source)
            continue
        relation.create_view(name)
    return con


def read_sql(query: str | Path) -> str:
    """A query's text, given as SQL, a path, or a file name in `config.SQL_DIR`."""
    if isinstance(query, Path) or str(query).endswith(".sql"):
        path = Path(query)
        if not path.exists():
            path = config.SQL_DIR / path
        return path.read_text()
    return str(query)


def run_sql(query: str | Path, con: duckdb.DuckDBPyConnection | None = None,
            params: Mapping[str, object] | None = None) -> pd.DataFrame:
    """Run one query and return its result.

    Args:
        query: SQL text, a path, or a file name in `config.SQL_DIR`.
        con: from `connect`; defaults to the Athena tables.
        params: values for ``$name`` placeholders in the query.
    """
    con = con or connect()
    return con.execute(read_sql(query), dict(params or {})).df()


def select_scenes(
    catalogue: Path | str | pd.DataFrame,
    glims: Path | str | pd.DataFrame = config.GLIMS_PARQUET,
    **rules: float,
) -> pd.DataFrame:
    """The catalogued scenes worth downloading, one row each (``sql/select_scenes.sql``).

    Args:
        catalogue: a DataFrame or Parquet file(s) with `metadata.CATALOGUE_COLUMNS`;
            a directory means every ``*.parquet`` in it (`config.catalogue_dir`).
        glims: the ``glims_18k`` table, for each glacier's region.
        rules: overrides of `SELECT_DEFAULTS`.
    """
    unknown = set(rules) - set(SELECT_DEFAULTS)
    if unknown:
        raise TypeError(f"unknown selection rules: {sorted(unknown)}")
    if isinstance(catalogue, (str, Path)) and Path(catalogue).is_dir():
        catalogue = str(Path(catalogue) / "*.parquet")
    con = connect({"catalogue": catalogue, "glims_18k": glims})
    return run_sql("select_scenes.sql", con, {**SELECT_DEFAULTS, **rules})
