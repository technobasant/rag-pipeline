"""
Bronze -> Silver -> Gold on a real local Spark session, over small fixture files.

The production code reads s3a://datalake/; here the same transformations run on
a temporary directory (base_path), so nothing needs MinIO. What this pins down:

* one Gold row per URL, the newest scraped_at wins, however the files are ordered
* `content` is the whole multi-line page body, without the scraper's header
* a rerun (more scrapes in raw/) still leaves one row per URL

Needs PySpark and a Java runtime. Locally the tests skip without them; CI sets
REQUIRE_SPARK=1, which turns a missing dependency into a failure so the job can
never go green by skipping.
"""

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.spark

URL_A = "https://example.com/a"
URL_B = "https://example.com/b"

# Bodies are multi-line on purpose: reading by line would give one row per line.
BODY_A_OLD = "old A first line\nold A second line\n"
BODY_A_MID = "mid A first line\nmid A second line\n"
BODY_A_NEW = "new A first line\n\nnew A second paragraph\nnew A third line\n"
# Lines that look like the header must survive when they are part of the body.
BODY_B = "B first line\nURL: https://inside.body/not-a-header\nTitle: also body\nTimestamp: body too\n\nB last line\n"
BODY_B_NEWER = "B rewritten page\nsecond line\n"


def _skip_or_fail(reason):
    if os.getenv("REQUIRE_SPARK") == "1":
        pytest.fail(reason)
    pytest.skip(reason)


def _real(module_name):
    module = sys.modules.get(module_name)
    return module is not None and getattr(module, "__file__", None) is not None


def _write_scrape(base, key_stamp, url_hash, url, title, timestamp, body):
    """Write one scrape the way scraper.py _store_page does."""
    text_key = f"raw/text/{key_stamp}_{url_hash}.txt"
    text = f"URL: {url}\nTitle: {title}\nTimestamp: {timestamp}\n\n{body}"
    metadata = {
        "url": url,
        "title": title,
        "timestamp": timestamp,
        "status_code": 200,
        "html_key": f"raw/html/{key_stamp}_{url_hash}.html",
        "text_key": text_key,
    }
    (base / text_key).write_text(text, encoding="utf-8")
    (base / f"raw/metadata/{key_stamp}_{url_hash}.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )


def _require_pyspark():
    try:
        import pyspark  # noqa: F401
    except ImportError:
        _skip_or_fail("pyspark is not installed")
    if not _real("pyspark"):
        _skip_or_fail("pyspark is only a test stub")


@pytest.fixture(scope="module")
def spark():
    _require_pyspark()
    if not (shutil.which("java") or os.getenv("JAVA_HOME")):
        _skip_or_fail("no Java runtime for Spark")

    from pyspark.sql import SparkSession

    session = (
        SparkSession.builder.master("local[2]")
        .appName("etl-local-test")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .getOrCreate()
    )
    yield session
    session.stop()


@pytest.fixture
def etl():
    _require_pyspark()  # the ETL module imports pyspark.sql.functions at the top
    from src.etl import bronze_silver_gold

    return bronze_silver_gold


@pytest.fixture
def lake(tmp_path):
    """A local lake root with page A scraped three times and page B once.

    The key stamps are chosen so that file order is NOT time order: the newest
    scrape of A has the alphabetically smallest key, so "last file wins" and
    "first file wins" would both pick the wrong row.
    """
    for sub in ("raw/text", "raw/metadata"):
        (tmp_path / sub).mkdir(parents=True)
    _write_scrape(tmp_path, "20250103_090000", "aaaaaaa1", URL_A, "Page A", "2025-01-03T09:00:00.123456", BODY_A_NEW)
    _write_scrape(tmp_path, "20250101_090000", "aaaaaaa1", URL_A, "Page A", "2025-01-01T09:00:00.500000", BODY_A_OLD)
    _write_scrape(tmp_path, "20250102_090000", "aaaaaaa1", URL_A, "Page A", "2025-01-02T09:00:00", BODY_A_MID)
    _write_scrape(tmp_path, "20250101_090000", "bbbbbbb2", URL_B, "Page B", "2025-01-01T09:00:00", BODY_B)
    return str(tmp_path)


def _run(etl, spark, base):
    bronze = etl.bronze_transformation(spark, base)
    silver = etl.silver_transformation(spark, base)
    gold = etl.gold_transformation(spark, base)
    return bronze, silver, gold


def _rows(df):
    return [r.asDict() for r in df.collect()]


def test_bronze_has_one_row_per_scrape_with_whole_body(spark, etl, lake):
    bronze, _, _ = _run(etl, spark, lake)

    rows = _rows(bronze)
    # 4 scrapes -> 4 rows. Read by line it would be 10+ rows (one per text line).
    assert len(rows) == 4
    by_stamp = {r["scraped_at"]: r["content"] for r in rows}
    assert by_stamp["2025-01-03T09:00:00.123456"] == BODY_A_NEW
    assert by_stamp["2025-01-01T09:00:00"] == BODY_B
    for row in rows:
        assert not row["content"].startswith("URL: ")
        assert "\nTimestamp: 2025-" not in row["content"]


def test_gold_has_exactly_one_row_per_url_and_newest_wins(spark, etl, lake):
    _, _, gold = _run(etl, spark, lake)

    rows = {r["url"]: r for r in _rows(gold)}
    assert sorted(rows) == [URL_A, URL_B]
    assert gold.count() == 2

    assert rows[URL_A]["scraped_at"] == "2025-01-03T09:00:00.123456"
    assert rows[URL_A]["content"] == BODY_A_NEW
    assert rows[URL_A]["title"] == "Page A"
    assert rows[URL_A]["content_length"] == len(BODY_A_NEW)


def test_content_is_the_full_body_without_the_header(spark, etl, lake):
    _, _, gold = _run(etl, spark, lake)
    rows = {r["url"]: r for r in _rows(gold)}

    # Multi-line, blank line kept, all four lines present.
    assert rows[URL_A]["content"].splitlines() == [
        "new A first line",
        "",
        "new A second paragraph",
        "new A third line",
    ]
    # The scraper header is gone, but header-looking lines inside the body stay.
    assert rows[URL_B]["content"] == BODY_B
    assert "URL: https://inside.body/not-a-header" in rows[URL_B]["content"]
    assert not rows[URL_B]["content"].startswith("URL: https://example.com/b")


def test_layers_are_written_where_base_path_says(spark, etl, lake):
    _run(etl, spark, lake)

    for layer, expected in (("bronze", 4), ("silver", 4), ("gold", 2)):
        assert spark.read.parquet(f"{lake}/{layer}/data/").count() == expected


def test_rerun_with_new_scrapes_still_gives_one_row_per_url(spark, etl, lake):
    _run(etl, spark, lake)
    # Another run of the scraper: raw/ keeps the old copies and gains a new one.
    _write_scrape(Path(lake), "20250105_090000", "bbbbbbb2", URL_B, "Page B", "2025-01-05T09:00:00", BODY_B_NEWER)

    _, silver, gold = _run(etl, spark, lake)

    assert silver.count() == 5  # Silver keeps the history
    rows = {r["url"]: r for r in _rows(gold)}
    assert gold.count() == 2  # Gold does not
    assert rows[URL_B]["content"] == BODY_B_NEWER
    assert rows[URL_B]["scraped_at"] == "2025-01-05T09:00:00"
    assert rows[URL_A]["content"] == BODY_A_NEW


def test_default_base_path_keeps_production_paths(etl):
    paths = etl.lake_paths()

    assert etl.DEFAULT_BASE_PATH == "s3a://datalake/"
    assert paths["raw_metadata"] == "s3a://datalake/raw/metadata/"
    assert paths["raw_text"] == "s3a://datalake/raw/text/"
    # The BRONZE_PATH / SILVER_PATH / GOLD_PATH environment overrides still apply.
    assert paths["bronze"] == etl.BRONZE_PATH
    assert paths["silver"] == etl.SILVER_PATH
    assert paths["gold"] == etl.GOLD_PATH


def test_header_regex_removes_only_the_scraper_header(etl):
    import re

    header = "URL: https://x/y\nTitle: T\nTimestamp: 2025-01-01 10:00:00.000001\n\n"
    assert re.sub(etl.SCRAPER_HEADER_REGEX, "", header + "body\nline2\n") == "body\nline2\n"
    # A title that spans two lines is still removed whole.
    two_line_title = "URL: https://x/y\nTitle: T\nsecond title line\nTimestamp: t\n\nbody"
    assert re.sub(etl.SCRAPER_HEADER_REGEX, "", two_line_title) == "body"


def test_session_reads_minio_over_s3a_with_the_jars_and_env_credentials(etl, monkeypatch):
    """The session the DAG builds: S3A against MinIO, path-style, no TLS, credentials from the env."""
    from unittest.mock import MagicMock, patch

    monkeypatch.setenv("MINIO_ENDPOINT", "minio:9000")
    monkeypatch.setenv("MINIO_ACCESS_KEY", "user-from-env")
    monkeypatch.setenv("MINIO_SECRET_KEY", "secret-from-env")
    builder = MagicMock()
    builder.appName.return_value = builder
    builder.config.return_value = builder
    with patch.object(etl, "resolve_spark_jars", return_value="/jars/a.jar,/jars/b.jar"), \
         patch.object(etl, "SparkSession") as session:
        session.builder = builder
        etl.get_spark_session()

    builder.appName.assert_called_once_with("ETL-Pipeline")
    conf = {c.args[0]: c.args[1] for c in builder.config.call_args_list}
    assert conf["spark.jars"] == "/jars/a.jar,/jars/b.jar"
    assert conf["spark.hadoop.fs.s3a.endpoint"] == "minio:9000"
    assert conf["spark.hadoop.fs.s3a.access.key"] == "user-from-env"
    assert conf["spark.hadoop.fs.s3a.secret.key"] == "secret-from-env"
    assert conf["spark.hadoop.fs.s3a.path.style.access"] == "true"
    assert conf["spark.hadoop.fs.s3a.impl"] == "org.apache.hadoop.fs.s3a.S3AFileSystem"
    assert conf["spark.hadoop.fs.s3a.connection.ssl.enabled"] == "false"
    builder.getOrCreate.assert_called_once()
