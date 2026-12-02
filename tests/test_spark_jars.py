"""Unit tests for Spark JAR resolution (no PySpark required)."""

from pathlib import Path
from unittest.mock import patch

import pytest

from src.etl.spark_jars import SPARK_JAR_FILENAMES, resolve_spark_jars


def test_resolve_spark_jars_missing_raises(tmp_path, monkeypatch):
    """Empty search paths must raise with make jars guidance."""
    empty_dir = tmp_path / "empty-jars"
    empty_dir.mkdir()
    monkeypatch.delenv("SPARK_JARS_DIR", raising=False)

    with patch("src.etl.spark_jars._spark_jar_search_directories", return_value=[empty_dir]):
        with pytest.raises(FileNotFoundError, match="make jars"):
            resolve_spark_jars()


def test_resolve_spark_jars_happy_path(tmp_path, monkeypatch):
    """All three JARs in one directory return comma-separated absolute paths."""
    jars_dir = tmp_path / "jars"
    jars_dir.mkdir()
    for name in SPARK_JAR_FILENAMES:
        (jars_dir / name).write_bytes(b"x")

    monkeypatch.setenv("SPARK_JARS_DIR", str(jars_dir))
    result = resolve_spark_jars()
    paths = result.split(",")
    assert len(paths) == len(SPARK_JAR_FILENAMES)
    for name in SPARK_JAR_FILENAMES:
        assert any(Path(p).name == name for p in paths)
        assert any(str(jars_dir.resolve()) in p for p in paths)