"""The DuckDB catalog loads httpfs before it touches any s3_* setting.

DuckDB 0.9.2 on arm64 autoloaded httpfs on the first `SET s3_*`, from a URL
that now answers 404, and every Silver/Gold read failed. These tests pin the
order of statements and that a missing httpfs is an error, not a warning.
"""

from unittest.mock import MagicMock, patch

import pytest

from src.catalog import duckdb_catalog


def _catalog_with(conn):
    with patch.object(duckdb_catalog.duckdb, "connect", return_value=conn, create=True):
        return duckdb_catalog.DuckDBDeltaCatalog(":memory:")


def _statements(conn):
    return [" ".join(c.args[0].split()) for c in conn.execute.call_args_list]


def test_httpfs_is_loaded_before_any_s3_setting():
    conn = MagicMock()

    _catalog_with(conn)

    sql = _statements(conn)
    assert sql[:2] == ["INSTALL httpfs;", "LOAD httpfs;"]
    first_s3 = next(i for i, s in enumerate(sql) if "s3_" in s)
    assert first_s3 > 1


def test_a_missing_httpfs_stops_the_catalog():
    conn = MagicMock()
    conn.execute.side_effect = lambda sql: (_ for _ in ()).throw(
        RuntimeError("Failed to download extension")) if sql.startswith("LOAD httpfs") else None

    with pytest.raises(RuntimeError, match="Failed to download extension"):
        _catalog_with(conn)

    assert not any("s3_" in s for s in _statements(conn))
