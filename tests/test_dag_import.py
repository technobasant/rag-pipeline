"""
The DAG file imports under real Airflow and has the intended shape.

Everything here needs apache-airflow (CI installs 2.8.1 with the official
constraints for the job's Python). The rest of the unit suite stubs Airflow, so
these tests skip locally without it; CI sets REQUIRE_AIRFLOW=1, which turns a
missing Airflow into a failure so the job cannot go green by skipping.

Covered:
* DagBag loads the file with no import errors
* dag id, schedule, catchup, fixed start_date, 30-minute execution_timeout
* task ids are stable and the chain is health_check first, then the pipeline
* the health check calls the three services with a timeout and fails when one is down
* validate_pipeline_completion raises when the RAG test query returns nothing
"""

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytestmark = pytest.mark.airflow

DAG_DIR = Path(__file__).resolve().parent.parent / "airflow" / "dags"
DAG_ID = "scrape_etl_embed_dag"

PIPELINE_ORDER = [
    "health_check",
    "scrape_websites",
    "etl_transformations.bronze_transformation",
    "etl_transformations.silver_transformation",
    "etl_transformations.gold_transformation",
    "generate_embeddings",
    "validate_pipeline_completion",
    "send_completion_notification",
]


def _skip_or_fail(reason):
    if os.getenv("REQUIRE_AIRFLOW") == "1":
        pytest.fail(reason)
    pytest.skip(reason)


@pytest.fixture(scope="module")
def dagbag():
    try:
        import airflow  # noqa: F401
    except ImportError:
        _skip_or_fail("apache-airflow is not installed")
    if getattr(sys.modules["airflow"], "__file__", None) is None:
        _skip_or_fail("airflow is only a test stub")

    from airflow.models import DagBag

    return DagBag(dag_folder=str(DAG_DIR), include_examples=False)


@pytest.fixture(scope="module")
def dag(dagbag):
    assert DAG_ID in dagbag.dags, f"{DAG_ID} not loaded; import errors: {dagbag.import_errors}"
    # dagbag.dags[...] rather than get_dag(): get_dag() queries the metadata DB,
    # which this test deliberately does not initialise.
    return dagbag.dags[DAG_ID]


def _callable(dag, task_id):
    return dag.get_task(task_id).python_callable


# ----------------------------------------------------------------------------
# Import and shape
# ----------------------------------------------------------------------------


def test_dagbag_has_no_import_errors(dagbag):
    assert dagbag.import_errors == {}
    assert DAG_ID in dagbag.dag_ids


def test_dag_settings(dag):
    assert dag.dag_id == "scrape_etl_embed_dag"
    assert dag.schedule_interval == "@daily"
    assert dag.catchup is False
    assert dag.max_active_runs == 1


def test_start_date_is_fixed(dag):
    # A start_date built from today() moves on every parse of the file.
    assert dag.start_date == datetime(2025, 1, 1, tzinfo=timezone.utc)
    assert dag.default_args["start_date"] == dag.start_date


def test_catchup_is_a_dag_argument_not_a_default_arg(dag):
    assert "catchup" not in dag.default_args


def test_every_task_has_a_30_minute_execution_timeout(dag):
    assert dag.default_args["execution_timeout"] == timedelta(minutes=30)
    for task in dag.tasks:
        assert task.execution_timeout == timedelta(minutes=30), task.task_id


def test_task_ids_are_stable(dag):
    assert sorted(t.task_id for t in dag.tasks) == sorted(PIPELINE_ORDER)


def test_health_check_runs_first_then_the_pipeline_in_order(dag):
    assert dag.get_task("health_check").upstream_task_ids == set()
    for previous, current in zip(PIPELINE_ORDER, PIPELINE_ORDER[1:]):
        assert dag.get_task(current).upstream_task_ids == {previous}, current


def test_doc_md_describes_parquet_not_delta(dag):
    assert "Parquet" in dag.doc_md
    assert "Delta" not in dag.doc_md
    assert "Health Check" in dag.doc_md


# ----------------------------------------------------------------------------
# health_check
# ----------------------------------------------------------------------------


class _Response:
    def __init__(self, status_code):
        self.status_code = status_code


def _fake_get(statuses, calls):
    """statuses: substring of the URL -> status code, or an exception to raise."""

    def get(url, timeout=None, **kwargs):
        calls.append((url, timeout))
        for needle, outcome in statuses.items():
            if needle in url:
                if isinstance(outcome, Exception):
                    raise outcome
                return _Response(outcome)
        raise AssertionError(f"unexpected URL {url}")

    return get


ALL_UP = {"/api/tags": 200, "/api/v2/heartbeat": 200, "/minio/health/live": 200}


def test_health_check_passes_when_all_services_answer(dag, monkeypatch):
    import requests

    calls = []
    monkeypatch.setattr(requests, "get", _fake_get(ALL_UP, calls))

    result = _callable(dag, "health_check")()

    assert result == {"ollama": "ok", "chroma": "ok", "minio": "ok"}
    assert len(calls) == 3
    urls = " ".join(url for url, _ in calls)
    for path in ("/api/tags", "/api/v2/heartbeat", "/minio/health/live"):
        assert path in urls


def test_health_check_calls_every_service_with_a_timeout(dag, monkeypatch):
    import requests

    calls = []
    monkeypatch.setattr(requests, "get", _fake_get(ALL_UP, calls))

    _callable(dag, "health_check")()

    assert all(timeout == 5 for _, timeout in calls)


@pytest.mark.parametrize(
    "service, path",
    [("ollama", "/api/tags"), ("chroma", "/api/v2/heartbeat"), ("minio", "/minio/health/live")],
)
def test_health_check_fails_when_a_service_returns_an_error(dag, monkeypatch, service, path):
    import requests

    monkeypatch.setattr(requests, "get", _fake_get({**ALL_UP, path: 503}, []))

    with pytest.raises(RuntimeError, match=service) as excinfo:
        _callable(dag, "health_check")()

    assert "HTTP 503" in str(excinfo.value)


def test_health_check_fails_when_a_service_is_unreachable_or_times_out(dag, monkeypatch):
    import requests

    outcomes = {
        **ALL_UP,
        "/api/tags": requests.ConnectionError("connection refused"),
        "/minio/health/live": requests.Timeout("timed out"),
    }
    monkeypatch.setattr(requests, "get", _fake_get(outcomes, []))

    with pytest.raises(RuntimeError) as excinfo:
        _callable(dag, "health_check")()

    message = str(excinfo.value)
    assert "ollama" in message and "minio" in message
    assert "chroma" not in message  # the healthy one is not listed as down


# ----------------------------------------------------------------------------
# validate_pipeline_completion
# ----------------------------------------------------------------------------


def _context():
    task_instance = MagicMock()
    task_instance.xcom_pull.return_value = {}
    return {
        "task_instance": task_instance,
        "ds": "2025-01-02",
        "dag_run": SimpleNamespace(start_date=datetime.now(timezone.utc) - timedelta(minutes=3)),
    }


def _with_query(monkeypatch, result=None, error=None):
    pipeline = MagicMock()
    if error is not None:
        pipeline.query_embeddings.side_effect = error
    else:
        pipeline.query_embeddings.return_value = result
    monkeypatch.setattr("src.embeddings.embedder.EmbeddingPipeline", MagicMock(return_value=pipeline))
    return pipeline


def test_validate_passes_when_the_query_returns_sources(dag, monkeypatch):
    _with_query(monkeypatch, {"documents": [["a page", "another page"]]})

    summary = _callable(dag, "validate_pipeline_completion")(**_context())

    assert summary["rag_test"] == "passed"
    assert summary["rag_test_sources"] == 2
    assert summary["status"] == "completed"


@pytest.mark.parametrize(
    "result",
    [{"documents": [[]]}, {"documents": []}, {"documents": None}, {}, None],
    ids=["empty-hit-list", "no-hit-lists", "none-documents", "empty-dict", "none"],
)
def test_validate_raises_when_the_query_returns_no_sources(dag, monkeypatch, result):
    _with_query(monkeypatch, result)

    with pytest.raises(ValueError, match="no sources"):
        _callable(dag, "validate_pipeline_completion")(**_context())


def test_validate_raises_when_the_rag_query_fails(dag, monkeypatch):
    _with_query(monkeypatch, error=RuntimeError("chroma is down"))

    with pytest.raises(RuntimeError, match="chroma is down"):
        _callable(dag, "validate_pipeline_completion")(**_context())
