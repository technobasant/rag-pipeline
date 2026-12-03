"""The /ask and /health contract, held strictly.

Each test pins one outcome: a 200 must say whether the answer is grounded, bad
input must be a 422, a dependency outage must be a 503 that does not leak the
cause, and /health must fall back to Chroma's v2 heartbeat when the SDK fails.
"""

import sys
import types
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi.testclient import TestClient

try:
    from src.api import main
    API_AVAILABLE = True
except ImportError:
    API_AVAILABLE = False

pytestmark = pytest.mark.skipif(not API_AVAILABLE, reason="API module not available")


@pytest.fixture
def client():
    # The request middleware moves an in-flight gauge; the test stubs of
    # prometheus_client have no inc/dec, so give it a Mock.
    with patch.object(main, "get_active_connections", return_value=Mock()):
        yield TestClient(main.app)


def _hits(*pairs):
    """A Chroma query result: (document, distance) pairs for one query."""
    return {
        "documents": [[d for d, _ in pairs]],
        "metadatas": [[{"title": f"Doc {i}", "url": f"https://example.org/{i}"} for i in range(len(pairs))]],
        "distances": [[dist for _, dist in pairs]],
    }


@pytest.fixture
def rag():
    """Patch retrieval and the model; the test sets what each returns."""
    with patch.object(main, "get_embedding", return_value=[0.1, 0.2, 0.3]) as emb, \
         patch.object(main, "EmbeddingPipeline") as pipeline_cls, \
         patch.object(main, "get_completion", return_value="An answer.") as llm:
        store = pipeline_cls.return_value.vector_store
        yield types.SimpleNamespace(embedding=emb, store=store, llm=llm)


# ---------------------------------------------------------------- /ask: 200s

def test_relevant_chunk_gives_a_grounded_answer_with_its_source(client, rag):
    # Cosine distance 0.2 is similarity 0.9, above the 0.25 default.
    rag.store.query_similar.return_value = _hits(("Python is a language.", 0.2))

    r = client.get("/ask", params={"question": "What is Python?"})

    assert r.status_code == 200
    body = r.json()
    assert body["grounded"] is True
    assert [s["url"] for s in body["sources"]] == ["https://example.org/0"]
    assert body["sources"][0]["similarity_score"] == pytest.approx(0.9)
    assert "Python is a language." in rag.llm.call_args.args[0]  # the chunk is in the prompt
    for key in ("answer", "query", "response_time", "timestamp"):
        assert key in body


def test_nothing_above_the_threshold_is_an_ungrounded_answer_with_no_sources(client, rag):
    # Distance 1.9 is similarity 0.05: retrieved, but not relevant.
    rag.store.query_similar.return_value = _hits(("Unrelated text.", 1.9))

    r = client.get("/ask", params={"question": "What is Python?"})

    assert r.status_code == 200
    body = r.json()
    assert body["grounded"] is False
    assert body["sources"] == []
    assert "Unrelated text." not in rag.llm.call_args.args[0]


def test_empty_collection_is_an_ungrounded_answer(client, rag):
    rag.store.query_similar.return_value = {"documents": [[]], "metadatas": [[]], "distances": [[]]}

    r = client.get("/ask", params={"question": "What is Python?"})

    assert r.status_code == 200
    assert r.json()["grounded"] is False


def test_top_k_is_passed_to_the_vector_store(client, rag):
    rag.store.query_similar.return_value = _hits(("a", 0.1))

    client.get("/ask", params={"question": "q", "top_k": 7})

    assert rag.store.query_similar.call_args.kwargs["n_results"] == 7


def test_include_meta_reports_counts(client, rag):
    rag.store.query_similar.return_value = _hits(("near", 0.2), ("far", 1.9))

    body = client.get("/ask", params={"question": "q", "include_meta": True}).json()

    assert body["total_documents_found"] == 2
    assert body["relevant_documents_count"] == 1
    assert body["context_used"] is True


# ---------------------------------------------------------------- /ask: 422s

@pytest.mark.parametrize("params", [
    {},                                        # missing
    {"question": ""},                          # empty
    {"question": "   "},                       # blank
    {"question": "x" * 2001},                  # too long
    {"question": "q", "top_k": 0},
    {"question": "q", "top_k": 21},
    {"question": "q", "similarity_threshold": 1.5},
    {"question": "q", "similarity_threshold": -0.1},
])
def test_bad_input_is_a_422_and_never_reaches_retrieval(client, rag, params):
    r = client.get("/ask", params=params)

    assert r.status_code == 422
    rag.embedding.assert_not_called()
    rag.llm.assert_not_called()


def test_the_longest_allowed_question_is_accepted(client, rag):
    rag.store.query_similar.return_value = _hits(("a", 0.1))

    assert client.get("/ask", params={"question": "x" * 2000}).status_code == 200


# ---------------------------------------------------------------- /ask: 503s

def test_vector_store_outage_is_a_503_without_the_cause(client, rag):
    rag.store.query_similar.side_effect = RuntimeError("chroma at 10.0.0.7:8000 refused")

    r = client.get("/ask", params={"question": "q"})

    assert r.status_code == 503
    assert "Retrieval is unavailable" in r.json()["detail"]
    assert "10.0.0.7" not in r.text
    rag.llm.assert_not_called()


def test_model_outage_is_a_503_without_the_cause(client, rag):
    rag.store.query_similar.return_value = _hits(("a", 0.1))
    rag.llm.side_effect = TimeoutError("ollama read timed out after 120 s")

    r = client.get("/ask", params={"question": "q"})

    assert r.status_code == 503
    assert r.json()["detail"] == "Language model is unavailable. Try again shortly."
    assert "120 s" not in r.text


@pytest.mark.parametrize("completion", ["", "   ", None])
def test_empty_completion_is_a_503_not_an_empty_answer(client, rag, completion):
    rag.store.query_similar.return_value = _hits(("a", 0.1))
    rag.llm.return_value = completion

    assert client.get("/ask", params={"question": "q"}).status_code == 503


# ---------------------------------------------------------------- /health

def _fake_chromadb(collection_names):
    """A stand-in chromadb module whose HttpClient lists the given collections."""
    mod = types.ModuleType("chromadb")
    cfg = types.ModuleType("chromadb.config")
    cfg.Settings = lambda **kw: kw
    client = Mock()
    client.list_collections.return_value = [types.SimpleNamespace(name=n) for n in collection_names]
    mod.HttpClient = Mock(return_value=client)
    mod.config = cfg
    return {"chromadb": mod, "chromadb.config": cfg}


@pytest.fixture
def sdk_down():
    """The Chroma SDK path fails, so /health must fall back to the HTTP heartbeat."""
    with patch.object(main, "get_embedding_pipeline", side_effect=RuntimeError("sdk broken")), \
         patch.object(main, "ollama_client") as ollama:
        ollama.health_check = AsyncMock(return_value=True)
        yield


def test_health_uses_the_v2_heartbeat_when_the_sdk_fails(client, sdk_down):
    target = main.config.chroma.collection_name
    with patch("requests.get", return_value=Mock(status_code=200)) as get, \
         patch.dict(sys.modules, _fake_chromadb([target, "other"])):
        body = client.get("/health").json()

    assert get.call_args.args[0].endswith("/api/v2/heartbeat")
    assert body["services"]["chroma"] == "connected (collection exists)"
    assert body["services"]["chroma_collections"] == "2"


def test_health_names_a_missing_target_collection(client, sdk_down):
    with patch("requests.get", return_value=Mock(status_code=200)), \
         patch.dict(sys.modules, _fake_chromadb(["other"])):
        body = client.get("/health").json()

    assert "not found" in body["services"]["chroma"]
    assert body["status"] == "unhealthy"


def test_health_is_unhealthy_when_the_heartbeat_fails(client, sdk_down):
    with patch("requests.get", return_value=Mock(status_code=500)):
        body = client.get("/health").json()

    assert body["services"]["chroma"] == "unhealthy: HTTP 500"
    assert body["status"] == "unhealthy"


def test_health_is_unhealthy_when_chroma_is_unreachable(client, sdk_down):
    with patch("requests.get", side_effect=ConnectionError("no route")):
        body = client.get("/health").json()

    assert body["services"]["chroma"].startswith("unhealthy")
    assert body["status"] == "unhealthy"


def test_health_reports_the_document_count_when_the_sdk_works(client):
    pipeline = Mock()
    pipeline.vector_store.get_collection_info.return_value = {"count": 42}
    with patch.object(main, "get_embedding_pipeline", return_value=pipeline), \
         patch.object(main, "ollama_client") as ollama:
        ollama.health_check = AsyncMock(return_value=True)
        body = client.get("/health").json()

    assert body["services"]["chroma"] == "healthy"
    assert body["services"]["chroma_documents"] == "42"
    assert body["status"] == "healthy"
