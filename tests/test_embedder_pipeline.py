"""
EmbeddingPipeline.process_embeddings against a fake Chroma collection.

The fake keeps rows in a dict and implements the calls the pipeline makes
(delete by where={"url": ...}, upsert, count), so these tests check what ends
up in the collection, not just which methods were called:

* a rerun keeps the count and the ids stable
* a page that shrank leaves no stale chunk ids behind
* the newest scrape of a URL wins, whatever the row order
* a chunk that cannot be embedded is dropped with its id and metadata
* more than 10% failed chunks raises (and fails early)
* Chroma errors propagate; the result is always a dict
"""

from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.embeddings import embedder
from src.embeddings.embedder import EmbeddingPipeline, chunk_text

URL_A = "https://example.com/a"
URL_B = "https://example.com/b"


def words(n, prefix="w"):
    """n distinct whitespace tokens; chunk_text splits on whitespace."""
    return " ".join(f"{prefix}{i}" for i in range(n))


def expected_chunks(text):
    return len(chunk_text(text))


class FakeCollection:
    """Just enough of a Chroma collection: ids -> (vector, document, metadata)."""

    def __init__(self):
        self.rows = {}
        self.calls = []  # ("delete", url) / ("upsert", [ids])
        self.metadata = {"description": "fake"}

    def delete(self, where=None, ids=None):
        self.calls.append(("delete", (where or {}).get("url")))
        if where is not None:
            url = where["url"]
            self.rows = {k: v for k, v in self.rows.items() if v["metadata"]["url"] != url}
        for doc_id in ids or []:
            self.rows.pop(doc_id, None)

    def upsert(self, ids, embeddings, documents, metadatas):
        assert len(ids) == len(embeddings) == len(documents) == len(metadatas)
        self.calls.append(("upsert", list(ids)))
        for doc_id, vector, document, metadata in zip(ids, embeddings, documents, metadatas):
            self.rows[doc_id] = {"vector": vector, "document": document, "metadata": metadata}

    def add(self, ids, embeddings, documents, metadatas):
        for doc_id in ids:
            if doc_id in self.rows:
                raise ValueError(f"Duplicate ID {doc_id}")
        self.upsert(ids, embeddings, documents, metadatas)

    def count(self):
        return len(self.rows)

    def ids_for(self, url):
        return sorted(k for k, v in self.rows.items() if v["metadata"]["url"] == url)


def gold(*pages):
    """pages: (url, content, scraped_at) tuples -> a Gold-shaped DataFrame."""
    return pd.DataFrame(
        {
            "url": [p[0] for p in pages],
            "title": [f"Title of {p[0]}" for p in pages],
            "content": [p[1] for p in pages],
            "scraped_at": [p[2] for p in pages],
            "source": ["web_scraper"] * len(pages),
        }
    )


@pytest.fixture
def collection():
    return FakeCollection()


@pytest.fixture
def make_pipeline(monkeypatch, collection):
    """Build a pipeline on the fake collection; embedding succeeds unless told otherwise."""
    monkeypatch.setattr(embedder, "LineageContext", MagicMock())
    monkeypatch.setattr(embedder, "lineage_tracker", MagicMock())

    def build(df, embed=None):
        embed_calls = []

        def default_embed(text, model=None):
            embed_calls.append(text)
            return [float(len(text)), 1.0, 2.0]

        def counting_embed(text, model=None):
            embed_calls.append(text)
            return embed(text, model)

        monkeypatch.setattr(embedder, "get_embedding", counting_embed if embed else default_embed)
        pipeline = EmbeddingPipeline()
        pipeline.vector_store.client = object()  # skip connect()
        pipeline.vector_store.collection = collection
        monkeypatch.setattr(pipeline, "load_gold_data", lambda: df)
        pipeline.embed_calls = embed_calls
        return pipeline

    return build


# ----------------------------------------------------------------------------
# Reruns
# ----------------------------------------------------------------------------


def test_rerun_keeps_count_and_ids_stable(make_pipeline, collection):
    df = gold((URL_A, words(1000), "2025-01-01T10:00:00.5"), (URL_B, words(300, "b"), "2025-01-01T10:00:01.5"))
    expected = expected_chunks(words(1000)) + expected_chunks(words(300, "b"))

    first = make_pipeline(df).process_embeddings()
    ids_after_first = sorted(collection.rows)
    second = make_pipeline(df).process_embeddings()

    assert first["status"] == second["status"] == "success"
    assert first["embeddings_generated"] == second["embeddings_generated"] == expected
    assert collection.count() == expected
    assert sorted(collection.rows) == ids_after_first


def test_rerun_replaces_page_with_delete_then_upsert(make_pipeline, collection):
    df = gold((URL_A, words(100), "2025-01-01T10:00:00.5"))
    make_pipeline(df).process_embeddings()
    collection.calls.clear()

    make_pipeline(df).process_embeddings()

    assert [c[0] for c in collection.calls] == ["delete", "upsert"]
    assert collection.calls[0] == ("delete", URL_A)


def test_shrunk_page_leaves_no_stale_chunk_ids(make_pipeline, collection):
    long_page = words(1000)
    short_page = words(300, "s")
    assert expected_chunks(long_page) == 3 and expected_chunks(short_page) == 1
    other = words(100, "b")

    make_pipeline(
        gold((URL_A, long_page, "2025-01-01T10:00:00.5"), (URL_B, other, "2025-01-01T10:00:01.5"))
    ).process_embeddings()
    assert collection.ids_for(URL_A) == [f"{URL_A}#chunk{i}" for i in range(3)]

    make_pipeline(
        gold((URL_A, short_page, "2025-01-02T10:00:00.5"), (URL_B, other, "2025-01-01T10:00:01.5"))
    ).process_embeddings()

    assert collection.ids_for(URL_A) == [f"{URL_A}#chunk0"]  # chunk1 and chunk2 are gone
    assert collection.rows[f"{URL_A}#chunk0"]["document"] == short_page
    assert collection.ids_for(URL_B) == [f"{URL_B}#chunk0"]
    assert collection.count() == 2


def test_page_that_became_empty_is_removed_from_the_collection(make_pipeline, collection):
    make_pipeline(
        gold((URL_A, words(100), "2025-01-01T10:00:00.5"), (URL_B, words(100, "b"), "2025-01-01T10:00:01.5"))
    ).process_embeddings()
    assert collection.count() == 2

    result = make_pipeline(
        gold((URL_A, "   \n  ", "2025-01-02T10:00:00.5"), (URL_B, words(100, "b"), "2025-01-01T10:00:01.5"))
    ).process_embeddings()

    assert result["status"] == "success"
    assert collection.ids_for(URL_A) == []
    assert collection.ids_for(URL_B) == [f"{URL_B}#chunk0"]


# ----------------------------------------------------------------------------
# Newest scrape per URL
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("newest_first", [True, False], ids=["newest-row-first", "newest-row-last"])
def test_newest_scrape_of_a_url_wins_in_either_row_order(make_pipeline, collection, newest_first):
    # The two timestamps have different shapes on purpose: isoformat() drops the
    # fraction when the microseconds are exactly zero.
    old = (URL_A, "old page body one two three", "2025-01-02T09:00:00")
    new = (URL_A, "new page body four five six", "2025-01-03T09:00:00.123456")
    df = gold(new, old) if newest_first else gold(old, new)

    result = make_pipeline(df).process_embeddings()

    assert result["pages"] == 1
    assert collection.ids_for(URL_A) == [f"{URL_A}#chunk0"]
    stored = collection.rows[f"{URL_A}#chunk0"]
    assert stored["document"] == "new page body four five six"
    assert stored["metadata"]["scraped_at"] == "2025-01-03T09:00:00.123456"


def test_latest_per_url_parses_timestamps_with_and_without_microseconds():
    # pandas 2 infers one format from the first value; the second would become
    # NaT, count as the oldest, and the stale page would win.
    df = gold(
        (URL_A, "a-old", "2025-01-01T10:00:00.900000"),
        (URL_A, "a-new", "2025-01-01T10:00:01"),
        (URL_B, "b-only", "2025-01-01T10:00:00"),
    )

    kept = embedder.latest_per_url(df)

    assert sorted(kept["url"]) == [URL_A, URL_B]
    assert kept.loc[kept["url"] == URL_A, "content"].item() == "a-new"


# ----------------------------------------------------------------------------
# Embedding failures
# ----------------------------------------------------------------------------


def test_failed_chunk_is_dropped_with_its_id_and_metadata(make_pipeline, collection):
    page = words(1000)  # 3 chunks
    bad = chunk_text(page)[1]
    # 1 failed chunk must stay within 10% of all chunks, so add 10 one-chunk pages (1 of 13).
    filler = [(f"https://example.com/p{i}", words(300, f"f{i}_"), "2025-01-01T10:00:00.5") for i in range(10)]
    df = gold((URL_A, page, "2025-01-01T10:00:00.5"), *filler)
    total = expected_chunks(page) + 10

    def embed(text, model):
        if text == bad:
            raise RuntimeError("model unavailable")
        return [1.0, 2.0, 3.0]

    pipeline = make_pipeline(df, embed=embed)
    result = pipeline.process_embeddings()

    assert result["status"] == "success"
    assert result["failed_chunks"] == 1
    assert result["embeddings_generated"] == total - 1
    assert collection.ids_for(URL_A) == [f"{URL_A}#chunk0", f"{URL_A}#chunk2"]
    # The surviving chunks keep their original index and the page's chunk count.
    assert collection.rows[f"{URL_A}#chunk2"]["metadata"]["chunk_index"] == 2
    assert collection.rows[f"{URL_A}#chunk2"]["metadata"]["total_chunks"] == 3
    assert bad not in [r["document"] for r in collection.rows.values()]
    # Every stored row has a vector, a document and metadata of the same length.
    assert all(r["vector"] and r["document"] and r["metadata"] for r in collection.rows.values())


def test_each_failing_chunk_is_tried_three_times(make_pipeline):
    page = words(100)
    seen = []

    def embed(text, model):
        seen.append(text)
        raise RuntimeError("down")

    pipeline = make_pipeline(gold((URL_A, page, "2025-01-01T10:00:00.5")), embed=embed)
    with pytest.raises(RuntimeError):
        pipeline.process_embeddings()

    assert len(seen) == 3  # one chunk, three tries


def test_flaky_chunk_that_succeeds_on_retry_is_kept(make_pipeline, collection):
    attempts = {"n": 0}

    def embed(text, model):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("blip")
        return [1.0, 2.0, 3.0]

    result = make_pipeline(gold((URL_A, words(100), "2025-01-01T10:00:00.5")), embed=embed).process_embeddings()

    assert result["status"] == "success"
    assert result["failed_chunks"] == 0
    assert collection.ids_for(URL_A) == [f"{URL_A}#chunk0"]
    assert attempts["n"] == 3


def test_raises_when_more_than_ten_percent_of_chunks_fail(make_pipeline, collection):
    pages = [(f"https://example.com/p{i}", words(100, f"p{i}_"), "2025-01-01T10:00:00.5") for i in range(10)]
    bad_texts = {pages[0][1], pages[1][1]}  # 2 of 10 chunks = 20%

    def embed(text, model):
        if text in bad_texts:
            raise RuntimeError("model unavailable")
        return [1.0, 2.0, 3.0]

    with pytest.raises(RuntimeError, match="2 of 10 chunks"):
        make_pipeline(gold(*pages), embed=embed).process_embeddings()


def test_exactly_ten_percent_failed_is_tolerated(make_pipeline, collection):
    pages = [(f"https://example.com/p{i}", words(100, f"p{i}_"), "2025-01-01T10:00:00.5") for i in range(10)]
    bad_text = pages[3][1]  # 1 of 10 = 10%

    def embed(text, model):
        if text == bad_text:
            raise RuntimeError("model unavailable")
        return [1.0, 2.0, 3.0]

    result = make_pipeline(gold(*pages), embed=embed).process_embeddings()

    assert result["status"] == "success"
    assert result["failed_chunks"] == 1
    assert collection.count() == 9


def test_dead_backend_fails_early_not_after_every_chunk(make_pipeline):
    pages = [(f"https://example.com/p{i}", words(100, f"p{i}_"), "2025-01-01T10:00:00.5") for i in range(20)]
    seen = []

    def embed(text, model):
        seen.append(text)
        raise RuntimeError("connection refused")

    with pytest.raises(RuntimeError, match="chunks"):
        make_pipeline(gold(*pages), embed=embed).process_embeddings()

    # Limit is int(0.10 * 20) = 2 failures; the third failing chunk aborts the run.
    assert len(set(seen)) == 3
    assert len(seen) == 3 * 3  # three chunks, three tries each


def test_page_whose_chunks_all_fail_keeps_its_stored_chunks(make_pipeline, collection):
    first = make_pipeline(
        gold((URL_A, words(100), "2025-01-01T10:00:00.5"), *[(f"https://example.com/p{i}", words(100, f"p{i}_"), "2025-01-01T10:00:00.5") for i in range(10)])
    )
    first.process_embeddings()
    before = dict(collection.rows[f"{URL_A}#chunk0"])

    new_page = words(100, "changed")

    def embed(text, model):
        if text == new_page:
            raise RuntimeError("model unavailable")
        return [1.0, 2.0, 3.0]

    df = gold((URL_A, new_page, "2025-01-02T10:00:00.5"), *[(f"https://example.com/p{i}", words(100, f"p{i}_"), "2025-01-01T10:00:00.5") for i in range(10)])
    result = make_pipeline(df, embed=embed).process_embeddings()

    assert result["failed_chunks"] == 1
    # Not deleted: the old chunk is stale but better than a hole in retrieval.
    assert collection.rows[f"{URL_A}#chunk0"] == before


# ----------------------------------------------------------------------------
# Result shape and Chroma errors
# ----------------------------------------------------------------------------


def test_chroma_error_propagates(make_pipeline, collection, monkeypatch):
    def boom(*args, **kwargs):
        raise ConnectionError("chroma is down")

    monkeypatch.setattr(collection, "upsert", boom)

    with pytest.raises(ConnectionError, match="chroma is down"):
        make_pipeline(gold((URL_A, words(100), "2025-01-01T10:00:00.5"))).process_embeddings()


def test_result_is_always_a_dict(make_pipeline, collection):
    no_data = make_pipeline(pd.DataFrame()).process_embeddings()
    all_empty = make_pipeline(gold((URL_A, "", "2025-01-01T10:00:00.5"))).process_embeddings()
    success = make_pipeline(gold((URL_A, words(100), "2025-01-01T10:00:00.5"))).process_embeddings()

    assert isinstance(no_data, dict) and no_data["status"] == "no_data"
    assert isinstance(all_empty, dict) and all_empty["status"] == "no_data"
    assert isinstance(success, dict) and success["status"] == "success"
    assert success["collection_info"]["count"] == 1


# ----------------------------------------------------------------------------
# Memory: page by page
# ----------------------------------------------------------------------------


def test_write_interleaves_with_embedding_page_by_page(make_pipeline, collection, monkeypatch):
    events = []
    pages = [(f"https://example.com/p{i}", words(50, f"p{i}_"), "2025-01-01T10:00:00.5") for i in range(3)]

    def embed(text, model):
        events.append("embed")
        return [1.0, 2.0, 3.0]

    original_upsert = collection.upsert

    def upsert(ids, embeddings, documents, metadatas):
        events.append("upsert")
        original_upsert(ids, embeddings, documents, metadatas)

    monkeypatch.setattr(collection, "upsert", upsert)

    make_pipeline(gold(*pages), embed=embed).process_embeddings()

    # Embedding all pages first and writing at the end would give embed x3 then upsert x3.
    assert events == ["embed", "upsert"] * 3


def test_a_large_page_is_embedded_in_batches_of_64(make_pipeline, collection, monkeypatch):
    # 150 chunks without building a 60k-word page: stand in for chunk_text.
    monkeypatch.setattr(embedder, "chunk_text", lambda text, *a, **k: [f"chunk {i}" for i in range(150)])
    batches = []
    pipeline = make_pipeline(gold((URL_A, "anything", "2025-01-01T10:00:00.5")))
    original = pipeline.embedding_generator.embed_texts

    def spy(texts):
        batches.append(len(texts))
        return original(texts)

    monkeypatch.setattr(pipeline.embedding_generator, "embed_texts", spy)

    result = pipeline.process_embeddings()

    assert batches == [64, 64, 22]
    assert result["embeddings_generated"] == 150
    assert collection.count() == 150


# ----------------------------------------------------------------------------
# Retry helper
# ----------------------------------------------------------------------------


def test_retry_fails_twice_then_succeeds(monkeypatch):
    calls = []

    def fake(text, model=None):
        calls.append(text)
        if len(calls) < 3:
            raise RuntimeError("blip")
        return [1.0]

    monkeypatch.setattr(embedder, "get_embedding", fake)

    assert embedder._embed_with_retry("hello") == [1.0]
    assert len(calls) == 3


def test_retry_gives_up_after_three_tries(monkeypatch):
    fake = MagicMock(side_effect=RuntimeError("down"))
    monkeypatch.setattr(embedder, "get_embedding", fake)

    assert embedder._embed_with_retry("hello") is None
    assert fake.call_count == 3


def test_retry_backs_off_between_tries(monkeypatch):
    sleeps = []
    monkeypatch.setattr(embedder.time, "sleep", sleeps.append)
    monkeypatch.setattr(embedder, "EMBED_RETRY_BACKOFF_S", 0.5)
    monkeypatch.setattr(embedder, "get_embedding", MagicMock(side_effect=RuntimeError("down")))

    embedder._embed_with_retry("hello")

    assert sleeps == [0.5, 1.0]  # no sleep after the last try


def test_empty_text_is_not_retried(monkeypatch):
    fake = MagicMock(side_effect=ValueError("empty text"))
    monkeypatch.setattr(embedder, "get_embedding", fake)

    assert embedder._embed_with_retry("") is None
    assert fake.call_count == 1


def test_query_raises_when_the_query_cannot_be_embedded(monkeypatch):
    monkeypatch.setattr(embedder, "get_embedding", MagicMock(side_effect=RuntimeError("down")))
    pipeline = EmbeddingPipeline()

    with pytest.raises(RuntimeError, match="Could not embed"):
        pipeline.query_embeddings("what is this?")
