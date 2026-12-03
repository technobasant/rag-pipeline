"""
Embedding generation module using SentenceTransformers and Chroma vector database.
"""

import os
import json
import time
from typing import List, Dict, Optional, Any, Tuple
from datetime import datetime

import pandas as pd
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from pyspark.sql import SparkSession
import structlog
import ollama

from ..common.config import config
from ..common.lineage import lineage_tracker, LineageContext
from src.common.llm_client import get_embedding
from src.catalog.duckdb_catalog import create_catalog

VECTOR_DB = os.environ.get("VECTOR_DB", "chroma").lower()
EMBEDDING_DEVICE = os.environ.get("EMBEDDING_DEVICE", "auto").lower()
EMBEDDING_BACKEND = os.environ.get("EMBEDDING_BACKEND", "sentence_transformers").lower()
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "nomic-embed-text")

# ------------------------  Embedding reliability  ---------------------------

# Chunks embedded (and upserted) per batch.
EMBED_BATCH_SIZE = 64
# Tries per text before it counts as failed, and the first backoff in seconds
# (doubles after each failed try: 0.5 s, then 1 s).
EMBED_MAX_ATTEMPTS = 3
EMBED_RETRY_BACKOFF_S = float(os.getenv("EMBED_RETRY_BACKOFF_S", "0.5"))
# The run fails when more than this share of chunks cannot be embedded.
EMBED_MAX_FAILURE_RATE = float(os.getenv("EMBED_MAX_FAILURE_RATE", "0.10"))

# -------------------------  Chunking configuration  -------------------------

# Approximate token length for chunks; default 512 (roughly 350-380 words)
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
# Fraction (0-1) of tokens to overlap between consecutive chunks
CHUNK_OVERLAP = float(os.getenv("CHUNK_OVERLAP", "0.2"))

# Helper to split a large text into overlapping token chunks.  Uses simple
# whitespace split for token approximation – good enough for similarity
# search with sentence-transformer embeddings.


def chunk_text(text: str, max_tokens: int = CHUNK_SIZE, overlap: float = CHUNK_OVERLAP):
    """Yield overlapping chunks from *text* capped at *max_tokens* tokens each."""
    if not text:
        return []

    tokens = text.split()
    if not tokens:
        return []

    stride = max(1, int(max_tokens * (1 - overlap)))
    chunks = []
    for start in range(0, len(tokens), stride):
        chunk_tokens = tokens[start : start + max_tokens]
        if not chunk_tokens:
            break
        chunks.append(" ".join(chunk_tokens))
        if start + max_tokens >= len(tokens):
            break
    return chunks

# Device selection logic for embeddings
def get_device():
    if EMBEDDING_DEVICE == "cpu":
        return "cpu"
    elif EMBEDDING_DEVICE == "cuda" and torch.cuda.is_available():
        return "cuda"
    else:
        return "cuda" if torch.cuda.is_available() else "cpu"

# Example vector DB switch logic
def save_embeddings(embeddings, ids):
    if VECTOR_DB == "faiss":
        try:
            import faiss
            print("[INFO] Using FAISS for vector DB.")
            dim = embeddings.shape[1]
            index = faiss.IndexFlatL2(dim)
            index.add(embeddings.astype(np.float32))
            # Save index to disk (stub)
            faiss.write_index(index, "faiss.index")
        except ImportError:
            print("[ERROR] faiss not installed. Please install faiss-cpu for FAISS support.")
    else:
        try:
            print("[INFO] Using Chroma for vector DB.")
            # Existing Chroma logic here
        except ImportError:
            print("[ERROR] chromadb not installed. Please install chromadb for Chroma support.")

def _parse_scraped_at(values: pd.Series) -> pd.Series:
    """Parse scraped_at strings into UTC timestamps.

    The scraper writes datetime.isoformat(), which drops the microseconds when
    they are exactly zero. pandas 2 would infer the format from the first value
    and turn every value in the other shape into NaT, so ISO8601 is explicit.
    """
    if int(pd.__version__.split(".")[0]) >= 2:
        return pd.to_datetime(values, errors="coerce", utc=True, format="ISO8601")
    return pd.to_datetime(values, errors="coerce", utc=True)


def latest_per_url(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the newest row per url (by scraped_at), not an arbitrary one.

    Gold already holds one row per url; this protects the embedder from a Gold
    table written by an older run that kept every scrape.
    """
    if df.empty or "url" not in df.columns:
        return df
    if "scraped_at" in df.columns:
        df = df.assign(_scraped=_parse_scraped_at(df["scraped_at"])).sort_values(
            "_scraped", kind="stable", na_position="first"
        )
        df = df.drop(columns="_scraped")
    return df.drop_duplicates(subset=["url"], keep="last").reset_index(drop=True)


def _embed_with_retry(text, model=None, logger=None):
    """Embed one text, trying up to EMBED_MAX_ATTEMPTS times with a short backoff.

    Returns the vector, or None when every try failed. An empty text is not
    retried: it will never succeed.
    """
    last_error = None
    for attempt in range(1, EMBED_MAX_ATTEMPTS + 1):
        try:
            return get_embedding(text, model=model)
        except ValueError as e:
            last_error = e
            break
        except Exception as e:
            last_error = e
            if attempt < EMBED_MAX_ATTEMPTS:
                time.sleep(EMBED_RETRY_BACKOFF_S * (2 ** (attempt - 1)))
    if logger is not None:
        logger.error(f"Embedding failed for text: {text[:30]}...", error=str(last_error))
    return None


class EmbeddingGenerator:
    """Generate embeddings using SentenceTransformers or Ollama."""
    
    def __init__(self, model=None):
        self.model = model
        self.logger = structlog.get_logger(__name__)
        self.logger.info("Using llm_client.get_embedding for embeddings", model=self.model)

    def embed_texts(self, texts):
        """Embed each text; the result lines up with *texts*.

        A text that still fails after the retries has None in its place, so the
        caller can drop that chunk together with its id and metadata.
        """
        return [_embed_with_retry(text, model=self.model, logger=self.logger) for text in texts]


class ChromaVectorStore:
    """Chroma vector database client."""
    
    def __init__(self):
        self.config = config
        self.logger = structlog.get_logger(__name__)
        self.client = None
        self.collection = None
        
    def connect(self) -> None:
        """Connect to Chroma database."""
        if self.client is None:
            self.logger.info("Connecting to Chroma", 
                           host=self.config.chroma.host,
                           port=self.config.chroma.port)
            
            self.client = chromadb.HttpClient(
                host=self.config.chroma.host,
                port=self.config.chroma.port,
                settings=Settings(allow_reset=True)
            )
            
            # Get or create collection
            try:
                self.collection = self.client.get_collection(
                    name=self.config.chroma.collection_name
                )
                self.logger.info("Connected to existing collection", 
                               collection=self.config.chroma.collection_name)
            except Exception:
                self.collection = self.client.create_collection(
                    name=self.config.chroma.collection_name,
                    metadata={"description": "Document chunks for RAG"}
                )
                self.logger.info("Created new collection", 
                               collection=self.config.chroma.collection_name)
    
    def add_documents(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[Dict[str, Any]]
    ) -> None:
        """Add documents with embeddings to the collection."""
        self.connect()
        
        self.logger.info("Adding documents to Chroma", 
                        document_count=len(ids))
        
        # Add documents in batches to avoid memory issues
        batch_size = 100
        for i in range(0, len(ids), batch_size):
            batch_ids = ids[i:i + batch_size]
            batch_embeddings = embeddings[i:i + batch_size]
            batch_documents = documents[i:i + batch_size]
            batch_metadatas = metadatas[i:i + batch_size]
            
            self.collection.add(
                ids=batch_ids,
                embeddings=batch_embeddings,
                documents=batch_documents,
                metadatas=batch_metadatas
            )
            
            self.logger.debug("Added batch to Chroma", 
                            batch_start=i,
                            batch_size=len(batch_ids))
        
        self.logger.info("Successfully added all documents to Chroma")
    
    def replace_page(
        self,
        url: str,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[Dict[str, Any]],
        batch_size: int = 100,
    ) -> int:
        """Replace every chunk of one page.

        Deletes whatever the collection holds for *url* and upserts the new
        chunks, so a page that shrank leaves no stale chunk behind and a rerun
        with the same content leaves the count unchanged. Errors propagate.
        """
        self.connect()
        self.collection.delete(where={"url": url})
        for i in range(0, len(ids), batch_size):
            self.collection.upsert(
                ids=ids[i:i + batch_size],
                embeddings=embeddings[i:i + batch_size],
                documents=documents[i:i + batch_size],
                metadatas=metadatas[i:i + batch_size],
            )
        return len(ids)

    def delete_page(self, url: str) -> None:
        """Remove every chunk stored for one page."""
        self.connect()
        self.collection.delete(where={"url": url})

    def query_similar(
        self,
        query_embedding: List[float],
        n_results: int = 5,
        where: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Query for similar documents."""
        self.connect()
        
        # Log the incoming query request (size of embedding only to avoid dumping full vector)
        self.logger.info("Chroma similarity search", 
                        embedding_dim=len(query_embedding), 
                        n_results=n_results, 
                        where_filter=bool(where))

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where
        )

        # Summarise the response for observability
        returned = len(results.get("ids", [[]])[0])
        top_distance = None
        if returned and results.get("distances") and results["distances"][0]:
            try:
                distance_vals = []
                for d in results["distances"][0]:
                    if d is not None:
                        try:
                            # Handle different types that ChromaDB might return
                            if isinstance(d, str):
                                distance_vals.append(float(d))
                            elif hasattr(d, '__float__'):
                                distance_vals.append(float(d))
                            else:
                                distance_vals.append(float(str(d)))
                        except (TypeError, ValueError) as item_err:
                            self.logger.warning("Unable to convert individual distance value",
                                              value=str(d),
                                              type=type(d).__name__,
                                              error=str(item_err))
                            continue
                if distance_vals:
                    top_distance = min(distance_vals)
            except (TypeError, ValueError) as conv_err:
                self.logger.warning("Unable to parse distance values from Chroma", error=str(conv_err))

        self.logger.info("Chroma similarity search complete", 
                        returned=returned, 
                        top_distance=top_distance)

        # Optional verbose debug of first few ids and scores
        import logging
        debug_enabled = logging.getLogger(__name__).isEnabledFor(logging.DEBUG)
        if debug_enabled and returned:
            preview = []
            for idx, doc_id in enumerate(results.get("ids", [[]])[0][:5]):
                distance = results.get("distances", [[]])[0][idx] if results.get("distances") else None
                preview.append({"id": doc_id, "distance": float(distance) if distance is not None else None})
            self.logger.debug("Chroma top results", preview=preview)

        return results
    
    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the collection."""
        self.connect()
        
        count = self.collection.count()
        return {
            "name": self.config.chroma.collection_name,
            "count": count,
            "metadata": self.collection.metadata
        }
    
    def reset_collection(self) -> None:
        """Reset the collection (delete all documents)."""
        self.connect()
        
        self.logger.warning("Resetting collection", 
                          collection=self.config.chroma.collection_name)
        
        self.client.delete_collection(self.config.chroma.collection_name)
        self.collection = self.client.create_collection(
            name=self.config.chroma.collection_name,
            metadata={"description": "Document chunks for RAG"}
        )


class EmbeddingPipeline:
    """Complete embedding pipeline from Gold data to Chroma."""
    
    def __init__(self):
        self.config = config
        self.logger = structlog.get_logger(__name__)
        self.embedding_generator = EmbeddingGenerator()
        self.vector_store = ChromaVectorStore()
        
    def load_gold_data(self) -> pd.DataFrame:
        """Load Gold layer data from DuckDB catalog."""
        # Persist DuckDB catalog to disk
        catalog_db_path = "data/catalog.duckdb"
        catalog = create_catalog(database_path=catalog_db_path)
        gold_path = f"s3a://{self.config.minio.bucket_name}/gold/data"
        # Register the table if not already registered
        if not any(t['name'] == 'gold_table' for t in catalog.list_tables('gold')):
            catalog.register_delta_table("gold_table", gold_path, schema="gold")
        df = catalog.query("SELECT * FROM gold.gold_table")
        self.logger.info("Loaded Gold data via DuckDB for embedding", records=len(df), columns=list(df.columns))
        return df
    
    def process_embeddings(self, reset_collection: bool = False) -> Dict[str, Any]:
        """Embed the newest scrape of every page and load it into Chroma.

        Works page by page: chunk, embed in batches, then replace that page's
        chunks in the collection. Memory stays at one page of chunks and vectors,
        and a rerun does not change the collection count. A chunk that cannot be
        embedded (3 tries) is dropped; the run raises when more than
        EMBED_MAX_FAILURE_RATE of all chunks fail, and on any Chroma error.
        """
        with LineageContext(
            job_name="embedding_generation",
            tracker=lineage_tracker,
            source_code_location="src/embeddings/embedder.py"
        ) as lineage_ctx:
            
            self.logger.info("Starting embedding pipeline", reset_collection=reset_collection)
            
            # Reset collection if requested
            if reset_collection:
                self.vector_store.reset_collection()
            
            # Load Gold data, newest scrape per URL
            gold_df = latest_per_url(self.load_gold_data())
            
            if gold_df.empty:
                self.logger.warning("No Gold data found for embedding generation")
                return {"status": "no_data", "embeddings_generated": 0}
            
            # Count chunks first (text splitting only, nothing is kept) so the
            # failure rate has a fixed denominator and a dead embedding backend
            # fails the run early instead of after every chunk has retried.
            total_chunks = sum(len(chunk_text(str(content))) for content in gold_df["content"])
            max_failures = int(EMBED_MAX_FAILURE_RATE * total_chunks)
            self.logger.info("Prepared pages for embedding", pages=len(gold_df), total_chunks=total_chunks)
            
            embedded = 0
            failed = 0
            embedding_dimension = 0
            
            for _, row in gold_df.iterrows():
                page_url = str(row["url"])
                page_title = str(row["title"])
                chunks = chunk_text(str(row["content"]))
                
                if not chunks:
                    # The page is empty now: nothing of it may stay in the collection.
                    self.vector_store.delete_page(page_url)
                    continue
                
                page_ids: List[str] = []
                page_texts: List[str] = []
                page_vectors: List[List[float]] = []
                page_metadatas: List[Dict[str, Any]] = []
                
                for b_start in range(0, len(chunks), EMBED_BATCH_SIZE):
                    batch = chunks[b_start : b_start + EMBED_BATCH_SIZE]
                    vectors = self.embedding_generator.embed_texts(batch)
                    for offset, (chunk, vector) in enumerate(zip(batch, vectors)):
                        if vector is None or len(vector) == 0:
                            failed += 1
                            continue
                        i = b_start + offset
                        page_ids.append(f"{page_url}#chunk{i}")
                        page_texts.append(chunk)
                        page_vectors.append(list(vector))
                        page_metadatas.append({
                            "url": page_url,
                            "title": page_title,
                            "scraped_at": str(row["scraped_at"]),
                            "source": str(row["source"]),
                            "content_length": len(chunk),
                            "chunk_index": i,
                            "total_chunks": len(chunks),
                        })
                    if failed > max_failures:
                        raise RuntimeError(
                            f"Embedding failed for {failed} of {total_chunks} chunks "
                            f"(limit {EMBED_MAX_FAILURE_RATE:.0%}); aborting before the collection is left half-updated"
                        )
                
                if not page_ids:
                    # Every chunk failed (within the limit): keep what Chroma holds for this page.
                    self.logger.warning("No chunk of this page could be embedded; keeping its stored chunks", url=page_url)
                    continue
                
                self.vector_store.replace_page(
                    page_url, page_ids, page_vectors, page_texts, page_metadatas
                )
                embedded += len(page_ids)
                embedding_dimension = embedding_dimension or len(page_vectors[0])
            
            if embedded == 0:
                self.logger.error("No embeddings generated after chunking.", failed_chunks=failed)
                return {"status": "no_data", "embeddings_generated": 0, "failed_chunks": failed}
            
            # Get collection info
            collection_info = self.vector_store.get_collection_info()
            
            # Add output to lineage
            output_dataset = lineage_tracker.create_output_dataset(
                name="vector_embeddings",
                namespace="chroma://documents",
                stats={
                    "embeddings_generated": embedded,
                    "embedding_dimension": embedding_dimension,
                    "collection_total_count": collection_info["count"]
                }
            )
            lineage_ctx.add_output(output_dataset)
            
            result = {
                "status": "success",
                "pages": len(gold_df),
                "embeddings_generated": embedded,
                "failed_chunks": failed,
                "embedding_dimension": embedding_dimension,
                "collection_info": collection_info
            }
            
            self.logger.info("Embedding pipeline completed", **result)
            return result
    
    def query_embeddings(self, query_text: str, n_results: int = 5) -> Dict[str, Any]:
        """Query embeddings for similar documents."""
        self.logger.info("Querying embeddings", query=query_text[:100], n_results=n_results)
        
        # Generate query embedding
        query_embedding = self.embedding_generator.embed_texts([query_text])[0]
        if query_embedding is None:
            raise RuntimeError("Could not embed the query text")
        
        # Query Chroma
        results = self.vector_store.query_similar(
            query_embedding=query_embedding,
            n_results=n_results
        )
        
        return results
    
    def cleanup(self) -> None:
        """Cleanup resources."""
        pass

    # ------------------------------------------------------------------
    # Back-compat helpers for legacy tests (generate_embeddings / store)
    # ------------------------------------------------------------------

    def generate_embeddings(self, texts):  # noqa: D401 – simple wrapper
        """Legacy alias – use embedding_generator.embed_texts internally."""
        return self.embedding_generator.embed_texts(texts)

    def store_embeddings(self, documents, embeddings):  # noqa: D401
        """Legacy alias – persist provided embeddings to vector store.

        This simplified implementation uses sequential IDs and empty
        metadata so older unit-tests that only assert the call succeeds
        continue to pass.  Production code should rely on process_embeddings.
        """
        if len(documents) != len(embeddings):
            raise ValueError("Documents and embeddings length mismatch")

        ids = [f"legacy_{i}" for i in range(len(documents))]
        metadatas = [{} for _ in range(len(documents))]
        self.vector_store.add_documents(ids, embeddings, documents, metadatas)
        return True


def main():
    """Main entry point for running the embedding pipeline."""
    from ..common.config import setup_logging
    
    setup_logging(config.log_level, config.log_format)
    
    pipeline = EmbeddingPipeline()
    
    try:
        # Process embeddings
        result = pipeline.process_embeddings(reset_collection=True)
        print(f"Embedding Pipeline Results: {json.dumps(result, indent=2)}")
        
        # Test query
        if result["status"] == "success":
            query_result = pipeline.query_embeddings("What is Python?", n_results=3)
            print(f"Query Results: {json.dumps(query_result, indent=2, default=str)}")
    
    finally:
        pipeline.cleanup()


if __name__ == "__main__":
    main()

def embed_texts(texts, model=None):
    """
    Generate embeddings for a list of texts using LiteLLM client.
    Each text is retried; one that still fails has None in its place.
    """
    import logging
    logger = logging.getLogger(__name__)
    embeddings = []
    for text in texts:
        emb = _embed_with_retry(text, model=model)
        if emb is None:
            logger.error(f"Embedding failed for text: {text[:30]}...")
        embeddings.append(emb)
    return embeddings
