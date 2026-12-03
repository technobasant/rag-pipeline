# Data-Scrape-to-RAG Lakehouse

An end-to-end, locally runnable scrape-to-RAG lakehouse. It scrapes a public documentation site into MinIO, refines the pages through Bronze, Silver and Gold layers with Spark, catalogs them in DuckDB, embeds the Gold chunks into Chroma, and answers questions through a FastAPI RAG API backed by a local Ollama model, called through the Ollama Python client (LiteLLM is optional and not installed in the images). Airflow orchestrates the pipeline, OpenLineage events feed a Marquez lineage graph, and Prometheus and Grafana provide observability.

## 🏗️ Architecture

![Architecture Diagram](architecture.png)

## Tech Stack

- **Orchestration:** Apache Airflow 2.8 (`scrape_etl_embed_dag`: scrape → bronze → silver → gold → embed)
- **Scraping:** requests + BeautifulSoup with robots.txt checks; optional Playwright engine for JavaScript-rendered pages (`SCRAPER_ENGINE`)
- **Object storage:** MinIO (S3-compatible), `datalake` bucket with `raw/`, `bronze/`, `silver/` and `gold/` prefixes
- **Transforms:** Apache Spark 3.5 (PySpark) writing Parquet for each layer. The ETL's `SparkSession` runs in local mode inside the Airflow container: the compose file's `spark-master` and `spark-worker` services are opt-in (`docker compose --profile spark-cluster up -d`) and the pipeline does not connect to them, so the default stack does not start them
- **Catalog:** DuckDB views over the lake layers (`data/catalog.duckdb`, created on the first run)
- **Embeddings and vector store:** `all-MiniLM-L6-v2` embeddings served by Ollama, stored in Chroma
- **LLM and API:** FastAPI (`/ask`, `/ask/stream`, `/search`, `/health`, `/metrics`, `/chat` web UI) calling Ollama (`qwen3:0.6b` by default) through `src/common/llm_client.py`. The images do not install LiteLLM (it is in neither requirements file), so every embedding and completion goes through the Ollama Python client; LiteLLM is an optional add-on (see "LLM Integration" below)
- **Lineage:** OpenLineage events, Marquez API and Marquez Web UI
- **Observability:** Prometheus metrics, provisioned Grafana dashboards, structlog JSON logs
- **Tooling:** Docker Compose, Make, pytest

## 🚀 Quick Start

```bash
make setup
make jars
make up
make run_all

# Ask the RAG API a question
curl "http://localhost:8001/ask?question=What%20is%20Python%3F"
```

MinIO no longer publishes container images, so the first `make up` builds the pinned MinIO server and `mc` releases from their upstream git tags with [`docker/minio/Dockerfile`](docker/minio/Dockerfile). That compiles two Go programs (a few minutes, needs access to github.com and the Go module proxy); later runs reuse the images.

`make run_all` first waits (up to 15 minutes) until every service with a healthcheck is healthy and Ollama has pulled its two models (about 570 MB on the first run), then runs the scrape, ETL and embedding steps directly in the Airflow scheduler container. To run the same steps as an Airflow DAG instead, open the Airflow UI, unpause `scrape_etl_embed_dag` (DAGs start paused) and trigger it. `make demo` does that for you: it starts from a clean stack, waits on the same healthchecks, then unpauses and triggers the DAG through the Airflow REST API.

Every published port binds to 127.0.0.1, because the services run with local development credentials (`RAG_BIND=0.0.0.0` publishes them on all interfaces). If a host port is already taken, move it for the whole session; the container side stays the same:

```bash
export AIRFLOW_HOST_PORT=18080   # and OLLAMA_HOST_PORT, MINIO_API_HOST_PORT, API_HOST_PORT, ...
make up
```

## 📋 Prerequisites

- Docker & Docker Compose
- Make
- 4GB+ RAM available for containers
- Internet connection for scraping
- Spark/Hadoop S3 JARs via `make jars` before ETL (not committed because of their size; details in [JARS_README.md](JARS_README.md))

## 🛠️ Development

### Available Commands

```bash
make help          # Show all available commands
make setup         # Initialize environment
make build         # Build Docker images
make up            # Start all services
make down          # Stop services
make clean         # Remove this project's containers, volumes and local data (no system-wide prune)
make test          # Run test suite
make demo          # clean + up, wait for healthchecks, then unpause and trigger scrape_etl_embed_dag
```

### Service Endpoints

The credentials below are local development defaults. Change them before exposing any service beyond your own machine.

- **Airflow UI**: <http://localhost:8080> (airflow/airflow, local development default)
- **MinIO Console**: <http://localhost:9001> (minioadmin/minioadmin, local development default)
- **RAG API**: <http://localhost:8001/docs>
- **Chroma DB**: <http://localhost:8000>
- **Spark Master UI**: <http://localhost:8081> (only with `--profile spark-cluster`, see Transforms above)
- **Marquez Web UI**: <http://localhost:3001>

## 📊 Pipeline Overview

1. **Scrape**: Web scraper fetches pages from docs.python.org and saves raw HTML, text and metadata to MinIO
2. **Bronze**: Raw text and metadata joined and stored as Parquet
3. **Silver**: Cleaned and normalized text data
4. **Gold**: Cleaned page text, one row per page. It is not chunked here
5. **Embed**: The embedder splits the Gold text into chunks (`chunk_text`), generates `all-MiniLM-L6-v2` vectors with Ollama and loads them into Chroma
6. **RAG**: Query interface with local LLM via Ollama

### `/ask`

`GET /ask?question=...&top_k=3`

- `question` is required, 1 to 2000 characters. An empty, blank or longer question gets a 422.
- `top_k` is optional, 1 to 20, default 3. A value outside that range gets a 422.
- Every 200 response has `answer`, `sources`, `query`, `response_time` and `timestamp`, plus `grounded`: `true` when the answer used retrieved sources, `false` when retrieval worked but found nothing relevant (the model still answers, without context).
- If retrieval fails (the embedding service or Chroma is unreachable) or the language model fails, the API returns 503 with a short message and no internal error text. It no longer answers 200 with an error field.
- `/search`, `/collection/info` and `/ask/stream` do their blocking work off the event loop, so `/health` keeps answering while a query or a model call is running.

## 🔧 Configuration

The containers read `.env.docker`, which `make setup` creates from the tracked `.env.docker.example` template. `.env.docker` is git-ignored, so edit it freely. `.env` (from `.env.example`) is a variant with `localhost` hosts for running modules outside Docker. All credentials in the templates are local development defaults, and the Airflow Fernet key and webserver secret key must be set for any real deployment.

- `SCRAPE_BASE_URL`: Target website to scrape
- `SCRAPE_MAX_PAGES`: Read into the config but has no effect: the scraper fetches only the configured `urls.start_urls` and does not follow links
- `OLLAMA_MODEL`: LLM model for RAG responses (default pulled automatically in `ollama-entrypoint.sh`)
- `LITELLM_EMBED_MODEL`: Embedding model served by Ollama (default `mahonzhan/all-MiniLM-L6-v2`, also pulled in `ollama-entrypoint.sh`)

## 📁 Project Structure

```md
├── airflow/dags/           # Airflow DAG definitions
├── src/
│   ├── common/            # Shared utilities
│   ├── scraper/           # Web scraping logic
│   ├── etl/               # Data transformation
│   ├── catalog/           # DuckDB catalog over the lake layers
│   ├── embeddings/        # Vector generation
│   └── api/               # FastAPI RAG service
├── sample_config/         # Scraping configuration
├── tests/                 # Test suite
├── data/                  # Data storage (mounted volumes)
└── lineage/               # OpenLineage events
```

## 🧪 Testing

```bash
# Run all tests
make test

# Test individual components
docker compose exec airflow-scheduler python -m pytest tests/test_scraper.py -v
```

`make test` runs the unit-suite dependencies in a throwaway [uv](https://docs.astral.sh/uv/) environment when `uv` is installed, and with `python3` otherwise (install `pytest` and the packages in `.github/workflows/ci.yml` first in that case). Point it at your own interpreter with `make test PYTHON=.venv/bin/python`.

## 📈 Monitoring

- **Airflow UI**: Monitor DAG execution and logs
- **MinIO Console**: Browse data lake contents  
- **API Metrics**: `/metrics` endpoint for Prometheus
- **Lineage**: OpenLineage events in `/lineage` directory
- **Prometheus**: <http://localhost:9090> - Metrics collection
- **Grafana**: <http://localhost:3000> (admin/admin, local development default) - Dashboard visualization

### Grafana Dashboards

The project includes pre-configured Grafana dashboards:

- **Data Pipeline Overview**: Complete pipeline monitoring including scraping, ETL, embeddings, and API metrics
- **Service Health**: Real-time status of all services

To export/import dashboards:

```bash
# Export all dashboards
python monitoring/dashboard_manager.py export --all

# Import a dashboard
python monitoring/dashboard_manager.py import monitoring/grafana/dashboards/data-pipeline-overview.json
```

## 🎥 Walkthrough

The pipeline end to end, in the order to run it:

1. `docker compose up` - Starting all services
2. Trigger Airflow DAG - Running the data pipeline
3. Show MinIO buckets and Delta tables - Data lake exploration
4. Call `/ask` endpoint - Testing the RAG API

## 🔍 Troubleshooting

### Common Issues

**Services not starting:**

```bash
make down && make clean && make up
```

**Out of memory:**

- Trim `urls.start_urls` in `sample_config/site.yaml` (`SCRAPE_MAX_PAGES` has no effect, the scraper does not follow links)
- Increase Docker memory limit

**Scraping blocked:**

- Check `robots.txt` compliance
- Adjust `SCRAPE_DELAY_SECONDS`

### Logs

```bash
# View all service logs
make logs

# Specific service logs
docker compose logs -f airflow-scheduler
docker compose logs -f rag-api
```

## 🚧 Implemented Nice-to-Have Features

- [x] JavaScript rendering with Playwright (configurable via `SCRAPER_ENGINE`)
- [x] Configurable site URL via environment variable (`SCRAPE_BASE_URL`)
- [x] S3 storage support (switch via `STORAGE_BACKEND`)
- [x] GPU-accelerated embeddings (auto-detected, set `EMBEDDING_DEVICE=cuda`)
- [x] Streaming API responses (`/ask/stream` endpoint)
- [x] pytest-airflow DAG tests
- [x] Marquez integration for lineage visualization (enable via `MARQUEZ_ENABLED`)
- [x] Grafana dashboards for monitoring

## 🔄 Linting and Tests

```bash
# Install development dependencies
pip install ruff black isort mypy pytest pytest-cov

# Run linting
ruff check src/ tests/
black --check src/ tests/
isort --check-only src/ tests/

# Run tests
pytest tests/ -v --cov=src
```

## Use this in your system

### The problem

Getting scraped documentation into a RAG API through a layered lake (Bronze, Silver, Gold), with each step's lineage recorded as OpenLineage events and the pipeline and the API observable in Prometheus and Grafana.

### What to copy

| File | What it does | What to change for your system |
|---|---|---|
| [`sample_config/site.yaml`](sample_config/site.yaml) | The scrape contract: the request headers, the start, follow and ignore URL patterns, the extraction selectors and the `skip_if_contains` quality rule. robots.txt is always honoured. The scraper fetches only the configured `urls.start_urls`: it does not follow links, so `max_depth` and `SCRAPE_MAX_PAGES` have no effect | `urls.start_urls` and the patterns, the selectors for your site's layout. Set the delay and user agent with `SCRAPE_DELAY_SECONDS` and `SCRAPE_USER_AGENT`; `SCRAPE_BASE_URL` is read into the config, but the scraper starts from `urls.start_urls` |
| [`src/scraper/scraper.py`](src/scraper/scraper.py) | `RobotChecker` and `WebScraper`: robots.txt check before every fetch, URL normalisation, content extraction driven by the config | The config path; the extraction if your pages are not server-rendered (see `src/scraper/playwright_scraper.py`) |
| [`src/etl/bronze_silver_gold.py`](src/etl/bronze_silver_gold.py) | The three layers in PySpark: Bronze joins raw text and metadata, Silver cleans and normalises, Gold keeps the cleaned text per page (chunking happens later, in the embedder) | Paths, schemas and the cleaning rules |
| [`src/embeddings/embedder.py`](src/embeddings/embedder.py) | `chunk_text` (size and overlap), `EmbeddingGenerator` and `ChromaVectorStore` | Chunk size and overlap, the embedding model, the collection |
| [`src/common/llm_client.py`](src/common/llm_client.py) | One client for embeddings and completions: LiteLLM when installed, the Ollama Python client otherwise | The provider variables under "LLM Integration (LiteLLM)" |
| [`src/common/lineage.py`](src/common/lineage.py) | `LineageTracker`: OpenLineage events with dataset helpers for MinIO, Spark and Chroma, sent to Marquez | The namespace and the Marquez URL |
| [`airflow/dags/scrape_etl_embed_dag.py`](airflow/dags/scrape_etl_embed_dag.py) | `scrape_etl_embed_dag`: scrape, Bronze, Silver, Gold, embed, then `validate_pipeline_completion` | The callables, the schedule and the retry settings |
| [`src/api/main.py`](src/api/main.py) | Take `create_rag_prompt`, `distance_to_similarity` and the `/similarity/validate` endpoint, which reports hit counts per similarity threshold for a query | The prompt, and the thresholds in the request |
| [`tests/test_similarity_search_validation.py`](tests/test_similarity_search_validation.py) | A script (`python tests/test_similarity_search_validation.py`) that queries a running API on localhost:8001 and prints, per query, the context-usage rate and the average relevant-document count across five similarity thresholds, including a query that should not match the knowledge base. It asserts nothing, exits non-zero only when the health check fails, and pytest collects no tests from it | `API_BASE_URL` and `TEST_QUERIES` |
| [`monitoring/prometheus.yml`](monitoring/prometheus.yml), [`monitoring/grafana/dashboards/rag-observability.json`](monitoring/grafana/dashboards/rag-observability.json) | Prometheus scrape config and the RAG dashboard, provisioned from files | Targets and the metric names your API exports |

### What this does not cover

The README lists what is not built yet under Future Enhancements: advanced RAG with reranking and hybrid search, real-time streaming data ingestion, distributed Spark processing on Kubernetes, and Helm charts for production deployment. The credentials in the templates are local development defaults, and the Airflow Fernet key and webserver secret key must be set for any real deployment ([Configuration](#-configuration)).

## 🚀 Future Enhancements

- [ ] Kubernetes Helm charts for production deployment
- [ ] Advanced RAG with reranking and hybrid search
- [ ] Real-time streaming data ingestion
- [ ] Multi-language support for scraping
- [ ] Distributed Spark processing on Kubernetes
- [ ] MLflow integration for model versioning

## 📄 License

Licensed under the [Apache License 2.0](LICENSE). Copyright 2025 Basant Bhattarai.

## 🤝 Contributing

1. Fork the repository
2. Create feature branch
3. Add tests for new functionality
4. Submit pull request

## LLM Integration (LiteLLM)

`src/common/llm_client.py` is the one client for both embeddings and text generation (completions). It uses [LiteLLM](https://github.com/BerriAI/litellm) when `litellm` is importable and the Ollama Python client otherwise. The images do not install `litellm`, so what runs is the Ollama Python client against the Ollama service in the compose file. On container start the entrypoint script pulls the required models, so the API is ready on first request. To use another provider, install `litellm` and set the variables below. The API's Prometheus labels report the configured `LITELLM_MODEL` (with any `ollama/` prefix removed).

### Example configuration for Ollama (local)

```text
LITELLM_API_BASE=http://localhost:11434
LITELLM_MODEL=qwen3:0.6b
LITELLM_EMBED_MODEL=mahonzhan/all-MiniLM-L6-v2
# LITELLM_API_KEY=  # Only needed for remote providers
```

- The embedding pipeline and RAG API both go through `src/common/llm_client.py` for all LLM operations.
- LiteLLM is optional: it is not in `requirements.txt`, and without it the client falls back to the Ollama Python client. Install `litellm` to use other providers.
- To switch providers, just change the environment variables.

See `sample_config/site.yaml` for a sample config.
