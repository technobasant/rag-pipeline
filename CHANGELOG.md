# Changelog

## 0.1.0 — 2026-12-03

First tagged release. A fresh clone now runs end to end: `make demo` (or `make setup jars up run_all`) scrapes the
configured docs.python.org pages, writes Bronze, Silver and Gold Parquet to MinIO, embeds the Gold
text into Chroma and answers `/ask` with sources. Checked on an arm64 host: the DAG ran green, the
collection held 104 chunks, a second run left it at 104, and it still held 104 after a restart.

Pipeline

- Bronze keeps the whole page; Gold has one row per URL. The embedder chunks Gold text itself.
- Embeddings are idempotent per URL: the embedder deletes what the collection holds for a URL and
  upserts the new chunks, so a rerun replaces a page instead of adding duplicates.
- The Airflow image pins DuckDB 1.5.6 and installs and loads `httpfs` at build time. DuckDB 0.9.2
  downloaded it at run time from a URL that now answers 404 on arm64, so every Silver and Gold read
  failed there. The catalog loads `httpfs` before the `s3_*` settings and a failed load raises.
- Ollama calls have a timeout (`LLM_TIMEOUT_S`, default 120 s); the DAG's health check has a 5 s
  timeout per service and tasks a 30-minute execution timeout.

API

- `/ask` validates before retrieval: `question` 1 to 2000 characters, `top_k` 1 to 20; anything
  else is a 422. Every 200 carries `grounded`, true when the answer used retrieved sources.
- A vector-store or model outage, or an empty completion, answers 503 with a short message and no
  internal error text, instead of a 200 with an error field.
- Blocking work in `/search`, `/collection/info` and `/ask/stream` runs off the event loop, so
  `/health` keeps answering during a query. `/health` falls back to Chroma's v2 heartbeat.

Images and start-up

- Every image has a fixed version tag. `bitnami/spark` is gone from Docker Hub, so Spark uses the official
  `apache/spark:3.5.5` image; `minio/minio` and `minio/mc` are gone too, so both are built from
  their upstream release tags. Ollama is pinned to 0.40.19 (`latest` dropped curl, so the model pull
  loop never ended).
- Healthchecks use a tool each image has. `make run_all` and `make demo` wait on them and on an Ollama
  marker written once both models are pulled, instead of sleeping; `make demo` unpauses and
  triggers the DAG.
- `minio-setup` retries, creates the bucket only if missing and leaves it private.
- Published ports bind to 127.0.0.1 and can be moved. The Spark master and worker are opt-in
  (`--profile spark-cluster`): the ETL's Spark session runs in local mode inside Airflow.
- The S3 JARs are a `make jars` step with a clear error when they are missing; nothing downloads
  them inside a container. `make clean` no longer prunes Docker system-wide.

Tests and CI

- New suites for the DAG import, the embedder pipeline, the LLM client timeouts, the `/ask` and
  `/health` contract (24 tests) and the ETL layers on a real local Spark.
- CI runs ruff, the unit suite, the DAG import, the ETL on real Spark, `docker compose config`, and
  builds the Airflow image and loads `httpfs` with `--network none`.
