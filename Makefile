.PHONY: help setup jars build up down clean logs scrape etl embed serve run_all test test-unit test-integration test-coverage test-report test-scraper test-etl test-embeddings test-api test-dag demo

# Hosts often have python3 but no `python`. Unless PYTHON is set, tests run in
# a throwaway uv environment holding only the unit-suite dependencies (the set
# CI uses) when uv is installed, and with python3 otherwise, which then needs
# those packages already. Use your own interpreter with:
#   make test PYTHON=.venv/bin/python
UNIT_TEST_DEPS := pytest pytest-mock pandas pyyaml requests fastapi httpx structlog prometheus-client python-dotenv beautifulsoup4 minio
ifeq ($(origin PYTHON),undefined)
PYTHON := python3
ifneq ($(shell command -v uv 2>/dev/null),)
TEST_PYTHON ?= uv run --no-project --python 3.12 $(addprefix --with ,$(UNIT_TEST_DEPS)) python
endif
endif
TEST_PYTHON ?= $(PYTHON)

# Default target
help:
	@echo "Data-Scrape-to-RAG Lakehouse - Development Commands"
	@echo ""
	@echo "Setup Commands:"
	@echo "  setup     - Create local env files (.env.docker, env.docker, .env) from their .example templates"
	@echo "  jars      - Download Spark/Hadoop S3 JARs into jars/ (required before ETL)"
	@echo "  build     - Build all Docker images"
	@echo "  up        - Start all services with docker compose"
	@echo "  down      - Stop all services"
	@echo "  clean     - Clean up data, logs, and Docker volumes"
	@echo ""
	@echo "Pipeline Commands:"
	@echo "  scrape    - Run web scraper only"
	@echo "  etl       - Run ETL pipeline (bronze → silver → gold)"
	@echo "  embed     - Generate embeddings and load to Chroma"
	@echo "  serve     - Start RAG API server"
	@echo "  run_all   - Execute full pipeline end-to-end"
	@echo ""
	@echo "Testing Commands:"
	@echo "  test           - Run all tests"
	@echo "  test-unit      - Run unit tests only"
	@echo "  test-integration - Run integration tests only"
	@echo "  test-coverage  - Run tests with coverage report"
	@echo "  test-report    - Generate comprehensive test report"
	@echo "  test-scraper   - Run scraper module tests"
	@echo "  test-etl       - Run ETL pipeline tests"
	@echo "  test-embeddings - Run embeddings module tests"
	@echo "  test-api       - Run API tests"
	@echo "  test-dag       - Run Airflow DAG tests"
	@echo ""
	@echo "Development Commands:"
	@echo "  demo      - Quick demo setup and execution"
	@echo "  logs      - Show logs from all services"

# Setup and initialization
# Local env files are git-ignored. Each one is created from its tracked
# <name>.example template when missing; existing files are never overwritten.
ENV_FILES := .env.docker env.docker .env

$(ENV_FILES):
	@cp $@.example $@
	@echo "Created $@ from $@.example"

setup: $(ENV_FILES)
	@echo "Environment setup complete!"
	@echo "Download ETL JARs with: make jars"

jars:
	./scripts/fetch-jars.sh

# Docker operations
build: .env.docker
	@echo "Building Docker images..."
	docker compose build

up: .env.docker
	@echo "Starting all services..."
	docker compose up -d
	@echo "Services started. Access points (credentials are local development defaults):"
	@echo "  - Airflow UI: http://localhost:8080 (airflow/airflow)"
	@echo "  - MinIO Console: http://localhost:9001 (minioadmin/minioadmin)"
	@echo "  - RAG API: http://localhost:8001/docs"
	@echo "  - Chroma: http://localhost:8000"

down: .env.docker
	@echo "Stopping all services..."
	docker compose --profile spark-cluster down

# Removes this project's containers, networks and volumes only. It does not
# prune Docker system-wide: other projects' stopped containers and images stay.
# The spark-cluster profile is named so its containers go too if it was started.
clean: .env.docker
	@echo "Cleaning up data, logs, and this project's Docker volumes..."
	docker compose --profile spark-cluster down -v --remove-orphans
	rm -rf data/raw/* data/bronze/* data/silver/* data/gold/* lineage/*
	@echo "Cleanup complete!"

logs: .env.docker
	@echo "Showing logs from all services..."
	docker compose logs -f

# Pipeline execution
scrape: .env.docker
	@echo "Running web scraper..."
	docker compose exec airflow-scheduler python -m src.scraper.scraper

etl: .env.docker jars
	@echo "Running ETL pipeline..."
	docker compose exec airflow-scheduler python -m src.etl.bronze_silver_gold

embed: .env.docker
	@echo "Generating embeddings..."
	docker compose exec airflow-scheduler python -m src.embeddings.embedder

serve:
	@echo "Starting RAG API server..."
	@echo "API will be available at http://localhost:8001"
	@echo "API documentation at http://localhost:8001/docs"

run_all: up jars
	@echo "Executing full pipeline..."
	@echo "Waiting for services (healthchecks, Ollama models)..."
	@./scripts/wait-ready.sh
	@echo "Step 1: Scraping data..."
	@$(MAKE) scrape
	@echo "Step 2: Running ETL..."
	@$(MAKE) etl
	@echo "Step 3: Generating embeddings..."
	@$(MAKE) embed
	@echo "Step 4: RAG API is ready!"
	@echo "Pipeline complete! Test with: curl 'http://localhost:8001/ask?question=What is Python?'"

# Testing
test:
	@echo "Running all tests..."
	$(TEST_PYTHON) scripts/run_tests.py all -v

test-unit:
	@echo "Running unit tests..."
	$(TEST_PYTHON) scripts/run_tests.py unit -v

test-integration:
	@echo "Running integration tests..."
	$(TEST_PYTHON) scripts/run_tests.py integration -v

test-coverage:
	@echo "Running tests with coverage..."
	$(TEST_PYTHON) scripts/run_tests.py unit -v -c

test-report:
	@echo "Generating comprehensive test report..."
	$(TEST_PYTHON) scripts/run_tests.py report

test-scraper:
	@echo "Running scraper module tests..."
	$(TEST_PYTHON) scripts/run_tests.py scraper -v

test-etl:
	@echo "Running ETL pipeline tests..."
	$(TEST_PYTHON) scripts/run_tests.py etl -v

test-embeddings:
	@echo "Running embeddings module tests..."
	$(TEST_PYTHON) scripts/run_tests.py embeddings -v

test-api:
	@echo "Running API tests..."
	$(TEST_PYTHON) scripts/run_tests.py api -v

test-dag:
	@echo "Running Airflow DAG tests..."
	$(TEST_PYTHON) scripts/run_tests.py dag -v

# Testing in Docker (alternative approach)
test-docker: .env.docker
	@echo "Running tests in Docker container..."
	docker compose exec airflow-scheduler python -m pytest tests/ -v

test-docker-coverage: .env.docker
	@echo "Running tests with coverage in Docker..."
	docker compose exec airflow-scheduler python -m pytest tests/ -v --cov=src --cov-report=html --cov-report=term-missing

# Demo workflow: a clean start, then the pipeline as an Airflow DAG run.
# Waits on healthchecks (not a fixed sleep), unpauses the DAG (DAGs start
# paused) and fails loudly if either API call is refused.
AIRFLOW_HOST_PORT ?= 8080
export AIRFLOW_HOST_PORT
AIRFLOW_API := http://localhost:$(AIRFLOW_HOST_PORT)/api/v1
AIRFLOW_AUTH := airflow:airflow
DEMO_DAG := scrape_etl_embed_dag

demo: clean setup jars build up
	@echo "Starting demo workflow..."
	@./scripts/wait-ready.sh
	@echo "Unpausing $(DEMO_DAG)..."
	@curl -fsS -o /dev/null -X PATCH "$(AIRFLOW_API)/dags/$(DEMO_DAG)" \
		-H "Content-Type: application/json" -u $(AIRFLOW_AUTH) \
		-d '{"is_paused": false}'
	@echo "Triggering $(DEMO_DAG)..."
	@curl -fsS -X POST "$(AIRFLOW_API)/dags/$(DEMO_DAG)/dagRuns" \
		-H "Content-Type: application/json" -u $(AIRFLOW_AUTH) \
		-d '{"dag_run_id": "demo_run_$(shell date +%s)"}'
	@echo ""
	@echo "Demo started! Monitor progress at:"
	@echo "  - Airflow UI: http://localhost:$(AIRFLOW_HOST_PORT)"
	@echo "  - MinIO Console: http://localhost:9001"
	@echo ""
	@echo "Once DAG completes, test RAG API:"
	@echo "  curl 'http://localhost:8001/ask?question=What is Python?'"

# Development helpers
install-deps:
	@echo "Installing Python dependencies locally..."
	$(PYTHON) -m pip install -r requirements.txt

format:
	@echo "Formatting code with black..."
	black src/ tests/

lint:
	@echo "Linting code with flake8..."
	flake8 src/ tests/

# Monitoring and debugging
status: .env.docker
	@echo "Service status:"
	docker compose ps

health:
	@echo "Health check for all services:"
	@curl -s http://localhost:8080/health || echo "Airflow: DOWN"
	@curl -s http://localhost:8001/health || echo "RAG API: DOWN"
	@curl -s http://localhost:8000/api/v2/heartbeat || echo "Chroma: DOWN"
	@curl -s http://localhost:9000/minio/health/live || echo "MinIO: DOWN"

# Data inspection
inspect-data:
	@echo "Data inspection:"
	@echo "Raw files:"
	@ls -la data/raw/ 2>/dev/null || echo "No raw data found"
	@echo "Bronze/Silver/Gold tables:"
	@ls -la data/bronze/ data/silver/ data/gold/ 2>/dev/null || echo "No processed data found"

# Quick API test
test-api-quick:
	@echo "Testing RAG API..."
	@curl -s "http://localhost:8001/ask?question=What%20is%20Python%3F&include_meta=1&top_k=5" | jq . || echo "API not responding"