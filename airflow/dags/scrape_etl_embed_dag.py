"""
Airflow DAG for the complete Data-Scrape-to-RAG pipeline.
Orchestrates: Scrape → Bronze → Silver → Gold → Embed
"""

from datetime import datetime, timedelta, timezone
from typing import Dict, Any

from airflow import DAG
from airflow.operators.python import PythonOperator
import requests
import structlog
import pendulum

# Import our modules - only lightweight imports at top level
import sys
import os
sys.path.append('/opt/airflow/src')

# Only import lightweight config and logging
from src.common.config import config, setup_logging

# Setup logging
setup_logging(config.log_level, config.log_format)
logger = structlog.get_logger(__name__)

# A fixed start date: a start_date computed from today() moves on every parse of
# the file, which gives the scheduler a different first interval each time.
DAG_START_DATE = pendulum.datetime(2025, 1, 1, tz="UTC")

# Default DAG arguments
default_args = {
    'owner': 'data-team',
    'depends_on_past': False,
    'start_date': DAG_START_DATE,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
    # A hung task (a stuck Spark job or model call) fails and retries instead of holding its slot forever.
    'execution_timeout': timedelta(minutes=30),
}

# Seconds to wait for each service in the health check.
HEALTH_CHECK_TIMEOUT_S = 5

# Create DAG
dag = DAG(
    'scrape_etl_embed_dag',
    default_args=default_args,
    description='Complete Data-Scrape-to-RAG pipeline',
    schedule='@daily',  # Use 'schedule' instead of 'schedule_interval'
    max_active_runs=1,
    catchup=False,
    start_date=default_args['start_date'],
    tags=['data-engineering', 'rag', 'scraping', 'etl', 'embeddings']
)


def check_service_health(**context) -> Dict[str, Any]:
    """First task: fail fast, with a clear message, when a dependency is down."""
    scheme = "https" if config.minio.secure else "http"
    endpoints = {
        'ollama': f"http://{config.ollama.host}:{config.ollama.port}/api/tags",
        'chroma': f"http://{config.chroma.host}:{config.chroma.port}/api/v2/heartbeat",
        'minio': f"{scheme}://{config.minio.endpoint}/minio/health/live",
    }
    status: Dict[str, str] = {}
    for name, url in endpoints.items():
        try:
            response = requests.get(url, timeout=HEALTH_CHECK_TIMEOUT_S)
            status[name] = 'ok' if response.status_code == 200 else f'HTTP {response.status_code}'
        except requests.RequestException as e:
            status[name] = f'unreachable: {e}'
        logger.info("Service health", service=name, url=url, status=status[name])

    down = {name: state for name, state in status.items() if state != 'ok'}
    if down:
        raise RuntimeError(f"Health check failed, services not ready: {down}")
    return status


def scrape_websites(**context) -> Dict[str, Any]:
    """Task function to scrape websites."""
    logger.info("Starting web scraping task")
    
    try:
        # Import heavy modules inside task function
        from src.scraper.scraper import WebScraper
        
        scraper = WebScraper()
        stats = scraper.run()
        
        logger.info("Web scraping completed", **stats)
        
        # Push stats to XCom for downstream tasks
        context['task_instance'].xcom_push(key='scrape_stats', value=stats)
        
        if stats['successful'] == 0:
            raise ValueError("No pages were successfully scraped")
        
        return stats
        
    except Exception as e:
        logger.error("Web scraping failed", error=str(e))
        raise


def run_bronze_transformation(**context) -> Dict[str, Any]:
    """Task function for Bronze transformation."""
    logger.info("Starting Bronze transformation")
    
    try:
        # Import heavy modules inside task function
        from src.etl.bronze_silver_gold import SparkETLPipeline
        
        pipeline = SparkETLPipeline()
        df = pipeline.bronze()
        # Log summary info, not DataFrame
        summary = {
            'status': 'success',
            'records_processed': df.count(),
            'columns': df.columns,
            'sample_row': df.limit(1).toPandas().to_dict(orient="records")[0] if df.count() > 0 else None
        }
        logger.info("Bronze transformation completed", **summary)
        context['task_instance'].xcom_push(key='bronze_stats', value=summary)
        return summary
    except Exception as e:
        logger.error("Bronze transformation failed", error=str(e))
        raise
    finally:
        # Cleanup Spark session
        try:
            pipeline.spark.stop()
        except:
            pass


def run_silver_transformation(**context) -> Dict[str, Any]:
    """Task function for Silver transformation."""
    logger.info("Starting Silver transformation")
    
    try:
        # Import heavy modules inside task function
        from src.etl.bronze_silver_gold import SparkETLPipeline
        
        pipeline = SparkETLPipeline()
        df = pipeline.silver()
        summary = {
            'status': 'success',
            'records_processed': df.count(),
            'columns': df.columns,
            'sample_row': df.limit(1).toPandas().to_dict(orient="records")[0] if df.count() > 0 else None
        }
        logger.info("Silver transformation completed", **summary)
        context['task_instance'].xcom_push(key='silver_stats', value=summary)
        return summary
    except Exception as e:
        logger.error("Silver transformation failed", error=str(e))
        raise
    finally:
        # Cleanup Spark session
        try:
            pipeline.spark.stop()
        except:
            pass


def run_gold_transformation(**context) -> Dict[str, Any]:
    """Task function for Gold transformation."""
    logger.info("Starting Gold transformation")
    
    try:
        # Import heavy modules inside task function
        from src.etl.bronze_silver_gold import SparkETLPipeline
        
        pipeline = SparkETLPipeline()
        df = pipeline.gold()
        summary = {
            'status': 'success',
            'records_processed': df.count(),
            'columns': df.columns,
            'sample_row': df.limit(1).toPandas().to_dict(orient="records")[0] if df.count() > 0 else None
        }
        logger.info("Gold transformation completed", **summary)
        context['task_instance'].xcom_push(key='gold_stats', value=summary)
        return summary
    except Exception as e:
        logger.error("Gold transformation failed", error=str(e))
        raise
    finally:
        # Cleanup Spark session
        try:
            pipeline.spark.stop()
        except:
            pass


def generate_embeddings(**context) -> Dict[str, Any]:
    """Task function to generate embeddings."""
    logger.info("Starting embedding generation")
    
    try:
        # Import heavy modules inside task function
        from src.embeddings.embedder import EmbeddingPipeline
        
        pipeline = EmbeddingPipeline()
        result = pipeline.process_embeddings(reset_collection=False)
        
        logger.info("Embedding generation completed", **result)
        
        context['task_instance'].xcom_push(key='embedding_stats', value=result)
        
        if result['status'] != 'success':
            raise ValueError(f"Embedding generation failed: {result}")
        
        return result
        
    except Exception as e:
        logger.error("Embedding generation failed", error=str(e))
        raise
    finally:
        # Cleanup resources
        try:
            pipeline.cleanup()
        except:
            pass


def validate_pipeline_completion(**context) -> Dict[str, Any]:
    """Task function to validate the complete pipeline."""
    logger.info("Validating pipeline completion")
    
    try:
        # Get stats from all previous tasks
        scrape_stats = context['task_instance'].xcom_pull(key='scrape_stats', task_ids='scrape_websites')
        bronze_stats = context['task_instance'].xcom_pull(key='bronze_stats', task_ids='etl_transformations.bronze_transformation')
        silver_stats = context['task_instance'].xcom_pull(key='silver_stats', task_ids='etl_transformations.silver_transformation')
        gold_stats = context['task_instance'].xcom_pull(key='gold_stats', task_ids='etl_transformations.gold_transformation')
        embedding_stats = context['task_instance'].xcom_pull(key='embedding_stats', task_ids='generate_embeddings')
        
        # Compile pipeline summary
        pipeline_summary = {
            'pipeline_run_date': context['ds'],
            'scraping': scrape_stats,
            'bronze': bronze_stats,
            'silver': silver_stats,
            'gold': gold_stats,
            'embeddings': embedding_stats,
            'total_runtime': str(datetime.now(timezone.utc) - context['dag_run'].start_date),
            'status': 'completed'
        }
        
        logger.info("Pipeline validation completed", summary=pipeline_summary)
        
        # Test retrieval end to end: a failure here fails the run, because a
        # pipeline whose collection cannot answer a query is not complete.
        from src.embeddings.embedder import EmbeddingPipeline
        test_pipeline = EmbeddingPipeline()
        test_result = test_pipeline.query_embeddings("What is Python?", n_results=3)

        # Chroma returns one list of documents per query, so [[]] means no hit.
        documents = (test_result or {}).get('documents') or [[]]
        if not documents[0]:
            raise ValueError("RAG test query returned no sources")

        pipeline_summary['rag_test'] = 'passed'
        pipeline_summary['rag_test_sources'] = len(documents[0])
        logger.info("RAG API test passed", sources=len(documents[0]))
        
        return pipeline_summary
        
    except Exception as e:
        logger.error("Pipeline validation failed", error=str(e))
        raise


def send_completion_notification(**context) -> None:
    """Task function to send completion notification."""
    logger.info("Sending pipeline completion notification")
    
    try:
        pipeline_summary = context['task_instance'].xcom_pull(key='return_value', task_ids='validate_pipeline_completion')
        
        # In a real implementation, this would send notifications via email, Slack, etc.
        # For now, we'll just log the completion
        logger.info("Pipeline completed successfully", 
                   run_date=context['ds'],
                   summary=pipeline_summary)
        
        print("=" * 80)
        print("DATA-SCRAPE-TO-RAG PIPELINE COMPLETED SUCCESSFULLY")
        print("=" * 80)
        print(f"Run Date: {context['ds']}")
        print(f"Pages Scraped: {pipeline_summary.get('scraping', {}).get('successful', 0)}")
        print(f"Bronze Records: {pipeline_summary.get('bronze', {}).get('records_processed', 0)}")
        print(f"Silver Records: {pipeline_summary.get('silver', {}).get('records_processed', 0)}")
        print(f"Gold Records: {pipeline_summary.get('gold', {}).get('records_processed', 0)}")
        print(f"Embeddings Generated: {pipeline_summary.get('embeddings', {}).get('embeddings_generated', 0)}")
        print(f"RAG Test: {pipeline_summary.get('rag_test', 'not_run')}")
        print(f"Total Runtime: {pipeline_summary.get('total_runtime', 'unknown')}")
        print("=" * 80)
        
    except Exception as e:
        logger.error("Failed to send completion notification", error=str(e))
        # Don't fail the DAG for notification issues
        pass


with dag:
    scrape_task = PythonOperator(
        task_id='scrape_websites',
        python_callable=scrape_websites,
    )
    scrape_task.doc = """Scrapes target websites using Playwright and BeautifulSoup. Handles JS rendering and falls back to static scraping if needed. Pushes scrape stats to XCom."""

    bronze_task = PythonOperator(
        task_id="etl_transformations.bronze_transformation",
        python_callable=run_bronze_transformation,
        dag=dag,
    )
    bronze_task.doc = """Performs Bronze-level ETL transformation: raw to bronze, schema enforcement, and initial cleaning."""

    silver_task = PythonOperator(
        task_id="etl_transformations.silver_transformation",
        python_callable=run_silver_transformation,
        dag=dag,
    )
    silver_task.doc = """Performs Silver-level ETL transformation: bronze to silver, deduplication, and enrichment."""

    gold_task = PythonOperator(
        task_id="etl_transformations.gold_transformation",
        python_callable=run_gold_transformation,
        dag=dag,
    )
    gold_task.doc = """Performs Gold-level ETL transformation: silver to gold, final aggregation, and analytics-ready output."""

    embedding_task = PythonOperator(
        task_id="generate_embeddings",
        python_callable=generate_embeddings,
        dag=dag,
    )
    embedding_task.doc = """Generates vector embeddings from Gold data using Chroma and stores them for RAG retrieval."""

    validate_task = PythonOperator(
        task_id="validate_pipeline_completion",
        python_callable=validate_pipeline_completion,
        dag=dag,
    )
    validate_task.doc = """Validates the successful completion of the entire pipeline and triggers downstream actions."""

    notify_task = PythonOperator(
        task_id="send_completion_notification",
        python_callable=send_completion_notification,
        dag=dag,
    )
    notify_task.doc = """Sends a notification upon successful pipeline completion."""

    health_check_task = PythonOperator(
        task_id="health_check",
        python_callable=check_service_health,
        dag=dag,
    )
    health_check_task.doc = """Checks that Ollama (/api/tags), Chroma (/api/v2/heartbeat) and MinIO (/minio/health/live) answer within a timeout. Fails the run when any of them is down."""

    # Set dependencies
    health_check_task >> scrape_task >> bronze_task >> silver_task >> gold_task >> embedding_task >> validate_task >> notify_task

# Add task documentation
dag.doc_md = """
# Data-Scrape-to-RAG Pipeline

This DAG orchestrates the complete data pipeline from web scraping to RAG-ready embeddings.

## Pipeline Flow

1. **Health Check** - Fail the run unless Ollama, Chroma and MinIO answer
2. **Web Scraping** - Scrape configured websites and store raw data
3. **ETL Transformations** - Transform data through Bronze → Silver → Gold layers
4. **Embedding Generation** - Generate vector embeddings and store in Chroma
5. **Validation** - Validate pipeline completion; fails if the test RAG query returns no sources
6. **Notification** - Send completion notification with summary

## Data Flow

```
Raw Web Pages → MinIO /raw → Bronze (Parquet) → Silver (Parquet) → Gold (Parquet, newest scrape per URL) → Chroma (Vectors) → RAG API
```

## Configuration

- **Schedule**: Daily
- **Max Active Runs**: 1 (prevents overlapping runs)
- **Retries**: 2 with 5-minute delay
- **Task timeout**: 30 minutes
- **Catchup**: Disabled
- **Start date**: 2025-01-01 (UTC), fixed

## Monitoring

- Check Airflow UI for task status and logs
- OpenLineage events stored in `/lineage` directory
- Service health endpoints available
- Pipeline metrics in task XCom data

## Troubleshooting

1. Check service health endpoints first
2. Review task logs in Airflow UI
3. Verify MinIO bucket contents
4. Test individual components manually if needed
"""