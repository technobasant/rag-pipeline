"""Spark S3 JAR discovery (no PySpark dependency)."""

import os
from pathlib import Path

SPARK_JAR_FILENAMES = (
    "aws-java-sdk-bundle-1.12.262.jar",
    "hadoop-aws-3.3.4.jar",
    "hadoop-common-3.3.4.jar",
)


def _spark_jar_search_directories():
    directories = []
    env_dir = os.environ.get("SPARK_JARS_DIR")
    if env_dir:
        directories.append(Path(env_dir))
    directories.extend(
        [
            Path("/opt/airflow/jars"),
            Path("/opt/bitnami/spark/jars"),
            Path("jars"),
            Path(__file__).resolve().parents[2] / "jars",
        ]
    )
    return directories


def resolve_spark_jars():
    """Return comma-separated absolute paths to required Spark S3 JARs."""
    for directory in _spark_jar_search_directories():
        if not directory.is_absolute():
            directory = (Path.cwd() / directory).resolve()
        else:
            directory = directory.resolve()
        jar_paths = []
        for name in SPARK_JAR_FILENAMES:
            jar_path = directory / name
            if jar_path.is_file() and jar_path.stat().st_size > 0:
                jar_paths.append(str(jar_path))
            else:
                jar_paths = []
                break
        if len(jar_paths) == len(SPARK_JAR_FILENAMES):
            return ",".join(jar_paths)
    raise FileNotFoundError(
        "Required Spark JARs not found "
        f"({', '.join(SPARK_JAR_FILENAMES)}). "
        "Download them from the repo root with: make jars"
    )