# JAR Files for Spark/Hadoop Integration

## Overview
This project requires large JAR files for Spark and Hadoop S3 integration. They are not committed to Git because of GitHub's 100 MB file size limit.

## Required JAR Files
The following JAR files must exist in the `jars/` directory for ETL:

- `aws-java-sdk-bundle-1.12.262.jar` (267.64 MB)
- `hadoop-aws-3.3.4.jar`
- `hadoop-common-3.3.4.jar`

## Download (recommended)

From the repo root:

```bash
make jars
```

This runs `scripts/fetch-jars.sh`, which downloads any missing JARs from Maven Central and verifies they are present and non-empty. Run `make jars` before `make etl` or `make run_all`.

Docker **does not** download these JARs automatically. `docker-compose.yaml` mounts the host `jars/` directory into Spark and Airflow; if the files are missing on the host, ETL will fail until you run `make jars`.

## Manual download (Maven Central)

```bash
mkdir -p jars/

curl -fL --retry 3 -o jars/aws-java-sdk-bundle-1.12.262.jar \
  https://repo1.maven.org/maven2/com/amazonaws/aws-java-sdk-bundle/1.12.262/aws-java-sdk-bundle-1.12.262.jar

curl -fL --retry 3 -o jars/hadoop-aws-3.3.4.jar \
  https://repo1.maven.org/maven2/org/apache/hadoop/hadoop-aws/3.3.4/hadoop-aws-3.3.4.jar

curl -fL --retry 3 -o jars/hadoop-common-3.3.4.jar \
  https://repo1.maven.org/maven2/org/apache/hadoop/hadoop-common/3.3.4/hadoop-common-3.3.4.jar
```

### Using Maven
If you have Maven installed:

```bash
mvn dependency:copy -Dartifact=com.amazonaws:aws-java-sdk-bundle:1.12.262 -DoutputDirectory=jars/
mvn dependency:copy -Dartifact=org.apache.hadoop:hadoop-aws:3.3.4 -DoutputDirectory=jars/
mvn dependency:copy -Dartifact=org.apache.hadoop:hadoop-common:3.3.4 -DoutputDirectory=jars/
```

## Why these files are excluded

1. **GitHub file size limit**: 100 MB per file
2. **Repository size**: large binaries slow clones
3. **Version control**: JARs are dependencies, not source
4. **Availability**: published on Maven Central

## Development impact

- **Tests**: ETL tests that start Spark need JARs or mocks; most unit tests skip Spark
- **Docker**: containers use the host `jars/` mount — run `make jars` on the host first
- **CI**: the fetch script is validated but the 267 MB bundle is not downloaded in CI

## Verification

```bash
ls -la jars/
# aws-java-sdk-bundle-1.12.262.jar
# hadoop-aws-3.3.4.jar
# hadoop-common-3.3.4.jar
```