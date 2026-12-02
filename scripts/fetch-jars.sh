#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
JARS_DIR="${ROOT}/jars"
mkdir -p "$JARS_DIR"

download_if_missing() {
  local url="$1"
  local dest="$2"
  local name
  name="$(basename "$dest")"
  if [[ -f "$dest" && -s "$dest" ]]; then
    echo "skip (exists): $name"
    return 0
  fi
  echo "downloading: $name"
  curl -fL --retry 3 -o "$dest" "$url"
}

download_if_missing \
  "https://repo1.maven.org/maven2/com/amazonaws/aws-java-sdk-bundle/1.12.262/aws-java-sdk-bundle-1.12.262.jar" \
  "$JARS_DIR/aws-java-sdk-bundle-1.12.262.jar"

download_if_missing \
  "https://repo1.maven.org/maven2/org/apache/hadoop/hadoop-aws/3.3.4/hadoop-aws-3.3.4.jar" \
  "$JARS_DIR/hadoop-aws-3.3.4.jar"

download_if_missing \
  "https://repo1.maven.org/maven2/org/apache/hadoop/hadoop-common/3.3.4/hadoop-common-3.3.4.jar" \
  "$JARS_DIR/hadoop-common-3.3.4.jar"

for jar in \
  "$JARS_DIR/aws-java-sdk-bundle-1.12.262.jar" \
  "$JARS_DIR/hadoop-aws-3.3.4.jar" \
  "$JARS_DIR/hadoop-common-3.3.4.jar"
do
  if [[ ! -f "$jar" || ! -s "$jar" ]]; then
    echo "error: missing or empty: $jar" >&2
    exit 1
  fi
done

echo "jars ready:"
ls -lh "$JARS_DIR/"