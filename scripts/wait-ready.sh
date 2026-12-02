#!/usr/bin/env bash
# Wait, with a bound, until the compose stack is ready for the pipeline:
#   - every container that defines a healthcheck reports "healthy"
#   - the Ollama entrypoint has finished pulling its models
# Replaces a fixed sleep. Exits non-zero, naming what was not ready, on timeout.
#
#   scripts/wait-ready.sh            # waits up to 900 s
#   WAIT_TIMEOUT=1800 scripts/wait-ready.sh
set -u

TIMEOUT="${WAIT_TIMEOUT:-900}"
start=$SECONDS

pending() {
  local id name status
  for id in $(docker compose ps -q); do
    status="$(docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{end}}' "$id" 2>/dev/null)"
    [ -z "$status" ] && continue   # no healthcheck defined
    if [ "$status" != "healthy" ]; then
      name="$(docker inspect -f '{{.Name}}' "$id" | sed 's|^/||')"
      echo "$name ($status)"
    fi
  done
  if ! docker compose exec -T ollama test -f /tmp/ollama-models-ready >/dev/null 2>&1; then
    echo "ollama models (still being pulled)"
  fi
}

while :; do
  waiting="$(pending)"
  if [ -z "$waiting" ]; then
    echo "Stack ready after $((SECONDS - start)) s."
    exit 0
  fi
  if [ $((SECONDS - start)) -ge "$TIMEOUT" ]; then
    echo "ERROR: not ready after ${TIMEOUT} s. Still waiting for:" >&2
    echo "$waiting" | sed 's/^/  - /' >&2
    exit 1
  fi
  sleep 5
done
