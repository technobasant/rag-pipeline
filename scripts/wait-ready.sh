#!/usr/bin/env bash
# Wait, with a bound, until the compose stack is ready for the pipeline. Looks
# at every container of the project, stopped ones included (`ps -a`):
#   - running, with a healthcheck: waits for "healthy"
#   - running, without a healthcheck: ready
#   - exited with code 0: a one-shot job that finished (minio-setup, airflow-init)
#   - exited non-zero, dead, or restarting WAIT_MAX_RESTARTS times or more:
#     fails at once, with the last log lines, instead of waiting out the timeout
#   - the Ollama entrypoint has finished pulling its models
# Replaces a fixed sleep. Exits 0 when ready, 1 on a failed container, on no
# containers at all, or on timeout, and names what was not ready.
#
#   scripts/wait-ready.sh            # waits up to 900 s
#   WAIT_TIMEOUT=1800 scripts/wait-ready.sh
#
# Tunables: WAIT_TIMEOUT (900 s), WAIT_INTERVAL (5 s), WAIT_MAX_RESTARTS (3).
# Test without a stack: scripts/test-wait-ready.sh (fake `docker` on PATH).
set -u

TIMEOUT="${WAIT_TIMEOUT:-900}"
INTERVAL="${WAIT_INTERVAL:-5}"
MAX_RESTARTS="${WAIT_MAX_RESTARTS:-3}"
OLLAMA_MARKER=/tmp/ollama-models-ready
start=$SECONDS

FMT='{{index .Config.Labels "com.docker.compose.service"}}|{{.State.Status}}|{{.State.ExitCode}}|{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}|{{.RestartCount}}'

# One line per problem: KIND|service|detail|container id, KIND being FAIL (will
# not recover by waiting) or WAIT (not ready yet). No output means ready.
scan() {
  local ids id line svc status code health restarts
  ids="$(docker compose ps -a -q 2>/dev/null)"
  if [ -z "$ids" ]; then
    echo "FAIL|(stack)|no containers found, run 'make up' first|"
    return
  fi
  for id in $ids; do
    line="$(docker inspect --format "$FMT" "$id" 2>/dev/null)" || continue
    IFS='|' read -r svc status code health restarts <<<"$line"
    case "$status" in
      exited)
        # exit 0 is a one-shot job that finished
        [ "$code" = 0 ] || echo "FAIL|$svc|exited with code $code|$id"
        ;;
      dead)
        echo "FAIL|$svc|container is dead|$id"
        ;;
      restarting)
        if [ "${restarts:-0}" -ge "$MAX_RESTARTS" ]; then
          echo "FAIL|$svc|restarting repeatedly ($restarts restarts, last exit code $code)|$id"
        else
          echo "WAIT|$svc|restarting ($restarts restarts)|$id"
        fi
        ;;
      running)
        case "$health" in
          none | healthy) ;; # no healthcheck defined, or healthy
          *) echo "WAIT|$svc|$health|$id" ;;
        esac
        ;;
      *)
        echo "WAIT|$svc|$status|$id"
        ;;
    esac
  done
  if ! docker compose exec -T ollama test -f "$OLLAMA_MARKER" >/dev/null 2>&1; then
    echo "WAIT|ollama models|still being pulled|"
  fi
}

while :; do
  report="$(scan)"
  failed="$(printf '%s\n' "$report" | grep '^FAIL|' || true)"
  if [ -n "$failed" ]; then
    echo "ERROR: the stack will not become ready:" >&2
    printf '%s\n' "$failed" | while IFS='|' read -r _ svc detail id; do
      echo "  - $svc: $detail" >&2
      if [ -n "$id" ]; then
        docker logs --tail 20 "$id" 2>&1 | sed 's/^/      | /' >&2
      fi
    done
    exit 1
  fi
  waiting="$(printf '%s\n' "$report" | grep '^WAIT|' || true)"
  if [ -z "$waiting" ]; then
    echo "Stack ready after $((SECONDS - start)) s."
    exit 0
  fi
  if [ $((SECONDS - start)) -ge "$TIMEOUT" ]; then
    echo "ERROR: not ready after ${TIMEOUT} s. Still waiting for:" >&2
    printf '%s\n' "$waiting" | awk -F'|' '{ printf "  - %s (%s)\n", $2, $3 }' >&2
    exit 1
  fi
  sleep "$INTERVAL"
done
