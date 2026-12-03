#!/usr/bin/env bash
# Tests scripts/wait-ready.sh without a running stack: a fake `docker` on PATH
# answers `compose ps -a -q`, `inspect`, `compose exec` and `logs` from files.
# Each case sets up containers (service|status|exit code|health|restarts) and
# checks the exit code and a line of the output.
#
#   scripts/test-wait-ready.sh
set -u
cd "$(dirname "$0")/.." || exit 1
SCRIPT="$PWD/scripts/wait-ready.sh"

WORK="$(mktemp -d)" || exit 1
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/bin"

cat >"$WORK/bin/docker" <<'FAKE'
#!/usr/bin/env bash
# $FAKE_DIR/containers: one "id|service|status|exitcode|health|restarts" per line.
# $FAKE_DIR/containers.N replaces it from the Nth `compose ps` call on.
n=$(($(cat "$FAKE_DIR/tick" 2>/dev/null || echo 0) + 1))
case "$1 $2" in
  "compose ps")
    echo "$n" >"$FAKE_DIR/tick"
    file="$FAKE_DIR/containers"
    for f in "$FAKE_DIR"/containers.*; do
      [ -e "$f" ] && [ "${f##*.}" -le "$n" ] && file="$f"
    done
    cp "$file" "$FAKE_DIR/current"
    cut -d'|' -f1 "$FAKE_DIR/current"
    ;;
  "compose exec")
    [ -f "$FAKE_DIR/ollama-ready" ]
    ;;
  inspect*)
    # docker inspect --format FMT ID
    grep "^$4|" "$FAKE_DIR/current" | cut -d'|' -f2-
    ;;
  logs*)
    echo "last log line of $4"
    ;;
esac
FAKE
chmod +x "$WORK/bin/docker"

pass=0
fail=0

# run_case NAME EXPECTED_RC EXPECTED_TEXT [ENV...]; containers come from $WORK/case
run_case() {
  local name="$1" want_rc="$2" want_text="$3"
  shift 3
  local out rc
  out="$(env FAKE_DIR="$WORK/case" PATH="$WORK/bin:$PATH" WAIT_INTERVAL=0 "$@" bash "$SCRIPT" 2>&1)"
  rc=$?
  if [ "$rc" = "$want_rc" ] && printf '%s' "$out" | grep -qF -- "$want_text"; then
    echo "ok   - $name"
    pass=$((pass + 1))
  else
    echo "FAIL - $name (exit $rc, wanted $want_rc, wanted text: $want_text)"
    printf '%s\n' "$out" | sed 's/^/       /'
    fail=$((fail + 1))
  fi
}

new_case() {
  rm -rf "$WORK/case"
  mkdir -p "$WORK/case"
  touch "$WORK/case/ollama-ready"
}

new_case
cat >"$WORK/case/containers" <<'EOF'
c1|minio|running|0|healthy|0
c2|minio-setup|exited|0|none|0
c3|airflow-init|exited|0|none|0
c4|api|running|0|none|0
c5|ollama|running|0|healthy|0
EOF
run_case "healthy stack and finished one-shot jobs are ready" 0 "Stack ready"

new_case
cat >"$WORK/case/containers" <<'EOF'
c1|minio|running|0|healthy|0
c2|minio-setup|exited|1|none|0
c3|chromadb|running|0|starting|0
EOF
run_case "one-shot job that exited non-zero fails fast, with its logs" 1 "minio-setup: exited with code 1" WAIT_TIMEOUT=60
run_case "failure output carries the container log" 1 "last log line of c2" WAIT_TIMEOUT=60

new_case
cat >"$WORK/case/containers" <<'EOF'
c1|chromadb|running|0|starting|0
c2|ollama|running|0|healthy|0
EOF
cat >"$WORK/case/containers.3" <<'EOF'
c1|chromadb|running|0|healthy|0
c2|ollama|running|0|healthy|0
EOF
run_case "waits through 'starting', then succeeds" 0 "Stack ready" WAIT_TIMEOUT=60

new_case
cat >"$WORK/case/containers" <<'EOF'
c1|chromadb|running|0|starting|0
EOF
run_case "healthcheck that never turns healthy times out, naming the service" 1 "chromadb (starting)" WAIT_TIMEOUT=0

new_case
cat >"$WORK/case/containers" <<'EOF'
c1|api|restarting|1|none|5
EOF
run_case "crash-looping container fails fast" 1 "api: restarting repeatedly" WAIT_TIMEOUT=60

new_case
cat >"$WORK/case/containers" <<'EOF'
c1|api|restarting|1|none|1
EOF
run_case "first restart is still waited out" 1 "api (restarting (1 restarts))" WAIT_TIMEOUT=0

new_case
cat >"$WORK/case/containers" <<'EOF'
c1|ollama|running|0|healthy|0
EOF
rm "$WORK/case/ollama-ready"
run_case "ollama models still being pulled is not ready" 1 "ollama models (still being pulled)" WAIT_TIMEOUT=0

new_case
: >"$WORK/case/containers"
run_case "no containers fails instead of reporting ready" 1 "no containers found" WAIT_TIMEOUT=60

echo
echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
