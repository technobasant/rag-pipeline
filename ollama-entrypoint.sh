#!/bin/sh
set -e

# Start Ollama server in the background
rm -f /tmp/ollama-models-ready
ollama serve &
SERVER_PID=$!

# Wait until the server answers. The image ships neither curl nor wget, so ask
# the CLI itself, and give up loudly instead of waiting forever.
echo "[Ollama Entrypoint] Waiting for Ollama server to be ready..."
waited=0
until ollama list >/dev/null 2>&1; do
  if [ "$waited" -ge 120 ]; then
    echo "[Ollama Entrypoint] ERROR: server not ready after 120 s" >&2
    kill "$SERVER_PID" 2>/dev/null || true
    exit 1
  fi
  waited=$((waited + 1))
  sleep 1
done

echo "[Ollama Entrypoint] Pulling models..."
# Pull required models (a model that is already present is not downloaded again).
# The marker file is what scripts/wait-ready.sh waits for; it is only written
# when both pulls succeeded.
if ollama pull mahonzhan/all-MiniLM-L6-v2 && ollama pull qwen3:0.6b; then
  touch /tmp/ollama-models-ready
  echo "[Ollama Entrypoint] Models pulled. Ollama ready."
else
  echo "[Ollama Entrypoint] ERROR: model pull failed. The server is up, but embeddings and /ask fail until the models are pulled." >&2
fi

# Bring the Ollama process to the foreground so container stays alive
wait $SERVER_PID
