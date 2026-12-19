#!/usr/bin/env bash
# Chat UI (Open WebUI) + private web search (SearXNG) in containers (podman or docker).
# Talks to the model served by ./nano.sh. Run ./webui.sh help for the options.
set -euo pipefail
source "$(dirname "$0")/lib.sh"

WEBUI_HOST="${WEBUI_HOST:-127.0.0.1}"
WEBUI_PORT="${WEBUI_PORT:-3000}"
NANO_PORT="${NANO_PORT:-8080}"
SEARX_PORT="${SEARX_PORT:-8888}"
WEBUI_IMAGE="${WEBUI_IMAGE:-ghcr.io/open-webui/open-webui:main}"
SEARX_IMAGE="${SEARX_IMAGE:-docker.io/searxng/searxng:latest}"
WEBUI_DATA="$DATA_DIR/open-webui"
SEARX_SECRET="$ROOT/config/searxng/.secret"

ENGINE="$(container_engine)" || die "podman or docker is required (see README.md)"

usage() {
  cat <<EOF
${B}webui.sh${N} - chat UI (Open WebUI) and web search (SearXNG) for Mistral 5 Nano

${B}Usage:${N} ./webui.sh <command>

${B}Commands:${N}
  start       Start both containers; UI on http://$WEBUI_HOST:$WEBUI_PORT
  stop        Stop and remove the containers (your data is kept)
  restart     Stop, then start
  status      Container state and UI address
  logs        Follow the Open WebUI log
  configure   Re-apply the model preset (web search tools, native function calling).
              Done automatically on start once an admin account exists; this
              overwrites changes you made to the model in Workspace > Models.
  update      Pull the latest container images, then restart
  help        Show this help

${B}Your data${N} (accounts, chats, settings, uploads) lives in data/open-webui/ and
survives restarts and image updates. Back up that folder to keep it.

${B}Environment / mistral.env:${N}
  WEBUI_HOST  127.0.0.1 = this machine only (default); 0.0.0.0 = reachable from your LAN
  WEBUI_PORT (3000)  SEARX_PORT (8888)  NANO_PORT (8080)  WEBUI_IMAGE  SEARX_IMAGE
  CONTAINER_ENGINE=podman|docker (default: podman if installed)
EOF
}

# Run the model preset script inside the container. Prints its result.
configure() {
  # An exec session does not inherit the secret key start.sh loaded, so read it from its file.
  # shellcheck disable=SC2016 # expanded inside the container
  "$ENGINE" exec -i mistral-webui sh -c \
    'WEBUI_SECRET_KEY="$(cat "$WEBUI_SECRET_KEY_FILE")" exec python - "$@"' sh "$@" <"$ROOT/config/webui-model.py"
}

start() {
  mkdir -p "$WEBUI_DATA"
  [[ -s $SEARX_SECRET ]] || { umask 077; head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' >"$SEARX_SECRET"; }
  "$ENGINE" rm -f mistral-searxng mistral-webui >/dev/null 2>&1 || true

  "$ENGINE" run -d --name mistral-searxng \
    -p "127.0.0.1:$SEARX_PORT:8080" \
    -e SEARXNG_SECRET="$(cat "$SEARX_SECRET")" \
    -v "$ROOT/config/searxng/settings.yml:/etc/searxng/settings.yml:ro,Z" \
    "$SEARX_IMAGE" >/dev/null

  # Host networking so the container reaches llama-server and SearXNG on 127.0.0.1.
  # The settings below only seed the first start; afterwards they live in the database
  # (Admin Panel > Settings), so changes you make in the UI are kept.
  # The login secret is kept in the data folder, so restarts do not log you out.
  "$ENGINE" run -d --name mistral-webui --network host \
    -v "$WEBUI_DATA:/app/backend/data:Z" \
    -e WEBUI_SECRET_KEY_FILE=/app/backend/data/.webui_secret_key \
    -e HOST="$WEBUI_HOST" -e PORT="$WEBUI_PORT" \
    -e WEBUI_NAME="Mistral 5 Nano" \
    -e ENABLE_OLLAMA_API=false \
    -e OPENAI_API_BASE_URL="http://127.0.0.1:$NANO_PORT/v1" -e OPENAI_API_KEY=none \
    -e DEFAULT_MODELS="$MODEL_ALIAS" \
    -e ENABLE_WEB_SEARCH=true -e WEB_SEARCH_ENGINE=searxng \
    -e SEARXNG_QUERY_URL="http://127.0.0.1:$SEARX_PORT/search?q=<query>" \
    -e WEB_SEARCH_RESULT_COUNT=4 \
    -e RAG_TOP_K=5 \
    -e TOOL_OUTPUT_MAX_CHARS=20000 \
    -e ENABLE_CODE_INTERPRETER=false \
    -e ANONYMIZED_TELEMETRY=false -e DO_NOT_TRACK=true -e SCARF_NO_ANALYTICS=true \
    "$WEBUI_IMAGE" >/dev/null

  echo -n "starting Open WebUI"
  for _ in $(seq 1 300); do
    if curl -sf "http://127.0.0.1:$WEBUI_PORT/health" >/dev/null; then
      echo " ${G}ready${N}: http://$WEBUI_HOST:$WEBUI_PORT"
      configure --if-missing || true
      curl -sf "http://127.0.0.1:$NANO_PORT/health" >/dev/null ||
        warn "the model server is not running: start it with ./nano.sh start"
      return 0
    fi
    if [[ "$("$ENGINE" inspect -f '{{.State.Running}}' mistral-webui 2>/dev/null)" != true ]]; then
      echo " ${R}FAILED${N}:"; "$ENGINE" logs --tail 30 mistral-webui; return 1
    fi
    echo -n .; sleep 2
  done
  echo " timed out; ./webui.sh logs"; return 1
}

stop() {
  "$ENGINE" stop -t 10 mistral-webui mistral-searxng >/dev/null 2>&1 || true
  "$ENGINE" rm mistral-webui mistral-searxng >/dev/null 2>&1 || true
  echo "webui + searxng stopped (your data is kept in data/open-webui)"
}

status() {
  "$ENGINE" ps -a --filter name=mistral- --format '{{.Names}}\t{{.Status}}'
  if curl -sf "http://127.0.0.1:$WEBUI_PORT/health" >/dev/null; then echo "UI: ${G}http://$WEBUI_HOST:$WEBUI_PORT${N}"
  else echo "UI: down"; return 1; fi
}

cmd="${1:-help}"
case "$cmd" in
  start) start ;;
  stop) stop ;;
  restart) stop; start ;;
  status) status ;;
  logs) "$ENGINE" logs -f mistral-webui ;;
  configure) configure --force ;;
  update) "$ENGINE" pull "$WEBUI_IMAGE" && "$ENGINE" pull "$SEARX_IMAGE" && { stop; start; } ;;
  help|-h|--help) usage ;;
  *) echo "${R}unknown command '$cmd'${N}"; echo; usage; exit 2 ;;
esac
