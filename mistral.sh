#!/usr/bin/env bash
# The whole stack: Mistral 5 Nano (llama.cpp) + Open WebUI + SearXNG. Run ./mistral.sh help.
set -euo pipefail
cd "$(dirname "$0")"
source ./lib.sh

usage() {
  cat <<EOF
${B}mistral.sh${N} - run Mistral 5 Nano locally with a chat UI

${B}Usage:${N} ./mistral.sh <command> [options]

${B}Commands:${N}
  setup      Check requirements, download llama.cpp and the model (~53 GB)
  up         Start the model server, then the UI
  down       Stop the UI, then the model server
  restart    down, then up
  status     Show what is running
  logs       Follow the model server log
  help       Show this help

${B}Options for up / restart${N} are passed to the model server, for example:
  ./mistral.sh up --fast            fastest setup (~51 tok/s, more RAM and VRAM)
  ./mistral.sh up --long       262k-token context

Each part also has its own script: ./nano.sh help, ./webui.sh help, ./setup.sh --help
EOF
}

cmd="${1:-help}"; shift || true
case "$cmd" in
  setup) ./setup.sh "$@" ;;
  up) ./nano.sh start "$@" && ./webui.sh start ;;
  down) ./webui.sh stop; ./nano.sh stop ;;
  restart) ./webui.sh stop; ./nano.sh restart "$@" && ./webui.sh start ;;
  status) ./nano.sh status || true; ./webui.sh status || true ;;
  logs) ./nano.sh logs ;;
  help|-h|--help) usage ;;
  *) echo "${R}unknown command '$cmd'${N}"; echo; usage; exit 2 ;;
esac
