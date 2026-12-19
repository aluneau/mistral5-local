# Shared settings for setup.sh, nano.sh, webui.sh and mistral.sh. Sourced, not run.
# Pinned versions live here; your own overrides go in mistral.env (see mistral.env.example).

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# llama.cpp release (prebuilt binaries from github.com/ggml-org/llama.cpp/releases).
LLAMA_VERSION="b13494"

# Model: Mistral's NemoChonk-Nano-95B-A7B-Preview, GGUF quantization by AtomicChat (MXFP4 experts).
MODEL_REPO="AtomicChat/NemoChonk-Nano-95B-A7B-GGUF"
MODEL_REVISION="bba6846a4e3ac82f21905d03d70607fab2810fda"
MODEL_NAME="NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE"
MODEL_DIR="$ROOT/models/nemochonk-nano"
MODEL_FILE="$MODEL_DIR/$MODEL_NAME/$MODEL_NAME-00001-of-00002.gguf"
MODEL_ALIAS="mistral-5-nano"
# Layers that have routed experts (ffn_up_exps / ffn_down_exps), used by nano.sh --gpu-experts.
MODEL_MOE_LAYERS="3 4 5 7 8 9 10 12 13 14 15 17 18 19 20 22 23 24 25 27 28 29 30 32 33 34 36 37"

RUN_DIR="$ROOT/run"
DATA_DIR="$ROOT/data"

# User overrides (not committed).
if [[ -f "$ROOT/mistral.env" ]]; then
  set -a; source "$ROOT/mistral.env"; set +a
fi

# Terminal colors, only when printing to a terminal.
if [[ -t 1 ]]; then B=$'\e[1m'; D=$'\e[2m'; G=$'\e[32m'; Y=$'\e[33m'; R=$'\e[31m'; N=$'\e[0m'
else B=; D=; G=; Y=; R=; N=; fi
info() { echo "${G}==>${N} $*"; }
warn() { echo "${Y}warning:${N} $*" >&2; }
die()  { echo "${R}error:${N} $*" >&2; exit 1; }

# Directory of the extracted llama.cpp binaries, and the CUDA runtime next to it (CUDA builds only).
llama_bin()    { echo "$ROOT/llama.cpp/llama-$LLAMA_VERSION"; }
llama_cudart() { compgen -G "$ROOT/llama.cpp/cudart-llama-$LLAMA_VERSION-*" | head -1 || true; }

# podman if available, else docker.
container_engine() {
  if [[ -n "${CONTAINER_ENGINE:-}" ]]; then echo "$CONTAINER_ENGINE"
  elif command -v podman >/dev/null; then echo podman
  elif command -v docker >/dev/null; then echo docker
  else return 1; fi
}
