#!/usr/bin/env bash
# One-time setup: check requirements, download llama.cpp and the model, pull the UI images.
# Safe to run again: finished steps are skipped, interrupted downloads resume.
set -euo pipefail
source "$(dirname "$0")/lib.sh"

BACKEND="${LLAMA_BACKEND:-auto}"
GET_MODEL=1; VERIFY=1; PULL=1

usage() {
  cat <<EOF
${B}setup.sh${N} - install everything Mistral 5 Nano needs, in this folder only

${B}Usage:${N} ./setup.sh [options]

  --backend B     llama.cpp build: cuda13, cuda12, vulkan or cpu (default: auto-detect)
  --skip-model    Do not download the model
  --no-verify     Skip the sha256 check of the model files (it reads all 53 GB once)
  --no-images     Do not pull the Open WebUI / SearXNG container images
  -h, --help      Show this help

Downloads: llama.cpp $LLAMA_VERSION (~0.3-0.7 GB), the model (~53 GB) from
huggingface.co/$MODEL_REPO, and the container images (~5 GB).
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend) BACKEND="${2:?--backend needs a value}"; shift ;;
    --skip-model) GET_MODEL=0 ;;
    --no-verify) VERIFY=0 ;;
    --no-images) PULL=0 ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option '$1' (see ./setup.sh --help)" ;;
  esac
  shift
done

# --- requirements -----------------------------------------------------------------
info "checking requirements"
[[ $(uname -s) == Linux ]] || die "Linux only"
case "$(uname -m)" in
  x86_64) ARCH=x64 ;;
  aarch64) ARCH=arm64 ;;
  *) die "unsupported CPU architecture $(uname -m)" ;;
esac
for c in curl tar sha256sum; do command -v "$c" >/dev/null || die "missing command: $c"; done
ENGINE="$(container_engine)" || die "podman (recommended) or docker is required for the chat UI"
echo "  container engine: $ENGINE"

ram_gib=$(awk '/MemTotal/ {printf "%d", $2/1048576}' /proc/meminfo)
echo "  RAM: $ram_gib GiB"
(( ram_gib >= 60 )) || warn "the model needs ~53 GB of RAM plus room for your system: 64 GB or more is recommended"

mkdir -p "$MODEL_DIR"
disk_gib=$(df -BG --output=avail "$MODEL_DIR" | tail -1 | tr -dc 0-9)
echo "  free disk: $disk_gib GiB"

GPU_CUDA=""
if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
  GPU_CUDA=$(nvidia-smi | grep -oE 'CUDA Version: [0-9]+' | grep -oE '[0-9]+$' || true)
  vram_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -dc 0-9)
  echo "  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), $((vram_mib / 1024)) GiB, driver CUDA $GPU_CUDA"
  (( vram_mib >= 9500 )) || warn "less than 10 GB of VRAM: start with a smaller context, e.g. ./nano.sh start --ctx 32768"
else
  echo "  GPU: no NVIDIA GPU found"
fi

if [[ $BACKEND == auto ]]; then
  if [[ -n $GPU_CUDA ]] && (( GPU_CUDA >= 13 )); then BACKEND=cuda13
  elif [[ -n $GPU_CUDA ]] && (( GPU_CUDA >= 12 )); then BACKEND=cuda12
  elif command -v vulkaninfo >/dev/null; then BACKEND=vulkan
  else BACKEND=cpu; fi
fi
case "$BACKEND" in
  cuda13) FLAVOR="cuda-13.5" ;;
  cuda12) FLAVOR="cuda-12.8" ;;
  vulkan) FLAVOR="vulkan" ;;
  cpu) FLAVOR="" ;;
  *) die "unknown backend '$BACKEND' (cuda13, cuda12, vulkan or cpu)" ;;
esac
[[ $BACKEND == cuda12 && $ARCH == arm64 ]] && die "no cuda12 build for arm64: use --backend cuda13"
[[ $BACKEND == cpu ]] && warn "CPU-only backend: it works, but expect slow prompt reading"
echo "  llama.cpp backend: $BACKEND"

# --- llama.cpp --------------------------------------------------------------------
REL="https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_VERSION"
fetch_extract() { # name of a release tarball
  local tgz="$ROOT/llama.cpp/$1"
  curl -fL --retry 3 -C - -o "$tgz" "$REL/$1" || die "download failed: $REL/$1"
  tar xzf "$tgz" -C "$ROOT/llama.cpp" && rm -f "$tgz"
}
mkdir -p "$ROOT/llama.cpp"
if [[ -x $(llama_bin)/llama-server ]]; then
  info "llama.cpp $LLAMA_VERSION already installed"
else
  info "downloading llama.cpp $LLAMA_VERSION ($BACKEND)"
  fetch_extract "llama-$LLAMA_VERSION-bin-ubuntu${FLAVOR:+-$FLAVOR}-$ARCH.tar.gz"
  [[ $BACKEND == cuda* ]] && fetch_extract "cudart-llama-$LLAMA_VERSION-bin-ubuntu-$FLAVOR-$ARCH.tar.gz"
  [[ -x $(llama_bin)/llama-server ]] || die "llama-server not found after extracting"
fi

# --- model ------------------------------------------------------------------------
if (( GET_MODEL )); then
  HF="https://huggingface.co/$MODEL_REPO/resolve/$MODEL_REVISION"
  files=("$MODEL_NAME.sha256" "$MODEL_NAME/LICENSE.md"
         "$MODEL_NAME/$MODEL_NAME-00001-of-00002.gguf" "$MODEL_NAME/$MODEL_NAME-00002-of-00002.gguf")
  info "model: $MODEL_REPO ($MODEL_NAME)"
  need=0
  for f in "${files[@]}"; do [[ -s $MODEL_DIR/$f ]] || need=1; done
  if (( need )) && (( disk_gib < 55 )); then
    warn "only $disk_gib GiB free in $MODEL_DIR; the model needs ~53 GB"
  fi
  for f in "${files[@]}"; do
    dest="$MODEL_DIR/$f"
    if [[ -s $dest && ! -f $dest.part ]]; then echo "  have $f"; continue; fi
    echo "  downloading $f"
    mkdir -p "$(dirname "$dest")"; touch "$dest.part"
    curl -fL --retry 5 -C - -o "$dest" "$HF/$f" || die "download failed: $f (run ./setup.sh again to resume)"
    rm -f "$dest.part" "$MODEL_DIR/.verified"
  done
  if (( VERIFY )) && [[ ! -f $MODEL_DIR/.verified ]]; then
    info "verifying checksums (reads 53 GB, a few minutes)"
    (cd "$MODEL_DIR/$MODEL_NAME" && sha256sum -c "../$MODEL_NAME.sha256") ||
      die "checksum mismatch: delete the bad file in $MODEL_DIR/$MODEL_NAME and run ./setup.sh again"
    touch "$MODEL_DIR/.verified"
  fi
fi

# --- container images -------------------------------------------------------------
if (( PULL )); then
  info "pulling container images"
  "$ENGINE" pull "${WEBUI_IMAGE:-ghcr.io/open-webui/open-webui:main}" >/dev/null
  "$ENGINE" pull "${SEARX_IMAGE:-docker.io/searxng/searxng:latest}" >/dev/null
fi

[[ -f $ROOT/mistral.env ]] || cp "$ROOT/mistral.env.example" "$ROOT/mistral.env"
info "${G}done.${N} Start everything with: ${B}./mistral.sh up${N}  (then open http://127.0.0.1:${WEBUI_PORT:-3000})"
