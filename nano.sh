#!/usr/bin/env bash
# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview, MXFP4 GGUF) served by llama.cpp.
# OpenAI-compatible API on http://127.0.0.1:8080/v1. Run ./nano.sh help for the options.
set -euo pipefail
source "$(dirname "$0")/lib.sh"

PIDFILE="$RUN_DIR/nano.pid"; LOG="$RUN_DIR/nano.log"

# Defaults: environment / mistral.env first, then command-line options override them.
PORT="${NANO_PORT:-8080}"
CTX="${NANO_CTX:-131072}"
SLOTS="${NANO_SLOTS:-2}"
THREADS="${NANO_THREADS:-}"
PIN="${NANO_PIN:-auto}"
EFFORT="${NANO_EFFORT:-low}"
LOAD="${NANO_LOAD:-mmap}"
UBATCH="${NANO_UBATCH:-2048}"
CPU_FFN="${NANO_CPU_FFN:-0}"
MOE_CACHE="${NANO_MOE_CACHE:-}"
FAST="${NANO_FAST:-0}"
MOE_CPU_SHARE="${NANO_MOE_CPU_SHARE:-0.8}"
EXTRA="${NANO_EXTRA:-}"

usage() {
  cat <<EOF
${B}nano.sh${N} - run the Mistral 5 Nano model server (llama.cpp, OpenAI-compatible API)

${B}Usage:${N} ./nano.sh <command> [options]

${B}Commands:${N}
  start      Load the model and serve it on http://127.0.0.1:$PORT/v1
  stop       Stop the server
  restart    Stop, then start (takes the same options as start)
  status     Is it running? Health, GPU memory, model RAM residency
  logs       Follow the server log (run/nano.log)
  bench      Measure prompt and generation speed (server must be running)
  help       Show this help

${B}Options for start / restart:${N}
  --fast            Fastest setup: --ram plus a 256 MiB GPU expert cache, one thread per
                    performance core. ~51 tok/s instead of ~40, ~870 tok/s prompts instead
                    of ~710. Costs: ~70 s start, ~50 GB RAM shown as "used", 9.3 of 10 GB VRAM
                    (close GPU apps first), answers equivalent but not bit-identical.
  --ram             Load the weights into pinned RAM instead of memory-mapping the file:
                    ~25% faster prompts, ~70 s start, the model shows as "used" in free -h.
  --mmap            Memory-map the model file (default): fast start, the weights show as
                    "buff/cache" in free -h and Linux can reclaim them.
  --moe-cache MIB   GPU cache for the most used experts (default 0, 256 with --fast; 512 is
                    ~2% faster than 256 if ~250 MB more VRAM is free). Best with --ram.
  --long            262k-token context on a 10 GB GPU: dense layers move to the CPU and
                    smaller batches are used. Slower (about -40% prompt, -15% generation).
  --ctx N           Total context in tokens, shared by all slots (default $CTX)
  --slots N         Parallel conversations (default $SLOTS)
  --threads N       CPU threads (default: the performance cores, pinned, else 8)
  --no-pin          Do not pin threads to the performance cores (Intel hybrid CPUs)
  --effort LEVEL    Default reasoning effort: low, high or max (default $EFFORT)
  --port N          API port (default $PORT)
  -- ARGS...        Pass the rest straight to llama-server

${B}Environment / mistral.env:${N}
  NANO_FAST=0|1  NANO_LOAD=mmap|ram  NANO_PIN=auto|off  NANO_CTX  NANO_SLOTS  NANO_THREADS  NANO_EFFORT  NANO_PORT
  NANO_MOE_CACHE  NANO_MOE_CPU_SHARE  NANO_UBATCH  NANO_CPU_FFN  NANO_EXTRA ("extra llama-server args")

${B}Examples:${N}
  ./nano.sh start --fast
  ./nano.sh start --fast --moe-cache 512
  ./nano.sh restart --long --effort high
  ./nano.sh start -- --verbose
EOF
}

parse_opts() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --fast) FAST=1 ;;
      --ram) LOAD=ram ;;
      --mmap) LOAD=mmap ;;
      --long) CTX=262144; UBATCH=1024; CPU_FFN=99; MOE_CACHE=0 ;;
      --moe-cache) MOE_CACHE="${2:?--moe-cache needs a size in MiB}"; shift ;;
      --ctx) CTX="${2:?--ctx needs a number}"; shift ;;
      --slots) SLOTS="${2:?--slots needs a number}"; shift ;;
      --effort) EFFORT="${2:?--effort needs low, high or max}"; shift ;;
      --port) PORT="${2:?--port needs a number}"; shift ;;
      --threads) THREADS="${2:?--threads needs a number}"; shift ;;
      --no-pin) PIN=off ;;
      --) shift; EXTRA="$EXTRA $*"; break ;;
      -h|--help) usage; exit 0 ;;
      *) die "unknown option '$1' (see ./nano.sh help)" ;;
    esac
    shift
  done
  if [[ $FAST == 1 ]]; then LOAD=ram; MOE_CACHE="${MOE_CACHE:-256}"; fi
  MOE_CACHE="${MOE_CACHE:-0}"
  [[ $MOE_CACHE =~ ^[0-9]+$ ]] || die "--moe-cache needs a size in MiB"
  [[ $EFFORT =~ ^(low|high|max)$ ]] || die "--effort must be low, high or max"
  [[ $LOAD =~ ^(mmap|ram)$ ]] || die "NANO_LOAD must be mmap or ram"
}

# Intel hybrid CPUs (12th gen and later) list their performance cores in
# /sys/devices/cpu_core/cpus, e.g. "0-15". Pinning llama.cpp to them stops the slower
# efficiency cores from holding every token back (i7-14700K: +7%). Without the expert cache,
# all their hardware threads are fastest ("0-15"); with it, one per core ("0,2,4,...,14").
pcore_list() {
  [[ $PIN == auto && -r /sys/devices/cpu_core/cpus ]] || return 0
  if [[ $1 == all ]]; then cat /sys/devices/cpu_core/cpus; return 0; fi
  local cpu first seen=" " out=()
  for cpu in $(cpus_expand "$(cat /sys/devices/cpu_core/cpus)"); do
    first=$(cut -d, -f1 <"/sys/devices/system/cpu/cpu$cpu/topology/thread_siblings_list" | cut -d- -f1)
    [[ $seen == *" $first "* ]] && continue
    seen+="$first "; out+=("$first")
  done
  (IFS=,; echo "${out[*]}")
}
# "0-3,8" -> "0 1 2 3 8"
cpus_expand() {
  local part parts i
  IFS=, read -ra parts <<<"$1"
  for part in "${parts[@]}"; do for ((i = ${part%-*}; i <= ${part#*-}; i++)); do echo "$i"; done; done
}
# "0-7,16-23" -> number of CPUs and hex mask
cpus_count_mask() {
  local count=0 mask=0 part lo hi i parts
  IFS=, read -ra parts <<<"$1"
  for part in "${parts[@]}"; do
    lo=${part%-*}; hi=${part#*-}
    for ((i = lo; i <= hi; i++)); do count=$((count + 1)); mask=$((mask | 1 << i)); done
  done
  printf '%d 0x%x\n' "$count" "$mask"
}

running() { [[ -f $PIDFILE ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

start() {
  parse_opts "$@"
  if running; then echo "nano already running (pid $(cat "$PIDFILE")); use restart to change options"; return 0; fi
  local bin; bin="$(llama_bin)"
  [[ -x $bin/llama-server ]] || die "llama.cpp not found in $bin: run ./setup.sh first"
  [[ -f $MODEL_FILE ]] || die "model not found ($MODEL_FILE): run ./setup.sh first"
  mkdir -p "$RUN_DIR"

  local cudart; cudart="$(llama_cudart)"
  export LD_LIBRARY_PATH="$bin${cudart:+:$cudart}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

  local load_args=()
  [[ $LOAD == ram ]] && load_args=(-lm none)
  local cpu_args=() pcores count mask
  local per_core=all; (( MOE_CACHE > 0 )) && per_core=one
  if pcores="$(pcore_list $per_core)" && [[ -n $pcores ]]; then
    read -r count mask < <(cpus_count_mask "$pcores")
    THREADS="${THREADS:-$count}"
    cpu_args=(-C "$mask" --cpu-strict 1)
  fi
  THREADS="${THREADS:-8}"
  # -cmoe: the routed experts (most of the 53 GB) stay in RAM, everything else goes to the GPU.
  # The MoE cache keeps the most used experts in VRAM (and reuses the prompt compute buffer
  # while generating); 80% of the cache misses are computed by the CPU instead of uploaded.
  local moe_args=(-cmoe)
  (( MOE_CACHE > 0 )) && moe_args+=(--moe-cache-mib "$MOE_CACHE" --moe-cache-cpu-share "$MOE_CPU_SHARE")
  local ffn_args=()
  [[ $CPU_FFN != 0 ]] && ffn_args=(-ncffn "$CPU_FFN")

  # -ub 2048: ~2.5x faster prompt reading than the default.
  # shellcheck disable=SC2086 # EXTRA is split on purpose
  nohup "$bin/llama-server" -m "$MODEL_FILE" --alias "$MODEL_ALIAS" \
    -ngl 99 "${moe_args[@]}" -fa on "${ffn_args[@]}" "${load_args[@]}" \
    -c "$CTX" -np "$SLOTS" -t "$THREADS" "${cpu_args[@]}" -b 2048 -ub "$UBATCH" --kv-unified \
    --jinja --chat-template-file "$ROOT/config/chat-template.jinja" \
    --chat-template-kwargs "{\"reasoning_effort\":\"$EFFORT\"}" \
    --temp 1.0 --top-p 1.0 --min-p 0.005 \
    --host 127.0.0.1 --port "$PORT" $EXTRA >"$LOG" 2>&1 &
  echo $! >"$PIDFILE"
  echo "${D}load=$LOAD ctx=$CTX slots=$SLOTS effort=$EFFORT threads=$THREADS moe_cache=${MOE_CACHE}MiB${pcores:+ pinned to CPUs $pcores}${N}"
  echo -n "loading model (pid $!)"
  for _ in $(seq 1 900); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then echo " ${G}ready${N}: http://127.0.0.1:$PORT/v1"; return 0; fi
    if ! running; then
      echo " ${R}FAILED${N}, last log lines:"; tail -15 "$LOG"; rm -f "$PIDFILE"
      grep -q "out of memory" "$LOG" && echo "${Y}hint:${N} not enough GPU memory: close GPU apps, or try --moe-cache 0 or a smaller --ctx"
      return 1
    fi
    echo -n .; sleep 1
  done
  echo " timed out; see $LOG"; return 1
}

stop() {
  if ! running; then echo "nano not running"; rm -f "$PIDFILE"; return 0; fi
  local pid; pid="$(cat "$PIDFILE")"
  kill "$pid"
  for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  kill -0 "$pid" 2>/dev/null && kill -9 "$pid"
  rm -f "$PIDFILE"; echo "nano stopped"
}

status() {
  if ! running; then echo "nano not running"; return 1; fi
  local pid; pid="$(cat "$PIDFILE")"
  echo "nano ${G}running${N} (pid $pid) on http://127.0.0.1:$PORT/v1"
  echo "health: $(curl -s "http://127.0.0.1:$PORT/health")"
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/GPU:    /'
  # RssFile = memory-mapped model pages in RAM, RssAnon = memory llama.cpp allocated itself.
  awk '/RssAnon|RssFile/ {printf "RAM:    %s %.1f GiB\n", $1, $2/1048576}' "/proc/$pid/status"
}

cmd="${1:-help}"; shift || true
case "$cmd" in
  start) start "$@" ;;
  stop) stop ;;
  restart) stop; start "$@" ;;
  status) status ;;
  logs) tail -f "$LOG" ;;
  bench) python3 -I "$ROOT/tools/bench.py" --port "$PORT" "$@" ;;
  help|-h|--help) usage ;;
  *) echo "${R}unknown command '$cmd'${N}"; echo; usage; exit 2 ;;
esac
