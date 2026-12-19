# Mistral 5 Nano, locally on Linux

Run Mistral's **NemoChonk-Nano-95B-A7B-Preview** ("Mistral 5 Nano") on your own Linux machine. You get a ChatGPT-style web UI with private web search, using a single consumer GPU and enough RAM.

- **Model server:** [llama.cpp](https://github.com/ggml-org/llama.cpp) (prebuilt release, nothing to compile) serves an OpenAI-compatible API on `http://127.0.0.1:8080/v1`.
- **Chat UI:** [Open WebUI](https://github.com/open-webui/open-webui) on `http://127.0.0.1:3000`. Accounts, chats and settings persist on disk.
- **Web search:** a local [SearXNG](https://github.com/searxng/searxng) instance. The model decides when to search or open a page.

Everything (binaries, model, data) stays inside this folder. Nothing is installed system-wide.

```bash
git clone https://github.com/aluneau/mistral5-local.git
cd mistral5-local
./setup.sh          # checks your machine, downloads ~55 GB
./mistral.sh up     # starts the model + UI
# open http://127.0.0.1:3000 and create your account (the first one becomes admin)
```

## Requirements

| | Minimum | Tested with |
|---|---|---|
| OS | Linux, x86_64 (arm64 should work) | CachyOS (Arch) |
| RAM | **64 GB** (the model takes ~53 GB) | 94 GiB |
| GPU | NVIDIA, **10 GB VRAM** for the default 131k context | RTX 3080 10 GB, driver 620 |
| Disk | ~60 GB free (model 53 GB + llama.cpp + images) | |
| Software | `bash`, `curl`, `tar`, `sha256sum`, `python3`, **podman** (or docker) | podman 6.2 |

- **No CUDA toolkit needed.** The llama.cpp release ships the CUDA runtime it needs. You only need the NVIDIA driver: CUDA 13 builds need a driver that reports `CUDA Version: 13.x` in `nvidia-smi`, and older drivers get the CUDA 12 build automatically.
- **No NVIDIA GPU?** `./setup.sh --backend vulkan` (AMD/Intel) or `--backend cpu` should work, but this setup was only tested on NVIDIA. CPU-only is much slower at reading prompts.
- **Less VRAM?** Use a smaller context: `./nano.sh start --ctx 32768`.
- Install podman with `sudo pacman -S podman` (Arch), `sudo apt install podman` (Debian/Ubuntu) or `sudo dnf install podman` (Fedora). Docker also works; set `CONTAINER_ENGINE=docker` if you have both.

## How it fits in a single GPU

The model is a 95B-parameter mixture-of-experts: 512 experts, of which 10 are used per token, plus a shared expert. About 7B parameters are active per token. Its attention layers are mostly replaced by state-space layers, so the KV cache is small.

- The **routed experts** (most of the 53 GB) stay in **system RAM** and run on the CPU (`-ot exps=CPU`).
- Everything else runs on the **GPU**: attention, state-space layers, shared expert, KV cache.

### Where the model sits in RAM

By default llama.cpp **memory-maps** the model file. Linux counts those pages as `buff/cache`, not `used`, even while the model is using them, and can reclaim them if another program needs the RAM. With `--ram` or `--fast`, the weights are copied into pinned RAM instead, so `free -h` shows ~50 GB as "used". To check:

```bash
./nano.sh status                         # RssFile = model pages in RAM
fincore models/nemochonk-nano/*/*.gguf   # RES = SIZE means fully loaded
```



## Usage

```
./mistral.sh up | down | restart | status | logs | setup | help
./nano.sh    start | stop | restart | status | logs | bench | help    # model server only
./webui.sh   start | stop | restart | status | logs | configure | update | help   # UI only
```

Model server options (`./nano.sh start ...`, also accepted by `./mistral.sh up ...`):

| Option | What it does |
|---|---|
| `--fast` | Fastest setup: `--ram` + 256 MiB GPU expert cache + one thread per performance core. See [Default or fast?](#default-or-fast). |
| `--ram` | Load the weights into pinned RAM (~70 s start, ~25% faster prompts). |
| `--mmap` | Memory-map the file (default). Fast start, RAM stays reclaimable. |
| `--moe-cache MIB` | Size of the GPU expert cache (default 0, 256 with `--fast`, 512 if VRAM allows). |
| `--long` | 262k-token context on a 10 GB GPU (experimental, see below). |
| `--ctx N` | Total context in tokens, shared by all slots (default 131072). |
| `--slots N` | Parallel conversations (default 2). |
| `--threads N` / `--no-pin` | CPU threads (default: the performance cores, pinned); disable pinning. |
| `--effort low\|high\|max` | Default reasoning effort (default `low`). |
| `--port N` | API port (default 8080). |
| `-- ARGS` | Pass the rest to `llama-server`. |

To keep your preferences, edit `mistral.env`, which `setup.sh` creates from [`mistral.env.example`](mistral.env.example). For example, set `NANO_FAST=1` or `WEBUI_HOST=0.0.0.0` there.

### Using the API directly

Any OpenAI-compatible client works:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "mistral-5-nano",
  "messages": [{"role": "user", "content": "Bonjour !"}],
  "chat_template_kwargs": {"reasoning_effort": "high"}
}'
```

## Benchmarks

Measured at the default 131k context on an i7-14700K, 94 GiB DDR5-5600 and an RTX 3080 10 GB. Generation was measured on realistic chat requests with reasoning (`tools/bench_chat.py`), and prompt reading on a 3k-token prompt (`./nano.sh bench`).

| Configuration | Generation | Prompt reading |
|---|---|---|
| first version (`-ot exps=CPU`, 8 threads, mmap) | 37.9 tok/s | 723 tok/s |
| **default**: + threads pinned to the performance cores | **40.1 tok/s** | **~710 tok/s** |
| `--ram` | 40.6 tok/s | 896 tok/s |
| **`--fast`**: pinned RAM + GPU expert cache 256 MiB + one thread per performance core | **51.1 tok/s** | **870 tok/s** |
| `--fast --moe-cache 512` (needs ~250 MB more VRAM) | 52.1 tok/s | 880 tok/s |

`--fast` gives **+27% generation and +20% prompt reading** over the default, with the same model, quantization, sampling and context.

- **The biggest win is llama.cpp's MoE expert cache.** It keeps the most used experts in VRAM and reuses the prompt compute buffer while generating. About 53% of expert reads hit the cache, and the CPU computes 80% of the misses instead of uploading them over PCIe.
- **Answers stay equivalent.** Cached experts are computed on the GPU, so rounding differs slightly and the text is not bit-identical to running without the cache. Nothing is dropped and no quantization is reduced. In a temperature-0 check, the answers stayed the same and correct.
- **Speculative decoding (MTP, n-gram) makes it slower here.** Generation is limited by RAM bandwidth, and checking several tokens at once reads many more experts.

See [BENCHMARKS.md](BENCHMARKS.md) for every configuration tested and why.

## Default or fast?

The default keeps the machine usable for other things. `--fast` is the best setup measured, for when the PC is mostly running the model.

| | Default (`./mistral.sh up`) | Fast (`./mistral.sh up --fast`) |
|---|---|---|
| Generation | ~40 tok/s | **~51 tok/s** (52 with `--moe-cache 512`) |
| Prompt reading | ~710 tok/s | **~870 tok/s** |
| Startup | a few seconds once the file is in the page cache | ~70 s every time |
| RAM | ~53 GB in `buff/cache`: Linux can reclaim it, and stops and restarts are cheap | ~50 GB pinned as `used`: other programs can't get it back while the server runs |
| VRAM (10 GB GPU, 131k context) | ~9.0 GB | ~9.3 GB (~9.6 GB with 512): close browsers and game launchers first, or it fails with `out of memory` |
| CPU | the 8 performance cores, both hardware threads each | one thread per performance core |
| Output | reference | equivalent answers, not bit-identical: cached experts run on the GPU, so rounding differs slightly |

Neither changes the model, its quantization, the number of experts or the reasoning effort.

**How `--fast` works:** llama.cpp's MoE expert cache (`--moe-cache-mib 256`) keeps the most used experts in VRAM, so about 53% of expert reads skip RAM. It also reuses the prompt compute buffer while generating. For the misses, the CPU computes 80% from RAM (`--moe-cache-cpu-share 0.8`), because reading RAM is faster than uploading the expert over PCIe. Pinned RAM (`-lm none`) is what lets the cache reach that speed.

To make it permanent, put `NANO_FAST=1` in `mistral.env`. If it doesn't fit in VRAM, use the default.

## Context length

The model supports up to 1M tokens. On a 10 GB GPU the limit comes from the compute buffers, which grow with the context:

- **131k** (default) fits, with full speed.
- **262k** does not fit with the default settings. `--long` makes it fit by moving the dense FFN layers to the CPU and halving the batch size, at the cost of speed. It was tested up to ~117k tokens of an actual prompt without running out of memory, but not yet filled to 262k, so treat it as experimental.

If the UI says *"request exceeds the available context size"*, the conversation (including web pages the model opened) is too long. Start a new chat, or restart with a larger `--ctx` if your GPU has room.

## Your data, and persistence

Everything the UI stores is in `data/open-webui/`: accounts, chats, uploaded files, settings changed in the Admin Panel, and the login secret (so restarts don't log you out). It survives `./webui.sh restart` and `./webui.sh update`. **Back up that folder** to keep your history.

The container settings in `webui.sh` (model endpoint, web search, ...) only seed the first start. After that, the values in the Admin Panel win.

The model preset (web search on by default, native function calling, a trimmed tool list) is applied automatically once your admin account exists. `./webui.sh configure` re-applies it and overwrites your own edits to that model.

## Access from other devices

By default the UI only listens on `127.0.0.1`. To reach it from your phone or another PC on your network, set `WEBUI_HOST=0.0.0.0` in `mistral.env` and run `./webui.sh restart`. Anyone on that network can then reach the login page. New sign-ups wait for admin approval. The model API itself always stays on `127.0.0.1`.

## Files

| Path | |
|---|---|
| `setup.sh` | Requirement checks, downloads (resumable), checksum verification |
| `mistral.sh` | Whole stack: `up` / `down` / `status` |
| `nano.sh` | Model server (llama.cpp) |
| `webui.sh` | Open WebUI + SearXNG containers |
| `lib.sh` | Pinned versions (llama.cpp release, model revision) and shared helpers |
| `config/chat-template.jinja` | Mistral's chat template, relaxed for Open WebUI (see below) |
| `config/chat-template.mistral-original.jinja` | The original template, for reference |
| `config/webui-model.py` | Open WebUI model preset |
| `config/searxng/settings.yml` | SearXNG settings (JSON output for Open WebUI) |
| `tools/bench.py`, `tools/bench_chat.py` | Speed benchmarks (fixed prompt / realistic chat) |
| `BENCHMARKS.md` | Tuning results |

Downloaded or generated and not in git: `llama.cpp/`, `models/`, `data/`, `run/`, `mistral.env`, `config/searxng/.secret`.

**Chat template changes:** Open WebUI sometimes sends message orderings and content types that Mistral's original template rejects with an error. Examples are system/developer messages for RAG, tool results, and empty assistant turns from aborted replies. The modified template accepts `developer` as a system role, drops the strict user/assistant alternation check, and skips empty assistant turns instead of failing.

## Troubleshooting

- **`out of memory` when starting:** other apps (browser, game launchers) are using VRAM. Close them, or start without `--fast`, or with a smaller `--ctx`.
- **The UI shows no model:** the model server isn't running (`./nano.sh status`). Start it, then reload the page.
- **Slow start after a reboot:** the 53 GB model file is read from disk the first time. Later starts take ~70 s.
- **Logs:** `./nano.sh logs` (model) and `./webui.sh logs` (UI). The model log is `run/nano.log`.

## Credits and licenses

- **Model:** [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) by Mistral AI, under the *Mistral 5 Ecosystem Open-Weight License*. That license is MIT-like for personal and internal use, but requires a commercial license from Mistral for "Model as a Service" businesses or companies with more than $1B in revenue. `setup.sh` downloads the license next to the model (`models/nemochonk-nano/*/LICENSE.md`); read it before using the model.
- **GGUF quantization:** [AtomicChat/NemoChonk-Nano-95B-A7B-GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF) (`MXFP4_MOE`), pinned to revision `bba6846`.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), [Open WebUI](https://github.com/open-webui/open-webui) (see its license), [SearXNG](https://github.com/searxng/searxng) (AGPL-3.0).
- The scripts in this repository are under the [MIT license](LICENSE). This project is not affiliated with Mistral AI.
