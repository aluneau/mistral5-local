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

### "free -h only shows a few GB used: is the model really in RAM?"

Yes. By default llama.cpp **memory-maps** the model file. Linux counts those pages as `buff/cache`, not `used`, even while the model is using them. To check:

```bash
./nano.sh status                         # RssFile = model pages in RAM
fincore models/nemochonk-nano/*/*.gguf   # RES = SIZE means fully loaded
```

To have the weights copied into llama.cpp's own memory instead, start with `--ram` (see the benchmarks below).

## Usage

```
./mistral.sh up | down | restart | status | logs | setup | help
./nano.sh    start | stop | restart | status | logs | bench | help    # model server only
./webui.sh   start | stop | restart | status | logs | configure | update | help   # UI only
```

Model server options (`./nano.sh start ...`, also accepted by `./mistral.sh up ...`):

| Option | What it does |
|---|---|
| `--ram` | Copy the weights into RAM instead of memory-mapping. Faster prompts, ~2 min start. |
| `--mmap` | Memory-map the file (default). Fast start once the file is in the page cache. |
| `--long` | 262k-token context on a 10 GB GPU (experimental, see below). |
| `--ctx N` | Total context in tokens, shared by all slots (default 131072). |
| `--slots N` | Parallel conversations (default 2). |
| `--threads N` / `--no-pin` | CPU threads; disable pinning to performance cores. |
| `--effort low\|high\|max` | Default reasoning effort (default `low`). |
| `--port N` | API port (default 8080). |
| `-- ARGS` | Pass the rest to `llama-server`. |

To keep your preferences, edit `mistral.env`, which `setup.sh` creates from [`mistral.env.example`](mistral.env.example). For example, set `NANO_LOAD=ram` or `WEBUI_HOST=0.0.0.0` there.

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

Measured on an i7-14700K, 94 GiB DDR5-5600 and an RTX 3080 10 GB. Generation was measured on realistic chat requests with reasoning (`tools/bench_chat.py`), and prompt reading on a 3k-token prompt (`./nano.sh bench`).

| Configuration | Generation | Prompt reading |
|---|---|---|
| old default (8 threads) | 37.9 tok/s | 723 tok/s |
| **default now** (threads pinned to performance cores) | **40.4 tok/s** | 706 tok/s |
| `--ram` | 40.4 tok/s | ~900 tok/s |
| `--long` (262k context) | ~31 tok/s | 506 tok/s |

On Intel hybrid CPUs (12th gen and later), `nano.sh` pins its threads to the performance cores automatically. That alone gives +7% generation speed. Generation is limited by RAM bandwidth, because the experts are read from RAM for every token. For the same reason, speculative decoding (MTP or n-gram) makes it slower here. See [BENCHMARKS.md](BENCHMARKS.md) for every configuration tested and why.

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

- **`out of memory` when starting:** the context doesn't fit in VRAM. Use a smaller `--ctx`, close other GPU apps, or try `--long`.
- **The UI shows no model:** the model server isn't running (`./nano.sh status`). Start it, then reload the page.
- **Slow first answer after a reboot (mmap mode):** the model file is read from disk the first time. Later answers are fast.
- **Logs:** `./nano.sh logs` (model) and `./webui.sh logs` (UI). The model log is `run/nano.log`.

## Credits and licenses

- **Model:** [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) by Mistral AI, under the *Mistral 5 Ecosystem Open-Weight License*. That license is MIT-like for personal and internal use, but requires a commercial license from Mistral for "Model as a Service" businesses or companies with more than $1B in revenue. `setup.sh` downloads the license next to the model (`models/nemochonk-nano/*/LICENSE.md`); read it before using the model.
- **GGUF quantization:** [AtomicChat/NemoChonk-Nano-95B-A7B-GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF) (`MXFP4_MOE`), pinned to revision `bba6846`.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), [Open WebUI](https://github.com/open-webui/open-webui) (see its license), [SearXNG](https://github.com/searxng/searxng) (AGPL-3.0).
- The scripts in this repository are under the [MIT license](LICENSE). This project is not affiliated with Mistral AI.
