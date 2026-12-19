# Benchmarks

Tuning of `nano.sh` for **generation speed (output tokens/s)**. The model and its quantization were not changed, so output quality was not traded for speed: no smaller quant, no fewer active experts, same sampling.

## Machine

| | |
|---|---|
| CPU | Intel i7-14700K: 8 performance cores (CPUs 0-15 with hyperthreading) + 12 efficiency cores (CPUs 16-27) |
| RAM | 94 GiB DDR5-5600 |
| GPU | RTX 3080 10 GB, driver 620.85 |
| llama.cpp | b13494, CUDA 13.5 build |
| Model | NemoChonk-Nano-95B-A7B-Preview, MXFP4_MOE (AtomicChat GGUF) |

Common settings: `-ngl 99 -ot exps=CPU -fa on -b 2048 -ub 2048 --kv-unified -np 2`, temperature 1.0, top-p 1.0, min-p 0.005.

## Method

`tools/bench_chat.py` sends 4 realistic chat requests (Python code, a French explanation, a reasoning puzzle, a technical comparison) with `reasoning_effort: high`. Each request generates up to 600 tokens, reasoning included, with the server's normal sampling. The value reported is the median generation speed of the 4 requests. Each configuration was run on a fresh server start.

Realistic prompts matter for speculative decoding, whose gain depends on how predictable the text is. Synthetic or repetitive prompts make it look much better than it is.

The tests ran at 64k context (32k for the MTP tests): other applications were using ~700 MB of VRAM at the time, so 131k no longer fit. Context size reserves memory but does not change speed: 32k and 64k gave the same results (40.5 vs 40.4 tok/s).

## Results

### CPU threads

| Configuration | Generation | vs baseline |
|---|---|---|
| 6 threads | 34.8 tok/s | -8% |
| **8 threads (old default)** | **37.9 tok/s** | baseline |
| 12 threads | 36.4 tok/s | -4% |
| 16 threads | 36.0 tok/s | -5% |
| 20 threads | 33.1 tok/s | -13% |
| 8 threads, `--poll 100` | 38.1 tok/s | +0% |
| 8 threads pinned, one per performance core (`-C 0x5555 --cpu-strict 1`) | 39.3 tok/s | +4% |
| **16 threads pinned to the performance cores (`-C 0xffff --cpu-strict 1`)** | **40.4 tok/s** | **+7%** |

Without pinning, the OS also schedules threads on the efficiency cores, which are slower. Every token then waits for the slowest thread. Pinned to the performance cores, more threads help.

### Model loading

| Configuration | Generation | Prompt reading (3k tokens) |
|---|---|---|
| mmap (default), 16 pinned | 40.4 tok/s | 706 tok/s |
| `--ram`, 16 pinned | 40.4 tok/s | ~900 tok/s (measured unpinned) |

`--ram` does not change generation speed. It reads long prompts ~25% faster, and startup takes ~2 min instead of seconds.

### Speculative decoding

Speculative decoding drafts tokens cheaply and has the model verify them in one batch. It does not change the output, but on this setup it is slower:

| Configuration | Generation | Drafts accepted |
|---|---|---|
| no speculation (32k context) | 40.5 tok/s | |
| MTP sidecar, 3 tokens drafted | 24.9 tok/s | 35% |
| MTP sidecar, 2 tokens drafted | 29.9 tok/s | 51% |
| MTP sidecar, 1 token drafted | 34.9 tok/s | 63% |
| n-gram (`--spec-type ngram-mod`), 8 threads pinned | 39.4 tok/s | |

The MTP sidecar is `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` from [ggml-org](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF), with `-otd exps=CPU`. It loses because generation speed is limited by RAM bandwidth: each token reads its 10 experts from RAM. Verifying k drafted tokens at once means reading up to 10k different experts, so a batch costs almost k times a single token, and the rejected drafts are wasted. Speculative decoding helps when the whole model fits in VRAM, not when the experts stay in RAM.

N-gram speculation only finds drafts when the output repeats earlier text (code edits, quoting). On ordinary chat it changes nothing.

### Not tried

- **Experts on the GPU** (`-ncmoe`): each layer's experts weigh ~1.3 GB, and the GPU is already full at 131k context. This only helps on GPUs with more VRAM.
- **Fewer active experts, a smaller quant, or lower reasoning effort:** each would be faster but would reduce answer quality.

## Result

`nano.sh` now pins its threads to the performance cores automatically on Intel hybrid CPUs, using `/sys/devices/cpu_core/cpus`, with one thread per hardware thread. It went from **37.9 to 40.4 tok/s (+7%)** with no settings to change. Use `--no-pin` or `NANO_PIN=off` to disable it, and `--threads N` to override the count. On other CPUs, the behavior stays as before (8 threads, not pinned).

To reproduce:

```bash
./nano.sh start
python3 tools/bench_chat.py --label mine   # generation on realistic chat
./nano.sh bench                            # prompt reading + generation on a fixed 3k prompt
```
