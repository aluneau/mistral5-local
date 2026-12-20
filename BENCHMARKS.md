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

Common settings: `-ngl 99 -ot exps=CPU -fa on -b 2048 -ub 2048 --kv-unified -np 2`, temperature 1.0, top-p 1.0, min-p 0.005. Everything except the routed experts (attention, state-space layers, shared expert, KV cache) is on the GPU; the routed experts, most of the ~53 GB, stay in RAM.

## Method

Two scripts in `tools/` talk to the running `llama-server` over HTTP and read the `timings` object that llama.cpp returns with every response. They only measure: they never start or configure the server, so each configuration is started by hand (or with `nano.sh` options) on a fresh server, then benchmarked.

**Generation speed: `tools/bench_chat.py`** (the number in every "Generation" column)

- Sends 4 fixed chat requests to `/v1/chat/completions`, one after the other: a Python coding task, a French explanation, a reasoning puzzle and a technical comparison.
- Each request asks for `reasoning_effort: high` (the server default is `low`), `max_tokens` 600 and a fixed seed (1000 to 1003). The 600 tokens include the reasoning.
- Sampling is the server's normal sampling (temperature 1.0, top-p 1.0, min-p 0.005), so the text is the same kind the UI gets.
- For each request it prints `predicted_per_second`, then the **median** of the 4 (and the mean). With speculative decoding it also sums `draft_n` / `draft_n_accepted` into an acceptance rate.
- Options: `--port`, `--tokens`, `--effort`, `--label`.

Realistic prompts matter for speculative decoding, whose gain depends on how predictable the text is. Synthetic or repetitive prompts make it look much better than it is.

**Prompt reading: `tools/bench.py`**, run by `./nano.sh bench` (the number in every "Prompt" column)

- Builds one synthetic prompt: "Summarize the following text" followed by a 2-sentence paragraph repeated 120 times, about 3,100 tokens.
- Sends it 3 times to the raw `/completion` endpoint with `cache_prompt: false` and a different `[i]` prefix, so the whole prompt is read again each run.
- Asks for 512 tokens with `ignore_eos: true` and temperature 0, so every run generates exactly 512 tokens.
- Prints prompt and generation speed per run, then the median of each. Its generation figure is not the one reported here: the repeated text is easier to predict than real chat and the output is greedy.
- Options: `--port`, `--runs`, `--repeat` (prompt size), `--tokens`, `--label`.

**Limits to keep in mind**

- **Context size is allocated, not filled.** "131k context" is the `-c` value. The benchmark conversations are short (a few hundred tokens of prompt, 600 generated), so the speeds are those of the start of a conversation. Generation slows down as a conversation grows, partly because sparse attention is not used yet (see below).
- **Run-to-run noise is about ±0.5 tok/s.** Each configuration was measured once (4 requests). For example, the same `--fast` setup gave 51.5 in the tuning table and 51.1 when measured again through `nano.sh --fast`. Differences under ~1 tok/s are not significant.
- **Outputs differ between configurations** at temperature 1.0 (and the expert cache changes GPU rounding), so the 4 answers do not have exactly the same length or content from one row to the next.

The round 1 tests ran at 64k context (32k for the MTP tests): other applications were using ~700 MB of VRAM at the time, so 131k no longer fit. Context size reserves memory but does not change speed: 32k and 64k gave the same results (40.5 vs 40.4 tok/s). Round 2 ran at 131k.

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

## Round 1 result

`nano.sh` now pins its threads to the performance cores automatically on Intel hybrid CPUs, using `/sys/devices/cpu_core/cpus`, with one thread per hardware thread. It went from **37.9 to 40.4 tok/s (+7%)** with no settings to change. Use `--no-pin` or `NANO_PIN=off` to disable it, and `--threads N` to override the count. On other CPUs, the behavior stays as before (8 threads, not pinned).

To reproduce:

```bash
./nano.sh start
python3 tools/bench_chat.py --label mine   # generation on realistic chat
./nano.sh bench                            # prompt reading + generation on a fixed 3k prompt
```

## Round 2: GPU expert cache (+27% over round 1)

All runs at **131072 context**. A [research pass](https://github.com/ggml-org/llama.cpp/blob/b13494/docs/moe-cache.md) found llama.cpp's MoE expert cache (PR [#29887](https://github.com/ggml-org/llama.cpp/pull/29887)), which is in b13494. It keeps the most used experts in VRAM, and during generation it also reuses the compute buffer that the 2048-token prompt batch needs.

| Configuration (changes from the line above it) | Generation | Prompt | VRAM |
|---|---|---|---|
| round 1 best (`-ot exps=CPU -t 16 -C 0xffff --cpu-strict 1`) | 40.2 tok/s | 716 tok/s | 8.98 GB |
| `-cmoe -lm none` (pinned RAM), no cache | 40.6 | 896 | 9.04 GB |
| `--moe-cache-fit` (it lowers `-ub` to 1024), CPU share 0 | 30.8 | 651 | |
| same, CPU share 0.5 / 0.7 / **0.8** / 0.9 / 1.0 | 41.3 / 47.3 / **48.9** / 47.5 / 38.9 | ~655 | |
| `--moe-cache-mib 256 --moe-cache-cpu-share 0.8`, `-ub 2048`, 16 threads | 50.0 | 878 | 9.31 GB |
| same, 8 threads (one per performance core, `-C 0x5555`) | 51.5 | 872 | 9.31 GB |
| same, cache 512 MiB | **52.1** | 880 | 9.56 GB |
| `--no-host` (CPU-repacked MXFP4 experts), no cache | 40.3 | 152 | |

### How 52 tok/s was reached, step by step

Each step keeps everything from the previous one. All at 131072 context, same model, same quantization, same 10 active experts.

| Step | What changes | Generation | Gain |
|---|---|---|---|
| 0. Round 1 best | experts in RAM (`-ot exps=CPU`), mmap, 16 threads pinned to the performance cores (`-t 16 -C 0xffff --cpu-strict 1`) | 40.2 tok/s | |
| 1. Pinned RAM | `-cmoe` (same expert placement as `-ot exps=CPU`) and `-lm none`: the weights are copied into pinned RAM instead of memory-mapped | 40.6 tok/s | +1% (prompt +25%) |
| 2. GPU expert cache | `--moe-cache-mib 256 --moe-cache-cpu-share 0.8`, prompt batch kept at `-ub 2048` | 50.0 tok/s | +23% |
| 3. One thread per core | `-t 8 -C 0x5555 --cpu-strict 1`: CPUs 0, 2, ..., 14, the first hardware thread of each performance core | 51.5 tok/s | +3% |
| 4. Bigger cache | `--moe-cache-mib 512` (+250 MB VRAM) | **52.1 tok/s** | +1% |

Step 2 is nearly all of the gain. Each token uses 10 of the 512 routed experts of every layer. Without the cache, the CPU computes all of them from RAM, and RAM bandwidth sets the speed. With the cache, the most used experts live in VRAM and the GPU computes them: ~53% of the expert lookups hit the cache. Of the misses, 80% are computed by the CPU from RAM and 20% are uploaded to the GPU over PCIe. So the CPU reads well under half of the expert weights it read before.

Step 3 inverts the round 1 result, where 16 threads beat 8. Why was not investigated: one plausible reason is that with less CPU work per token, the cost of syncing 16 threads outweighs what the second hardware thread of each core adds.

Step 4 is +0.6 tok/s, about the run-to-run noise. That is why `--fast` uses 256 MiB, and 512 MiB is an option for when VRAM allows it.

The full command of the 52.1 tok/s run, as `nano.sh start --fast --moe-cache 512` builds it on this machine:

```bash
llama-server -m models/<model>/<model>-00001-of-00002.gguf --alias mistral-5-nano \
  -ngl 99 -cmoe --moe-cache-mib 512 --moe-cache-cpu-share 0.8 \
  -fa on -lm none \
  -c 131072 -np 2 -t 8 -C 0x5555 --cpu-strict 1 \
  -b 2048 -ub 2048 --kv-unified \
  --jinja --chat-template-file config/chat-template.jinja \
  --temp 1.0 --top-p 1.0 --min-p 0.005
```

Then `python3 tools/bench_chat.py` for generation and `./nano.sh bench` for prompt reading.

### Notes on the tuning table

- **CPU share:** the fraction of cache misses the CPU computes from RAM instead of uploading the expert over PCIe. PCIe 4.0 (~25 GB/s) is slower than the CPU reading RAM, so 0.8 is best. The hit rate is ~53%.
- **Explicit `--moe-cache-mib` beats `--moe-cache-fit`:** fit lowers the prompt batch to 1024, which costs ~25% prompt speed.
- **`--no-host`:** it repacks the experts, but generation doesn't improve and prompt reading collapses.
- **Quality check** (temperature 0, a reasoning prompt): without the cache, the output is byte-identical to round 1. With the cache, the wording diverges after ~20 tokens because cached experts run on the GPU and rounding differs. The final answers and their structure are the same and correct.

**`nano.sh --fast`:** `-cmoe -lm none --moe-cache-mib 256 --moe-cache-cpu-share 0.8 -t 8` pinned one per performance core, measured **51.1 tok/s and 870 tok/s prompt** at 131k context. Add `--moe-cache 512` for 52 tok/s if ~250 MB more VRAM is free.

The default stays the round 1 setup (mmap, no cache, 16 threads pinned, ~40 tok/s): it keeps the model's RAM reclaimable, starts quickly and leaves more VRAM to other apps. The README's [Default or fast?](README.md#default-or-fast) section compares them.

### Code review of the nemochonk path in llama.cpp

- **The CPU expert path is already close to the RAM limit.** Routing, the latent projections and the shared expert run on the GPU, and CUDA graphs are active.
- **Sparse attention is not used yet.** The model's top-2048 sparse attention runs as dense attention with a mask, which costs speed in long conversations. Open PR [#35176](https://github.com/ggml-org/llama.cpp/pull/35176) fixes it, but it hits a wrong-output bug on RTX 30-series GPUs ([#35232](https://github.com/ggml-org/llama.cpp/issues/35232)) during prompt reading.
- **Nothing merged after b13494 speeds up this setup**, except an MTP improvement, and MTP is slower here.

### Alternatives considered

- **vLLM** streams weights over PCIe with this much offload: under 1 tok/s.
- **exllamav3** needs the whole model in VRAM, ≥24 GB.
- **ik_llama.cpp** and **KTransformers** don't support this architecture.
- **Ollama** and **LM Studio** wrap llama.cpp.
