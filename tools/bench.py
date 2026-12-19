#!/usr/bin/env python3
"""Measure prompt-reading and generation speed of the running llama-server.

Sends the same ~3k-token prompt several times (prompt cache off) and asks for 512 tokens.
Usage: ./nano.sh bench [--runs N] [--repeat N] [--label NAME]
"""
import argparse
import json
import statistics
import urllib.request

p = argparse.ArgumentParser()
p.add_argument("--port", type=int, default=8080)
p.add_argument("--runs", type=int, default=3)
p.add_argument("--repeat", type=int, default=120, help="prompt size: 120 is about 3,100 tokens")
p.add_argument("--tokens", type=int, default=512, help="tokens to generate per run")
p.add_argument("--label", default="bench")
a = p.parse_args()

base = ("The history of computing spans centuries, from mechanical calculators to modern "
        "processors. Engineers improved memory, storage and networking step by step. ")
prompt = "Summarize the following text in detail.\n\n" + base * a.repeat + "\n\nSummary:"

pp, tg = [], []
for i in range(a.runs):
    body = json.dumps({"prompt": f"[{i}] " + prompt, "n_predict": a.tokens, "ignore_eos": True,
                       "cache_prompt": False, "temperature": 0.0, "seed": 1}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/completion", body,
                                 {"Content-Type": "application/json"})
    t = json.load(urllib.request.urlopen(req, timeout=7200))["timings"]
    pp.append(t["prompt_per_second"])
    tg.append(t["predicted_per_second"])
    print(f"{a.label} #{i + 1}: prompt {t['prompt_n']} tok @ {t['prompt_per_second']:.1f} t/s | "
          f"generation {t['predicted_n']} tok @ {t['predicted_per_second']:.2f} t/s", flush=True)
print(f"{a.label} median: prompt {statistics.median(pp):.1f} t/s | "
      f"generation {statistics.median(tg):.2f} t/s")
