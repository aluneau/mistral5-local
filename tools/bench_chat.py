#!/usr/bin/env python3
"""Generation speed on realistic chat requests (with the model's reasoning), as the UI sends them.

Unlike bench.py (fixed synthetic prompt), this measures what speculative decoding really gains:
its acceptance rate depends on the text. Uses the server's default sampling (temperature 1.0).
Usage: python3 tools/bench_chat.py [--port 8080] [--tokens 600] [--label NAME]
"""
import argparse
import json
import statistics
import urllib.request

PROMPTS = [
    "Write a Python function that parses an ISO-8601 duration like 'P3DT4H5M' into seconds, "
    "with tests.",
    "Explique simplement comment fonctionne une pompe à chaleur, et quand elle est rentable.",
    "A train leaves at 14:05 going 92 km/h; another leaves the same station at 14:35 going "
    "121 km/h on the same track. When and where does the second catch up? Show your reasoning.",
    "Summarize the main trade-offs between PostgreSQL and SQLite for a small web app.",
]

p = argparse.ArgumentParser()
p.add_argument("--port", type=int, default=8080)
p.add_argument("--tokens", type=int, default=600)
p.add_argument("--effort", default="high", help="reasoning effort sent with each request")
p.add_argument("--label", default="chat")
a = p.parse_args()

speeds, drafted, accepted = [], 0, 0
for i, prompt in enumerate(PROMPTS):
    body = json.dumps({
        "model": "mistral-5-nano", "max_tokens": a.tokens, "seed": 1000 + i,
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"reasoning_effort": a.effort},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    t = json.load(urllib.request.urlopen(req, timeout=3600))["timings"]
    speeds.append(t["predicted_per_second"])
    drafted += t.get("draft_n", 0)
    accepted += t.get("draft_n_accepted", 0)
    print(f"{a.label} #{i + 1}: {t['predicted_n']} tok @ {t['predicted_per_second']:.2f} t/s", flush=True)

acc = f" | draft acceptance {accepted / drafted:.0%} ({accepted}/{drafted})" if drafted else ""
print(f"{a.label} median: generation {statistics.median(speeds):.2f} t/s "
      f"(mean {statistics.mean(speeds):.2f}){acc}")
