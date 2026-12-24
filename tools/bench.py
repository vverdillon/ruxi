#!/usr/bin/env python3
"""Speed through the HTTP API; works with ruxi and with llama.cpp. Usage: tools/bench.py [URL]"""
import json, os, sys, urllib.request

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:9931"
with open(os.path.join(os.path.dirname(__file__), "../tests/gold/long.txt")) as f: src = f.read()
for name, text, n in [
    ("code", "Write a Rust function that parses a CSV line with quotes, with tests. Be complete.", 400),
    ("french", "Explique en détail le fonctionnement d'un cache processeur, en français.", 400),
    ("long", "Summarise what this file does:\n" + src[:40000], 200),
]:
    body = {"model": "qwen4", "messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0}
    r = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = json.load(urllib.request.urlopen(r, timeout=300))["timings"]
    print(f"{name:7} prompt {t['prompt_n']:6} tok {t['prompt_per_second']:7.1f} tok/s | answer {t['predicted_n']:4} tok {t['predicted_per_second']:6.1f} tok/s | drafts {t.get('draft_n_accepted', 0)}/{t.get('draft_n', 0)}")
