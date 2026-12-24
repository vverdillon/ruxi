#!/usr/bin/env python3
"""Rebuilds the reference outputs in DIR from a running llama.cpp server, for `ruxi verify DIR`.
Usage: tools/reference.py [URL] [DIR]    (defaults: http://127.0.0.1:9931 tests/gold)
The inputs (texts, conversations, img.jpeg) are read from DIR and kept; only the outputs are replaced."""
import base64, json, sys, urllib.request

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:9931"
d = (sys.argv[2] if len(sys.argv) > 2 else "tests/gold") + "/"

def post(path, body):
    r = urllib.request.Request(url + path, json.dumps({"model": "qwen4", **body}).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))

def load(name):
    with open(d + name) as f: return json.load(f)

new = {
    "tok.json": [{"text": c["text"], "tokens": post("/tokenize", {"content": c["text"], "parse_special": True})["tokens"]} for c in load("tok.json")],
    "tmpl.json": [{"req": c["req"], "prompt": post("/apply-template", c["req"])["prompt"]} for c in load("tmpl.json")],
    "gen.json": [],
}
for c in load("gen.json"):
    r = post("/completion", {"prompt": c["text"], "n_predict": len(c["probs"]), "temperature": 0, "n_probs": 10, "cache_prompt": False, "speculative.n_max": 0})
    new["gen.json"].append({"text": c["text"], "content": r["content"], "probs": r["completion_probabilities"]})
with open(d + "img.jpeg", "rb") as f: img = base64.b64encode(f.read()).decode()
new["img.json"] = post("/v1/chat/completions", {"temperature": 0, "max_tokens": 60, "logprobs": True, "top_logprobs": 10, "reasoning_effort": "off", "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img}}, {"type": "text", "text": "Describe the image in detail."}]}]})
# written only once everything has succeeded
for name, v in new.items():
    with open(d + name, "w") as f: json.dump(v, f)
print("references written to", d)
