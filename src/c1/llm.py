"""Minimal Ollama client (stdlib only) with an on-disk JSONL cache."""
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from c1.io import sha

OLLAMA = "http://127.0.0.1:11434"


def chat(model, messages, *, json_mode=False, temperature=0.0, num_predict=128, seed=13,
         options=None, timeout=600, top_logprobs=0):
    body = dict(model=model, messages=messages, stream=False,
                options=dict(temperature=temperature, num_predict=num_predict, seed=seed,
                             **(options or {})))
    if top_logprobs:
        body.update(logprobs=True, top_logprobs=top_logprobs)
    if json_mode:
        body["format"] = "json"
    data = json.dumps(body).encode()
    for attempt in range(6):  # Ollama returns transient 500s while swapping models
        try:
            req = urllib.request.Request(OLLAMA + "/api/chat", data=data,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == 5:
                raise
            detail = e.read().decode(errors="replace")[:300] if isinstance(e, urllib.error.HTTPError) else ""
            print(f"[llm] retry {attempt + 1} after {e} {detail} model={model}", flush=True)
            if "repeat limit" in detail:
                # deterministic degenerate loop: perturb decoding; give up after 3 -> empty answer
                if attempt >= 2:
                    return dict(message=dict(content=""), error="repeat_limit")
                body["options"].update(temperature=0.5, seed=seed + 101 * (attempt + 1), repeat_penalty=1.2)
                data = json.dumps(body).encode()
                continue
            time.sleep(5 * (attempt + 1))


class Cache:
    def __init__(self, path):
        self.path = Path(path)
        self.data = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    self.data[d["key"]] = d["value"]

    def key(self, *parts):
        return sha(parts, 20)

    def get(self, k):
        return self.data.get(k)

    def put(self, k, v):
        self.data[k] = v
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf8") as f:
            f.write(json.dumps(dict(key=k, value=v), ensure_ascii=False) + "\n")
