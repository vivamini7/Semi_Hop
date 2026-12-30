"""J4: what would the trained 3B filler cost if served by Ollama (Q4_K_M) like the 7B/14B?

The trained filler has the same architecture/size as qwen2.5:3b-instruct, so its Ollama speed is measured on the
base model with the real LOOKUP prompts (first tries of the E2h run), then applied to the trained run's own
token counts (prompt + generated tokens per lookup call, logged in its cost records).
    est_sec(call) = load_overhead + prompt_tokens / prompt_rate + gen_tokens / gen_rate
"""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.candidates.slot_plan import LOOKUP  # noqa: E402
from c1.io import iter_jsonl  # noqa: E402
from c1.llm import chat  # noqa: E402

RUN = ROOT / "runs/e2g_filler_3b_trained"
P = json.load(open(RUN / "per_question.json", encoding="utf8"))
O = P["ours_final"]
qi = {r["qid"]: r for f in ["musique_eval", "2wiki_eval"] for r in iter_jsonl(ROOT / f"data/processed/{f}.jsonl") if r["qid"] in O}
need = {d for o in P["ours"].values() for s in o["slots"].values() for t in s["tries"] for d in t["docs"]}
docs = {}
with open(ROOT / "data/corpus/pooled.jsonl", encoding="utf8") as fh:
    for i, line in enumerate(fh):
        if str(i) in need:
            d = json.loads(line)
            docs[str(i)] = d


def ev_text(ds, cap=600):
    return "\n".join(f"[{i + 1}] {d['title']}: {d['text'][:cap]}" for i, d in enumerate(ds))


prompts = []
for qid, o in P["ours"].items():
    for s in o["slots"].values():
        for t in s["tries"]:
            b = s["b"]
            ask = f"What is the {s['relation']} of {b}?" if b else f"Which entity is: {s['relation']}?"
            prompts.append(LOOKUP.format(q=qi[qid]["question"], ev=ev_text([docs[d] for d in t["docs"]]), ask=ask))
prompts = prompts[::max(1, len(prompts) // 150)][:150]
chat("qwen2.5:3b-instruct", [dict(role="user", content="hi")], num_predict=1)  # load once
pp, gr, tot = [], [], []
for p in prompts:
    r = chat("qwen2.5:3b-instruct", [dict(role="user", content=p)], json_mode=True, num_predict=120,
             options=dict(num_ctx=8192))
    pp.append(r["prompt_eval_count"] / (r["prompt_eval_duration"] / 1e9))
    gr.append(r["eval_count"] / (r["eval_duration"] / 1e9))
    over = (r["total_duration"] - r["prompt_eval_duration"] - r["eval_duration"]) / 1e9
    tot.append(over)
prompt_rate, gen_rate, overhead = st.median(pp), st.median(gr), st.median(tot)
print(f"Ollama qwen2.5:3b Q4_K_M: prompt {prompt_rate:.0f} tok/s, gen {gen_rate:.0f} tok/s, overhead {overhead:.3f}s")

est, hf, other = [], [], []
for qid, o in O.items():
    e = h = x = 0.0
    for c in o["cost"]:
        if c["kind"] == "lookup":
            h += c["sec"]
            e += overhead + c["prompt"] / prompt_rate + c["gen"] / gen_rate
        else:
            x += c["sec"]
    est.append(e)
    hf.append(h)
    other.append(x)
res = dict(prompt_rate=round(prompt_rate), gen_rate=round(gen_rate), overhead=round(overhead, 3),
           filler_hf_sec=round(st.mean(hf), 2), filler_ollama_est_sec=round(st.mean(est), 2),
           rest_sec=round(st.mean(other), 2), total_hf=round(st.mean(hf) + st.mean(other), 2),
           total_ollama_est=round(st.mean(est) + st.mean(other), 2), n_prompts_timed=len(prompts))
print(res)
json.dump(res, open(ROOT / "runs/j4_ollama3b_latency.json", "w"), indent=1)
