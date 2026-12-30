"""P1 step 2: same input, 3B vs 14B (no retrieval, no plan change). Resumable through the caches.

  3b_lp : the 3B rerun on its own prompt with token logprobs -> value confidence (all ALIGNED units)
  A0    : 14B on the exact 3B LOOKUP prompt (independent extraction, 3B answer not shown)
  B     : 14B verification of the 3B answer (KEEP / REPLACE / NONE)          prompts/p1_B_verify.txt
  C     : B + question, slot plan, resolved slots (plan-aware verification)  prompts/p1_C_plan_verify.txt
Sample for the 14B methods: every ALIGNED unit the 3B got wrong (wrong value or NONE) + 500 random ALIGNED
units it got right (seed 0); the analysis reweights the correct stratum.
"""
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.io import norm  # noqa: E402
from c1.llm import Cache, chat  # noqa: E402

OUT = ROOT / "runs/p1_correction"
BIG, SMALL = "qwen2.5:14b-instruct", "c1-filler-3b-q8"
CTX = dict(num_ctx=8192)
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 0
STEPS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["3b_lp", "A0", "B", "C"]
cache = Cache(ROOT / "data/labels/cache_p1.jsonl")
PB = (ROOT / "scripts/prompts/p1_B_verify.txt").read_text(encoding="utf8")
PC = (ROOT / "scripts/prompts/p1_C_plan_verify.txt").read_text(encoding="utf8")


def hit(v, g):
    v = norm(v or "")
    return bool(v) and v not in ("none", "unknown") and any(
        v == x or (len(x) > 3 and x in v) or (len(v) > 3 and v in x) for x in g)


def is_none(v):
    return norm(v or "") in ("", "none", "unknown", "n a", "null")


def call(tag, model, prompt, num_predict, lp=0):
    k = cache.key(tag, model, prompt)
    o = cache.get(k)
    if o is None:
        t = time.time()
        r = chat(model, [dict(role="user", content=prompt)], json_mode=True, num_predict=num_predict, options=CTX,
                 top_logprobs=lp)
        load = r.get("load_duration", 0) / 1e9
        o = dict(content=r["message"]["content"], gen=r.get("eval_count", 0), prompt=r.get("prompt_eval_count", 0),
                 sec=r.get("total_duration", 0) / 1e9 - load, wall=time.time() - t,
                 logprobs=[(x["token"], x["logprob"], [(y["token"], y["logprob"]) for y in x.get("top_logprobs", [])])
                           for x in r.get("logprobs") or []] if lp else None)
        cache.put(k, o)
    return o


def value_conf(o):
    """Confidence of the value tokens only: exp(mean logprob), min prob, entropy (top-k), top1-top2 margin."""
    toks = o.get("logprobs") or []
    text, spans = "", []
    for t, lp, top in toks:
        spans.append((len(text), len(text) + len(t), lp, top))
        text += t
    i = text.find('"value"')
    if i < 0:
        return None
    s = text.find('"', text.find(":", i) + 1) + 1
    e = text.find('"', s)
    sel = [x for x in spans if x[1] > s and x[0] < e] or [x for x in spans if x[0] >= s][:1]
    if not sel:
        return None
    lps = [x[2] for x in sel]
    ent, marg = [], []
    for _, _, lp, top in sel:
        ps = sorted((math.exp(y) for _, y in top), reverse=True)
        ent.append(-sum(p * math.log(p) for p in ps if p > 0))
        marg.append(ps[0] - (ps[1] if len(ps) > 1 else 0))
    first_top = {t.strip().strip('"'): math.exp(y) for t, y in sel[0][3]}
    p_none = sum(p for t, p in first_top.items() if t.upper().startswith("NON") or t.upper() == "N")
    return dict(conf=math.exp(sum(lps) / len(lps)), min_p=math.exp(min(lps)), entropy=sum(ent) / len(ent),
                margin=min(marg), p_none_first=p_none, n_tok=len(sel))


def parse(o):
    try:
        return json.loads(o["content"])
    except Exception:
        return None


U = [json.loads(l) for l in open(OUT / "units.jsonl", encoding="utf8")]
U = [u for u in U if u["align"] == "ALIGNED"]
for u in U:
    u["ok_3b"] = hit(u["pred_3b"], {norm(x) for x in u["gold"] if x})
wrong = [u for u in U if not u["ok_3b"]]
right = [u for u in U if u["ok_3b"]]
rs = random.Random(0).sample(right, min(500, len(right)))
sample = wrong + rs
key = lambda u: (u["qid"], u["slot_id"])  # noqa: E731
in_sample = {key(u) for u in sample}
if LIMIT:
    sample = sample[:LIMIT // 2] + rs[:LIMIT // 2]
    U = sample
print("aligned", len(U), "sample", len(sample), "wrong", len(wrong), "right", len(right), flush=True)

res = {key(u): dict(qid=u["qid"], slot_id=u["slot_id"], in_sample=key(u) in in_sample) for u in U}
def dump():
    with open(OUT / ("results.jsonl" if not LIMIT else "results_smoke.jsonl"), "w", encoding="utf8") as f:
        for r in res.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


t0 = time.time()
if "3b_lp" in STEPS:
    for n, u in enumerate(U):
        o = call("lookup_lp", SMALL, u["prompt_3b"], 120, lp=5)
        j = parse(o) or {}
        res[key(u)]["lp"] = value_conf(o)
        res[key(u)]["lp_value"] = str(j.get("value", ""))
    print("3b_lp done", f"{time.time() - t0:.0f}s", flush=True)

for step in ("A0", "B", "C"):
    if step not in STEPS:
        continue
    for n, u in enumerate(sample):
        if step == "A0":
            p = u["prompt_3b"]
        else:
            pred = u["pred_3b"] if not is_none(u["pred_3b"]) else "NONE"
            quote = u["quote_3b"] or "NONE"
            fmt = dict(entity=u["entity"], attribute=u["attribute"], pred=pred, quote=quote, ev=u["ev"])
            if step == "B":
                p = PB.format(**fmt)
            else:
                plan = "\n".join(u["slot_plan"])
                resolved = "\n".join(f"Slot {k} = {r}({b}) -> {v}" for k, r, b, v in u["resolved"]) or "(none)"
                p = PC.format(question=u["question"], plan=plan, resolved=resolved, slot_id=u["slot_id"], **fmt)
        o = call(f"p1_{step}", BIG, p, 200)
        j = parse(o)
        if j is None:
            v, act = "", "PARSE_ERROR"
        elif step == "A0":
            v, act = str(j.get("value", "")).strip(), None
        else:
            act = str(j.get("action", "")).strip().upper()
            v = str(j.get("value", "")).strip()
            if act == "KEEP" and is_none(v):
                v = u["pred_3b"]
        evid = str((j or {}).get("evidence", "") or (j or {}).get("quote", "") or "")
        res[key(u)][step] = dict(value=v, action=act, error_type=(j or {}).get("error_type"),
                                 quote_in_docs=bool(norm(evid)) and norm(evid) in norm(u["ev"]),
                                 sec=o["sec"], gen=o["gen"], prompt=o["prompt"])
        if (n + 1) % 100 == 0:
            print(step, n + 1, f"{time.time() - t0:.0f}s", flush=True)
    print(step, "done", f"{time.time() - t0:.0f}s", flush=True)
    dump()
dump()
