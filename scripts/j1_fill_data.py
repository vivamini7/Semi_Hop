"""J1: training data for the small slot filler (LOOKUP: question + 3 docs + slot ask -> value + quote | NONE).

Train split only (no eval/calib question). 1,200 questions: MuSiQue 2/3/4-hop x 200, 2Wiki 4 types x 150.
Inputs come from the same loop as E2g, with a 7B plan (14B plans cost 18 s/q; caveat: plan wording shifts a bit):
  per slot up to 3 tries (pair_search b,r top-3 / next 3 / "question b r" top-3), 7B LOOKUP on each try's 3 docs.
Labels (gold hop string match first, 14B only for hard cases):
  G = gold hop answers that appear in the shown text of the 3 docs (excluding the slot's own b and yes/no).
  easy positive : 7B value matches an answer in G and its quote is copied from the shown text -> 7B output
  easy negative : G empty and 7B says NONE -> NONE
  hard          : everything else -> 14B LOOKUP (phase 2, so 7B and 14B are never swapped on the GPU)
     14B value in G (quote ok)              -> 14B output
     14B NONE                               -> NONE
     G empty, 14B value (quote ok)          -> 14B output (slot the plan has but no gold hop covers)
     G non-empty, 14B value not in G / bad quote -> dropped (ambiguous)
Continuation: a slot's value feeds '#k' dependents. Filled = 7B value with a valid quote; if 7B never fills it but
  exactly one gold answer appeared across its tries, that answer is forced (so later hops still get examples).
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.candidates.slot_plan import LOOKUP, PLAN_EX, PLAN_SYS, _is_ref, _parse_plan  # noqa: E402
from c1.io import iter_jsonl, norm, write_json  # noqa: E402
from c1.llm import Cache, chat  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--planner", default="qwen2.5:7b-instruct")
ap.add_argument("--filler", default="qwen2.5:7b-instruct")
ap.add_argument("--teacher", default="qwen2.5:14b-instruct")
ap.add_argument("--per_mq", type=int, default=200)
ap.add_argument("--per_2w", type=int, default=150)
ap.add_argument("--tries", type=int, default=3)
ap.add_argument("--step_cap", type=int, default=12)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out", default=str(ROOT / "data/fill_train"))
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
pcache = Cache(ROOT / "data/labels/cache_plans_greedy.jsonl")
cache = Cache(ROOT / "data/labels/cache_fill_train.jsonl")
CTX = dict(num_ctx=8192)

# ---------- sample (train split)
rng = random.Random(13)
ok = {r["qid"] for r in iter_jsonl(ROOT / "data/labels/gold_chunks.jsonl")
      if r["split"] == "train" and not r["mapping_failed"] and all(r["answer_in_text"])}
pools = defaultdict(list)
for ds in ("musique", "2wiki"):
    for r in iter_jsonl(ROOT / f"data/processed/{ds}_train.jsonl"):
        if r["qid"] in ok and all(h.get("answer") for h in r["hops"]):
            pools[f"musique_{r['type'][0]}hop" if ds == "musique" else f"2wiki_{r['type']}"].append(r)
sample = []
for grp in sorted(pools):
    n = args.per_mq if grp.startswith("musique") else args.per_2w
    for r in rng.sample(pools[grp], min(n, len(pools[grp]))):
        sample.append((grp, r))
rng.shuffle(sample)
if args.limit:
    sample = sample[:args.limit]
dev_q = {r["qid"] for _, r in sample[:100]}  # held out from training (loss monitoring only)
print("sample", len(sample), Counter(g for g, _ in sample), flush=True)

from c1.retrieval.client import Retriever  # noqa: E402
ret = Retriever()


def llm(tag, model, prompt, json_mode=False, num_predict=64):
    k = cache.key(tag, model, prompt)
    o = cache.get(k)
    if o is None:
        o = chat(model, [dict(role="user", content=prompt)], json_mode=json_mode, num_predict=num_predict,
                 options=CTX)["message"]["content"]
        cache.put(k, o)
    return o


def plan_of(q):
    msgs = [dict(role="system", content=PLAN_SYS)]
    for qq, a in PLAN_EX:
        msgs += [dict(role="user", content=qq), dict(role="assistant", content=json.dumps(a))]
    msgs.append(dict(role="user", content=q))
    k = pcache.key("plan_greedy", args.planner, msgs)
    o = pcache.get(k)
    if o is None:
        r = chat(args.planner, msgs, json_mode=True, temperature=0.0, num_predict=400)
        o = dict(content=r["message"]["content"], sec=None, eval_count=r.get("eval_count"))
        pcache.put(k, o)
    return _parse_plan(o["content"])


def ev_text(docs, cap=600):
    return "\n".join(f"[{i + 1}] {d['title']}: {d['text'][:cap]}" for i, d in enumerate(docs)) or "(none)"


def is_none(v):
    return not norm(v) or norm(v) in ("none", "unknown", "n a", "null")


def match(v, golds):
    v = norm(v)
    return bool(v) and any(norm(g) and (norm(g) in v or v in norm(g)) for g in golds)


def parse(o, shown):
    try:
        d = json.loads(o)
        v, qt = str(d.get("value", "")).strip(), str(d.get("quote", "") or "").strip()
    except Exception:
        return None, "", False
    return v, qt, bool(norm(qt)) and norm(qt) in shown


# ---------- phase 1: rollout with 7B
items = []
for n, (grp, rec) in enumerate(sample):
    q = rec["question"]
    golds = [h["answer"] for h in rec["hops"]]
    slots = plan_of(q)
    by_id = {s["id"]: s for s in slots}
    vals, done, calls = {}, set(), 0
    while True:
        ready = [s for s in slots if s["id"] not in done
                 and all(d in vals for d in (s["needs"] if _is_ref(s["target"]) else []) if d in by_id)]
        if not ready or calls >= args.step_cap:
            break
        s = ready[0]
        done.add(s["id"])
        deps = [d for d in s["needs"] if d in by_id] if _is_ref(s["target"]) else []
        b = ", ".join(vals[d] for d in deps) if deps else (s["target"] or "")
        ask = f"What is the {s['relation']} of {b}?" if b else f"Which entity is: {s['relation']}?"
        G_b = [g for g in golds if norm(g) not in ("yes", "no") and not (b and (norm(g) in norm(b) or norm(b) in norm(g)))]
        slot_docs, filled, seen_g = [], None, set()
        for t in range(args.tries):
            if calls >= args.step_cap:
                break
            calls += 1
            ex = [d["id"] for d in slot_docs]
            if t < 2:
                docs = ret.pair_search([(b, s["relation"])], exclude=ex, k=3)
            else:
                docs = ret.search([f"{q} {b} {s['relation']}".strip()], 3, exclude=[ex])[0]
            docs = [{k: d[k] for k in ("id", "title", "text")} for d in docs]
            slot_docs += docs
            evt = ev_text(docs)
            shown = norm(evt)
            G = [g for g in G_b if norm(g) and norm(g) in shown]
            seen_g |= {norm(g) for g in G}
            prompt = LOOKUP.format(q=q, ev=evt, ask=ask)
            o = llm("lookup", args.filler, prompt, json_mode=True, num_predict=120)
            v, qt, qok = parse(o, shown)
            if v is not None and not is_none(v) and qok and match(v, G):
                lab, src = dict(value=v, quote=qt), "gold_match_7b"
            elif not G and (v is None or is_none(v)):
                lab, src = dict(value="NONE"), "agree_none"
            else:
                lab, src = None, "hard"
            items.append(dict(qid=rec["qid"], grp=grp, dev=rec["qid"] in dev_q, slot=s["id"], try_=t, ask=ask,
                              prompt=prompt, G=G, shown=shown, v7=v, qok7=qok, label=lab, src=src))
            if v is not None and not is_none(v) and qok:
                filled = v
                break
        if filled is None and len(seen_g) == 1:
            filled = next(g for g in golds if norm(g) in seen_g)  # forced continuation
        if filled is not None:
            vals[s["id"]] = filled
    if (n + 1) % 100 == 0:
        print(f"rollout {n + 1}/{len(sample)} items {len(items)}", flush=True)
del ret
print("phase1", Counter(x["src"] for x in items), flush=True)

# ---------- phase 2: 14B on hard cases
hard = [x for x in items if x["src"] == "hard"]
for k, x in enumerate(hard):
    o = llm("lookup", args.teacher, x["prompt"], json_mode=True, num_predict=120)
    v, qt, qok = parse(o, x["shown"])
    if v is not None and not is_none(v) and qok and match(v, x["G"]):
        x["label"], x["src"] = dict(value=v, quote=qt), "14b_gold"
    elif v is not None and is_none(v):
        x["label"], x["src"] = dict(value="NONE"), "14b_none"
    elif not x["G"] and v is not None and qok:
        x["label"], x["src"] = dict(value=v, quote=qt), "14b_nogold"
    else:
        x["src"] = "drop"
    if (k + 1) % 200 == 0:
        print(f"teacher {k + 1}/{len(hard)}", flush=True)

kept = [x for x in items if x["label"] is not None]
with open(out / "fill_sft.jsonl", "w", encoding="utf8") as f:
    for x in kept:
        f.write(json.dumps(dict(qid=x["qid"], grp=x["grp"], dev=x["dev"], src=x["src"], prompt=x["prompt"],
                                target=json.dumps(x["label"], ensure_ascii=False)), ensure_ascii=False) + "\n")
summary = dict(n_questions=len(sample), n_items=len(items), n_kept=len(kept), n_dev_items=sum(x["dev"] for x in kept),
               src=dict(Counter(x["src"] for x in items)),
               none_share=round(sum(x["label"]["value"] == "NONE" for x in kept) / max(1, len(kept)), 4),
               by_grp={g: dict(Counter(x["src"] for x in items if x["grp"] == g)) for g in sorted(pools)},
               v7_quote_fail=sum(1 for x in items if x["v7"] and not is_none(x["v7"]) and not x["qok7"]))
write_json(out / "summary.json", summary)
print(json.dumps(summary, indent=1, ensure_ascii=False))
