"""E2e: big-LLM slot-plan quality vs the gold decomposition (one greedy plan call per question).

Sample: MuSiQue eval 50 x {2,3,4}-hop, 2Wiki eval 25 x {comparison, inference, compositional,
bridge_comparison} (seed 13).  Gold = normalized hops (2Wiki evidences / MuSiQue
question_decomposition) with relations from gold_pairs (MuSiQue r is LLM-extracted).
Per model: plans are generated first (wall time recorded per call, kept in the cache), matching afterwards (7B judge),
so Ollama does not swap models between questions.
Metrics
  gold_coverage   : gold hops matched by a plan slot (relation: exact -> vocab cluster -> 7B judge;
                    among same-relation slots prefer the matching target / '#k' for dependent hops)
  extra_slot_rate : plan slots matched to no gold hop
  dep precision / recall : '#k' edges between matched slots vs gold dependency edges
  exact_structure : all gold matched, no extra slot, edges identical
"""
import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.candidates.relation_cands import RelEmbed  # noqa: E402
from c1.candidates.slot_plan import PLAN_EX, PLAN_SYS, _is_ref, _parse_plan  # noqa: E402
from c1.candidates.target_cands import same_target  # noqa: E402
from c1.data.relations import RelationVocab  # noqa: E402
from c1.eval.relmatch import RelMatcher  # noqa: E402
from c1.io import iter_jsonl, write_json  # noqa: E402
from c1.llm import Cache, chat  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="qwen2.5:7b-instruct,qwen2.5:14b-instruct,qwen2.5:32b-instruct")
ap.add_argument("--per_mq", type=int, default=50)
ap.add_argument("--per_2w", type=int, default=25)
ap.add_argument("--out", default=str(ROOT / "runs/e2e_plan_quality"))
args = ap.parse_args()
cache = Cache(ROOT / "data/labels/cache_plans_greedy.jsonl")
jcache = Cache(ROOT / "data/labels/cache_candidates.jsonl")
emb = RelEmbed()
vocab = RelationVocab(ROOT / "data/labels/relation_vocab.json", emb)
matcher = RelMatcher(vocab, jcache)
pairs = {r["qid"]: r["pairs"] for r in iter_jsonl(ROOT / "data/labels/gold_pairs.jsonl") if r["split"] == "eval"}

rng = random.Random(13)
sample = []
mq = defaultdict(list)
for r in iter_jsonl(ROOT / "data/processed/musique_eval.jsonl"):
    if r["qid"] in pairs and all(p["valid"] for p in pairs[r["qid"]]):
        mq[f"musique_{r['type'][0]}hop"].append(r)
tw = defaultdict(list)
for r in iter_jsonl(ROOT / "data/processed/2wiki_eval.jsonl"):
    if r["qid"] in pairs and all(p["valid"] for p in pairs[r["qid"]]):
        tw[f"2wiki_{r['type']}"].append(r)
for grp, n in [(g, args.per_mq) for g in sorted(mq)] + [(g, args.per_2w) for g in sorted(tw)]:
    pool = (mq | tw)[grp]
    for r in rng.sample(pool, min(n, len(pool))):
        sample.append((grp, r))
print("sample", len(sample), {g: sum(1 for x, _ in sample if x == g) for g in dict.fromkeys(g for g, _ in sample)}, flush=True)


def gen(model, q):
    msgs = [dict(role="system", content=PLAN_SYS)]
    for qq, a in PLAN_EX:
        msgs += [dict(role="user", content=qq), dict(role="assistant", content=json.dumps(a))]
    msgs.append(dict(role="user", content=q))
    k = cache.key("plan_greedy", model, msgs)
    o = cache.get(k)
    if o is not None:
        return o["content"], o["sec"]  # recorded wall time of the original (uncached) call
    t = time.time()
    r = chat(model, msgs, json_mode=True, temperature=0.0, num_predict=400)
    dt = time.time() - t
    cache.put(k, dict(content=r["message"]["content"], sec=dt, eval_count=r.get("eval_count")))
    return r["message"]["content"], dt


def gold_of(rec):
    out = []
    for i, (h, p) in enumerate(zip(rec["hops"], pairs[rec["qid"]])):
        b = " ".join(p["b"]) if isinstance(p["b"], list) else (p["b"] or "")
        out.append(dict(b=b, r=p["r"] or "", deps=h["deps"]))
    return out


def evaluate(rec, plan):
    gold = gold_of(rec)
    slots = plan
    assigned = {}  # gold idx -> slot idx
    used = set()
    for gi, g in enumerate(gold):
        def pref(k):
            t = slots[k]["target"]
            if g["deps"]:
                return 0 if _is_ref(t) else 1
            return 0 if (t and not _is_ref(t) and same_target(t, g["b"])) else (1 if t is None else 2)
        # try slots one at a time, target-compatible first (a multi-candidate judge call picks loosely)
        for k in sorted((k for k in range(len(slots)) if k not in used), key=lambda k: (pref(k), k)):
            if matcher.match(rec["question"], g["b"], g["r"], [slots[k]["relation"]])[0] is not None:
                assigned[gi] = k
                used.add(k)
                break
    sid = {s["id"]: k for k, s in enumerate(slots)}
    slot2gold = {k: gi for gi, k in assigned.items()}
    plan_edges = {(slot2gold[k], slot2gold[sid[d]]) for k, s in enumerate(slots) if k in slot2gold and _is_ref(s["target"])
                  for d in s["needs"] if d in sid and sid[d] in slot2gold}
    gold_edges = {(gi, d) for gi, g in enumerate(gold) for d in g["deps"] if gi in assigned and d in assigned}
    return dict(n_gold=len(gold), n_slots=len(slots), matched=len(assigned),
                extra=len(slots) - len(assigned), edge_tp=len(plan_edges & gold_edges),
                n_plan_edges=len(plan_edges), n_gold_edges=len(gold_edges),
                exact=len(assigned) == len(gold) and len(slots) == len(gold) and plan_edges == gold_edges
                and len(gold_edges) == sum(len(g["deps"]) for g in gold))


res = defaultdict(dict)
timing = {}
for model in args.models.split(","):
    t0, secs = time.time(), []
    plans = {}
    for n, (grp, rec) in enumerate(sample):
        o, dt = gen(model, rec["question"])
        plans[rec["qid"]] = o
        if dt is not None:
            secs.append(dt)
        if (n + 1) % 25 == 0:
            print(model, n + 1, f"{time.time() - t0:.0f}s", flush=True)
    timing[model] = dict(new_calls=len(secs), sec_per_question=round(sum(secs) / len(secs), 2) if secs else None)
    for grp, rec in sample:
        res[model][rec["qid"]] = dict(grp=grp, **evaluate(rec, _parse_plan(plans[rec["qid"]])))
    print(model, "timing", timing[model], flush=True)

summary = dict(timing=timing)
groups = ["all", "musique", "2wiki"] + sorted({g for g, _ in sample})
for model, per in res.items():
    summary[model] = {}
    for g in groups:
        xs = [v for v in per.values() if g == "all" or v["grp"] == g or v["grp"].startswith(g + "_")]
        if not xs:
            continue
        summary[model][g] = dict(
            n=len(xs),
            gold_coverage=round(sum(x["matched"] for x in xs) / sum(x["n_gold"] for x in xs), 4),
            extra_slot_rate=round(sum(x["extra"] for x in xs) / max(sum(x["n_slots"] for x in xs), 1), 4),
            dep_precision=round(sum(x["edge_tp"] for x in xs) / max(sum(x["n_plan_edges"] for x in xs), 1), 4),
            dep_recall=round(sum(x["edge_tp"] for x in xs) / max(sum(x["n_gold_edges"] for x in xs), 1), 4),
            exact_structure=round(sum(x["exact"] for x in xs) / len(xs), 4),
            slots_per_q=round(sum(x["n_slots"] for x in xs) / len(xs), 2),
            gold_per_q=round(sum(x["n_gold"] for x in xs) / len(xs), 2))
Path(args.out).mkdir(parents=True, exist_ok=True)
write_json(Path(args.out) / "summary.json", summary)
write_json(Path(args.out) / "per_question.json", res, indent=None)
print(json.dumps(summary["timing"], indent=1))
for model in res:
    print("==", model)
    for g, d in summary[model].items():
        print(f"  {g:26s}", d)
