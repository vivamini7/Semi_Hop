"""K1: why does a slot stay stuck? (slot-format run, 1,016 questions, analysis only: no LLM calls)

For every question that ended 'stuck', take the stuck slot (value None after its tries) and place it:
  A. its target does not match any gold hop's entity
     A1 upstream value wrong   : target came from an earlier slot whose value is not a gold hop value
     A2 plan mismatch          : target from the question / description, or a correct upstream value that no gold hop uses
  B. its target matches gold hop h (gold doc d = hop_gold[h])
     B1 retrieval miss         : d never shown in the slot's tries
         (counterfactuals with the same retriever: target only top-3 / target + gold relation top-3 / any of 9 shown)
     B2 reader miss            : d shown, 3B said NONE every time
         visible   : hop answer inside the first 600 characters the 3B sees
         cut off   : answer in the doc but after the 600-character cut
         indirect  : answer string not in the doc text (paraphrase, alias)
Matching uses the pipeline's own norm/containment rule (gold_hit).
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.io import iter_jsonl, norm, write_json  # noqa: E402

RUN = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "runs/slotfmt_big") / "per_question.json"
OUT = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "runs/k1_stuck_analysis")
OUT.mkdir(parents=True, exist_ok=True)
CAP = 600  # ev_text cap used for LOOKUP


def hit(v, g):
    v = norm(v or "")
    return bool(v) and v != "none" and any(v == x or (len(x) > 3 and x in v) or (len(v) > 3 and v in x) for x in g)


def as_set(b):
    return {norm(x) for x in (b if isinstance(b, list) else [b]) if x}


P = json.load(open(RUN, encoding="utf8"))["ours_final"]
recs = {}
for f in ("musique", "2wiki"):
    for r in iter_jsonl(ROOT / f"data/processed/{f}_eval.jsonl"):
        if r["qid"] in P:
            recs[r["qid"]] = r
gch = {r["qid"]: r for r in iter_jsonl(ROOT / "data/labels/gold_chunks.jsonl") if r["qid"] in P}

need_docs = set()
for q, o in P.items():
    need_docs |= set(gch.get(q, {}).get("hop_gold", []))
docs = {}
with open(ROOT / "data/corpus/pooled.jsonl", encoding="utf8") as fh:
    for i, l in enumerate(fh):
        if str(i) in need_docs:
            d = json.loads(l)
            docs[str(i)] = (d["title"], d["text"])

rows, cf_queries = [], []
for q, o in P.items():
    if o["stop"] != "stuck":
        continue
    rec, gc = recs[q], gch.get(q)
    hops = rec["hops"]
    hop_ans = [h.get("answer") or (h.get("triple") or [None, None, None])[2] for h in hops]
    gold_vals = {norm(x) for x in hop_ans + [rec["answer"]] + list(rec.get("aliases") or []) if x}
    stuck = [(int(k), s) for k, s in o["slots"].items() if s["value"] is None and s["tries"]]
    if not stuck:
        continue
    sid, s = stuck[-1]
    b = s["b"]
    filled = {int(k): x["value"] for k, x in o["slots"].items() if x["value"]}
    from_ref = b is not None and any(norm(b) == norm(v) for v in filled.values())
    cand = [h for h, hp in enumerate(hops) if b and hit(b, as_set(hp["b"]))]
    cand = [h for h in cand if not any(hit(v, {norm(hop_ans[h] or "")}) for v in filled.values())] or cand
    row = dict(qid=q, grp=o["grp"], slot=sid, b=b, r=s["relation"], n_slots=o["n_slots"], n_hops=len(hops))
    if not cand:
        if from_ref and not hit(b, gold_vals):
            row["cat"] = "A1 upstream value wrong"
        else:
            row["cat"] = "A2 plan mismatch"
        rows.append(row)
        continue
    h = cand[0]
    row.update(hop=h, gold_r=hops[h]["r"], gold_ans=hop_ans[h])
    d = gc["hop_gold"][h] if gc and h < len(gc["hop_gold"]) else None
    shown = [x for t in s["tries"] for x in t["docs"]]
    if d is None or d not in docs:
        row["cat"] = "B? no gold doc mapped"
    elif d not in shown:
        row["cat"] = "B1 retrieval miss"
        row["gold_doc"] = d
        row["title_is_b"] = norm(docs[d][0]) == norm(b)
        cf_queries.append(row)
    else:
        title, text = docs[d]
        full = f"{title}: {text}"
        a = norm(hop_ans[h] or "")
        if a and a in norm(full[:CAP + len(title) + 2]):
            row["cat"] = "B2 reader miss: answer visible"
        elif a and a in norm(full):
            row["cat"] = "B2 reader miss: answer after 600-char cut"
        else:
            row["cat"] = "B2 reader miss: answer not literally in doc"
        row["try_of_gold"] = next(i for i, t in enumerate(s["tries"]) if d in t["docs"])
    rows.append(row)

# counterfactual retrieval for B1 (same pooled retriever, same top-3)
if cf_queries:
    from c1.retrieval.client import Retriever  # noqa: E402
    ret = Retriever()
    for key, mk in (("cf_b_only", lambda r: (r["b"], "")), ("cf_b_goldr", lambda r: (r["b"], r["gold_r"])),
                    ("cf_b_r_top9", None)):
        if mk is None:
            for r in cf_queries:
                ids = [d["id"] for d in ret.pair_search([(r["b"], r["r"])], k=9, with_text=False)]
                r[key] = r["gold_doc"] in ids
            continue
        for r in cf_queries:
            ids = [d["id"] for d in ret.pair_search([mk(r)], k=3, with_text=False)]
            r[key] = r["gold_doc"] in ids

n_stuck = len(rows)
cat = Counter(r["cat"] for r in rows)
by_ds = defaultdict(Counter)
for r in rows:
    by_ds[r["grp"].split("_")[0]][r["cat"]] += 1
summary = dict(n_questions=len(P), n_stuck=n_stuck, categories=dict(cat.most_common()),
               by_dataset={k: dict(v.most_common()) for k, v in by_ds.items()})
b1 = [r for r in rows if r["cat"] == "B1 retrieval miss"]
if b1:
    summary["B1_counterfactual"] = {k: round(sum(r[k] for r in b1) / len(b1), 3)
                                    for k in ("cf_b_only", "cf_b_goldr", "cf_b_r_top9", "title_is_b")}
    summary["B1_any_fix"] = round(sum(r["cf_b_only"] or r["cf_b_goldr"] for r in b1) / len(b1), 3)
b2 = [r for r in rows if r["cat"].startswith("B2")]
if b2:
    summary["B2_gold_doc_in_try"] = dict(Counter(r["try_of_gold"] for r in b2))
a2 = [r for r in rows if r["cat"] == "A2 plan mismatch"]
summary["A2_fewer_slots_than_hops"] = sum(r["n_slots"] < r["n_hops"] for r in a2)
write_json(OUT / "summary.json", summary)
write_json(OUT / "rows.json", rows)
print(json.dumps(summary, indent=1, ensure_ascii=False))
rng = random.Random(0)
for c in sorted(cat):
    ex = [r for r in rows if r["cat"] == c]
    for r in rng.sample(ex, min(3, len(ex))):
        print(c, "|", recs[r["qid"]]["question"][:110], "| slot", r["r"], "(", r["b"], ") gold r:", r.get("gold_r"), "ans:", r.get("gold_ans"))
