"""Step 4: hop-level gold (b, r) pairs.

- 2Wiki: b = triple subject (question surface form at hop 1), r = Wikidata relation label.
- MuSiQue: 'X >> rel' hops by rule; natural-language hops via LLM (Qwen2.5-7B) ->
  {"target","relation"}; target must be a span of (sub-question, main question,
  previous hop answers) or the pair is dropped (valid=False).  For hops whose target
  is fixed by #k (previous answer) the LLM only names the relation.
- HotpotQA: no pairs.
Writes data/labels/gold_pairs.jsonl and an audit CSV of LLM-extracted pairs.
"""
import argparse
import csv
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.io import iter_jsonl, norm, write_jsonl  # noqa: E402
from c1.llm import Cache, chat  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--processed", default=str(ROOT / "data/processed"))
ap.add_argument("--splits", default="eval,calib", help="comma list; train is large (run later)")
ap.add_argument("--relation_llm", default="qwen2.5:7b-instruct")
ap.add_argument("--out", default=str(ROOT / "data/labels/gold_pairs.jsonl"))
ap.add_argument("--audit_out", default=str(ROOT / "data/labels/audit_pairs.csv"))
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
cache = Cache(ROOT / "data/labels/cache_pair_llm.jsonl")

SYS = ("You convert one step of a multi-hop question into a (target, relation) pair for a search "
       "engine. target = the entity/phrase the step is about, copied EXACTLY from the given text. "
       "relation = a short English relation phrase of 1-5 words naming what is asked about the "
       "target, in knowledge-base style, e.g. 'place of birth', 'founded by', 'date of death', "
       "'country', 'performer', 'located in the administrative territorial entity'. "
       "Answer with JSON {\"target\": ..., \"relation\": ...}.")
EX = [("Main question: Who founded the company that distributed the film UHF?\n"
       "Step question: What company distributed UHF?\nFixed target: (none)",
       '{"target": "UHF", "relation": "distributed by"}'),
      ("Main question: When was the institute that owned The Collegian founded?\n"
       "Step question: When was Houston Baptist University founded?\nFixed target: Houston Baptist University",
       '{"target": "Houston Baptist University", "relation": "inception"}')]


def extract(rec, h, prev_answers):
    fixed = h["b"] if isinstance(h["b"], str) else (", ".join(h["b"]) if h["b"] else None)
    user = (f"Main question: {rec['question']}\nStep question: {h['sub_question']}\n"
            f"Fixed target: {fixed or '(none)'}")
    msgs = [dict(role="system", content=SYS)]
    for u, a in EX:
        msgs += [dict(role="user", content=u), dict(role="assistant", content=a)]
    msgs.append(dict(role="user", content=user))
    k = cache.key(args.relation_llm, msgs)
    out = cache.get(k)
    if out is None:
        out = chat(args.relation_llm, msgs, json_mode=True, num_predict=80)["message"]["content"]
        cache.put(k, out)
    try:
        import json
        d = json.loads(out)
        target, rel = str(d.get("target", "")).strip(), str(d.get("relation", "")).strip()
    except Exception:
        return None, None, False
    if fixed:
        target = h["b"]
    span_src = norm(" ".join([h["sub_question"], rec["question"], *prev_answers]))
    ok = bool(rel) and bool(target) and (
        isinstance(target, list) or (norm(target) and norm(target) in span_src))
    return target, rel, ok


rows, audit = [], []
t0, n_llm = time.time(), 0
for f in sorted(Path(args.processed).glob("*.jsonl")):
    ds, split = f.stem.rsplit("_", 1)
    if split not in args.splits.split(","):
        continue
    recs = list(iter_jsonl(f))[: args.limit or None]
    for rec in recs:
        hops = []
        for i, h in enumerate(rec["hops"]):
            b, r, kind, ok = h["b"], h["r"], h["r_kind"], True
            if ds == "hotpotqa":
                b = r = kind = None
                ok = False
            elif ds == "musique" and r is None:
                prev = [rec["hops"][j]["answer"] for j in range(i)]
                b, r, ok = extract(rec, h, prev)
                kind, n_llm = "llm", n_llm + 1
                if ok and split == "eval":
                    audit.append(dict(qid=rec["qid"], hop=h["hop"], item=i, question=rec["question"],
                                      sub_question=h["sub_question"], b=b if isinstance(b, str) else " | ".join(b),
                                      r=r, ok=""))
                if n_llm % 200 == 0:
                    print(f"{ds}/{split} llm calls {n_llm} {time.time() - t0:.0f}s", flush=True)
            hops.append(dict(hop=h["hop"], item=i, b=b, r=r, b_kind=h["b_kind"], r_kind=kind, valid=ok))
        rows.append(dict(qid=rec["qid"], dataset=ds, split=split, pairs=hops))
    print(ds, split, "questions", len(recs), "invalid hops",
          sum(not p["valid"] for r in rows if r["dataset"] == ds and r["split"] == split for p in r["pairs"]),
          flush=True)
write_jsonl(args.out, rows)
if audit:
    sample = random.Random(13).sample(audit, min(200, len(audit)))
    with open(args.audit_out, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sample[0]))
        w.writeheader()
        w.writerows(sample)
print("llm calls", n_llm, f"{time.time() - t0:.0f}s")
