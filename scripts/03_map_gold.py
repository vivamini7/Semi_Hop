"""Step 3: map each hop's supporting paragraph to a corpus doc id (Gate G1 audit file).

On the pooled corpus the paragraph itself is in the corpus, so the lookup is exact
(title, text).  What can still be wrong -- and what the audit checks -- is the
hop -> paragraph assignment (2Wiki triple->paragraph, HotpotQA hop order).
Fill the `ok` column of the audit CSV with O/X, then run 03b_audit_score.py.
"""
import argparse
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.io import iter_jsonl, norm, write_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--processed", default=str(ROOT / "data/processed"))
ap.add_argument("--corpus", default=str(ROOT / "data/corpus/pooled.jsonl"))
ap.add_argument("--out", default=str(ROOT / "data/labels/gold_chunks.jsonl"))
ap.add_argument("--audit_sample", type=int, default=200)
ap.add_argument("--audit_out", default=str(ROOT / "data/labels/audit_g1.csv"))
args = ap.parse_args()

lookup = {(d["title"], d["text"]): d["id"] for d in iter_jsonl(args.corpus)}
rows, audit_pool = [], []
for f in sorted(Path(args.processed).glob("*.jsonl")):
    for rec in iter_jsonl(f):
        gold, ans_in = [], []
        for h in rec["hops"]:
            did = lookup.get((h["support_title"].strip(), h["support_text"].strip())) \
                if h["support_text"] is not None else None
            gold.append(did)
            ans_in.append(None if h["answer"] is None or did is None
                          else norm(h["answer"]) in norm(h["support_text"]))
        failed = any(g is None for g in gold)
        rows.append(dict(qid=rec["qid"], dataset=rec["dataset"], split=rec["split"],
                         hop_gold=gold, hop_level=[h["hop"] for h in rec["hops"]],
                         answer_in_text=ans_in, mapping_failed=failed))
        if rec["split"] == "eval" and not failed:
            for k, h in enumerate(rec["hops"]):
                audit_pool.append(dict(qid=rec["qid"], dataset=rec["dataset"], type=rec["type"],
                                       question=rec["question"], hop=h["hop"], item=k,
                                       triple=" | ".join(h["triple"]) if h["triple"] else "",
                                       sub_question=h["sub_question"] or "",
                                       hop_answer=h["answer"] or "", doc_id=gold[k],
                                       doc_title=h["support_title"], doc_text=h["support_text"][:600],
                                       answer_in_text=ans_in[k], ok=""))
write_jsonl(args.out, rows)
for ds in ("musique", "2wiki", "hotpotqa"):
    sub = [r for r in rows if r["dataset"] == ds]
    hops = [a for r in sub if not r["mapping_failed"] for a in r["answer_in_text"] if a is not None]
    print(ds, "questions", len(sub), "mapping_failed", sum(r["mapping_failed"] for r in sub),
          "hop answer string in gold text", f"{sum(hops)}/{len(hops)}")
# audit: 2Wiki and HotpotQA assignments are rule-based -> sample them; MuSiQue is given by the dataset
rng = random.Random(13)
pool = [a for a in audit_pool if a["dataset"] in ("2wiki", "hotpotqa")]
sample = rng.sample(pool, min(args.audit_sample, len(pool)))
with open(args.audit_out, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(sample[0]))
    w.writeheader()
    w.writerows(sample)
print("audit rows", len(sample), "->", args.audit_out)
