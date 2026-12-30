"""E0 smoke: student-only rollout (no teacher) on the 20-question smoke subset per dataset.

Pass = finishes without errors and pytest tests/ passes. Numbers here are NOT results
(untrained Round-0 student = base Qwen2.5-3B-Instruct).
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.candidates.relation_cands import RelEmbed  # noqa: E402
from c1.data.relations import RelationVocab  # noqa: E402
from c1.io import iter_jsonl, read_json, write_json  # noqa: E402
from c1.llm import Cache  # noqa: E402
from c1.loop.pipeline import em_f1, run_question  # noqa: E402
from c1.model.scorer import HFScorer  # noqa: E402
from c1.retrieval.client import Retriever  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--student", default="Qwen/Qwen2.5-3B-Instruct")
ap.add_argument("--cand_model", default="qwen2.5:3b-instruct")
ap.add_argument("--reader", default="qwen2.5:7b-instruct")
ap.add_argument("--datasets", default="musique,2wiki,hotpotqa")
ap.add_argument("--limit", type=int, default=20)
ap.add_argument("--out", default=str(ROOT / "runs/e0_smoke"))
args = ap.parse_args()

smoke = read_json(ROOT / "data/splits/splits.json")["smoke"]
gold = {r["qid"]: r for r in iter_jsonl(ROOT / "data/labels/gold_chunks.jsonl") if r["split"] == "eval"}
ret = Retriever()
scorer = HFScorer(args.student)
emb = RelEmbed()
cand_cfg = dict(model=args.cand_model, cache=Cache(ROOT / "data/labels/cache_candidates.jsonl"),
                emb=emb, vocab=RelationVocab(ROOT / "data/labels/relation_vocab.json", emb))
res = []
t0 = time.time()
for ds in args.datasets.split(","):
    prefix = {"musique": "musique_", "2wiki": "2wiki_", "hotpotqa": "hotpot_"}[ds]
    keep = {prefix + i for i in smoke[ds][:args.limit]}
    for q in iter_jsonl(ROOT / f"data/processed/{ds}_eval.jsonl"):
        if q["qid"] not in keep:
            continue
        r = run_question(q, scorer=scorer, retriever=ret, cand_cfg=cand_cfg, reader_model=args.reader)
        em, f1 = em_f1(r["answer"], [q["answer"]] + q.get("aliases", []))
        g = [x for x in gold[q["qid"]]["hop_gold"] if x]
        r.update(dataset=ds, gold_answer=q["answer"], em=em, f1=f1,
                 gold_recall=len(set(g) & set(r["retrieved"])) / max(len(set(g)), 1))
        res.append(r)
        print(ds, q["qid"], f"hops={r['n_hops']} stop={r['stop_reason']} em={em} f1={f1:.2f} "
              f"recall={r['gold_recall']:.2f} pred={r['answer']!r} gold={q['answer']!r}", flush=True)
summary = {ds: dict(n=len(rs), em=sum(r["em"] for r in rs) / len(rs), f1=sum(r["f1"] for r in rs) / len(rs),
                    gold_recall=sum(r["gold_recall"] for r in rs) / len(rs),
                    hops=sum(r["n_hops"] for r in rs) / len(rs))
           for ds in args.datasets.split(",") for rs in [[r for r in res if r["dataset"] == ds]] if rs}
summary["seconds"] = round(time.time() - t0)
Path(args.out).mkdir(parents=True, exist_ok=True)
write_json(Path(args.out) / "summary.json", summary)
with open(Path(args.out) / "rollouts.jsonl", "w", encoding="utf8") as f:
    for r in res:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(json.dumps(summary, indent=1))
