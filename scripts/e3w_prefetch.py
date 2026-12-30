"""wiki-18 E3 prep: exact (Flat-equivalent) top-50 for every query E3 / state building will issue.

Queries per wiki-18-mapped eval question: the main question, and per gold pair
"b", "r", "b r", "q b r" (same strings as e3_query_oracle / build_states produce).
Also measures how far the approximate path (IVF-PQ nprobe/cand + exact rerank) is from exact
on a random sample of these queries (top-20 overlap, top-1 agreement).
"""
import argparse
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.data.build_states import pair_text  # noqa: E402
from c1.io import iter_jsonl, write_json  # noqa: E402
from c1.retrieval.wiki18 import WikiRetriever  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="eval")
ap.add_argument("--datasets", default="musique,2wiki")
ap.add_argument("--cache", default=str(ROOT / "runs/wiki18_cache_eval.pkl"))
ap.add_argument("--approx_n", type=int, default=300)
args = ap.parse_args()

gold = {r["qid"]: r for r in iter_jsonl(ROOT / "data/labels/gold_chunks_wiki18.jsonl")
        if r["split"] == args.split and not r["mapping_failed"]}
pairs = {r["qid"]: r["pairs"] for r in iter_jsonl(ROOT / "data/labels/gold_pairs.jsonl")
         if r["split"] == args.split}
queries = []
for ds in args.datasets.split(","):
    for rec in iter_jsonl(ROOT / f"data/processed/{ds}_{args.split}.jsonl"):
        if rec["qid"] not in gold or rec["qid"] not in pairs:
            continue
        q = rec["question"]
        queries.append(q)
        for p in pairs[rec["qid"]]:
            b, r = pair_text(p["b"], p["r"])
            queries += [b.strip(), r.strip(), f"{b} {r}".strip(), f"{q + ' ' + b} {r}".strip()]
queries = [x for x in dict.fromkeys(queries) if x]
print("questions", len(gold), "unique queries", len(queries), flush=True)

R = WikiRetriever(cache_file=args.cache)
t0 = time.time()
n = R.prefetch(queries, depth=50)
print(f"prefetched {n} new queries in {time.time() - t0:.0f}s", flush=True)
R.save_cache()

# approximate-path fidelity on a random sample
rng = random.Random(13)
samp = rng.sample(queries, min(args.approx_n, len(queries)))
t0 = time.time()
approx = R.approx_ranked(samp, depth=20)
dt = time.time() - t0
ov, top1, gold_top3 = [], [], []
for q, a in zip(samp, approx):
    ex = [i for i, _ in R._cache[(q, 50)][:20]]
    ov.append(len(set(ex) & {i for i, _ in a}) / 20)
    top1.append(float(a[0][0] == ex[0]))
    gold_top3.append(len(set(ex[:3]) & {i for i, _ in a[:3]}) / 3)
res = dict(n_queries=len(queries), approx=dict(
    nprobe=R.nprobe, cand=R.cand, n=len(samp), overlap20=round(sum(ov) / len(ov), 4),
    top1_agree=round(sum(top1) / len(top1), 4), overlap3=round(sum(gold_top3) / len(gold_top3), 4),
    sec_per_query=round(dt / len(samp), 3)))
print(res)
write_json(ROOT / "runs/e3w_prefetch_summary.json", res)
