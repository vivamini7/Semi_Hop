"""Step 5b: build teacher-forced states for a split (runbook §1.9)."""
import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.data.build_states import build_states  # noqa: E402
from c1.io import iter_jsonl, read_json, write_jsonl  # noqa: E402
from c1.retrieval.client import Retriever  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="eval")
ap.add_argument("--datasets", default="musique,2wiki")
ap.add_argument("--smoke", action="store_true", help="only the 20-question smoke subset")
ap.add_argument("--out", default=None)
ap.add_argument("--corpus", default="pooled", choices=["pooled", "wiki18"])
ap.add_argument("--cache", default=None, help="wiki18 prefetch cache (runs/wiki18_cache_<split>.pkl)")
args = ap.parse_args()
suf = "_wiki18" if args.corpus == "wiki18" else ""
out = args.out or str(ROOT / f"data/labels/states_{args.split}{'_smoke' if args.smoke else ''}{suf}.jsonl")

gold = {r["qid"]: r for r in iter_jsonl(ROOT / f"data/labels/gold_chunks{suf}.jsonl") if r["split"] == args.split}
pairs = {r["qid"]: r["pairs"] for r in iter_jsonl(ROOT / "data/labels/gold_pairs.jsonl") if r["split"] == args.split}
smoke = read_json(ROOT / "data/splits/splits.json")["smoke"]
if args.corpus == "wiki18":
    from c1.retrieval.wiki18 import WikiRetriever
    ret = WikiRetriever(cache_file=args.cache or ROOT / f"runs/wiki18_cache_{args.split}.pkl")
else:
    ret = Retriever()
states, skipped = [], Counter()
for ds in args.datasets.split(","):
    prefix = {"musique": "musique_", "2wiki": "2wiki_", "hotpotqa": "hotpot_"}[ds]
    keep = {prefix + i for i in smoke[ds]} if args.smoke else None
    for rec in iter_jsonl(ROOT / f"data/processed/{ds}_{args.split}.jsonl"):
        if keep is not None and rec["qid"] not in keep:
            continue
        g = gold[rec["qid"]]
        if g["mapping_failed"] or rec["qid"] not in pairs:
            skipped[ds, "mapping_failed" if g["mapping_failed"] else "no_pairs"] += 1
            continue
        states += build_states(rec, g, pairs[rec["qid"]], ret)
write_jsonl(out, states)
if args.corpus == "wiki18":
    print("approx-fallback queries (should be 0):", ret.n_fallback)
print("states", len(states), Counter((s["dataset"], s["t"]) for s in states), "skipped", dict(skipped))
