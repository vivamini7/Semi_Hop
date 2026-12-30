"""E3: retrieval upper bound on teacher-forced eval states (runbook Phase A).

Query variants at each non-terminal state (already-seen evidence excluded):
  main   : the main question only
  b_only : one query per gold pair, b only        (weighted RRF over pairs)
  r_only : one query per gold pair, r only
  pair   : one query per gold pair, "b r"
  main+pair (extra): main question appended to each "b r"
Metrics: next-gold Recall@3, Hit@3 (any next gold in top-3), MRR@20 (first next gold).
"""
import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.io import iter_jsonl, write_json  # noqa: E402
from c1.retrieval.client import Retriever  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--states", default=str(ROOT / "data/labels/states_eval.jsonl"))
ap.add_argument("--out", default=str(ROOT / "runs/e3_oracle_query"))
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--corpus", default="pooled", choices=["pooled", "wiki18"])
ap.add_argument("--cache", default=str(ROOT / "runs/wiki18_cache_eval.pkl"))
args = ap.parse_args()

if args.corpus == "wiki18":
    from c1.retrieval.wiki18 import WikiRetriever
    ret = WikiRetriever(cache_file=args.cache)
else:
    ret = Retriever()
states = [s for s in iter_jsonl(args.states) if s["gold_pairs"] != [None] and s["pairs_valid"]]
VARIANTS = ["main", "b_only", "r_only", "pair", "main+pair", "main+b", "main+r"]


def run(s, v):
    ex = s["seen"]
    if v == "main":
        return [d["id"] for d in ret.search([s["question"]], 20, exclude=[ex], with_text=False)[0]]
    pairs = {"b_only": [(b, "") for b, _ in s["gold_pairs"]],
             "r_only": [("", r) for _, r in s["gold_pairs"]],
             "pair": s["gold_pairs"],
             "main+pair": [(s["question"] + " " + b, r) for b, r in s["gold_pairs"]],
             "main+b": [(s["question"] + " " + b, "") for b, _ in s["gold_pairs"]],
             "main+r": [(s["question"], r) for _, r in s["gold_pairs"]]}[v]
    return [d["id"] for d in ret.pair_search(pairs, exclude=ex, k=20, with_text=False)]


if args.corpus == "wiki18":  # exact top-50 for the new query strings in one corpus scan
    qs = [f"{s['question']} {b}".strip() for s in states for b, _ in s["gold_pairs"]]
    qs += [f"{s['question']} {r}".strip() for s in states for _, r in s["gold_pairs"]]
    ret.prefetch(qs)
    ret.save_cache()

per = defaultdict(list)  # (variant, group) -> [(recall3, hit3, rr)]
rows = []
for s in states:
    gold = set(s["next_gold"])
    row = dict(sid=s["sid"], dataset=s["dataset"], t=s["t"])
    for v in VARIANTS:
        ids = run(s, v)
        rec3 = len(gold & set(ids[:3])) / len(gold)
        hit3 = float(bool(gold & set(ids[:3])))
        rr = next((1 / (i + 1) for i, d in enumerate(ids) if d in gold), 0.0)
        row[v] = dict(recall3=rec3, hit3=hit3, rr=rr)
        for g in ("all", s["dataset"], f"{s['dataset']}_t{min(s['t'], 3)}"):
            per[v, g].append((rec3, hit3, rr, s["qid"]))
    rows.append(row)


def boot_ci(vals, qids, B):
    """Question-clustered bootstrap 95% CI of the mean."""
    by_q = defaultdict(list)
    for v, q in zip(vals, qids):
        by_q[q].append(v)
    keys = list(by_q)
    rng = random.Random(13)
    means = []
    for _ in range(B):
        samp = [x for k in (rng.choice(keys) for _ in keys) for x in by_q[k]]
        means.append(sum(samp) / len(samp))
    means.sort()
    return round(means[int(.025 * B)], 4), round(means[int(.975 * B)], 4)


summary = {}
groups = sorted({g for _, g in per})
for g in groups:
    summary[g] = {}
    for v in VARIANTS:
        xs = per[v, g]
        q = [x[3] for x in xs]
        summary[g][v] = dict(n=len(xs),
                             recall3=round(sum(x[0] for x in xs) / len(xs), 4),
                             recall3_ci=boot_ci([x[0] for x in xs], q, args.boot),
                             hit3=round(sum(x[1] for x in xs) / len(xs), 4),
                             mrr20=round(sum(x[2] for x in xs) / len(xs), 4))
# paired difference pair - main
for g in ("all", "musique", "2wiki"):
    xs = [(r["pair"]["recall3"] - r["main"]["recall3"], r["sid"].split("#")[0]) for r in rows
          if g == "all" or r["dataset"] == g]
    if xs:
        summary[g]["pair_minus_main_recall3"] = dict(
            mean=round(sum(x[0] for x in xs) / len(xs), 4),
            ci=boot_ci([x[0] for x in xs], [x[1] for x in xs], args.boot))
Path(args.out).mkdir(parents=True, exist_ok=True)
write_json(Path(args.out) / "summary.json", summary)
write_json(Path(args.out) / "per_state.json", rows, indent=None)
for g in groups:
    print(g, {v: (summary[g][v]["recall3"], summary[g][v]["mrr20"]) for v in VARIANTS},
          "n", summary[g]["main"]["n"])
if args.corpus == "wiki18":
    print("approx-fallback queries (should be 0):", ret.n_fallback)
for g in ("all", "musique", "2wiki"):
    print(g, "pair-main", summary[g].get("pair_minus_main_recall3"))
