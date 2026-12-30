"""E2f: G2 re-measure for M3 -- gold b AND gold r in the executable top-5 candidates.

Reuses E2c (same 400 non-terminal states, same 7B plans, resolver records of E2c 7B / 14B).
A candidate slot c (missing, deps resolved, ranked by slot p) carries
  r_c = slot relation
  b_c = literal target (anchor) | values of its '#k' deps (filled earlier) | none (target null)
Hit(b+r): one candidate whose relation matches gold r (RelMatcher) AND whose b matches gold b (string).
Per gold pair the outcome is one category:
  hit
  r ok, b wrong : ref slot (dep value filled wrong) / literal anchor wrong / no target
  r miss        : relation not in plan / matching slot marked resolved / deps unresolved / outside top-5
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.candidates.relation_cands import RelEmbed  # noqa: E402
from c1.candidates.slot_plan import _is_ref, merge_plans, sample_plans  # noqa: E402
from c1.data.relations import RelationVocab  # noqa: E402
from c1.eval.relmatch import RelMatcher  # noqa: E402
from c1.io import iter_jsonl, norm, write_json  # noqa: E402
from c1.llm import Cache  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--resolvers", default="7b,14b")
ap.add_argument("--rules", default="R0_exact|ref,R3_nonnone|ref")
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--out", default=str(ROOT / "runs/e2f_br_recall"))
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

cache = Cache(ROOT / "data/labels/cache_candidates.jsonl")
emb = RelEmbed()
vocab = RelationVocab(ROOT / "data/labels/relation_vocab.json", emb)
matcher = RelMatcher(vocab, cache)

allst = list(iter_jsonl(ROOT / "data/labels/states_eval.jsonl"))
nonterm = [s for s in allst if s["gold_pairs"] != [None] and s["pairs_valid"]]
nonterm = random.Random(13).sample(nonterm, min(1000, len(nonterm)))[:400]  # = E2b / E2c states


def b_match(cand, gold):
    c, g = norm(cand), norm(gold)
    if not c or not g:
        return False
    if c == g or (len(g) >= 3 and g in c) or (len(c) >= 3 and c in g):
        return True
    return fuzz.token_set_ratio(c, g) >= 90


def b_match_in(text, gold):
    t, g = norm(text), norm(gold)
    return len(g) >= 3 and g in t


PRIORITY = ["hit", "r_miss:outside_topk", "fill:dep_wrong_value", "fill:dep_unresolved", "r_miss:marked_resolved",
            "plan:anchor_wrong", "plan:no_target"]

rmemo = {}


def r_match(q, b, r, rel):
    k = (q, b, r, rel)
    if k not in rmemo:
        rmemo[k] = matcher.match(q, b, r, [rel])[1]
    return rmemo[k]


merged_of = {s["sid"]: merge_plans(sample_plans(s["question"], model="qwen2.5:7b-instruct", cache=cache, n=4), emb, vocab)
             for s in nonterm}
print("plans merged", len(merged_of), flush=True)

summary, ex_rows = {}, []
for tag in args.resolvers.split(","):
    d = ROOT / f"runs/e2c_resolution_{tag}"
    per_state = {r["sid"]: r for r in json.load(open(d / "per_state.json", encoding="utf8"))}
    recs = defaultdict(dict)
    for r in json.load(open(d / "slots.json", encoding="utf8")):
        recs[r["sid"]][r["slot"]] = r
    for rule in args.rules.split(","):
        cats, by_ds, n_pairs = Counter(), defaultdict(Counter), 0
        agg = Counter()
        for s in nonterm:
            merged, rec = merged_of[s["sid"]], recs[s["sid"]]
            res = set(per_state[s["sid"]]["resolved"][rule])
            deps = [m["needs"] if _is_ref(m["target"]) else [] for m in merged]
            missing = [i for i in range(len(merged)) if i not in res]
            exe = [i for i in missing if all(x in res for x in deps[i])]
            top = sorted(exe, key=lambda i: -merged[i]["p"])[:args.k]

            def b_vals(i):
                m = merged[i]
                if m["target"] is None:
                    return "none", []
                if _is_ref(m["target"]):
                    return "ref", [rec[x].get("value", "") for x in deps[i] if x in rec]
                return "anchor", [m["target"]]

            def b_ok(i, b):
                # gold b may be written inside the relation text (e.g. "performer of Almost Made Ya")
                return any(b_match(v, b) for v in b_vals(i)[1]) or b_match_in(merged[i]["relation"], b)

            for b, r in s["gold_pairs"]:
                b = b if isinstance(b, str) else str(b)
                n_pairs += 1
                meth = {i: r_match(s["question"], b, r, merged[i]["relation"]) for i in range(len(merged))}
                strong = [i for i, x in meth.items() if x in ("exact", "cluster")]
                r_slots = strong or [i for i, x in meth.items() if x == "llm"]  # LLM judge only if no strong match
                agg["r_hit"] += any(i in top for i in r_slots)
                agg["r_hit_strong"] += any(i in top for i in strong)
                agg["b_hit"] += any(b_ok(i, b) for i in top)

                def status(i):
                    if i in res:
                        return "r_miss:marked_resolved"
                    if i not in exe:
                        return "fill:dep_unresolved"
                    if b_ok(i, b):
                        return "hit" if i in top else "r_miss:outside_topk"
                    return {"ref": "fill:dep_wrong_value", "anchor": "plan:anchor_wrong",
                            "none": "plan:no_target"}[b_vals(i)[0]]
                if not r_slots:
                    cat = "plan:relation_not_in_plan"
                else:
                    sts = {status(i): i for i in r_slots}
                    cat = next(c for c in PRIORITY if c in sts)
                    i = sts[cat]
                    if (cat != "hit" or meth[i] == "llm") and len(ex_rows) < 2000:
                        ex_rows.append(dict(resolver=tag, rule=rule, sid=s["sid"], cat=cat, question=s["question"],
                                            gold_b=b, gold_r=r, slot_rel=merged[i]["relation"], match=meth[i],
                                            slot_target=merged[i]["target"], b_cand=" | ".join(b_vals(i)[1])))
                cats[cat] += 1
                by_ds[s["dataset"]][cat] += 1
        key = f"{tag}|{rule}"
        summary[key] = dict(
            n_pairs=n_pairs,
            br_recall=round(cats["hit"] / n_pairs, 4),
            r_recall=round(agg["r_hit"] / n_pairs, 4),
            r_recall_strong=round(agg["r_hit_strong"] / n_pairs, 4),
            b_recall=round(agg["b_hit"] / n_pairs, 4),
            categories={c: round(v / n_pairs, 4) for c, v in sorted(cats.items())},
            by_dataset={ds: dict(n=sum(c.values()), br_recall=round(c["hit"] / sum(c.values()), 4),
                                 categories={k: round(v / sum(c.values()), 4) for k, v in sorted(c.items())})
                        for ds, c in by_ds.items()})
        print(key, json.dumps(summary[key], ensure_ascii=False), flush=True)

write_json(out / "summary.json", summary)
with open(out / "b_wrong_examples.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(ex_rows[0]))
    w.writeheader()
    w.writerows(ex_rows)
