"""E2 / Gate G2: is the gold (b, r) inside the candidate sets? (runbook §1.10)

R = relation_candidates(question, history)   -- student base model, T=0.8, n=8
B = target_candidates(question, evidence, history)
Gold b in B  : every gold target matches some candidate (norm_title / fuzz>=90).
Gold r in R  : exact / same vocab cluster, else an LLM equivalence judge (one call per
               state, cached) -- MiniLM cosine alone misses 'birthplace' vs 'place of birth'.
G2 counts a state as covered when, for at least one gold pair, both its b and r are
present (comparison states have 2 gold pairs sharing r; we require all b and the r).
"""
import argparse
import csv
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.candidates.relation_cands import RelEmbed, norm_rel, relation_candidates  # noqa: E402
from c1.candidates.target_cands import same_target, target_candidates  # noqa: E402
from c1.data.relations import RelationVocab  # noqa: E402
from c1.io import iter_jsonl, write_json  # noqa: E402
from c1.llm import Cache, chat  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--states", default=str(ROOT / "data/labels/states_eval.jsonl"))
ap.add_argument("--model", default="qwen2.5:3b-instruct", help="student base (Round 0) for R")
ap.add_argument("--judge", default="qwen2.5:7b-instruct")
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--max_r", type=int, default=5)
ap.add_argument("--max_b", type=int, default=12)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out", default=str(ROOT / "runs/g2_candidates"))
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
cache = Cache(ROOT / "data/labels/cache_candidates.jsonl")
emb = RelEmbed()
vocab = RelationVocab(ROOT / "data/labels/relation_vocab.json", emb)

JUDGE = ("Question: {q}\nTarget entity: {b}\nGold relation (what must be looked up about the target): "
         "\"{g}\"\nCandidate relations:\n{c}\n"
         "Which candidates ask for the SAME information about the target as the gold relation "
         "(same meaning and direction; paraphrases count, broader/narrower or different facts do not)? "
         "Answer JSON {{\"same\": [candidate numbers]}}.")


def judge(q, b, gold_r, cands):
    if not cands:
        return []
    c = "\n".join(f"{i + 1}. {r}" for i, r in enumerate(cands))
    prompt = JUDGE.format(q=q, b=b, g=gold_r, c=c)
    k = cache.key("judge", args.judge, prompt)
    o = cache.get(k)
    if o is None:
        o = chat(args.judge, [dict(role="user", content=prompt)], json_mode=True, num_predict=40)["message"]["content"]
        cache.put(k, o)
    try:
        return [cands[i - 1] for i in json.loads(o).get("same", []) if isinstance(i, int) and 0 < i <= len(cands)]
    except Exception:
        return []


def r_match(q, b, gold_r, cands):
    gn = norm_rel(gold_r)
    for r in cands:
        if norm_rel(r) == gn:
            return r, "exact"
        cg, cr = vocab.cluster(gold_r), vocab.cluster(r)
        if cg is not None and cg == cr:
            return r, "cluster"
    same = judge(q, b, gold_r, cands)
    return (same[0], "llm") if same else (None, "none")


states = [s for s in iter_jsonl(args.states) if s["gold_pairs"] != [None] and s["pairs_valid"]]
if args.limit:
    states = random.Random(13).sample(states, min(args.limit, len(states)))
rows, t0 = [], time.time()
for n, s in enumerate(states):
    R, samples = relation_candidates(s["question"], s["history"], model=args.model, cache=cache,
                                     emb=emb, vocab=vocab, n=args.n, max_r=args.max_r)
    Rtext = [r for r in R if r]
    B_all = target_candidates(s["question"], s["evidence"], s["history"], max_b=10 ** 6)
    B = B_all[:args.max_b]
    golds_b = [b for b, _ in s["gold_pairs"]]
    gold_r = s["gold_pairs"][0][1]
    b_in = all(any(same_target(g, c["text"]) for c in B) for g in golds_b)
    b_uncapped = all(any(same_target(g, c["text"]) for c in B_all) for g in golds_b)
    matched, how = r_match(s["question"], golds_b[0], gold_r, Rtext)
    rows.append(dict(sid=s["sid"], dataset=s["dataset"], t=s["t"], type=s["type"],
                     question=s["question"], gold_b=golds_b, gold_r=gold_r, R=Rtext, samples=samples,
                     B=[c["text"] for c in B], b_in=b_in, b_uncapped=b_uncapped,
                     r_in=matched is not None, r_match=matched, r_how=how, n_B_all=len(B_all)))
    if (n + 1) % 100 == 0:
        print(f"{n + 1}/{len(states)} {time.time() - t0:.0f}s", flush=True)

summary = {}
for g in ["all", "musique", "2wiki"] + sorted({f"{r['dataset']}_t{r['t']}" for r in rows}):
    rs = [r for r in rows if g == "all" or r["dataset"] == g or f"{r['dataset']}_t{r['t']}" == g]
    if not rs:
        continue
    c = Counter((r["b_in"], r["r_in"]) for r in rs)
    summary[g] = dict(n=len(rs), both=round(c[True, True] / len(rs), 4),
                      b_in=round(sum(r["b_in"] for r in rs) / len(rs), 4),
                      b_uncapped=round(sum(r["b_uncapped"] for r in rs) / len(rs), 4),
                      r_in=round(sum(r["r_in"] for r in rs) / len(rs), 4),
                      only_b=c[True, False], only_r=c[False, True], neither=c[False, False],
                      r_how=dict(Counter(r["r_how"] for r in rs)))
summary["G2_pass"] = summary["all"]["both"] >= 0.85
summary["config"] = vars(args)
write_json(out / "summary.json", summary)
write_json(out / "per_state.json", rows)
# human audit of the relation judgement: 100 matched (incl. llm) + 100 unmatched
rng = random.Random(13)
m = [r for r in rows if r["r_in"]]
u = [r for r in rows if not r["r_in"]]
audit = rng.sample(m, min(100, len(m))) + rng.sample(u, min(100, len(u)))
with open(out / "audit_relation_match.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["sid", "question", "gold_b", "gold_r", "candidates", "auto_match", "how", "human_ok(O/X)"])
    for r in audit:
        w.writerow([r["sid"], r["question"], " | ".join(r["gold_b"]), r["gold_r"], " | ".join(r["R"]),
                    r["r_match"] or "", r["r_how"], ""])
print(json.dumps({k: v for k, v in summary.items() if k != "config"}, ensure_ascii=False, indent=1))
