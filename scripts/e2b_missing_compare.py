"""E2b: how to find the main question's missing requirements -- 3 definitions x model size.

Methods
  M1 sample : relation sampling from (q, H), n=8, T=0.8 (current runbook R); p_null = share of NONE
  M2 anchor : no model; vocab relations whose words appear in q (or q noun chunks ~ vocab label),
              minus relations already in H; missing = empty -> stop
  M3 plan   : n=4 slot plans from q -> merged slots with probability -> per-state resolution
              (value + verbatim quote) -> missing / executable / sigma_t
Models: 3B and 7B for M1 and M3 (2x2), so definition and size effects separate.
Judge for gold-relation matching is fixed (7B) for every method.

States: the same 1000 non-terminal states as E2 (seed 13) + the terminal states of the same
questions.  Metrics
  cand_recall_exec : share of gold pairs of level t whose r is in the method's candidates
                     (M3: executable missing slots; also M3 'any missing')
  all_gold_r       : all gold r of the state covered
  premature_stop   : non-terminal states where the method says missing = empty (stop)
  missed_stop      : terminal states where the method does NOT stop
  M3 only: plan_recall (gold r of level t anywhere in merged plan), resolution precision/recall
           at slot level vs gold-resolved levels (< t), quote-rejection count
"""
import argparse
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.candidates.relation_cands import RelEmbed, norm_rel, relation_candidates, same_relation  # noqa: E402
from c1.candidates.slot_plan import merge_plans, missing_state, resolve_iterative, sample_plans  # noqa: E402
from c1.data.relations import RelationVocab  # noqa: E402
from c1.eval.relmatch import RelMatcher  # noqa: E402
from c1.io import iter_jsonl, norm, write_json  # noqa: E402
from c1.llm import Cache  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--states", default=str(ROOT / "data/labels/states_eval.jsonl"))
ap.add_argument("--limit", type=int, default=1000)
ap.add_argument("--models", default="qwen2.5:3b-instruct,qwen2.5:7b-instruct")
ap.add_argument("--methods", default="M1,M2,M3")
ap.add_argument("--n_plans", type=int, default=4)
ap.add_argument("--out", default=str(ROOT / "runs/e2b_missing_compare"))
args = ap.parse_args()
cache = Cache(ROOT / "data/labels/cache_candidates.jsonl")
emb = RelEmbed()
vocab = RelationVocab(ROOT / "data/labels/relation_vocab.json", emb)
matcher = RelMatcher(vocab, cache)

allst = list(iter_jsonl(args.states))
nonterm = [s for s in allst if s["gold_pairs"] != [None] and s["pairs_valid"]]
nonterm = random.Random(13).sample(nonterm, min(1000, len(nonterm)))[:args.limit]  # prefix of the E2 sample
qids = {s["qid"] for s in nonterm}
terminal = [s for s in allst if s["gold_pairs"] == [None] and s["qid"] in qids]
hop_answers = {r["qid"]: [h["answer"] for h in r["hops"] if h["answer"]]
               for ds in ("musique", "2wiki") for r in iter_jsonl(ROOT / f"data/processed/{ds}_eval.jsonl")}


def value_ok(val, golds):
    v = norm(val)
    return bool(v) and any(norm(g) and (norm(g) in v or v in norm(g)) for g in golds)

states = nonterm + terminal
print("states", len(nonterm), "non-terminal +", len(terminal), "terminal", flush=True)


def m2_anchor(s):
    qn = set(norm(s["question"]).split())
    cands = [lab for lab in vocab.labels if lab and set(lab.split()) <= qn]
    cands = [c for c in cands if not any(same_relation(c, h["r"], emb, vocab) for h in s["history"])]
    return cands[:5]


rows = []
plans_cache = {}
t0 = time.time()
for n, s in enumerate(states):
    term = s["gold_pairs"] == [None]
    gold = [] if term else s["gold_pairs"]
    res = dict(sid=s["sid"], qid=s["qid"], dataset=s["dataset"], t=s["t"], type=s["type"], terminal=term,
               gold_r=[r for _, r in gold])
    variants = {}
    for method in args.methods.split(","):
        models = [None] if method == "M2" else args.models.split(",")
        for model in models:
            name = method if model is None else f"{method}_{model.split(':')[1].split('-')[0]}"
            v = {}
            if method == "M1":
                R, samples = relation_candidates(s["question"], s["history"], model=model, cache=cache,
                                                 emb=emb, vocab=vocab)
                v["cands"] = [r for r in R if r]
                none = sum(1 for x in samples if not x or norm(x) in ("none", "nothing", "n a"))
                v["sigma"] = none / len(samples)
            elif method == "M2":
                v["cands"] = m2_anchor(s)
                v["sigma"] = 1.0 if not v["cands"] else 0.0
            else:
                key = (s["qid"], model)
                if key not in plans_cache:
                    plans = sample_plans(s["question"], model=model, cache=cache, n=args.n_plans)
                    plans_cache[key] = merge_plans(plans, emb, vocab)
                merged = plans_cache[key]
                resolved, rejected, calls = resolve_iterative(s["question"], merged, s["evidence"], model=model, cache=cache)
                v["value_ok"] = sum(value_ok(x["value"], hop_answers.get(s["qid"], [])) for x in resolved.values())
                v["lookup_calls"] = calls
                missing, execu, sigma = missing_state(merged, resolved, args.n_plans)
                v.update(sigma=sigma, rejected_quotes=rejected, n_slots=len(merged),
                         resolved=sorted(resolved), plan=[(m["target"], m["relation"], round(m["p"], 2), m["needs"]) for m in merged])
                v["cands"] = [merged[i]["relation"] for i in sorted(execu, key=lambda i: -merged[i]["p"])][:5]
                v["cands_any"] = [merged[i]["relation"] for i in sorted(missing, key=lambda i: -merged[i]["p"])][:8]
                v["plan_rel"] = [m["relation"] for m in merged]
                # slot-level resolution vs gold: gold resolved relations = history r's
                gold_res = [h["r"] for h in s["history"]]
                pred_res = [merged[i]["relation"] for i in resolved]
                v["res_tp"] = sum(any(same_relation(p, g, emb, vocab) for g in gold_res) for p in pred_res)
                v["res_pred"], v["res_gold"] = len(pred_res), len(set(gold_res))
                v["res_gold_hit"] = sum(any(same_relation(p, g, emb, vocab) for p in pred_res) for g in set(gold_res))
            v["stop"] = v["sigma"] > 0.5
            for field in ("cands", "cands_any", "plan_rel"):
                if field in v and gold:
                    hits = [matcher.match(s["question"], b if isinstance(b, str) else str(b), r, v[field])[0] is not None
                            for b, r in gold]
                    v[field + "_hit"] = sum(hits) / len(hits)
                    v[field + "_all"] = all(hits)
            variants[name] = v
    res["v"] = variants
    rows.append(res)
    if (n + 1) % 100 == 0:
        print(f"{n + 1}/{len(states)} {time.time() - t0:.0f}s", flush=True)

summary = defaultdict(dict)
names = list(rows[0]["v"])
for g in ("all", "musique", "2wiki"):
    rs = [r for r in rows if g == "all" or r["dataset"] == g]
    nt, te = [r for r in rs if not r["terminal"]], [r for r in rs if r["terminal"]]
    for name in names:
        d = dict(
            n_nonterm=len(nt), n_term=len(te),
            cand_recall_exec=round(sum(r["v"][name]["cands_hit"] for r in nt) / len(nt), 4),
            all_gold_r=round(sum(r["v"][name]["cands_all"] for r in nt) / len(nt), 4),
            premature_stop=round(sum(r["v"][name]["stop"] for r in nt) / len(nt), 4),
            missed_stop=round(sum(not r["v"][name]["stop"] for r in te) / max(len(te), 1), 4))
        try:
            from sklearn.metrics import roc_auc_score
            d["sigma_auroc_terminal"] = round(roc_auc_score([r["terminal"] for r in rs], [r["v"][name]["sigma"] for r in rs]), 4)
        except ValueError:
            d["sigma_auroc_terminal"] = None
        if name.startswith("M3"):
            d["cand_recall_any_missing"] = round(sum(r["v"][name]["cands_any_hit"] for r in nt) / len(nt), 4)
            d["plan_recall"] = round(sum(r["v"][name]["plan_rel_hit"] for r in nt) / len(nt), 4)
            tp = sum(r["v"][name]["res_tp"] for r in rs)
            d["resolution_precision"] = round(tp / max(sum(r["v"][name]["res_pred"] for r in rs), 1), 4)
            d["resolution_recall"] = round(sum(r["v"][name]["res_gold_hit"] for r in rs) /
                                           max(sum(r["v"][name]["res_gold"] for r in rs), 1), 4)
            d["rejected_quotes"] = sum(r["v"][name]["rejected_quotes"] for r in rs)
            d["resolved_value_acc"] = round(sum(r["v"][name]["value_ok"] for r in rs) / max(sum(len(r["v"][name]["resolved"]) for r in rs), 1), 4)
            d["n_resolved"] = sum(len(r["v"][name]["resolved"]) for r in rs)
            d["mean_slots"] = round(sum(r["v"][name]["n_slots"] for r in rs) / len(rs), 2)
        summary[g][name] = d
summary["seconds"] = round(time.time() - t0)
Path(args.out).mkdir(parents=True, exist_ok=True)
write_json(Path(args.out) / "summary.json", summary)
write_json(Path(args.out) / "per_state.json", rows, indent=None)
for g in ("all", "musique", "2wiki"):
    print("==", g)
    for name, d in summary[g].items():
        print(f"  {name:8s}", {k: v for k, v in d.items() if not k.startswith("n_")})
