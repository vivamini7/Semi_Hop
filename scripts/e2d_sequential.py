"""E2d: sequential slot filling + big-LLM final stop check (simulation on E2c states).

Reuses the E2c permissive traces (7B = small judge, 14B = big judge); no new small-judge calls.
Structure per state:
  * plan = the most-consensual of the 4 sampled 7B plans (highest mean merged-slot p), slots in
    dependency order.  Walk the slots one at a time: only the ACTIVE slot (first unresolved one
    whose #k deps are filled) is judged; when it is filled move on; if every slot is filled ->
    propose STOP.
  * soft variant for threshold curves: sigma = prod_i P_i over the plan (P = p_res * rule gate).
  * big-LLM final check on a STOP proposal:
      (a) reuse : 14B's own sequential judgement of the same plan in the same state
      (b) direct: 14B asked "can the question be answered from these filled values + quotes?"
          (answer + quote; the quote must occur in the evidence)  -> new 14B calls, cached.
Labels are value-based (no relation-string matching):
  slot correct  <=> its value matches a gold hop answer of a level < t
  hop recall    = gold hop answers (levels < t) recovered by some filled slot value
"""
import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.candidates.relation_cands import RelEmbed  # noqa: E402
from c1.candidates.slot_plan import _is_ref, merge_plans, sample_plans  # noqa: E402
from c1.data.relations import RelationVocab  # noqa: E402
from c1.io import iter_jsonl, norm, write_json  # noqa: E402
from c1.llm import Cache, chat  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--states", default=str(ROOT / "data/labels/states_eval.jsonl"))
ap.add_argument("--limit", type=int, default=400)
ap.add_argument("--small", default="7b")
ap.add_argument("--big", default="14b")
ap.add_argument("--direct", action="store_true", help="run (b) direct 14B check (new calls)")
ap.add_argument("--out", default=str(ROOT / "runs/e2d_sequential"))
args = ap.parse_args()

cache = Cache(ROOT / "data/labels/cache_candidates.jsonl")
ccache = Cache(ROOT / "data/labels/cache_stopcheck.jsonl")
emb = RelEmbed()
vocab = RelationVocab(ROOT / "data/labels/relation_vocab.json", emb)
allst = list(iter_jsonl(args.states))
nonterm = [s for s in allst if s["gold_pairs"] != [None] and s["pairs_valid"]]
nonterm = random.Random(13).sample(nonterm, min(1000, len(nonterm)))[:args.limit]
qids = {s["qid"] for s in nonterm}
states = nonterm + [s for s in allst if s["gold_pairs"] == [None] and s["qid"] in qids]
hops = {r["qid"]: r["hops"] for ds in ("musique", "2wiki") for r in iter_jsonl(ROOT / f"data/processed/{ds}_eval.jsonl")}
gold_ans = {r["qid"]: [r["answer"]] + r.get("aliases", []) for ds in ("musique", "2wiki")
            for r in iter_jsonl(ROOT / f"data/processed/{ds}_eval.jsonl")}


def load_slots(tag):
    d = defaultdict(dict)
    for r in json.load(open(ROOT / f"runs/e2c_resolution_{tag}/slots.json", encoding="utf8")):
        d[r["sid"]][r["slot"]] = r
    return d


SM, BG = load_slots(args.small), load_slots(args.big)
RULES = {"R0_exact": lambda r: r.get("nonnone") and r.get("q_exact"),
         "R3_nonnone": lambda r: r.get("nonnone")}


def vmatch(v, a):
    v, a = norm(v), norm(a)
    return bool(v) and bool(a) and (a in v or v in a)


def plan_sequence(merged, n_plans=4):
    """Merged-slot ids of the most consensual plan, in dependency (topological) order."""
    best, score = [], -1
    for pj in range(n_plans):
        ids = [i for i, m in enumerate(merged) if pj in m["plans"]]
        if ids and sum(merged[i]["p"] for i in ids) / len(ids) > score:
            best, score = ids, sum(merged[i]["p"] for i in ids) / len(ids)
    order, left = [], list(best)
    while left:
        ready = [i for i in left if all(d in order or d not in best for d in (merged[i]["needs"] if _is_ref(merged[i]["target"]) else []))]
        nxt = ready[0] if ready else left[0]
        order.append(nxt)
        left.remove(nxt)
    return order


def walk(seq, recs, rule):
    """Sequential filling: returns (filled ids, judged count, active slot or None)."""
    filled, judged = [], 0
    for i in seq:
        r = recs.get(i)
        judged += 1
        if r is None or not r.get("asked") or not RULES[rule](r):
            return filled, judged, i
        filled.append(i)
    return filled, judged, None


def soft_sigma(seq, recs, rule):
    s = 1.0
    for i in seq:
        r = recs.get(i)
        if r is None or not r.get("asked"):
            return 0.0
        gate = 1.0 if (RULES[rule](r) or not r.get("nonnone")) else 0.0
        s *= r["p_res"] * gate
    return s


CHECK = (
    "Question: {q}\n\nFacts found so far (value, with the exact supporting quote):\n{facts}\n\n"
    "Can the question be answered using ONLY these facts (no outside knowledge)? If yes, give the "
    "answer and a short quote copied EXACTLY from the facts that supports it. Output JSON "
    "{{\"answerable\": true, \"answer\": ..., \"quote\": ...}} or {{\"answerable\": false, \"missing\": ...}}.")


def direct_check(s, merged, seq, recs):
    facts = "\n".join(f"- {merged[i]['relation']} of {merged[i]['target'] or '(description)'}: "
                      f"{recs[i]['value']}  [quote: \"{recs[i].get('quote', '')}\"]" for i in seq)
    prompt = CHECK.format(q=s["question"], facts=facts)
    k = ccache.key("stopcheck", args.big, prompt)
    o = ccache.get(k)
    if o is None:
        if not args.direct:
            return None
        o = chat(f"qwen2.5:{args.big}-instruct", [dict(role="user", content=prompt)], json_mode=True, num_predict=150)["message"]["content"]
        ccache.put(k, o)
    try:
        d = json.loads(o)
    except Exception:
        return dict(approve=False, answer="")
    evn = norm(" ".join(x["title"] + " " + x["text"] for x in s["evidence"]))
    q = norm(str(d.get("quote", "") or ""))
    ok = d.get("answerable") is True and bool(q) and q in evn
    return dict(approve=ok, answer=str(d.get("answer", "")))


rows = []
for s in states:
    term = s["gold_pairs"] == [None]
    merged = merge_plans(sample_plans(s["question"], model="qwen2.5:7b-instruct", cache=cache, n=4), emb, vocab)
    seq = plan_sequence(merged)
    sm, bg = SM.get(s["sid"], {}), BG.get(s["sid"], {})
    prev = [h["answer"] for h in hops[s["qid"]] if h["answer"] and h["hop"] < s["t"]]
    row = dict(sid=s["sid"], qid=s["qid"], t=s["t"], n_levels=s["n_levels"], terminal=term, n_seq=len(seq),
               n_merged=len(merged))
    for rule in RULES:
        filled, judged, active = walk(seq, sm, rule)
        val = [sm[i]["value"] for i in filled]
        r = dict(propose=active is None, judged=judged,
                 unasked_chain=(len(seq) - judged) / max(len(seq), 1),
                 slot_correct=sum(any(vmatch(sm[i]["value"], a) for a in prev) for i in filled), n_filled=len(filled),
                 hop_found=sum(any(vmatch(v, a) for v in val) for a in prev), n_prev=len(prev),
                 sigma=soft_sigma(seq, sm, rule))
        # value-oracle judge: accept a slot iff its value is a gold prior-hop answer
        r["oracle_propose"] = all(sm.get(i, {}).get("asked") and any(vmatch(sm[i].get("value", ""), a) for a in prev) for i in seq) if seq else False
        # (a) big judge reuses its own sequential judgement of the same plan
        r["big_a"] = walk(seq, bg, rule)[2] is None
        if r["propose"] and seq:
            dc = direct_check(s, merged, seq, sm)
            r["big_b"] = None if dc is None else dc["approve"]
            r["big_b_answer_ok"] = None if dc is None else any(vmatch(dc["answer"], a) for a in gold_ans[s["qid"]])
        row[rule] = r
    rows.append(row)

# ---------------- summary
nt = [r for r in rows if not r["terminal"]]
te = [r for r in rows if r["terminal"]]
mean_states = sum(r["n_levels"] + 1 for r in te) / len(te)  # states per question in a full loop
S = dict(n_nonterm=len(nt), n_term=len(te), mean_states_per_question=round(mean_states, 2),
         e2c_unasked_terminal_ref=0.275)


def rate(xs):
    return round(sum(xs) / max(len(xs), 1), 4)


for rule in RULES:
    d = {}
    d["small_only"] = dict(premature=rate([r[rule]["propose"] for r in nt]), missed=rate([not r[rule]["propose"] for r in te]))
    d["value_oracle_judge"] = dict(premature=rate([r[rule]["oracle_propose"] for r in nt]), missed=rate([not r[rule]["oracle_propose"] for r in te]))
    d["unasked_chain_terminal"] = rate([r[rule]["unasked_chain"] for r in te])
    d["unasked_chain_all"] = rate([r[rule]["unasked_chain"] for r in rows])
    d["small_judge_calls_per_state"] = rate([r[rule]["judged"] for r in rows])
    fl = sum(r[rule]["n_filled"] for r in rows)
    d["slot_precision_value"] = round(sum(r[rule]["slot_correct"] for r in rows) / max(fl, 1), 4)
    d["hop_recall_value"] = round(sum(r[rule]["hop_found"] for r in rows) / max(sum(r[rule]["n_prev"] for r in rows), 1), 4)
    for mode in ("big_a", "big_b"):
        prop_nt = [r for r in nt if r[rule]["propose"] and r[rule].get(mode) is not None]
        prop_te = [r for r in te if r[rule]["propose"] and r[rule].get(mode) is not None]
        if mode == "big_b" and not (prop_nt or prop_te):
            continue
        stop = lambda r: r[rule]["propose"] and bool(r[rule].get(mode))  # noqa: E731
        d[mode] = dict(
            premature=rate([stop(r) for r in nt]), missed=rate([not stop(r) for r in te]),
            wrong_stop_rejected=rate([not r[rule][mode] for r in prop_nt]),
            wrong_stop_approved=rate([r[rule][mode] for r in prop_nt]),
            right_stop_rejected=rate([not r[rule][mode] for r in prop_te]),
            n_wrong_proposals=len(prop_nt), n_right_proposals=len(prop_te),
            big_checks_per_state=rate([r[rule]["propose"] for r in rows]),
            big_checks_per_question_est=round(rate([r[rule]["propose"] for r in rows]) * mean_states, 3),
            big_plan_calls_per_question=1)
        if mode == "big_b":
            d[mode]["answer_ok_when_approved_terminal"] = rate([r[rule]["big_b_answer_ok"] for r in prop_te if r[rule]["big_b"]])
    curve = []
    for tau in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        p = lambda r: r[rule]["sigma"] >= tau  # noqa: E731
        curve.append(dict(tau=tau, premature=rate([p(r) for r in nt]), missed=rate([not p(r) for r in te]),
                          premature_with_big_a=rate([p(r) and r[rule]["big_a"] for r in nt]),
                          missed_with_big_a=rate([not (p(r) and r[rule]["big_a"]) for r in te]),
                          big_checks_per_state=rate([p(r) for r in rows])))
    d["sigma_curve"] = curve
    S[rule] = d
Path(args.out).mkdir(parents=True, exist_ok=True)
write_json(Path(args.out) / "summary.json", S)
write_json(Path(args.out) / "per_state.json", rows, indent=None)
print(json.dumps({k: v for k, v in S.items() if k not in RULES}, indent=1))
for rule in RULES:
    d = S[rule]
    print("==", rule)
    for k, v in d.items():
        if k != "sigma_curve":
            print(" ", k, v)
    for c in d["sigma_curve"]:
        print("   ", c)
