"""E2c: slot-resolution judgment for M3 (sigma_t) -- (c) acceptance rules, (a) resolver size,
probabilistic sigma.  Plans are FIXED (7B plans from E2b) so only the resolver varies.

One permissive resolver pass per state records, for every slot that can be asked:
  value, quote, p_res = 1 - P(first value token is NONE) [Ollama logprobs], and quote/value checks.
A dependency counts as available in the permissive pass when its value is non-NONE, so the
prompt of a '#k' slot is the same as under any stricter rule (it only uses dependency values).
Each acceptance rule x dependency definition is then simulated offline (fixed point):
  slot resolved  <=>  accepted(rule)  and  all deps resolved
Rules  R0 exact quote (E2b)   R1 fuzzy quote (partial ratio >= 90)   R2 value in evidence
       R3 non-NONE only       R4 exact quote and value inside quote
Deps   needs : majority-voted needs field (E2b)        ref : only '#k' targets (literal -> none)

Slot-level gold: slot relation matches a gold relation of a level < t (same_relation, as E2b);
value_ok against the gold hop answers of levels < t.
State-level: sigma variants vs terminal label -> AUROC, premature / missed stop @0.5.
  bin   : share of plans whose slots are all resolved (E2b definition)
  soft  : mean over plans of prod_i P_i,  P_i = p_res_i * gate_i(rule) * prod_deps P_d
  slot  : prod over merged slots of (1 - p_slot * (1 - P_i))
  oracle: bin with gold slot labels as resolution (upper bound of the plan itself)
"""
import argparse
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

from rapidfuzz import fuzz
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.candidates.relation_cands import RelEmbed, same_relation  # noqa: E402
from c1.candidates.slot_plan import LOOKUP, _is_ref, merge_plans, sample_plans  # noqa: E402
from c1.data.relations import RelationVocab  # noqa: E402
from c1.eval.relmatch import RelMatcher  # noqa: E402
from c1.io import iter_jsonl, norm, write_json  # noqa: E402
from c1.llm import Cache, chat  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--states", default=str(ROOT / "data/labels/states_eval.jsonl"))
ap.add_argument("--limit", type=int, default=400)
ap.add_argument("--plan_model", default="qwen2.5:7b-instruct")
ap.add_argument("--model", default="qwen2.5:7b-instruct", help="resolver")
ap.add_argument("--n_plans", type=int, default=4)
ap.add_argument("--out", default=None)
args = ap.parse_args()
tag = args.model.split(":")[1].split("-")[0]
out = Path(args.out or ROOT / f"runs/e2c_resolution_{tag}")
cache = Cache(ROOT / "data/labels/cache_candidates.jsonl")
lpcache = Cache(ROOT / "data/labels/cache_lookup_lp.jsonl")
emb = RelEmbed()
vocab = RelationVocab(ROOT / "data/labels/relation_vocab.json", emb)
matcher = RelMatcher(vocab, cache)

allst = list(iter_jsonl(args.states))
nonterm = [s for s in allst if s["gold_pairs"] != [None] and s["pairs_valid"]]
nonterm = random.Random(13).sample(nonterm, min(1000, len(nonterm)))[:args.limit]  # = E2b states
qids = {s["qid"] for s in nonterm}
terminal = [s for s in allst if s["gold_pairs"] == [None] and s["qid"] in qids]
states = nonterm + terminal
hops = {r["qid"]: r["hops"] for ds in ("musique", "2wiki") for r in iter_jsonl(ROOT / f"data/processed/{ds}_eval.jsonl")}
print("states", len(nonterm), "+", len(terminal), "resolver", args.model, flush=True)

NONE_TOK = {"none", "non", "no", "unknown", "n/a", "na", "null"}
VAL_START = re.compile(r'"value"\s*:\s*"$')


def p_none_first(logprobs):
    """P(first token of the value string is NONE-like), from top_logprobs."""
    text = ""
    for t in logprobs or []:
        if VAL_START.search(text):
            return sum(math.exp(c["logprob"]) for c in t["top_logprobs"]
                       if c["token"].strip().strip('"').lower() in NONE_TOK)
        text += t["token"]
    return None  # value not a string (e.g. null) -> decided by greedy output


def lookup(question, ev, ask):
    prompt = LOOKUP.format(q=question, ev=ev, ask=ask)
    k = lpcache.key("lookup_lp", args.model, prompt)
    o = lpcache.get(k)
    if o is None:
        r = chat(args.model, [dict(role="user", content=prompt)], json_mode=True, num_predict=120, top_logprobs=10)
        o = dict(content=r["message"]["content"], p_none=p_none_first(r.get("logprobs")))
        lpcache.put(k, o)
    return o


def is_none(v):
    return not norm(v) or norm(v) in ("none", "unknown", "n a", "null")


def trace(s, merged):
    """Permissive pass: ask every slot whose deps have a non-NONE value."""
    ev = "\n".join(f"[{i + 1}] {d['title']}: {d['text'][:600]}" for i, d in enumerate(s["evidence"]))
    evn = norm(" ".join(d["title"] + " " + d["text"] for d in s["evidence"]))
    recs, val = {}, {}
    if not s["evidence"]:
        return recs
    for _ in range(6):
        prog = False
        for i, m in enumerate(merged):
            if i in recs:
                continue
            dep = m["needs"] if _is_ref(m["target"]) else []
            if not all(d in val for d in dep):
                continue
            if m["target"] is None:
                ask = f"Which entity is: {m['relation']}?"
            else:
                tgt = m["target"]
                if _is_ref(tgt):
                    tgt = ", ".join(val[d] for d in m["needs"]) or tgt
                ask = f"What is the {m['relation']} of {tgt}?"
            o = lookup(s["question"], ev, ask)
            try:
                d = json.loads(o["content"])
                v, q = str(d.get("value", "")).strip(), str(d.get("quote", "") or "")
            except Exception:
                v, q = "", ""
            nn = not is_none(v)
            qn, vn = norm(q), norm(v)
            pn = o["p_none"]
            recs[i] = dict(value=v, quote=q, nonnone=nn,
                           p_res=(1 - pn) if pn is not None else float(nn),
                           q_exact=bool(qn) and qn in evn,
                           q_fuzzy=bool(qn) and fuzz.partial_ratio(qn, evn) >= 90,
                           v_in_quote=bool(vn) and vn in qn,
                           v_in_ev=bool(vn) and vn in evn)
            if nn:
                val[i] = v
                prog = True
        if not prog:
            break
    return recs


RULES = {
    "R0_exact": lambda r: r["nonnone"] and r["q_exact"],
    "R1_fuzzy": lambda r: r["nonnone"] and r["q_fuzzy"],
    "R2_v_in_ev": lambda r: r["nonnone"] and r["v_in_ev"],
    "R3_nonnone": lambda r: r["nonnone"],
    "R4_exact_vq": lambda r: r["nonnone"] and r["q_exact"] and r["v_in_quote"],
}


def deps_of(m, mode):
    return m["needs"] if mode == "needs" or _is_ref(m["target"]) else []


def simulate(merged, recs, rule, mode):
    """Fixed point of resolved sets + soft probabilities with chained dependencies."""
    res, P = set(), {}
    for _ in range(len(merged) + 1):
        for i, m in enumerate(merged):
            d = deps_of(m, mode)
            r = recs.get(i)
            if r is None:
                P[i] = 0.0
                continue
            gate = 1.0 if (rule == "R3_nonnone" or RULES[rule](r) or not r["nonnone"]) else 0.0
            # not-NONE but failing the gate -> 0; NONE answers keep their (small) p_res
            P[i] = r["p_res"] * gate * math.prod(P.get(x, 0.0) for x in d)
            if RULES[rule](r) and all(x in res for x in d):
                res.add(i)
    return res, P


def sigmas(merged, res, P, n_plans):
    plans = [[i for i, m in enumerate(merged) if pj in m["plans"]] for pj in range(n_plans)]
    plans = [pl for pl in plans if pl]
    if not plans:
        return 0.0, 0.0, 0.0
    sb = sum(all(i in res for i in pl) for pl in plans) / len(plans)
    ss = sum(math.prod(P.get(i, 0.0) for i in pl) for pl in plans) / len(plans)
    sl = math.prod(1 - m["p"] * (1 - P.get(i, 0.0)) for i, m in enumerate(merged))
    return sb, ss, sl


def value_ok(v, golds):
    v = norm(v)
    return bool(v) and any(norm(g) and (norm(g) in v or v in norm(g)) for g in golds)


rows, slot_rows = [], []
t0 = time.time()
for n, s in enumerate(states):
    term = s["gold_pairs"] == [None]
    merged = merge_plans(sample_plans(s["question"], model=args.plan_model, cache=cache, n=args.n_plans), emb, vocab)
    recs = trace(s, merged)
    gold_r = [h["r"] for h in s["history"]]
    prev_ans = [h["answer"] for h in hops.get(s["qid"], []) if h["answer"] and h["hop"] < s["t"]]
    gold_slot = {i: any(same_relation(m["relation"], g, emb, vocab) for g in gold_r) for i, m in enumerate(merged)}
    for i, m in enumerate(merged):
        r = recs.get(i)
        slot_rows.append(dict(sid=s["sid"], terminal=term, slot=i, relation=m["relation"], target=m["target"],
                              p=m["p"], gold=gold_slot[i], asked=r is not None,
                              value_ok=bool(r) and value_ok(r["value"], prev_ans), **(r or {})))
    row = dict(sid=s["sid"], qid=s["qid"], dataset=s["dataset"], t=s["t"], terminal=term, sig={}, cands={})
    orc = {i for i, g in gold_slot.items() if g}
    row["sig"]["oracle"] = sigmas(merged, orc, {i: float(i in orc) for i in range(len(merged))}, args.n_plans)
    for rule in RULES:
        for mode in ("needs", "ref"):
            res, P = simulate(merged, recs, rule, mode)
            row["sig"][f"{rule}|{mode}"] = sigmas(merged, res, P, args.n_plans)
            row.setdefault("resolved", {})[f"{rule}|{mode}"] = sorted(res)
            if rule in ("R0_exact", "R3_nonnone") and not term:
                missing = [i for i in range(len(merged)) if i not in res]
                exe = [i for i in missing if all(x in res for x in deps_of(merged[i], mode))]
                cands = [merged[i]["relation"] for i in sorted(exe, key=lambda i: -merged[i]["p"])][:5]
                hits = [matcher.match(s["question"], b if isinstance(b, str) else str(b), r, cands)[0] is not None
                        for b, r in s["gold_pairs"]]
                row["cands"][f"{rule}|{mode}"] = sum(hits) / len(hits)
    rows.append(row)
    if (n + 1) % 50 == 0:
        print(f"{n + 1}/{len(states)} {time.time() - t0:.0f}s", flush=True)

# ---------- summary
summary = dict(resolver=args.model, plan_model=args.plan_model, seconds=round(time.time() - t0))
gold_n = sum(r["gold"] for r in slot_rows)
asked = [r for r in slot_rows if r["asked"]]
summary["slots"] = dict(n=len(slot_rows), gold=gold_n, asked=len(asked),
                        nonnone=sum(r["nonnone"] for r in asked),
                        nonnone_but_quote_miss=sum(r["nonnone"] and not r["q_exact"] for r in asked),
                        quote_miss_but_fuzzy=sum(r["nonnone"] and not r["q_exact"] and r["q_fuzzy"] for r in asked),
                        exact_but_value_not_in_quote=sum(r["nonnone"] and r["q_exact"] and not r["v_in_quote"] for r in asked))
# slot-level P/R per rule (dependency mode 'needs' and 'ref'); a slot counts as resolved via the simulation
by_sid = {r["sid"]: r for r in rows}
slot_idx = defaultdict(dict)
for r in slot_rows:
    slot_idx[r["sid"]][r["slot"]] = r
summary["slot_level"] = {}
for key in rows[0]["resolved"]:
    tp = pred = vok = 0
    for row in rows:
        res = set(row["resolved"][key])
        for i, sr in slot_idx[row["sid"]].items():
            if i in res:
                pred += 1
                tp += sr["gold"]
                vok += sr["value_ok"]
    summary["slot_level"][key] = dict(pred=pred, precision=round(tp / max(pred, 1), 4),
                                      recall=round(tp / max(gold_n, 1), 4),
                                      value_acc=round(vok / max(pred, 1), 4))
# p_res as a slot classifier of the gold label (asked slots only)
try:
    summary["p_res_auroc_gold_slot"] = round(roc_auc_score([r["gold"] for r in asked], [r["p_res"] for r in asked]), 4)
except ValueError:
    summary["p_res_auroc_gold_slot"] = None
summary["state_level"] = {}
y = [r["terminal"] for r in rows]
nt = [r for r in rows if not r["terminal"]]
te = [r for r in rows if r["terminal"]]
for key in rows[0]["sig"]:
    d = {}
    for j, kind in enumerate(("bin", "soft", "slot")):
        sc = [r["sig"][key][j] for r in rows]
        d[kind] = dict(auroc=round(roc_auc_score(y, sc), 4),
                       premature=round(sum(r["sig"][key][j] > .5 for r in nt) / len(nt), 4),
                       missed=round(sum(r["sig"][key][j] <= .5 for r in te) / len(te), 4))
    summary["state_level"][key] = d
summary["cand_recall_exec"] = {k: round(sum(r["cands"][k] for r in nt) / len(nt), 4) for k in nt[0]["cands"]}
out.mkdir(parents=True, exist_ok=True)
write_json(out / "summary.json", summary)
write_json(out / "per_state.json", rows, indent=None)
write_json(out / "slots.json", slot_rows, indent=None)
print(json.dumps({k: v for k, v in summary.items() if k != "state_level"}, indent=1))
for k, d in summary["state_level"].items():
    print(f"{k:20s}", {kind: (x["auroc"], x["premature"], x["missed"]) for kind, x in d.items()})
