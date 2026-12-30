"""P3: the 14B's plan (as written, from the plan cache) vs the gold decomposition -> edit labels. No LLM calls.

Gold: hops (b, r, answer); hop j is a child of hop i when j's target contains i's answer.
Plan: slots 'Slot k = relation(target)'; target = question entity | Slot j (ref) | empty (description).
Every slot gets exactly one label, every gold hop is covered or not (MECE):
  MATCH     slot <-> hop, same target, same relation
  RELATION  same target (entity, or ref to the slot of the parent hop), relation differs   -> change relation
  RETARGET  relation fits a hop, target does not                                          -> change target
  MERGE     slot repeats a hop another slot already covers                                -> merge / drop
  DELETE    slot fits no hop                                                              -> drop
  REASON    slot over >= 2 earlier slots (compare/combine; answered by the final 14B)     -> keep
  INSERT    gold hop no slot covers (omitted hop, or a composite slot like 'paternal grandfather')
Relation sameness: E5 cosine of 'relation of target' texts >= TAU (fitted on executed slots whose value is
a hop answer: that hop = positive, the question's other hops = negative).
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.candidates.slot_plan import PLAN_EX  # noqa: E402
from c1.io import iter_jsonl, norm, write_json  # noqa: E402
from c1.llm import Cache  # noqa: E402
from c1.retrieval.client import Retriever  # noqa: E402

RUN = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "runs/fix1_reason_win") / "per_question.json"
OUT = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "runs/p3_plan_edits")
OUT.mkdir(parents=True, exist_ok=True)
PLANNER = "qwen2.5:14b-instruct"
pcache = Cache(ROOT / "data/labels/cache_plans_retime.jsonl")
ret = Retriever()

PLAN_SYS_SLOT = (  # copy of e2g_end_to_end.PLAN_SYS_SLOT (cache key must match)
    "Break the question into the facts (slots) that must be looked up, in order. Each slot is one lookup, "
    "written on its own line as\nSlot k = relation(target)\nRules:\n"
    "- target: an entity copied exactly from the question, or \"Slot j\" meaning the answer of slot j, "
    "or empty if the slot is a description to search for (no named entity).\n"
    "- relation: short knowledge-base phrase (1-5 words), e.g. 'director', 'date of birth', "
    "'country of citizenship', 'place of death'. Make implicit facts explicit "
    "(a comparison needs the same fact for each compared item).\n"
    "Output only the slot lines.")


def slot_text(a):
    def tg(t):
        return "" if t is None else (f"Slot {t[1:]}" if str(t).startswith("#") else t)
    return "\n".join(f"Slot {x['id']} = {x['relation']}({tg(x['target'])})" for x in a["slots"])


def plan_text(q):
    msgs = [dict(role="system", content=PLAN_SYS_SLOT)]
    for qq, a in PLAN_EX:
        msgs += [dict(role="user", content=qq), dict(role="assistant", content=slot_text(a))]
    msgs.append(dict(role="user", content=q))
    o = pcache.get(pcache.key("plan_greedy", PLANNER, msgs))
    return None if o is None else o["content"]


def parse(text):
    out = []
    for line in text.splitlines():
        m = re.match(r"\s*Slot\s*(\d+)\s*[=:]\s*([^()]+?)\s*\((.*)\)\s*$", line)
        if not m:
            continue
        t = m.group(3).strip().strip("\"'")
        refs = [int(x) for x in re.findall(r"(?:Slot\s*|#)(\d+)", t)]
        out.append(dict(id=int(m.group(1)), r=m.group(2).strip(), refs=list(dict.fromkeys(refs)),
                        ent=None if refs else (t or None)))
    return out


def hit(v, g):
    v = norm(v or "")
    return bool(v) and v not in ("none", "unknown") and any(
        v == x or (len(x) > 3 and x in v) or (len(v) > 3 and v in x) for x in g)


def as_set(b):
    return {norm(x) for x in (b if isinstance(b, list) else [b]) if x}


P = json.load(open(RUN, encoding="utf8"))["ours_final"]
recs = {}
for f in ("musique", "2wiki"):
    for r in iter_jsonl(ROOT / f"data/processed/{f}_eval.jsonl"):
        if r["qid"] in P:
            recs[r["qid"]] = r

Q, texts, nomiss = [], set(), 0
for q, o in P.items():
    rec = recs[q]
    hops = []
    for h in rec["hops"]:
        ans = h.get("answer") or (h.get("triple") or [None, None, None])[2]
        b = h["b"][0] if isinstance(h["b"], list) else h["b"]
        rtxt = h.get("r") or re.sub(r"\s+", " ", (h.get("sub_question") or "").split(">>")[-1]).strip()
        hops.append(dict(b=as_set(h["b"]), bt=b, r=rtxt, ans=norm(ans or ""), text=f"{rtxt} of {b}"))
    for j, hj in enumerate(hops):
        hj["parents"] = [i for i, hi in enumerate(hops) if i != j and hi["ans"] and hit(hj["bt"], {hi["ans"]})]
    pt = plan_text(rec["question"])
    if pt is None:
        nomiss += 1
        continue
    slots = parse(pt)
    Q.append(dict(qid=q, grp=o["grp"], judge=bool(o["judge"]), stop=o["stop"], question=rec["question"],
                  plan=pt, hops=hops, slots=slots, exec_slots=o["slots"]))
    for h in hops:
        texts.add(h["text"])
print("questions", len(Q), "plan cache misses", nomiss)


def stext(s, slots, rev):
    if s["ent"]:
        return f"{s['r']} of {s['ent']}"
    return s["r"]  # ref / description: the relation alone (target text unknown at plan time)


for x in Q:
    for s in x["slots"]:
        s["text"] = stext(s, x["slots"], None)
        texts.add(s["text"])
        for h in x["hops"]:
            texts.add(h["r"])
texts = sorted(texts)
emb = ret.encode(texts).float()
E = {t: emb[i] for i, t in enumerate(texts)}


def rsim(s, h):
    """entity slots: 'r of b' vs 'r of b'; ref/description slots: relation vs relation."""
    if s["ent"]:
        return float(E[s["text"]] @ E[h["text"]])
    return float(E[s["r"]] @ E[h["r"]])


# TAU from executed slots whose value is a hop answer (map executed slot -> plan slot by id)
pos, neg = [], []
for x in Q:
    for s in x["slots"]:
        es = x["exec_slots"].get(str(s["id"]))
        if not es or not es.get("value"):
            continue
        vh = [i for i, h in enumerate(x["hops"]) if h["ans"] and hit(es["value"], {h["ans"]})]
        if len(vh) != 1:
            continue
        pos.append(rsim(s, x["hops"][vh[0]]))
        for i, h in enumerate(x["hops"]):
            if i != vh[0] and h["ans"] != x["hops"][vh[0]]["ans"]:
                neg.append(rsim(s, h))
best = max(((sum(p >= t for p in pos) / len(pos) + sum(n < t for n in neg) / len(neg)) / 2, t)
           for t in [0.70 + 0.005 * i for i in range(56)])
TAU = best[1]
print(f"TAU={TAU:.3f} balanced acc={best[0]:.3f} pos={len(pos)} neg={len(neg)}")

qrows = []
for x in Q:
    hops, slots = x["hops"], x["slots"]
    s2h, lab = {}, {}
    covered = defaultdict(list)
    for s in slots:
        if len(s["refs"]) >= 2:
            lab[s["id"]] = "REASON"
            continue
        if s["ent"]:
            cand = [i for i, h in enumerate(hops) if hit(s["ent"], h["b"])]
        elif s["refs"]:
            pj = s2h.get(s["refs"][0])
            cand = [i for i, h in enumerate(hops) if pj is not None and pj in h["parents"]]
        else:
            cand = []
        if cand:
            i = max(cand, key=lambda i: rsim(s, hops[i]))
            kind = "MATCH" if rsim(s, hops[i]) >= TAU else "RELATION"
        else:
            i = max(range(len(hops)), key=lambda i: rsim(s, hops[i])) if hops else None
            kind = "RETARGET" if i is not None and rsim(s, hops[i]) >= TAU else "DELETE"
        if kind != "DELETE" and covered[i] and kind != "MATCH":
            kind = "MERGE"
        elif kind == "MATCH" and covered[i]:
            kind = "MERGE"
        lab[s["id"]] = kind
        if kind in ("MATCH", "RELATION", "RETARGET"):
            s2h[s["id"]] = i
            covered[i].append(s["id"])
    hop_cov = ["covered" if covered.get(i) else "INSERT" for i in range(len(hops))]
    ops = sorted({v for v in lab.values() if v not in ("MATCH", "REASON")} | ({"INSERT"} if "INSERT" in hop_cov else set()))
    qrows.append(dict(qid=x["qid"], grp=x["grp"], judge=x["judge"], stop=x["stop"], question=x["question"],
                      plan=x["plan"], gold=[f"{h['r']}({h['bt']}) -> {h['ans']}" for h in hops],
                      slot_labels=lab, hop_cov=hop_cov, ops=ops, plan_ok=not ops))

OPS = ("RELATION", "RETARGET", "MERGE", "DELETE", "INSERT")
S = dict(TAU=round(TAU, 3), tau_balanced_acc=round(best[0], 3), n_questions=len(qrows))
S["plan_ok"] = sum(r["plan_ok"] for r in qrows)
S["acc_plan_ok"] = round(sum(r["judge"] for r in qrows if r["plan_ok"]) / max(S["plan_ok"], 1), 3)
S["acc_plan_bad"] = round(sum(r["judge"] for r in qrows if not r["plan_ok"]) / max(len(qrows) - S["plan_ok"], 1), 3)
S["slot_labels"] = dict(Counter(v for r in qrows for v in r["slot_labels"].values()).most_common())
S["hops"] = dict(Counter(v for r in qrows for v in r["hop_cov"]))
S["questions_with_op"] = {op: sum(op in r["ops"] for r in qrows) for op in OPS}
S["only_op"] = {op: sum(r["ops"] == [op] for r in qrows) for op in OPS}
S["acc_with_op"] = {op: round(sum(r["judge"] for r in qrows if op in r["ops"]) / max(n, 1), 3)
                    for op, n in S["questions_with_op"].items()}
S["n_ops_hist"] = dict(sorted(Counter(len(r["ops"]) for r in qrows).items()))
by = defaultdict(Counter)
for r in qrows:
    g = r["grp"]
    by[g]["n"] += 1
    by[g]["plan_ok"] += r["plan_ok"]
    by[g]["acc_ok"] += r["judge"] and r["plan_ok"]
    by[g]["acc_bad"] += r["judge"] and not r["plan_ok"]
    for op in r["ops"]:
        by[g][op] += 1
S["by_group"] = {g: dict(c) for g, c in sorted(by.items())}
write_json(OUT / "summary.json", S)
write_json(OUT / "questions.json", qrows)
print(json.dumps(S, indent=1, ensure_ascii=False))
