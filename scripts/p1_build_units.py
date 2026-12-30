"""P1 step 1: hop-level units from an existing run (no new LLM calls; the 3B output is read back from the run cache).

Unit = one slot of one question, with the exact 3 docs + prompt the 3B saw:
  filled slot -> the try that filled it; NONE slot -> the try that showed the hop's gold doc, else the first try.
Alignment to the dataset's gold hops (gold only for evaluation, never in a prompt):
  ALIGNED        slot target matches exactly one gold hop entity (same rule as K1/K3)
  AMBIGUOUS      matches several hops with different answers
  UPSTREAM_ERROR target came from an earlier slot whose value is not a gold value
  UNALIGNED      anything else (description slots, plan slots with no gold hop)
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.candidates.slot_plan import LOOKUP  # noqa: E402
from c1.io import iter_jsonl, norm  # noqa: E402
from c1.llm import Cache  # noqa: E402
from c1.retrieval.client import Retriever  # noqa: E402

RUN = ROOT / "runs/fix1_reason_win/per_question.json"
OUT = ROOT / "runs/p1_correction"
OUT.mkdir(parents=True, exist_ok=True)
FILLER = "c1-filler-3b-q8"
CAP = 600
cache = Cache(ROOT / "data/labels/cache_e2g_retime.jsonl")
ret = Retriever()


def doc_window(text, b, r, cap=CAP):  # identical to e2g_end_to_end.doc_window
    if len(text) <= cap:
        return text
    sents = [x for x in re.split(r"(?<=[.!?])\s+", text) if x.strip()]
    if len(sents) <= 1:
        return text[:cap]
    v = ret.encode([f"{b} {r}".strip()] + sents)
    score = (v[1:].float() @ v[0].float()).tolist()
    keep, used = {0}, len(sents[0])
    for i in sorted(range(1, len(sents)), key=lambda i: -score[i]):
        if used + len(sents[i]) + 5 <= cap:
            keep.add(i)
            used += len(sents[i]) + 5
    out, prev = [], -1
    for i in sorted(keep):
        out.append(("... " if i != prev + 1 else "") + sents[i])
        prev = i
    return " ".join(out)[:cap + 50]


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
gch = {r["qid"]: r for r in iter_jsonl(ROOT / "data/labels/gold_chunks.jsonl") if r["qid"] in P}
need = set()
for o in P.values():
    for s in o["slots"].values():
        for t in s.get("tries", []):
            need |= set(t["docs"])
for g in gch.values():
    need |= set(g["hop_gold"])
docs = {}
with open(ROOT / "data/corpus/pooled.jsonl", encoding="utf8") as fh:
    for i, l in enumerate(fh):
        if str(i) in need:
            d = json.loads(l)
            docs[str(i)] = dict(id=str(i), title=d["title"], text=d["text"])

units, miss = [], 0
for q, o in P.items():
    rec, gc = recs[q], gch.get(q)
    hops = rec["hops"]
    hop_ans = [h.get("answer") or (h.get("triple") or [None, None, None])[2] for h in hops]
    gold_vals = {norm(x) for x in hop_ans + [rec["answer"]] + list(rec.get("aliases") or []) if x}
    slots = o["slots"]
    order = [int(k) for k in o["order"]]
    filled = {int(k): x["value"] for k, x in slots.items() if x["value"]}
    for pos, sid in enumerate(order):
        s = slots[str(sid)]
        if s.get("reason") or not s.get("tries") or not s.get("b"):
            continue
        b, r = s["b"], s["relation"]
        cand = [h for h, hp in enumerate(hops) if hit(b, as_set(hp["b"]))]
        prior = {k: v for k, v in filled.items() if order.index(k) < pos} if all(k in order for k in filled) else {}
        cand = [h for h in cand if not any(hit(v, {norm(hop_ans[h] or "")}) for v in prior.values())] or cand
        from_ref = any(norm(b) == norm(v) for v in prior.values())
        answers = {norm(hop_ans[h] or "") for h in cand} - {""}
        if len(answers) == 1:
            align = "ALIGNED"
        elif len(answers) > 1:
            align = "AMBIGUOUS"
        elif from_ref and not hit(b, gold_vals):
            align = "UPSTREAM_ERROR"
        else:
            align = "UNALIGNED"
        h = cand[0] if cand else None
        gdoc = gc["hop_gold"][h] if (h is not None and gc and h < len(gc["hop_gold"])) else None
        gold = None
        if h is not None:
            gold = [hop_ans[h]] + (list(rec.get("aliases") or []) + [rec["answer"]] if norm(hop_ans[h] or "") == norm(rec["answer"]) else [])
        tries = s["tries"]
        if s["value"] is not None:
            ti = next((i for i, t in enumerate(tries) if not str(t["value"]).upper() == "NONE" and t.get("quote_ok")), len(tries) - 1)
        else:
            ti = next((i for i, t in enumerate(tries) if gdoc in t["docs"]), 0)
        t = tries[ti]
        if "fb_query" in t:
            continue
        ddocs = [docs[d] for d in t["docs"] if d in docs]
        ev = "\n".join(f"[{i + 1}] {d['title']}: {doc_window(d['text'], b, r)}" for i, d in enumerate(ddocs)) or "(none)"
        ask = f"What is the {r} of {b}?"
        prompt = LOOKUP.format(q=rec["question"], ev=ev, ask=ask)
        c = cache.get(cache.key("lookup", FILLER, prompt))
        if c is None:
            miss += 1
            out3 = None
        else:
            out3 = c["content"] if isinstance(c, dict) else c
        try:
            j = json.loads(out3) if out3 else {}
            v3, q3 = str(j.get("value", "")).strip(), str(j.get("quote", "") or "")
        except Exception:
            v3, q3 = "", ""
        shown = norm(" ".join(x["title"] + " " + x["text"] for x in ddocs))
        win = norm(ev)
        gnorm = {norm(x) for x in (gold or []) if x}
        units.append(dict(
            qid=q, grp=o["grp"], question=rec["question"], slot_id=sid, hop_pos=pos, n_slots=len(order),
            remaining=len(order) - pos - 1, entity=b, attribute=r, ask=ask, try_idx=ti, doc_ids=[d["id"] for d in ddocs],
            ev=ev, prompt_3b=prompt, cache_hit=c is not None, pred_3b=v3, quote_3b=q3,
            run_value=s["value"], run_is_none=s["value"] is None,
            slot_plan=[f"Slot {k} = {slots[str(k)]['relation']}({slots[str(k)]['b'] or ''})" for k in order],
            resolved=[(k, slots[str(k)]["relation"], slots[str(k)]["b"], filled[k]) for k in order[:pos] if k in filled],
            align=align, gold=gold, gold_doc=gdoc, gold_doc_shown=gdoc in t["docs"] if gdoc else False,
            gold_in_window=any(x in win for x in gnorm), gold_in_docs=any(x in shown for x in gnorm),
            q_judge=bool(o["judge"]), q_stop=o["stop"]))
print("units", len(units), "3B cache misses", miss)
from collections import Counter  # noqa: E402
print(Counter(u["align"] for u in units))
with open(OUT / "units.jsonl", "w", encoding="utf8") as f:
    for u in units:
        f.write(json.dumps(u, ensure_ascii=False) + "\n")
