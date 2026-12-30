"""K3: which 3B NONE answers hide an answer? (analysis only, no LLM calls)

Unit = one LOOKUP try (3 docs) where the 3B said NONE, over all slots of all questions in a run.
Label (positive = "answer was there"):
  the slot's target matches gold hop h (same rule as K1) and one of the 3 docs is h's gold doc
  and h's answer string is inside what the 3B saw for that doc (title + window).
  pos_full: same but the answer anywhere in the gold doc (window may have cut it).
Signals (computable at run time, without an LLM):
  title_eq   : some doc title == target (normalized)
  title_part : some doc title contains the target or the reverse
  b_in_text  : target string appears in some doc text
  sim        : max E5 cosine between 'target relation' and a sentence of the docs (window sentences)
  sim_title  : same, only over title-matched docs (0 if none)
  try_idx    : 0/1/2
Report: base rate, per-signal precision/recall, AUROC of sim, a small logistic model with question-level
5-fold CV, and how many stuck questions a trigger would reach.
"""
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.io import iter_jsonl, norm, write_json  # noqa: E402
from c1.retrieval.client import Retriever  # noqa: E402

RUN = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "runs/fix1_reason_win") / "per_question.json"
OUT = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "runs/k3_trigger_signals")
OUT.mkdir(parents=True, exist_ok=True)
CAP = 600


def hit(v, g):
    v = norm(v or "")
    return bool(v) and v != "none" and any(v == x or (len(x) > 3 and x in v) or (len(v) > 3 and v in x) for x in g)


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
            if t["value"] == "NONE":
                need |= set(t["docs"])
docs = {}
with open(ROOT / "data/corpus/pooled.jsonl", encoding="utf8") as fh:
    for i, l in enumerate(fh):
        if str(i) in need:
            d = json.loads(l)
            docs[str(i)] = (d["title"], d["text"])
print("docs", len(docs))

ret = Retriever()


def window_and_sim(text, b, r):
    """Same window as the pipeline's doc_window; also returns the max sentence cosine to 'b r'."""
    sents = [x for x in re.split(r"(?<=[.!?])\s+", text) if x.strip()] or [text]
    v = ret.encode([f"{b} {r}".strip()] + sents)
    score = (v[1:].float() @ v[0].float()).tolist()
    if len(text) <= CAP:
        return text, max(score)
    if len(sents) <= 1:
        return text[:CAP], max(score)
    keep, used = {0}, len(sents[0])
    for i in sorted(range(1, len(sents)), key=lambda i: -score[i]):
        if used + len(sents[i]) + 5 <= CAP:
            keep.add(i)
            used += len(sents[i]) + 5
    out, prev = [], -1
    for i in sorted(keep):
        out.append(("... " if i != prev + 1 else "") + sents[i])
        prev = i
    return " ".join(out)[:CAP + 50], max(score[i] for i in keep)


rows = []
for q, o in P.items():
    rec, gc = recs[q], gch.get(q)
    hops = rec["hops"]
    hop_ans = [h.get("answer") or (h.get("triple") or [None, None, None])[2] for h in hops]
    filled = {int(k): x["value"] for k, x in o["slots"].items() if x["value"]}
    for sid, s in o["slots"].items():
        b, r = s.get("b"), s["relation"]
        if not b or s.get("reason"):
            continue
        cand = [h for h, hp in enumerate(hops) if hit(b, as_set(hp["b"]))]
        cand = [h for h in cand if not any(hit(v, {norm(hop_ans[h] or "")}) for v in filled.values())] or cand
        gold = {}
        for h in cand:
            if gc and h < len(gc["hop_gold"]) and hop_ans[h]:
                gold[gc["hop_gold"][h]] = norm(hop_ans[h])
        for ti, t in enumerate(s.get("tries", [])):
            if t["value"] != "NONE":
                continue
            f = dict(qid=q, grp=o["grp"], slot=int(sid), try_idx=ti, b=b, r=r, stuck_slot=s["value"] is None,
                     q_stuck=o["stop"] == "stuck", q_judge=bool(o.get("judge")),
                     title_eq=False, title_part=False, b_in_text=False, sim=-1.0, sim_title=0.0,
                     pos=False, pos_full=False, gold_shown=False, target_is_gold=bool(cand))
            nb = norm(b)
            for d in t["docs"]:
                if d not in docs:
                    continue
                title, text = docs[d]
                nt = norm(title)
                win, sm = window_and_sim(text, b, r)
                te = nt == nb
                tp = te or (len(nb) > 3 and nb in nt) or (len(nt) > 3 and nt in nb)
                f["title_eq"] |= te
                f["title_part"] |= tp
                f["b_in_text"] |= len(nb) > 3 and nb in norm(text)
                f["sim"] = max(f["sim"], sm)
                if tp:
                    f["sim_title"] = max(f["sim_title"], sm)
                if d in gold:
                    f["gold_shown"] = True
                    a = gold[d]
                    f["pos"] |= a in norm(f"{title}: {win}")
                    f["pos_full"] |= a in norm(f"{title}: {text}")
            rows.append(f)

print("NONE tries", len(rows))


def auroc(y, s):
    y, s = np.asarray(y, bool), np.asarray(s, float)
    order = np.argsort(s)
    rk = np.empty(len(s))
    rk[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):  # ties -> average rank
        m = s == v
        rk[m] = rk[m].mean()
    npos, nneg = y.sum(), (~y).sum()
    return float((rk[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def pr(y, pred):
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    tp = (y & pred).sum()
    return dict(n_trigger=int(pred.sum()), precision=round(float(tp / max(pred.sum(), 1)), 3),
                recall=round(float(tp / max(y.sum(), 1)), 3))


y = [r["pos"] for r in rows]
S = dict(n_questions=len(P), n_none_tries=len(rows), n_pos=int(sum(y)), base_rate=round(float(np.mean(y)), 3),
         n_pos_full=int(sum(r["pos_full"] for r in rows)),
         gold_shown_rate=round(float(np.mean([r["gold_shown"] for r in rows])), 3),
         target_is_gold_rate=round(float(np.mean([r["target_is_gold"] for r in rows])), 3))
S["by_try"] = {ti: dict(n=sum(r["try_idx"] == ti for r in rows),
                        pos=round(float(np.mean([r["pos"] for r in rows if r["try_idx"] == ti] or [0])), 3))
               for ti in range(3)}
S["binary"] = {k: pr(y, [r[k] for r in rows]) for k in ("title_eq", "title_part", "b_in_text")}
S["auroc"] = {k: round(auroc(y, [r[k] for r in rows]), 3) for k in ("sim", "sim_title")}
S["sim_thresholds"] = {}
for th in (0.80, 0.82, 0.84, 0.86, 0.88, 0.90):
    S["sim_thresholds"][f"sim>={th}"] = pr(y, [r["sim"] >= th for r in rows])
    S["sim_thresholds"][f"title_part&sim>={th}"] = pr(y, [r["title_part"] and r["sim"] >= th for r in rows])


# logistic model, question-level 5-fold CV
def feats(r):
    return [1.0, r["title_eq"], r["title_part"], r["b_in_text"], r["sim"], r["sim_title"], r["try_idx"] == 0,
            r["try_idx"] == 2, r["grp"].startswith("2wiki")]


X = np.array([feats(r) for r in rows], float)
mu, sd = X[:, 1:].mean(0), X[:, 1:].std(0) + 1e-6
X[:, 1:] = (X[:, 1:] - mu) / sd
Y = np.array(y, float)
qids = sorted({r["qid"] for r in rows})
random.Random(0).shuffle(qids)
fold = {q: i % 5 for i, q in enumerate(qids)}
F = np.array([fold[r["qid"]] for r in rows])
pred = np.zeros(len(rows))
for k in range(5):
    tr, te = F != k, F == k
    w = np.zeros(X.shape[1])
    for _ in range(3000):
        p = 1 / (1 + np.exp(-X[tr] @ w))
        w -= 0.5 * (X[tr].T @ (p - Y[tr]) / tr.sum() + 1e-3 * np.r_[0, w[1:]])
    pred[te] = 1 / (1 + np.exp(-X[te] @ w))
S["logistic_cv_auroc"] = round(auroc(y, pred), 3)
S["logistic_ops"] = {}
for th in (0.3, 0.4, 0.5, 0.6, 0.7):
    m = pred >= th
    o = pr(y, m)
    o["calls_per_question"] = round(float(m.sum() / len(P)), 3)
    # stuck questions whose stuck slot gets a triggered try that really had the answer
    reach = {r["qid"] for r, mm in zip(rows, m) if mm and r["pos"] and r["stuck_slot"]}
    o["stuck_q_reached"] = len(reach)
    o["stuck_q_reached_wrong"] = len({q for q in reach if not P[q].get("judge")})
    S["logistic_ops"][f"p>={th}"] = o
S["n_stuck_q"] = sum(o["stop"] == "stuck" for o in P.values())
S["n_stuck_q_with_pos_try"] = len({r["qid"] for r in rows if r["pos"] and r["stuck_slot"]})
S["n_stuck_wrong_with_pos_try"] = len({r["qid"] for r in rows if r["pos"] and r["stuck_slot"] and not r["q_judge"]})
for r, p in zip(rows, pred):
    r["p_cv"] = round(float(p), 3)
write_json(OUT / "summary.json", S)
write_json(OUT / "rows.json", rows)
print(json.dumps(S, indent=1, ensure_ascii=False))
