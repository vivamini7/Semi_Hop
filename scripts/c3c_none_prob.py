"""C3c: does the trained 3B filler's p(NONE) separate "answer was in the docs but 3B missed it" from
"answer really absent"?  Teacher-forced on the exact first-try LOOKUP prompt (same docs, same ask).

Sets
  A  the T1-triggered slots of runs/c3_fb_t1 (first try = NONE)
  B  every first try of the no-feedback run runs/e2g_filler_3b_trained (filled or NONE)
p(NONE) = prob of the first token where '{"value": "NONE' departs from a value answer.
Labels from gold hop answers (string match, b excluded); see c3b_feedback_analysis.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.candidates.slot_plan import LOOKUP  # noqa: E402
from c1.io import iter_jsonl, norm  # noqa: E402
from c1.model.filler import chat_ids, load  # noqa: E402

FB = json.load(open(ROOT / "runs/c3_fb_t1/per_question.json", encoding="utf8"))["ours"]
BA = json.load(open(ROOT / "runs/e2g_filler_3b_trained/per_question.json", encoding="utf8"))["ours"]
pairs = {r["qid"]: r["pairs"] for r in iter_jsonl(ROOT / "data/labels/gold_pairs.jsonl")}
qinfo = {r["qid"]: r for f in ["musique_eval", "2wiki_eval"] for r in iter_jsonl(ROOT / f"data/processed/{f}.jsonl")
         if r["qid"] in FB}
need = {d for R in (FB, BA) for o in R.values() for s in o["slots"].values() for d in s["tries"][0]["docs"]}
docs = {}
with open(ROOT / "data/corpus/pooled.jsonl", encoding="utf8") as f:
    for i, line in enumerate(f):
        if str(i) in need:
            d = json.loads(line)
            docs[str(i)] = dict(title=d["title"], text=d["text"])


def gold_set(qid):
    r = qinfo[qid]
    g = {r["answer"], *r.get("aliases", [])}
    for p in pairs[qid]:
        if p["b_kind"] == "prev_answer":
            g |= set(p["b"]) if isinstance(p["b"], list) else {p["b"]}
    return {norm(x) for x in g if x and norm(x) not in ("yes", "no")}


def hit(v, G):
    v = norm(v or "")
    return bool(v) and v != "none" and any(v == g or (len(g) > 3 and g in v) or (len(v) > 3 and v in g) for g in G)


def ev_text(ds, cap=600):
    return "\n".join(f"[{i + 1}] {d['title']}: {d['text'][:cap]}" for i, d in enumerate(ds)) or "(none)"


def items(R, only_fb):
    for qid, o in R.items():
        G, qn = gold_set(qid), norm(qinfo[qid]["question"])
        for sid, s in o["slots"].items():
            if only_fb and not s.get("fb"):
                continue
            t0 = s["tries"][0]
            ds = [docs[d] for d in t0["docs"]]
            b = s["b"]
            ask = f"What is the {s['relation']} of {b}?" if b else f"Which entity is: {s['relation']}?"
            nb = norm(b or "")
            txt = norm(" ".join(d["title"] + " " + d["text"] for d in ds))
            shown = any(g in txt for g in G if g != nb and len(g) > 2)
            b_ok = (bool(b) and nb in qn) or hit(b, G)
            out = "NONE" if t0["value"] in (None, "NONE") else ("fill_ok" if hit(t0["value"], G) else "fill_wrong")
            yield dict(qid=qid, sid=sid, grp=o["grp"], prompt=LOOKUP.format(q=qinfo[qid]["question"], ev=ev_text(ds), ask=ask),
                       shown=shown, b_ok=b_ok, out=out, raw=t0["value"])


tok, model = load(adapter=str(ROOT / "runs/j2_filler_3b/adapter"))
t_none = tok('{"value": "NONE"}', add_special_tokens=False)["input_ids"]
t_val = tok('{"value": "Paris", "quote": "x"}', add_special_tokens=False)["input_ids"]
k = next(i for i, (a, b) in enumerate(zip(t_none, t_val)) if a != b)
NONE_TOK = t_none[k]
print("split at token", k, repr(tok.decode(t_none[:k])), "| NONE token", repr(tok.decode([NONE_TOK])), flush=True)


@torch.inference_mode()
def p_none(prompt):
    ids = chat_ids(tok, prompt) + t_none[:k]
    logits = model(torch.tensor([ids], device="cuda")).logits[0, -1].float()
    pr = torch.softmax(logits, -1)
    return pr[NONE_TOK].item()


def auroc(pos, neg):
    if not pos or not neg:
        return float("nan")
    pos, neg = np.array(pos), np.array(neg)
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


res = {}
for name, R, only in [("A_triggered", FB, True), ("B_all_first_tries", BA, False)]:
    rows = list(items(R, only))
    for i, r in enumerate(rows):
        r["p_none"] = p_none(r.pop("prompt"))
        if i % 100 == 0:
            print(name, i, len(rows), flush=True)
    res[name] = rows

out = {}
for name, rows in res.items():
    print(f"\n===== {name}  n={len(rows)}")
    cats = {
        "NONE, b ok, answer shown (missed)": [r for r in rows if r["out"] == "NONE" and r["b_ok"] and r["shown"]],
        "NONE, b ok, answer absent": [r for r in rows if r["out"] == "NONE" and r["b_ok"] and not r["shown"]],
        "NONE, b wrong": [r for r in rows if r["out"] == "NONE" and not r["b_ok"]],
        "filled, correct": [r for r in rows if r["out"] == "fill_ok"],
        "filled, wrong": [r for r in rows if r["out"] == "fill_wrong"],
    }
    st = {}
    for c, v in cats.items():
        if not v:
            continue
        p = np.array([r["p_none"] for r in v])
        st[c] = dict(n=len(v), mean=round(float(p.mean()), 3), median=round(float(np.median(p)), 3),
                     q25=round(float(np.quantile(p, .25)), 3), q75=round(float(np.quantile(p, .75)), 3),
                     frac_below_0_9=round(float((p < 0.9).mean()), 3), frac_below_0_99=round(float((p < 0.99).mean()), 3))
        print(f"  {c:36s} {st[c]}")
    miss = [r["p_none"] for r in cats["NONE, b ok, answer shown (missed)"]]
    absn = [r["p_none"] for r in cats["NONE, b ok, answer absent"] + cats["NONE, b wrong"]]
    a = auroc(absn, miss)  # higher p_none for truly absent = good
    print(f"  AUROC p(NONE): absent(+b wrong) vs missed = {a:.3f}")
    # recall of 'missed' when flagging the lowest-p_none fraction of NONE slots
    allnone = sorted(miss + absn)
    curve = []
    for th in [0.5, 0.8, 0.9, 0.95, 0.99, 0.999]:
        fl_m = sum(p < th for p in miss)
        fl_a = sum(p < th for p in absn)
        curve.append(dict(th=th, flagged=fl_m + fl_a, missed_caught=fl_m, missed_total=len(miss),
                          precision=round(fl_m / (fl_m + fl_a), 3) if fl_m + fl_a else None))
        print(f"   p<{th}: flagged {fl_m + fl_a:3d}/{len(allnone)}  missed caught {fl_m}/{len(miss)}"
              f"  precision {curve[-1]['precision']}")
    out[name] = dict(stats=st, auroc_absent_vs_missed=a, threshold_curve=curve)
    if name == "B_all_first_tries":
        fo = [r["p_none"] for r in cats["filled, correct"]]
        fw = [r["p_none"] for r in cats["filled, wrong"]]
        print(f"  AUROC p(NONE): filled wrong vs filled correct = {auroc(fw, fo):.3f}")
        out[name]["auroc_fill_wrong_vs_ok"] = auroc(fw, fo)

d = ROOT / "runs/c3c_none_prob"
d.mkdir(exist_ok=True)
json.dump(out, open(d / "summary.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
json.dump(res, open(d / "rows.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
