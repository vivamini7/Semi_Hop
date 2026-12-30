"""C3d: why does 14B feedback (T1, all actions) not raise accuracy?  Follows each intervention to the end.

Stages checked (runs/c3_fb_t1 vs runs/e2g_filler_3b_trained):
  1 input   : was the gold hop answer visible to the 14B (docs are cut at 600 chars in the DIAG prompt)?
  2 choice  : action vs situation
  3 execute : query -> did new docs contain the answer, did 3B fill it, was it correct;
              fill -> correct?; replan -> did the new plan reuse the same lookup / reach the end?
  4 downstream: after a 'recovered' slot, did the question reach plan_exhausted, and was the final answer right?
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.io import iter_jsonl, norm  # noqa: E402

FB = json.load(open(ROOT / "runs/c3_fb_t1/per_question.json", encoding="utf8"))
BA = json.load(open(ROOT / "runs/e2g_filler_3b_trained/per_question.json", encoding="utf8"))
fo, ff, bo, bf = FB["ours"], FB["ours_final"], BA["ours"], BA["ours_final"]
pairs = {r["qid"]: r["pairs"] for r in iter_jsonl(ROOT / "data/labels/gold_pairs.jsonl")}
qi = {r["qid"]: r for f in ["musique_eval", "2wiki_eval"] for r in iter_jsonl(ROOT / f"data/processed/{f}.jsonl") if r["qid"] in fo}
need = {d for o in fo.values() for s in o["slots"].values() for t in s["tries"] for d in t["docs"]}
docs = {}
with open(ROOT / "data/corpus/pooled.jsonl", encoding="utf8") as f:
    for i, line in enumerate(f):
        if str(i) in need:
            d = json.loads(line)
            docs[str(i)] = (d["title"], d["text"])


def G(q):
    r = qi[q]
    g = {r["answer"], *r.get("aliases", [])}
    for p in pairs[q]:
        if p["b_kind"] == "prev_answer":
            g |= set(p["b"]) if isinstance(p["b"], list) else {p["b"]}
    return {norm(x) for x in g if x and norm(x) not in ("yes", "no")}


def hit(v, g):
    v = norm(v or "")
    return bool(v) and v != "none" and any(v == x or (len(x) > 3 and x in v) or (len(v) > 3 and v in x) for x in g)


def shown(ids, g, b, cap=None):
    nb = norm(b or "")
    t = norm(" ".join(docs[d][0] + " " + (docs[d][1][:cap] if cap else docs[d][1]) for d in ids))
    return any(x in t for x in g if x != nb and len(x) > 2)


P = lambda a, b: f"{a}/{b} ({a / b:.0%})" if b else "0/0"
rows = []
for q, o in fo.items():
    g, qn = G(q), norm(qi[q]["question"])
    for sid, s in o["slots"].items():
        fb = s.get("fb")
        if not fb:
            continue
        t0 = s["tries"][0]
        b = s["b"]
        r = dict(q=q, sid=sid, a=fb["action"], ok=fb["ok"],
                 b_ok=(bool(b) and norm(b) in qn) or hit(b, g),
                 full=shown(t0["docs"], g, b), vis=shown(t0["docs"], g, b, cap=600))
        r["sit"] = "upstream wrong" if not r["b_ok"] else ("answer in docs" if r["full"] else "answer not retrieved")
        if fb["action"] == "query":
            new = [d for t in s["tries"] if t.get("fb_query") for d in t["docs"]]
            r["new_has"] = shown(new, g, b) if new else False
            r["same"] = norm(fb.get("target") or "") == norm(b or "") and norm(fb.get("relation") or "") == norm(s["relation"] or "")
            r["contam"] = len((fb.get("target") or "").split()) >= 5 or "#" in (fb.get("target") or "")
            r["correct"] = fb["ok"] and hit(s["value"], g)
        if fb["action"] == "fill":
            r["correct"] = fb["ok"] and hit(s["value"], g)
        if fb["action"] == "replan":
            ns = fb.get("new_slots") or []
            r["n_new"] = len(ns)
            r["repeat_same"] = any(norm(x.get("target") or "") == norm(b or "") and norm(x.get("relation") or "") == norm(s["relation"] or "") for x in ns)
            r["repeat_target"] = any(norm(x.get("target") or "") == norm(b or "") for x in ns)
        r["q_stop"] = o["stop"]
        r["q_final_ok"] = bool(ff[q]["judge"])
        r["base_final_ok"] = bool(bf[q]["judge"])
        rows.append(r)

n = len(rows)
print(f"interventions {n}\n")
print("== 1. input: was the answer visible to the 14B? (docs cut at 600 chars)")
full = [r for r in rows if r["full"]]
print("  answer string anywhere in the 3 docs:", P(len(full), n))
print("  ... and inside the 600-char cut     :", P(sum(r["vis"] for r in full), len(full)))

print("\n== 2. choice: action by situation")
for sit in ["answer in docs", "upstream wrong", "answer not retrieved"]:
    v = [r for r in rows if r["sit"] == sit]
    print(f"  {sit:22s} n={len(v):3d}", dict(Counter(r["a"] for r in v)))
v = [r for r in rows if r["sit"] == "answer in docs" and r["vis"]]
print("  answer in docs AND visible to 14B:", len(v), dict(Counter(r["a"] for r in v)))

print("\n== 3. execution")
qy = [r for r in rows if r["a"] == "query"]
print(f"  query n={len(qy)}: identical query {P(sum(r['same'] for r in qy), len(qy))},"
      f" long/description target {P(sum(r['contam'] for r in qy), len(qy))}")
print(f"    new docs contain answer {P(sum(r['new_has'] for r in qy), len(qy))};"
      f" of those 3B filled {P(sum(r['ok'] for r in qy if r['new_has']), sum(r['new_has'] for r in qy))},"
      f" correct {sum(r['correct'] for r in qy if r['new_has'])}")
print(f"    new docs without answer: 3B filled anyway {sum(r['ok'] for r in qy if not r['new_has'])}"
      f" (correct {sum(r['correct'] for r in qy if not r['new_has'])})")
fl = [r for r in rows if r["a"] == "fill"]
print(f"  fill n={len(fl)}: accepted {sum(r['ok'] for r in fl)}, gold-correct {sum(r['correct'] for r in fl)}"
      f"  | by situation {dict(Counter((r['sit'], r['correct']) for r in fl))}")
rp = [r for r in rows if r["a"] == "replan"]
print(f"  replan n={len(rp)}: applied {sum(r['ok'] for r in rp)}, new plan repeats the stuck lookup "
      f"{P(sum(r['repeat_same'] for r in rp if r['ok']), sum(r['ok'] for r in rp))}, keeps the stuck target "
      f"{P(sum(r['repeat_target'] for r in rp if r['ok']), sum(r['ok'] for r in rp))}")
print(f"    replan by situation: {dict(Counter(r['sit'] for r in rp))}")

print("\n== 4. downstream: questions with >=1 recovered slot")
qs = {}
for r in rows:
    qs.setdefault(r["q"], []).append(r)
rec = {q: v for q, v in qs.items() if any(x["ok"] for x in v)}
norec = {q: v for q, v in qs.items() if not any(x["ok"] for x in v)}
for name, S in [("recovered >=1", rec), ("none recovered", norec)]:
    stop = Counter(fo[q]["stop"] for q in S)
    fin = sum(ff[q]["judge"] for q in S)
    base = sum(bf[q]["judge"] for q in S)
    print(f"  {name:15s} q={len(S):3d} stop={dict(stop)} final ok {fin} (no-feedback run {base})")
# recovered and reached the end
reach = [q for q in rec if fo[q]["stop"] == "plan_exhausted"]
print(f"  recovered & plan_exhausted: {len(reach)}; final ok {sum(ff[q]['judge'] for q in reach)};"
      f" all recovered values gold-correct in {sum(all(x.get('correct', x['ok']) for x in qs[q] if x['ok']) for q in reach)}")
json.dump(rows, open(ROOT / "runs/c3_fb_t1/why_rows.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
