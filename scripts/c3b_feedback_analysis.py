"""C3b: when does T1 feedback fire, what does the 14B do, and does it help (vs. the no-feedback run).

Reads runs/c3_fb_<tag>/per_question.json and runs/e2g_filler_3b_trained/per_question.json (same plans, same slot ids).
Gold hop answers G = gold-pair targets that are earlier answers + final answer/aliases (yes/no dropped).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.io import iter_jsonl, norm  # noqa: E402

tag = sys.argv[1] if len(sys.argv) > 1 else "t1"
FB = json.load(open(ROOT / f"runs/c3_fb_{tag}/per_question.json", encoding="utf8"))
BASE = json.load(open(ROOT / "runs/e2g_filler_3b_trained/per_question.json", encoding="utf8"))
fb_o, fb_f = FB["ours"], FB.get("ours_final", {})
ba_o, ba_f = BASE["ours"], BASE.get("ours_final", {})

pairs = {r["qid"]: r["pairs"] for r in iter_jsonl(ROOT / "data/labels/gold_pairs.jsonl")}
qinfo = {}
for f in ["musique_eval", "2wiki_eval"]:
    for r in iter_jsonl(ROOT / f"data/processed/{f}.jsonl"):
        if r["qid"] in fb_o:
            qinfo[r["qid"]] = r
docs = {}
need = {d for o in list(fb_o.values()) + list(ba_o.values()) for s in o["slots"].values() for t in s["tries"] for d in t["docs"]}
with open(ROOT / "data/corpus/pooled.jsonl", encoding="utf8") as f:
    for i, line in enumerate(f):
        if str(i) in need:
            d = json.loads(line)
            docs[str(i)] = norm(d["title"] + " " + d["text"])


def gold_set(qid):
    r = qinfo[qid]
    g = {r["answer"], *r.get("aliases", [])}
    for p in pairs[qid]:
        if p["b_kind"] == "prev_answer":
            g |= set(p["b"]) if isinstance(p["b"], list) else {p["b"]}
    return {norm(x) for x in g if x and norm(x) not in ("yes", "no")}


def hit(val, G):
    v = norm(val or "")
    return bool(v) and any(v == g or (len(g) > 3 and g in v) or (len(v) > 3 and v in g) for g in G)


def present(dids, G, b):
    nb = norm(b or "")
    txt = " ".join(docs.get(d, "") for d in dids)
    return any(g in txt for g in G if g != nb and len(g) > 2)


def judge(rows, q):
    x = rows.get(q, {})
    return bool(x.get("judge"))


rec = []
for qid, o in fb_o.items():
    G = gold_set(qid)
    qtext = norm(qinfo[qid]["question"])
    for sid, s in o["slots"].items():
        fb = s.get("fb")
        if not fb:
            continue
        b0 = ba_o[qid]["slots"].get(sid)
        t0 = s["tries"][0]
        r = dict(qid=qid, grp=o["grp"], sid=sid, pos=list(map(str, o["order"])).index(sid) if sid in map(str, o["order"]) else -1,
                 action=fb["action"], ok=fb["ok"], b=s["b"], rel=s["relation"])
        r["b_from_q"] = bool(s["b"]) and norm(s["b"]) in qtext
        r["b_ok"] = r["b_from_q"] or hit(s["b"], G)
        r["ans_in_docs"] = present(t0["docs"], G, s["b"])
        r["base_filled"] = bool(b0 and b0["value"])
        r["base_try"] = next((i for i, t in enumerate(b0["tries"]) if t["value"] not in (None, "NONE") and t.get("quote_ok")), None) if b0 else None
        r["base_correct"] = bool(b0 and hit(b0["value"], G))
        r["fb_value_correct"] = fb["ok"] and hit(s["value"], G) if fb["action"] != "replan" else None
        if fb["action"] == "query":
            r["same_target"] = norm(fb.get("target") or "") == norm(s["b"] or "")
            r["same_rel"] = norm(fb.get("relation") or "") == norm(s["relation"] or "")
            r["new_target"], r["new_rel"] = fb.get("target"), fb.get("relation")
        if fb["action"] == "fill":
            r["fill_value"] = s["value"]
        rec.append(r)

n = len(rec)
print(f"== {tag}: {n} interventions in {len({r['qid'] for r in rec})} questions")
C = Counter


def tab(title, key, rows=rec):
    print(f"\n-- {title}")
    by = defaultdict(list)
    for r in rows:
        by[key(r)].append(r)
    for k, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
        a = C(x["action"] for x in v)
        print(f"  {str(k):38s} n={len(v):3d}  actions={dict(a)}  ok={sum(x['ok'] for x in v)/len(v):.2f}"
              f"  base_filled={sum(x['base_filled'] for x in v)/len(v):.2f}")


tab("slot position in plan (0 = first)", lambda r: min(r["pos"], 2))
tab("target b correct? (from question / gold hop answer)", lambda r: ("b ok" if r["b_ok"] else "b WRONG"))
tab("gold answer string in first-try docs", lambda r: ("answer shown" if r["ans_in_docs"] else "answer not shown"))
tab("situation", lambda r: ("b WRONG (upstream error)" if not r["b_ok"] else
                             "b ok, answer shown (3B missed)" if r["ans_in_docs"] else "b ok, answer not shown (retrieval miss)"))
tab("group", lambda r: r["grp"])

print("\n-- what the no-feedback run did with the same slot")
print("  ", C(("filled@try%d" % (r["base_try"] + 1)) if r["base_try"] is not None else "never filled" for r in rec))
print("   correct value in no-feedback run:", sum(r["base_correct"] for r in rec))

print("\n-- action x situation (ok rate)")
for a in ["fill", "query", "replan", "none"]:
    v = [r for r in rec if r["action"] == a]
    if not v:
        continue
    sit = C("b WRONG" if not r["b_ok"] else "shown" if r["ans_in_docs"] else "not shown" for r in v)
    print(f"  {a:7s} n={len(v):3d} ok={sum(r['ok'] for r in v)/len(v):.2f}  situations={dict(sit)}")
    if a == "fill":
        print(f"          fill value correct (gold) {sum(bool(r['fb_value_correct']) for r in v)}/{len(v)}")
    if a == "query":
        print(f"          same target {sum(r['same_target'] for r in v)}, same relation {sum(r['same_rel'] for r in v)},"
              f" both same {sum(r['same_target'] and r['same_rel'] for r in v)}; ok&correct {sum(bool(r['fb_value_correct']) for r in v)}")

# question-level effect
qs = sorted(fb_o)
flip = C()
by_act = defaultdict(Counter)
for q in qs:
    a, b = judge(ba_f, q), judge(fb_f, q)
    k = "same" if a == b else ("gain" if b else "loss")
    flip[k] += 1
    acts = "+".join(sorted({x["action"] for x in fb_o[q].get("feedback", [])})) or "(no feedback)"
    by_act[acts][k] += 1
print("\n-- question-level vs no-feedback (final 14B, judge):", dict(flip))
for k, v in sorted(by_act.items(), key=lambda kv: -sum(kv[1].values())):
    print(f"  {k:24s} {dict(v)}")

# examples
print("\n-- examples: query")
for r in [r for r in rec if r["action"] == "query"][:12]:
    print(f"  [{r['grp']}] ({r['rel']} | {r['b']}) -> ({r['new_rel']} | {r['new_target']}) ok={r['ok']} shown={r['ans_in_docs']} b_ok={r['b_ok']}")
print("\n-- examples: fill")
for r in [r for r in rec if r["action"] == "fill"][:8]:
    print(f"  [{r['grp']}] ({r['rel']} | {r['b']}) -> {r['fill_value']!r} ok={r['ok']} correct={r['fb_value_correct']}")
json.dump(rec, open(ROOT / f"runs/c3_fb_{tag}/fb_analysis.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
