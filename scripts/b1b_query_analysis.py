"""B1b: query-log analysis of IRCoT-14B vs ours (same 250 questions, E2h logs).

(b) requirement forgetting: a "bridge hop" is a gold hop whose subject b is NOT named in the question (its b is an
    earlier hop's answer). It counts as queried if some generated query (IRCoT: CoT sentences, step >= 1; ours: the
    slot queries "b relation") contains b (normalized substring) and a 7B judge says the query asks about, or states,
    that hop's relation of b. Also a string-only upper bound (b appears at all).
    Reported: share of bridge hops never queried; share of questions answered with >= 1 bridge hop never queried,
    and their accuracy.
(a) query contamination: an entity from earlier evidence = the title (parenthetical removed) of a doc retrieved at an
    earlier step that is not a gold doc of the question, not named in the question, and not a gold hop subject/answer.
    A query is contaminated if it contains such a title. Reported: contaminated-query share, and for contaminated vs
    clean queries the share that retrieve a new gold doc.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.io import iter_jsonl, norm, write_json  # noqa: E402
from c1.llm import Cache, chat  # noqa: E402

JUDGE_MODEL = "qwen2.5:7b-instruct"
cache = Cache(ROOT / "data/labels/cache_query_analysis.jsonl")
out = ROOT / "runs/b1b_query_analysis"
out.mkdir(parents=True, exist_ok=True)

ir = json.load(open(ROOT / "runs/b1_ircot_14b/per_question.json", encoding="utf8"))
ours = json.load(open(ROOT / "runs/e2g_filler_3b_trained/per_question.json", encoding="utf8"))
ours_ans, ours = ours["ours_final"], ours["ours"]
pairs = {r["qid"]: r["pairs"] for r in iter_jsonl(ROOT / "data/labels/gold_pairs.jsonl") if r["split"] == "eval"}
recs = {}
for ds in ("musique", "2wiki"):
    for r in iter_jsonl(ROOT / f"data/processed/{ds}_eval.jsonl"):
        if r["qid"] in ir:
            recs[r["qid"]] = r
gold_docs = {r["qid"]: set(r["hop_gold"]) for r in iter_jsonl(ROOT / "data/labels/gold_chunks.jsonl") if r["qid"] in ir}

from c1.retrieval.client import Retriever  # noqa: E402  (titles of our retrieved docs)
ret = Retriever()


def title_of(i):
    return ret.doc(int(i))["title"]


def core(t):
    return norm(re.sub(r"\(.*?\)", "", t))


def judge(query, b, r):
    p = (f"Search query: {query}\n\nDoes this query ask about, or state, the \"{r}\" of \"{b}\"? "
         "Answer JSON {\"yes\": true} or {\"yes\": false}.")
    k = cache.key("qa_judge", JUDGE_MODEL, p)
    o = cache.get(k)
    if o is None:
        o = chat(JUDGE_MODEL, [dict(role="user", content=p)], json_mode=True, num_predict=12)["message"]["content"]
        cache.put(k, o)
    try:
        return bool(json.loads(o).get("yes"))
    except Exception:
        return False


def hops_of(qid):
    rec = recs[qid]
    hs = []
    for h, p in zip(rec["hops"], pairs[qid]):
        b = " ".join(p["b"]) if isinstance(p["b"], list) else (p["b"] or "")
        hs.append(dict(b=b, r=p["r"] or "", answer=h.get("answer") or "",
                       bridge=bool(norm(b)) and norm(b) not in norm(rec["question"])))
    return hs


def ircot_queries(x):
    """(step, query text, retrieved doc ids, titles) for generated queries (step >= 1), plus step-0 docs."""
    return [(z["step"], z["query"], z["docs"], z["titles"]) for z in x["queries"]]


def ours_queries(o, q):
    qs, step = [], 0
    for sid in o["order"]:
        s = o["slots"][str(sid)]
        for t, tr in enumerate(s["tries"]):
            step += 1
            text = f"{s['b']} {s['relation']}".strip() if t < 2 else f"{q} {s['b']} {s['relation']}".strip()
            qs.append((step, text, tr["docs"], [title_of(i) for i in tr["docs"]]))
    return qs


def analyse(qid, queries, q, gen_from):
    hs = hops_of(qid)
    gd = gold_docs.get(qid, set())
    protect = {norm(q)} | {norm(h["b"]) for h in hs} | {norm(h["answer"]) for h in hs}
    gen = [z for z in queries if z[0] >= gen_from]
    # (b) bridge hops queried?
    hop_res = []
    for h in hs:
        if not h["bridge"]:
            continue
        nb = norm(h["b"])
        toks = nb.split()
        def named(t):  # full name, or the last word (surname / head noun) if it is >= 4 chars
            t = norm(t)
            return bool(nb) and (nb in t or (len(toks) >= 2 and len(toks[-1]) >= 4 and toks[-1] in t.split()))
        cand = [z for z in gen if named(z[1])]
        hop_res.append(dict(string=bool(cand), judged=any(judge(z[1], h["b"], h["r"]) for z in cand)))
    # (a) contamination
    seen_bad, seen_ids, qres = [], set(), []
    for step, text, docs, titles in queries:
        if step >= gen_from:
            nt = norm(text)
            bad = [t for t in seen_bad if t and len(t) >= 4 and t in nt
                   and t not in norm(q) and not any(t in p or p in t for p in protect if p)]
            new_gold = bool(set(docs) & gd - seen_ids)
            qres.append(dict(contaminated=bool(bad), new_gold=new_gold, ents=bad[:3]))
        for d, t in zip(docs, titles):
            if d not in gd:
                c = core(t)
                if c not in seen_bad:
                    seen_bad.append(c)
            seen_ids.add(d)
    return hop_res, qres


res = {}
for name, src, gen_from in (("ircot14", ir, 1), ("ours", ours, 1)):
    hop_all, q_all, qlevel = [], [], []
    for qid in ir:
        if qid not in pairs or len(pairs[qid]) != len(recs[qid]["hops"]):
            continue
        q = recs[qid]["question"]
        queries = ircot_queries(src[qid]) if name == "ircot14" else ours_queries(src[qid], q)
        hop_res, qres = analyse(qid, queries, q, gen_from)
        hop_all += hop_res
        q_all += qres
        correct = ir[qid]["scores"]["final"]["judge"] if name == "ircot14" else ours_ans[qid]["judge"]
        if name == "ircot14":
            x = src[qid]
            end = "answered_itself" if x["cot_answer"] and x["calls"] < 12 else "budget_or_no_answer"
        else:
            end = src[qid]["stop"]
        if hop_res:
            qlevel.append(dict(missed=any(not h["judged"] for h in hop_res), correct=correct, end=end))
    nh, nq = len(hop_all), len(q_all)
    c = [z for z in q_all if z["contaminated"]]
    cl = [z for z in q_all if not z["contaminated"]]
    missed_q = [z for z in qlevel if z["missed"]]
    res[name] = dict(
        n_bridge_hops=nh,
        bridge_hop_never_queried=round(sum(not h["judged"] for h in hop_all) / max(1, nh), 4),
        bridge_hop_never_named=round(sum(not h["string"] for h in hop_all) / max(1, nh), 4),
        n_questions_with_bridge=len(qlevel),
        questions_answered_with_missed_hop=round(len(missed_q) / max(1, len(qlevel)), 4),
        acc_when_hop_missed=round(sum(z["correct"] for z in missed_q) / max(1, len(missed_q)), 4),
        acc_when_all_queried=round(sum(z["correct"] for z in qlevel if not z["missed"]) / max(1, len(qlevel) - len(missed_q)), 4),
        missed_by_end=dict(Counter(z["end"] for z in missed_q)),
        all_by_end=dict(Counter(z["end"] for z in qlevel)),
        n_generated_queries=nq,
        contaminated_query_share=round(len(c) / max(1, nq), 4),
        new_gold_rate_contaminated=round(sum(z["new_gold"] for z in c) / max(1, len(c)), 4),
        new_gold_rate_clean=round(sum(z["new_gold"] for z in cl) / max(1, len(cl)), 4),
        examples=[z["ents"] for z in c[:15]])
# IRCoT CoT sentences containing CJK characters
cjk = re.compile(r"[一-鿿]")
res["ircot14"]["cot_with_chinese_share"] = round(
    sum(any(cjk.search(s) for s in x["cot"]) for x in ir.values()) / len(ir), 4)
write_json(out / "summary.json", res)
print(json.dumps(res, indent=1, ensure_ascii=False))
