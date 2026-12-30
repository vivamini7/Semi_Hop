"""B1: IRCoT baseline (Trivedi et al. 2023, interleaving retrieval with chain-of-thought), re-implemented.

Same setting as E2g: E5 + pooled corpus (gold docs included -> optimistic upper bound), the E2e 250-question sample,
top-3 per retrieval, retrieval-call budget 12 = our method's step cap (initial question retrieval + up to 11
CoT-sentence retrievals). CoT model = the teacher (14B) by default, as the user asked; 7B is a variant.
Loop: retrieve(question) -> CoT model writes ONE next sentence over all docs so far -> retrieve(that sentence) -> ...
      stop when the sentence says "the answer is" or the budget is used.
Answer: 7B reader (E2g READ prompt) on all retrieved docs, plus a row answered by the 14B (as in E2g '*_final').
        The CoT's own "answer is" is also scored (row 'cot').
Cost (per question, all LLM calls incl. the reader): number of calls, generated tokens, prompt tokens, latency
        (Ollama total_duration; for cached calls the duration recorded at the original call).
Query log: every query with its step, source sentence and retrieved doc ids/titles -> per_question.json, for the
        later analyses (a) gold hop relation never queried, (b) distractor entity from earlier evidence in a query.
"""
import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.io import iter_jsonl, write_json  # noqa: E402
from c1.llm import Cache, chat  # noqa: E402
from c1.loop.pipeline import em_f1  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cot_model", default="qwen2.5:14b-instruct", help="teacher model (user decision); 7B = variant")
ap.add_argument("--reader", default="qwen2.5:7b-instruct")
ap.add_argument("--final", default="qwen2.5:14b-instruct")
ap.add_argument("--judge", default="qwen2.5:14b-instruct")
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--budget", type=int, default=12, help="max retrieval calls per question (= our step cap)")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out", default="")
ap.add_argument("--cache", default="data/labels/cache_ircot.jsonl", help="fresh file = re-time every call")
ap.add_argument("--big", action="store_true", help="~1,000-question sample (superset of the 250)")
args = ap.parse_args()
tag = args.cot_model.split(":")[1].split("-")[0]  # 7b / 14b
out = Path(args.out or ROOT / f"runs/b1_ircot_{tag}")
out.mkdir(parents=True, exist_ok=True)
cache = Cache(ROOT / args.cache)
CTX = dict(num_ctx=8192)

# ---------- sample (identical to E2e / E2g)
pairs = {r["qid"]: r["pairs"] for r in iter_jsonl(ROOT / "data/labels/gold_pairs.jsonl") if r["split"] == "eval"}
rng = random.Random(13)
sample, mq, tw = [], defaultdict(list), defaultdict(list)
for r in iter_jsonl(ROOT / "data/processed/musique_eval.jsonl"):
    if r["qid"] in pairs and all(p["valid"] for p in pairs[r["qid"]]):
        mq[f"musique_{r['type'][0]}hop"].append(r)
for r in iter_jsonl(ROOT / "data/processed/2wiki_eval.jsonl"):
    if r["qid"] in pairs and all(p["valid"] for p in pairs[r["qid"]]):
        tw[f"2wiki_{r['type']}"].append(r)
for grp, n in [(g, 50) for g in sorted(mq)] + [(g, 25) for g in sorted(tw)]:
    pool = (mq | tw)[grp]
    for r in rng.sample(pool, min(n, len(pool))):
        sample.append((grp, r))

if args.big:  # extend the 250 E2h questions (kept as is) to ~1,000: MuSiQue 175 per hop type, 2Wiki 125 per type
    rng2, have, cnt = random.Random(29), {r["qid"] for _, r in sample}, defaultdict(int)
    for grp, _ in sample:
        cnt[grp] += 1
    for grp in sorted(mq) + sorted(tw):
        rest = [r for r in (mq | tw)[grp] if r["qid"] not in have]
        need = (175 if grp.startswith("musique") else 125) - cnt[grp]
        for r in rng2.sample(rest, max(0, min(need, len(rest)))):
            sample.append((grp, r))
if args.limit:
    sample = sample[::max(1, len(sample) // args.limit)][:args.limit]
gold_docs = {r["qid"]: r["hop_gold"] for r in iter_jsonl(ROOT / "data/labels/gold_chunks.jsonl")}
print("sample", len(sample), flush=True)


def llm(kind, model, prompt, cost, json_mode=False, num_predict=64):
    """Cached call; appends (kind, model, gen tokens, prompt tokens, seconds) to cost."""
    k = cache.key(kind, model, prompt, num_predict)
    o = cache.get(k)
    if o is None:
        r = chat(model, [dict(role="user", content=prompt)], json_mode=json_mode, num_predict=num_predict, options=CTX)
        o = dict(content=r["message"]["content"], gen=r.get("eval_count", 0), prompt=r.get("prompt_eval_count", 0),
                 sec=r.get("total_duration", 0) / 1e9 - r.get("load_duration", 0) / 1e9,
                 load=r.get("load_duration", 0) / 1e9)  # model swap time kept apart, as in e2g
        cache.put(k, o)
    cost.append(dict(kind=kind, model=model, gen=o["gen"], prompt=o["prompt"], sec=o["sec"], load=o.get("load", 0)))
    return o["content"]


def paras(docs, cap=600):
    return "\n\n".join(f"Wikipedia Title: {d['title']}\n{d['text'][:cap]}" for d in docs)


DEMOS = [
    (["Jaws (film)", "Jaws is a 1975 American thriller film directed by Steven Spielberg."],
     ["Steven Spielberg", "Steven Allan Spielberg (born December 18, 1946) is an American filmmaker."],
     "When was the director of the film Jaws born?",
     "Jaws was directed by Steven Spielberg. Steven Spielberg was born on December 18, 1946. "
     "So the answer is: December 18, 1946."),
    (["Titanic (1997 film)", "Titanic is a 1997 American epic romance and disaster film."],
     ["Avatar (2009 film)", "Avatar is a 2009 epic science fiction film."],
     "Which film came out first, Avatar or Titanic?",
     "Titanic was released in 1997. Avatar was released in 2009. So the answer is: Titanic."),
]
COT_HEAD = ("Answer the question by reasoning step by step over the Wikipedia paragraphs. Each step is one short "
            "sentence stating one fact about a specific entity (it is used as the next search query). "
            "Do not describe your plan and do not say that the paragraphs lack information: if the next fact you "
            "need is not in the paragraphs, state it as your best guess. When you know the final answer, write "
            "\"So the answer is: <answer>.\"\n\n")
COT_DEMO = "".join(f"Wikipedia Title: {a[0]}\n{a[1]}\n\nWikipedia Title: {b[0]}\n{b[1]}\n\nQ: {q}\nA: {c}\n\n\n"
                   for a, b, q, c in DEMOS)
COT = COT_HEAD + COT_DEMO + "{paras}\n\nQ: {q}\nA: {cot}"
READ = ("Answer the question using the evidence. Reply with a short answer span only "
        "(a name, date, number or short phrase), no explanation.\n\nEvidence:\n{ev}\n{facts}\nQuestion: {q}\nAnswer:")
JUDGE = ("Question: {q}\nGold answer: {g}\nPredicted answer: {p}\n"
         "Does the predicted answer mean the same as the gold answer for this question "
         "(minor wording, abbreviations or extra precision are fine; a different entity, date or number is not)? "
         "Output JSON {{\"correct\": true}} or {{\"correct\": false}}.")
READ_FINAL = ("Answer the question using the evidence and the facts. Reply with a short answer span only "
              "(a name, date, number or short phrase), no explanation. If the evidence is incomplete, still give "
              "your best guess; never reply that the information is missing.\n\nEvidence:\n{ev}\n{facts}\nQuestion: {q}\nAnswer:")
REFUSE_RE = re.compile(r"(not (provided|mentioned|available|specified|given)|does not (mention|contain|include|specify|provide|state)|no information|cannot be (answered|determined))", re.I)
ANS_RE = re.compile(r"answer is:?\s*(.+)", re.I)


def ev_text(docs, cap=600):
    return "\n".join(f"[{i + 1}] {d['title']}: {d['text'][:cap]}" for i, d in enumerate(docs)) or "(none)"


def first_sentence(t):
    t = t.strip().split("\n")[0].strip()
    if ANS_RE.search(t):
        return t
    m = re.match(r"(.+?[.!?])(\s|$)", t)
    return (m.group(1) if m else t).strip()


def read(q, docs, model, cost):
    o = llm("read", model, (READ_FINAL if model == args.final else READ).format(ev=ev_text(docs[:15]), facts="", q=q), cost, num_predict=32).strip()
    return o.splitlines()[0].strip() if o else ""


from c1.retrieval.client import Retriever  # noqa: E402
ret = Retriever()

# ---------- phase 1: IRCoT loop (CoT model only)
res = {}
t0 = time.time()
for n, (grp, rec) in enumerate(sample):
    q, cost = rec["question"], []
    docs = ret.search([q], args.k)[0]
    E = [{k: d[k] for k in ("id", "title", "text")} for d in docs]
    queries = [dict(step=0, query=q, source="question", docs=[d["id"] for d in E], titles=[d["title"] for d in E])]
    cot, cot_ans, n_refuse = [], "", 0
    while True:
        prompt = COT.format(paras=paras(E), q=q, cot=" ".join(cot))
        s = first_sentence(llm("cot", args.cot_model, prompt, cost, num_predict=64))
        if REFUSE_RE.search(s):  # one retry: a "the paragraphs lack it" sentence is useless as a query
            n_refuse += 1
            s = first_sentence(llm("cot", args.cot_model, prompt + "\n(Write the next sentence as a concrete fact "
                                   "about a named entity, as a best guess if the paragraphs do not state it.)\nA: "
                                   + " ".join(cot), cost, num_predict=64))
        if not s:
            break
        cot.append(s)
        m = ANS_RE.search(s)
        if m:
            cot_ans = m.group(1).strip().rstrip(".").strip()
            break
        if len(queries) >= args.budget:
            break
        seen = [d["id"] for d in E]
        new = [{k: d[k] for k in ("id", "title", "text")} for d in ret.search([s], args.k, exclude=[seen])[0]]
        E += new
        queries.append(dict(step=len(queries), query=s, source="cot", docs=[d["id"] for d in new],
                            titles=[d["title"] for d in new]))
    res[rec["qid"]] = dict(grp=grp, question=q, cot=cot, cot_answer=cot_ans, n_refuse_retry=n_refuse, queries=queries,
                           docs=[d["id"] for d in E], calls=len(queries), _E=E, cost=cost)
    if (n + 1) % 25 == 0:
        print(f"{n + 1}/{len(sample)} {time.time() - t0:.0f}s", flush=True)
t_run = time.time() - t0
del ret
import torch  # noqa: E402
torch.cuda.empty_cache()

# ---------- phase 2: readers (7B, then 14B) -> phase 3: judge (14B)
for x in res.values():
    x["answer_reader"] = read(x["question"], x["_E"], args.reader, x["cost"])
cost_final = {}
for qid, x in res.items():
    c = []
    x["answer_final"] = read(x["question"], x["_E"], args.final, c)
    cost_final[qid] = c
    del x["_E"]
print("read done", flush=True)

recs = {rec["qid"]: rec for _, rec in sample}
cond_answer = dict(cot="cot_answer", reader="answer_reader", final="answer_final")
scores = defaultdict(dict)
for qid, x in res.items():
    rec = recs[qid]
    golds = [rec["answer"]] + list(rec.get("aliases") or [])
    gd = set(gold_docs.get(qid, []))
    x["gold_doc_recall"] = len(gd & set(x["docs"])) / max(len(gd), 1)
    for cond, key in cond_answer.items():
        p = x[key]
        em, f1 = em_f1(p, golds)
        if em == 1:
            jc = True
        elif not p:
            jc = False
        else:
            j = llm("judge", args.judge, JUDGE.format(q=rec["question"], g=" / ".join(golds), p=p), [],
                    json_mode=True, num_predict=12)
            try:
                jc = bool(json.loads(j).get("correct"))
            except Exception:
                jc = False
        scores[cond][qid] = dict(em=em, f1=f1, judge=jc)
    x["scores"] = {c: scores[c][qid] for c in cond_answer}


def cost_of(qid, cond):
    c = list(res[qid]["cost"])
    if cond == "cot":
        c = [z for z in c if z["kind"] == "cot"]
    elif cond == "final":
        c = [z for z in c if z["kind"] == "cot"] + cost_final[qid]
    return dict(llm_calls=len(c), gen_tokens=sum(z["gen"] for z in c), prompt_tokens=sum(z["prompt"] for z in c),
                sec=sum(z["sec"] for z in c),
                big_calls=sum(1 for z in c if "14b" in z["model"] or "32b" in z["model"]))


def agg(qids, cond):
    n = len(qids)
    if not n:
        return None
    s = [scores[cond][q] for q in qids]
    cs = [cost_of(q, cond) for q in qids]
    return dict(n=n, em=round(sum(z["em"] for z in s) / n, 4), f1=round(sum(z["f1"] for z in s) / n, 4),
                judge=round(sum(z["judge"] for z in s) / n, 4),
                retrieval_calls=round(sum(res[q]["calls"] for q in qids) / n, 2),
                gold_doc_recall=round(sum(res[q]["gold_doc_recall"] for q in qids) / n, 4),
                **{k: round(sum(c[k] for c in cs) / n, 2) for k in cs[0]})


groups = ["all", "musique", "2wiki"] + sorted({g for g, _ in sample})
summary = dict(setting="pooled corpus (gold docs included): optimistic upper bound", cot_model=args.cot_model,
               reader=args.reader, final=args.final, judge=args.judge, k=args.k, budget=args.budget,
               run_seconds=round(t_run), results={}, refuse_retry_per_q=round(sum(x["n_refuse_retry"] for x in res.values()) / len(res), 3), cot_answered=round(sum(bool(x["cot_answer"]) for x in res.values()) / len(res), 4),
               note="cost = all LLM calls of the row (CoT steps + its reader); judge calls excluded; "
                    "sec = Ollama total_duration (cached calls: recorded at the original call)")
for cond in cond_answer:
    summary["results"][cond] = {g: agg([q for q, x in res.items() if g == "all" or x["grp"] == g
                                        or x["grp"].startswith(g + "_")], cond) for g in groups}
write_json(out / "summary.json", summary)
write_json(out / "per_question.json", res, indent=None)
print(json.dumps(summary["results"], indent=1, ensure_ascii=False)[:3000])
