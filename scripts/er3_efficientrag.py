"""ER3: EfficientRAG inference on the E2h 250 questions (same sample, E5 retriever, pooled corpus, 14B final + 14B judge).

Loop (Zhuang et al. 2024, Fig. 3): frontier = [question]
  for each query: retrieve top-k (excluding seen docs); Labeler&Tagger on (query, chunk)
     <Continue>  -> chunk joins the candidate pool; Filter("Q: question Info: useful words") -> next query
     <Terminate> -> branch stops
  stop when no <Continue> chunk, max_iter reached, or the retrieval-call cap (12, same as ours) is hit
Final: the 14B reads the candidate pool (READ_FINAL prompt shared with E2g; if the pool is empty, the first top-k).
"""
import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from c1.io import iter_jsonl, write_json  # noqa: E402
from c1.llm import Cache, chat  # noqa: E402
from c1.loop.pipeline import em_f1  # noqa: E402
from er2_train import ERModel  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--max_iter", type=int, default=4)
ap.add_argument("--cap", type=int, default=12)
ap.add_argument("--final", default="qwen2.5:14b-instruct")
ap.add_argument("--judge", default="qwen2.5:14b-instruct")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out", default=str(ROOT / "runs/er3_efficientrag"))
ap.add_argument("--cache", default="data/labels/cache_er.jsonl", help="fresh file = re-time every call")
ap.add_argument("--big", action="store_true", help="~1,000-question sample (superset of the 250)")
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
cache = Cache(ROOT / args.cache)
CTX = dict(num_ctx=8192)

# ---------- same sample as E2g/E2h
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

from c1.retrieval.client import Retriever  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

ret = Retriever()
W = re.compile(r"\w+|[^\w\s]")


def words(t):
    return W.findall(t or "")


def load(which):
    tok = AutoTokenizer.from_pretrained(ROOT / f"runs/er2_{which}")
    m = ERModel("microsoft/deberta-v3-base")
    m.load_state_dict(torch.load(ROOT / f"runs/er2_{which}/model.pt", map_location="cpu"))
    return tok, m.cuda().eval().half()


ltok, lab = load("labeler")
ftok, fil = load("filter")


@torch.inference_mode()
def labeler(query, chunk_words):
    e = ltok(words(query), chunk_words, is_split_into_words=True, truncation="only_second", max_length=384,
             return_tensors="pt")
    lt, lc = lab(e["input_ids"].cuda(), e["attention_mask"].cuda())
    p = lt[0].argmax(-1).tolist()
    keep = sorted({w for w, s, pi in zip(e.word_ids(), e.sequence_ids(), p) if s == 1 and w is not None and pi == 1})
    return lc[0].argmax(-1).item() == 1, [chunk_words[w] for w in keep]


@torch.inference_mode()
def filt(question, info_words):
    ws = ["Q", ":"] + words(question) + ["Info", ":"] + info_words
    e = ftok(ws, is_split_into_words=True, truncation=True, max_length=256, return_tensors="pt")
    lt, _ = fil(e["input_ids"].cuda(), e["attention_mask"].cuda())
    p = lt[0].argmax(-1).tolist()
    keep = sorted({w for w, pi in zip(e.word_ids(), p) if w is not None and pi == 1 and w > 1})
    return " ".join(ws[w] for w in keep if ws[w] not in ("Info", ":"))


def ev_text(docs, cap=600):
    return "\n".join(f"[{i + 1}] {d['title']}: {d['text'][:cap]}" for i, d in enumerate(docs)) or "(none)"


READ_FINAL = ("Answer the question using the evidence and the facts. Reply with a short answer span only "
              "(a name, date, number or short phrase), no explanation. If the evidence is incomplete, still give "
              "your best guess; never reply that the information is missing.\n\nEvidence:\n{ev}\n{facts}\nQuestion: {q}\nAnswer:")
JUDGE = ("Question: {q}\nGold answer: {g}\nPredicted answer: {p}\n"
         "Does the predicted answer mean the same as the gold answer for this question "
         "(minor wording, abbreviations or extra precision are fine; a different entity, date or number is not)? "
         "Output JSON {{\"correct\": true}} or {{\"correct\": false}}.")


def llm(tag, model, prompt, json_mode=False, num_predict=64):
    k = cache.key(tag, model, prompt)
    o = cache.get(k)
    if o is None:
        r = chat(model, [dict(role="user", content=prompt)], json_mode=json_mode, num_predict=num_predict, options=CTX)
        o = dict(content=r["message"]["content"], gen=r.get("eval_count", 0), prompt=r.get("prompt_eval_count", 0),
                 sec=r.get("total_duration", 0) / 1e9 - r.get("load_duration", 0) / 1e9,
                 load=r.get("load_duration", 0) / 1e9)  # model swap kept apart, as in e2g
        cache.put(k, o)
    return o


def run(rec):
    q = rec["question"]
    t0 = time.time()
    frontier, asked, seen, pool, first, calls, trace = [q], {q.lower()}, [], [], None, 0, []
    for it in range(args.max_iter):
        nxt = []
        for query in frontier:
            if calls >= args.cap:
                break
            calls += 1
            docs = ret.search([query], args.k, exclude=[seen])[0]
            seen += [d["id"] for d in docs]
            first = first or docs
            for d in docs:
                cont, useful = labeler(query, words(f"{d['title']}: {d['text']}")[:300])
                nq = filt(q, useful) if cont else ""
                trace.append(dict(it=it, query=query, doc=d["id"], title=d["title"], cont=cont, useful=" ".join(useful),
                                  next_query=nq))
                if cont:
                    pool.append(d)
                    if nq and nq.lower() not in asked:
                        asked.add(nq.lower())
                        nxt.append(nq)
        frontier = nxt
        if not frontier or calls >= args.cap:
            break
    small_sec = time.time() - t0
    docs = pool or first
    o = llm("read", args.final, READ_FINAL.format(ev=ev_text(docs[:15]), facts="", q=q), num_predict=32)
    ans = o["content"].strip().splitlines()[0].strip() if o["content"].strip() else ""
    return dict(answer=ans, calls=calls, iters=it + 1, docs=seen, pool=[d["id"] for d in pool], empty_pool=not pool,
                trace=trace, sec_small=round(small_sec, 2), sec_llm=o["sec"], sec=round(small_sec + o["sec"], 2),
                big_calls=1, gen_tokens=o["gen"], prompt_tokens=o["prompt"])


results = {}
for n, (grp, rec) in enumerate(sample):
    results[rec["qid"]] = run(rec) | dict(grp=grp)
    if (n + 1) % 25 == 0:
        print(f"{n + 1}/{len(sample)}", flush=True)
recs = {rec["qid"]: rec for _, rec in sample}
for qid, o in results.items():
    rec = recs[qid]
    golds = [rec["answer"]] + list(rec.get("aliases") or [])
    em, f1 = em_f1(o["answer"], golds)
    if em == 1:
        jc = True
    elif not o["answer"]:
        jc = False
    else:
        try:
            jc = bool(json.loads(llm("judge", args.judge, JUDGE.format(q=rec["question"], g=" / ".join(golds), p=o["answer"]),
                                     json_mode=True, num_predict=12)["content"]).get("correct"))
        except Exception:
            jc = False
    gd = set(gold_docs.get(qid, []))
    o.update(em=em, f1=f1, judge=jc, gold_doc_recall=len(gd & set(o["docs"])) / max(len(gd), 1),
             pool_gold_recall=len(gd & set(o["pool"])) / max(len(gd), 1))


def agg(xs):
    n = len(xs)
    return {k: round(sum(float(x[k]) for x in xs) / n, 4) for k in
            ["em", "f1", "judge", "calls", "iters", "gold_doc_recall", "pool_gold_recall", "empty_pool", "sec", "sec_small",
             "sec_llm", "big_calls"]} | dict(n=n, docs=round(sum(len(x["docs"]) for x in xs) / n, 2),
                                             pool=round(sum(len(x["pool"]) for x in xs) / n, 2))


groups = defaultdict(list)
for o in results.values():
    groups["all"].append(o)
    groups[o["grp"].split("_")[0]].append(o)
    groups[o["grp"]].append(o)
summary = dict(setting="EfficientRAG re-implementation (DeBERTa-v3-base, labels from dataset decompositions), E5, pooled corpus",
               args=vars(args), results={g: agg(v) for g, v in groups.items()})
write_json(out / "summary.json", summary)
write_json(out / "per_question.json", results, indent=None)
print(json.dumps(summary["results"], indent=1))
