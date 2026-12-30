"""ER1: EfficientRAG training data from the datasets' own decompositions (no LLM annotation).

Original (Zhuang et al., EMNLP 2024) annotates with Llama-3-70B; here labels come from MuSiQue/2Wiki gold hops:
  Labeler & Tagger  input (query, chunk)
     query  = the question for first-level hops; for a dependent hop, the next-hop query (Filter target below)
     chunk  = the hop's gold doc -> tag <Continue>, useful words = the hop answer span(s) + the hop entity b
              hard negative = top E5 hit for the query that is no gold doc of the question -> <Terminate>, no useful words
  Filter            input "Q: question Info: useful words of the dependency hops' chunks"
     target words   = input words that occur in the next-hop question (MuSiQue sub-question; 2Wiki "r of b")
Same train questions as H1 (MuSiQue 8000 + 2Wiki 6000, seed 7); 5% of questions held out as dev.
"""
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.io import iter_jsonl  # noqa: E402

OUT = ROOT / "data/efficientrag"
OUT.mkdir(parents=True, exist_ok=True)
W = re.compile(r"\w+|[^\w\s]")


def words(t):
    return W.findall(t or "")


def low(ws):
    return [w.lower() for w in ws]


def mark_spans(ws, phrase):
    """indices of ws covered by occurrences of phrase (word sequence, case-insensitive)."""
    p = low(words(phrase))
    lw = low(ws)
    hit = set()
    if not p:
        return hit
    for i in range(len(lw) - len(p) + 1):
        if lw[i:i + len(p)] == p:
            hit.update(range(i, i + len(p)))
    return hit


gold = {r["qid"]: r for r in iter_jsonl(ROOT / "data/labels/gold_chunks.jsonl")}
recs = []
for f, n in [("musique_train", 8000), ("2wiki_train", 6000)]:
    rs = list(iter_jsonl(ROOT / f"data/processed/{f}.jsonl"))
    random.Random(7).shuffle(rs)
    recs += rs[:n]
recs = [r for r in recs if r["qid"] in gold and not gold[r["qid"]]["mapping_failed"]
        and len(gold[r["qid"]]["hop_gold"]) == len(r["hops"])]
qids = [r["qid"] for r in recs]
random.Random(0).shuffle(qids)
dev_q = set(qids[: len(qids) // 20])

need = {d for r in recs for d in gold[r["qid"]]["hop_gold"]}
docs = {}
with open(ROOT / "data/corpus/pooled.jsonl", encoding="utf8") as fh:
    for i, line in enumerate(fh):
        if str(i) in need:
            d = json.loads(line)
            docs[str(i)] = f"{d['title']}: {d['text']}"


def next_query_text(h):
    if h.get("sub_question") and "#" not in h["sub_question"] and ">>" not in h["sub_question"]:
        return h["sub_question"]
    b = ", ".join(h["b"]) if isinstance(h.get("b"), list) else (h.get("b") or "")
    return f"{h['r'] or ''} of {b}".strip()


lab, fil, negq = [], [], []
for r in recs:
    qid, q, hops = r["qid"], r["question"], r["hops"]
    hg = gold[qid]["hop_gold"]
    useful = {}
    for i, h in enumerate(hops):
        cw = words(docs[hg[i]])[:300]
        u = set()
        cand = []
        for a in [h.get("answer"), h.get("b")]:
            cand += a if isinstance(a, list) else [a]
        for a in cand:
            if a and str(a).lower() not in ("yes", "no"):
                u |= mark_spans(cw, a)
        useful[i] = [cw[j] for j in sorted(u)]
        if h["deps"]:
            info = " ".join(" ".join(useful.get(d, [])) for d in h["deps"])
            fin = ["Q", ":"] + words(q) + ["Info", ":"] + words(info)
            # each target word occurrence marks one input word: Info words first (the found values), then the question
            need = {}
            for w in low(words(next_query_text(h))):
                need[w] = need.get(w, 0) + 1
            labels = [0] * len(fin)
            ii = fin.index("Info")
            for k in list(range(ii + 2, len(fin))) + list(range(2, ii)):
                w = fin[k].lower()
                if need.get(w, 0) > 0:
                    labels[k], need[w] = 1, need[w] - 1
            fil.append(dict(qid=qid, dev=qid in dev_q, words=fin, labels=labels))
            query = " ".join(w for w, l in zip(fin, labels) if l) or next_query_text(h)
        else:
            query = q
        lab.append(dict(qid=qid, dev=qid in dev_q, query=words(query), chunk=cw,
                        labels=[int(j in u) for j in range(len(cw))], tag=1))
        negq.append((qid, query, set(hg)))

# hard negatives: top E5 hit for the hop query that is not a gold doc of the question
from c1.retrieval.client import Retriever  # noqa: E402

ret = Retriever()
for s in range(0, len(negq), 512):
    batch = negq[s:s + 512]
    hits = ret.search([b[1] for b in batch], 5)
    for (qid, query, gs), hs in zip(batch, hits):
        h = next((x for x in hs if x["id"] not in gs), None)
        if h:
            lab.append(dict(qid=qid, dev=qid in dev_q, query=words(query), chunk=words(f"{h['title']}: {h['text']}")[:300],
                            labels=[0] * len(words(f"{h['title']}: {h['text']}")[:300]), tag=0))
    print("neg", s, len(negq), flush=True)

for name, rows in [("labeler", lab), ("filter", fil)]:
    with open(OUT / f"{name}.jsonl", "w", encoding="utf8") as fh:
        for x in rows:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
stats = dict(questions=len(recs), labeler=len(lab), labeler_pos=sum(x["tag"] for x in lab),
             labeler_dev=sum(x["dev"] for x in lab), filter=len(fil), filter_dev=sum(x["dev"] for x in fil),
             useful_word_rate=round(sum(sum(x["labels"]) for x in lab) / max(1, sum(len(x["labels"]) for x in lab)), 4),
             filter_keep_rate=round(sum(sum(x["labels"]) for x in fil) / max(1, sum(len(x["labels"]) for x in fil)), 4))
json.dump(stats, open(OUT / "stats.json", "w"), indent=1)
print(stats)
for x in fil[:3]:
    print(" ".join(w for w, l in zip(x["words"], x["labels"]) if l), "|", " ".join(x["words"])[:200])
