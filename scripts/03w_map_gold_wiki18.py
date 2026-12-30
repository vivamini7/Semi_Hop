"""Step 3 on wiki-18 (runbook §1.7, Gate G1): supporting paragraph -> wiki-18 100-word chunk.

1. title -> chunk ids (exact title, then norm_title i.e. case/accents/trailing '(...)' removed)
2. among the title's chunks pick the one with the largest token overlap with the support text,
   preferring chunks that contain the hop answer string
3. hops with no title match -> mapping_failed (question excluded later)
4. audit CSV: 200 random eval hops (question, hop, original paragraph, mapped chunk) -> fill O/X
"""
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.io import iter_jsonl, norm, norm_title, write_jsonl  # noqa: E402
from c1.retrieval.wiki18 import WikiRetriever  # noqa: E402

WIKI = Path("D:/c1_wiki18")
titles = (WIKI / "wiki18_titles.txt").read_text(encoding="utf8").split("\n")
exact, loose = defaultdict(list), defaultdict(list)
for i, t in enumerate(titles):
    exact[t].append(i)
    loose[norm_title(t)].append(i)
print("titles", len(titles), "unique", len(exact), flush=True)


class DocReader(WikiRetriever):  # doc() only, no index / model
    def __init__(self):
        import numpy as np
        self.offsets = np.load(WIKI / "wiki18_offsets.npy")
        self.corpus = open(WIKI / "wiki18.jsonl", "rb")


reader = DocReader()


def best_chunk(title, text, answer):
    ids = exact.get(title) or exact.get(title.strip()) or loose.get(norm_title(title)) or []
    if not ids:
        return None, "no_title", None
    st = set(norm(text).split())
    best = None
    for i in ids[:200]:
        d = reader.doc(i)
        dn = norm(d["text"])
        has_ans = bool(answer) and norm(answer) in dn
        overlap = len(st & set(dn.split())) / max(len(st), 1)
        key = (has_ans, overlap)
        if best is None or key > best[0]:
            best = (key, i)
    (has_ans, overlap), i = best
    return str(i), "exact" if exact.get(title) else "loose", dict(has_answer=has_ans, overlap=round(overlap, 3))


rows, audit, stats = [], [], Counter()
for split in ("eval", "calib"):
    for ds in ("musique", "2wiki", "hotpotqa"):
        f = ROOT / f"data/processed/{ds}_{split}.jsonl"
        if not f.exists():
            continue
        for rec in iter_jsonl(f):
            gold, info = [], []
            for k, h in enumerate(rec["hops"]):
                if h["support_title"] is None:
                    gold.append(None)
                    info.append(None)
                    stats[ds, "no_support"] += 1
                    continue
                cid, how, meta = best_chunk(h["support_title"], h["support_text"], h["answer"])
                gold.append(cid)
                info.append(dict(how=how, **(meta or {})))
                stats[ds, how] += 1
                if cid is not None and split == "eval":
                    d = reader.doc(cid)
                    audit.append(dict(qid=rec["qid"], dataset=ds, question=rec["question"], hop=h["hop"],
                                      item=k, hop_answer=h["answer"] or "", orig_title=h["support_title"],
                                      orig_text=h["support_text"][:500], chunk_id=cid, chunk_title=d["title"],
                                      chunk_text=d["text"][:500], has_answer=meta["has_answer"],
                                      overlap=meta["overlap"], ok=""))
            rows.append(dict(qid=rec["qid"], dataset=ds, split=split, hop_gold=gold,
                             hop_level=[h["hop"] for h in rec["hops"]], map_info=info,
                             mapping_failed=any(g is None for g in gold)))
        print(split, ds, dict((k[1], v) for k, v in stats.items() if k[0] == ds), flush=True)
write_jsonl(ROOT / "data/labels/gold_chunks_wiki18.jsonl", rows)
for ds in ("musique", "2wiki", "hotpotqa"):
    sub = [r for r in rows if r["dataset"] == ds and r["split"] == "eval"]
    hops = [i for r in sub for i in r["map_info"] if i and "has_answer" in i]
    print(ds, "eval questions", len(sub), "mapping_failed", sum(r["mapping_failed"] for r in sub),
          "hops with answer in chunk", f"{sum(i['has_answer'] for i in hops)}/{len(hops)}",
          "mean overlap", round(sum(i["overlap"] for i in hops) / max(len(hops), 1), 3))
sample = random.Random(13).sample(audit, min(200, len(audit)))
with open(ROOT / "data/labels/audit_g1_wiki18.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(sample[0]))
    w.writeheader()
    w.writerows(sample)
print("audit -> data/labels/audit_g1_wiki18.csv")
