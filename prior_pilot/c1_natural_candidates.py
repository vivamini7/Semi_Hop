"""Candidate coverage on the frozen pilot. No answer insertion or model downloads."""
import json
import re
from collections import Counter
from pathlib import Path

import spacy
from sklearn.feature_extraction.text import TfidfVectorizer

OUT = Path(__file__).resolve().parent / "c1_pair_pilot"
ROOT = OUT.parents[1]


def norm(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def words(text):
    return set(norm(text).split())


cases = json.loads((OUT / "pilot_cases.json").read_text(encoding="utf8"))
docs = json.loads((ROOT.parent / "PANDA_RAG/data/corpus.json").read_text(encoding="utf8"))
pilot_questions = {norm(c["main"]) for c in cases}
train = [json.loads(line) for line in (OUT / "train_dependency_pairs.jsonl").read_text(
    encoding="utf8").splitlines()]
train = [t for t in train if norm(t["main"]) not in pilot_questions]
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
matrix = vec.fit_transform(t["main"] for t in train)
nlp = spacy.load("en_core_web_sm")
cache = {}
rows = []
for case in cases:
    query = case["main"]
    similarity = (matrix @ vec.transform([query]).T).tocoo()
    neighbors = sorted(zip(similarity.row, similarity.data),
                       key=lambda x: (-x[1], x[0]))
    relations = {}
    for idx, _ in neighbors:
        if train[idx]["step"] == case["step"]:
            r = train[idx]["relation_proxy"]
            relations.setdefault(norm(r), r)
            if len(relations) == 5:  # reserve the sixth slot for null
                break
    pool = {}
    sources = [(doc_id, docs[doc_id]["text"]) for doc_id in reversed(case["seen"])]
    sources.append(("main", query))
    for order, (source, text) in enumerate(sources):
        if text not in cache:
            cache[text] = nlp(text)
        doc = cache[text]
        for entity, spans in [(1, doc.ents), (0, doc.noun_chunks)]:
            for span in spans:
                key = norm(span.text)
                if not key:
                    continue
                overlap = len(words(span.sent.text) & words(query))
                priority = (entity, overlap, -order, -span.start)
                if key not in pool or priority > pool[key][0]:
                    pool[key] = (priority, span.text, source, span.start_char, span.end_char)
    selected = sorted(pool, key=lambda k: pool[k][0], reverse=True)[:12]
    gold_b = set(map(norm, case["bridges"]))
    rows.append(dict(id=case["id"], step=case["step"], gold_b=case["bridges"],
                     gold_r=case["relation_proxy"], bridges=[pool[k][1:] for k in selected],
                     relations=list(relations.values()), b=gold_b.issubset(selected),
                     b_unlimited=gold_b.issubset(pool), r=norm(case["relation_proxy"]) in relations))
counts = Counter((row["b"], row["r"]) for row in rows)
summary = dict(n=len(rows), both=counts[True, True], only_b=counts[True, False],
               only_r=counts[False, True], neither=counts[False, False],
               b_before_cap=sum(r["b_unlimited"] for r in rows), train_states=len(train))
for name, data in [("natural_candidates", rows), ("natural_summary", summary)]:
    (OUT / (name + ".json")).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
print(summary)
