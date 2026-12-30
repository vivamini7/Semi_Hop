"""Train-only span reranker and relation templates; evaluate the fixed development pilot."""
import json
import random
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import spacy
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent / "c1_pair_pilot"
RAW = OUT.parents[1] / "Rag_llm_policy/Data_preprocess/musique/data"
nlp = spacy.load("en_core_web_sm")
parse = lru_cache(maxsize=2048)(nlp)


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf8"))


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf8")


def norm(s):
    return " ".join(re.findall(r"\w+", s.casefold()))


def clean(template):
    if ">>" in template:
        subject, relation = template.rsplit(">>", 1)
        return relation.strip(), subject.strip()
    # Preserve other arguments in the source; mask named fillers in the reusable label.
    text = re.sub(r"#\d+", " ", template).strip(" ?")
    for ent in reversed(parse(text).ents):
        if ent.label_ in {"PERSON", "ORG", "GPE", "LOC", "FAC", "EVENT", "WORK_OF_ART"}:
            text = text[:ent.start_char] + "[" + ent.label_ + "]" + text[ent.end_char:]
    return " ".join(text.split()), template


clean = lru_cache(maxsize=None)(clean)


def dataset(split):
    with (RAW / f"musique_ans_v1.0_{split}.jsonl").open(encoding="utf8") as stream:
        return {r["id"]: r for r in map(json.loads, stream)}


def spans(question, passages):
    pool = {}
    q = set(norm(question).split())
    for order, (source, text) in enumerate([*passages, ("main", question)]):
        doc = parse(text)
        for is_entity, group in [(1, doc.ents), (0, doc.noun_chunks)]:
            for span in group:
                key = norm(span.text)
                if not key:
                    continue
                overlap = len(q & set(norm(span.sent.text).split()))
                priority = (is_entity, overlap, -order, -span.start)
                item = pool.setdefault(key, dict(priority=priority, occurrences=[]))
                item["priority"] = max(priority, item["priority"])
                label = span.label_ if is_entity else ""
                feat = [is_entity, source == "main", order, span.start / max(len(doc), 1),
                        span.start < 5, len(span), overlap, len(q & set(key.split())),
                        key in norm(question), span.root.dep_ in {"nsubj","nsubjpass"},
                        span.root.pos_ == "PROPN", span.text[:1].isupper(),
                        *[label == tag for tag in ("PERSON","ORG","GPE","LOC","DATE","CARDINAL","NORP")]]
                item["occurrences"].append((feat, source, span.text, span.start_char,
                                            span.end_char, span.sent.text))
    for item in pool.values():
        occ = item["occurrences"]
        a = np.array([o[0] for o in occ])
        item["features"] = [*a.max(axis=0), *a.min(axis=0), len(set((o[1],o[3]) for o in occ)),
                            len(set(o[1] for o in occ))]
    return pool


train = dataset("train")
dev = dataset("dev")
baseline = read("natural_candidates.json")
cases = read("pilot_cases.json")
docs = json.loads((OUT.parents[1].parent / "PANDA_RAG/data/corpus.json").read_text(encoding="utf8"))
excluded = {norm(c["main"]) for c in cases}
records = [r for r in map(json.loads,(OUT / "train_dependency_pairs.jsonl").read_text(encoding="utf8").splitlines())
           if norm(r["main"]) not in excluded]
features, labels = [], []
for r in random.Random(42).sample(records, 1000):
    paragraphs = {p["idx"]: p["paragraph_text"] for p in train[r["id"]]["paragraphs"]}
    pool = spans(r["main"], [(i, paragraphs[i]) for i in reversed(r["previous"])])
    gold = set(map(norm,r["bridges"]))
    for key, item in pool.items():
        features.append(item["features"])
        labels.append(key in gold)
model = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=15, random_state=42)
with threadpool_limits(2):
    model.fit(features, labels)

catalog = []
for r in records:
    source = train[r["id"]]["question_decomposition"][r["step"]-1]["question"]
    label, args = clean(source)
    catalog.append(dict(id=r["id"], step=r["step"], original=r["relation_proxy"],
                        template=label, arguments_or_source=args))
with (OUT/"clean_train_relations.jsonl").open("w",encoding="utf8") as f:
    for record in catalog:
        f.write(json.dumps(record,ensure_ascii=False)+"\n")
vec = TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)
matrix = vec.fit_transform(r["main"] for r in records)
results = []
for c, old in zip(cases,baseline):
    pool = spans(c["main"],[(i,docs[i]["text"]) for i in reversed(c["seen"])])
    before = sorted(pool,key=lambda k:pool[k]["priority"],reverse=True)
    assert before[:12] == [norm(x[0]) for x in old["bridges"]]
    with threadpool_limits(2):
        scores = model.predict_proba([pool[k]["features"] for k in before])[:,1]
    after = sorted(before,key=dict(zip(before,scores)).get,reverse=True)
    sims = (matrix @ vec.transform([c["main"]]).T).tocoo()
    nearby = [i for i, v in sorted(zip(sims.row,sims.data),key=lambda x:(-x[1],x[0]))
              if records[i]["step"]==c["step"]]
    sim = dict(zip(sims.row,sims.data))
    raw_to_clean = {}
    for i in nearby:
        raw_to_clean.setdefault(norm(records[i]["relation_proxy"]),norm(catalog[i]["template"]))
    votes = Counter()
    for i in nearby[:40]:
        votes[norm(catalog[i]["template"])] += sim[i] ** 3
    rels = [k for k,_ in votes.most_common(5)]
    target = norm(clean(dev[c["id"]]["question_decomposition"][c["step"]-1]["question"])[0])
    detail = []
    for b in c["bridges"]:
        k = norm(b)
        detail.append(dict(value=b,old=before.index(k)+1 if k in pool else None,
                           new=after.index(k)+1 if k in pool else None,
                           priority=pool[k]["priority"] if k in pool else None,
                           sentence=pool[k]["occurrences"][0][-1] if k in pool else None))
    results.append(dict(id=c["id"],step=c["step"],main=c["main"],gold=detail,
                        old_top=before[:12],new_top=after[:12],old_relations=old["relations"],
                        new_relations=rels,old_gold_relation=c["relation_proxy"],gold_template=target,
                        old_b=old["b"],new_b=all(d["new"] and d["new"]<=12 for d in detail),
                        old_r=old["r"],rescored_r=target in [raw_to_clean[norm(r)] for r in old["relations"]],
                        new_r=target in rels))
dump("repair_cases.json",results)
dump("repair_22.json",[r for r,o in zip(results,baseline) if o["b_unlimited"] and not o["b"]])
for b,r in [("old_b","old_r"),("old_b","rescored_r"),("old_b","new_r"),("new_b","new_r")]:
    print(b,r, sum(bool(x[b]) for x in results),sum(x[r] for x in results),
          sum(bool(x[b]) and x[r] for x in results))
