"""Paired diagnostic of relation retrieval using annotated prefix questions only."""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

OUT = Path(__file__).resolve().parent / "c1_pair_pilot"
RAW = OUT.parents[1] / "Rag_llm_policy/Data_preprocess/musique/data"


def load(split):
    with (RAW / f"musique_ans_v1.0_{split}.jsonl").open(encoding="utf8") as f:
        return {v["id"]: v for v in map(json.loads, f)}


def norm(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def fields(row, step):
    main = norm(row["question"])
    prefix = [norm(s["question"]) for s in row["question_decomposition"][:step-1]]
    covered = set(" ".join(prefix).split())
    remaining = " ".join(w for w in main.split() if w not in covered)
    return [main, remaining, " ".join(prefix), prefix[-1]]


def bound_history(row, step):
    records = []
    for s in row["question_decomposition"][:step-1]:
        question = s["question"]
        refs = [int(n)-1 for n in re.findall(r"#(\d+)", question)]
        inputs = [records[k]["value"] for k in refs if 0 <= k < len(records)]
        if ">>" in question:
            lhs, rel = question.rsplit(">>", 1)
            lhs = re.sub(r"#(\d+)", lambda m: records[int(m[1])-1]["value"]
                         if 1 <= int(m[1]) <= len(records) else "unknown", lhs)
            inputs = [lhs.strip()]
        else:
            rel = re.sub(r"#\d+", " ", question)
            if not inputs:
                # Conservative anchors for raw first-hop questions; keep unresolved anchors explicit.
                inputs = [m for m in re.findall(r"\b[A-Z][\w’-]*(?:\s+[A-Z][\w’-]*)*", question)
                          if norm(m) not in {"who","what","when","where","which","how","in","the","on","why"}]
                for anchor in inputs:
                    rel = rel.replace(anchor," ")
        records.append(dict(target=inputs, relation=norm(rel), value=s["answer"]))
    return records


def pair_terms(records):
    terms = []
    for row in records:
        subjects = norm(" ".join(row["target"])).split()
        relations = row["relation"].split()
        terms += ["rel_"+r for r in relations]
        terms += ["bind_"+s+"_"+r for s in subjects for r in relations]
    return " ".join(terms)


old = json.loads((OUT/"repair_cases.json").read_text(encoding="utf8"))
train, dev = load("train"), load("dev")
with (OUT/"clean_train_relations.jsonl").open(encoding="utf8") as f:
    catalog = list(map(json.loads,f))
labels = [norm(c["template"]) for c in catalog]
names = sorted(set(labels))
index = {r:i for i,r in enumerate(names)}
y = np.array([index[r] for r in labels])
steps = np.array([c["step"] for c in catalog])
tr = [fields(train[c["id"]],c["step"]) for c in catalog]
ev = [fields(dev[c["id"]],c["step"]) for c in old]
vec = TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,dtype=np.float32)
vec.fit([v[0] for v in tr]+[v[2] for v in tr]+names)
label_matrix = vec.transform(names)
def similarity(a,b):
    return (vec.transform(a) @ vec.transform(b).T).toarray()

similarities = [similarity([e[j] for e in ev],[t[j] for t in tr]) for j in range(4)]
direct = [(vec.transform([v[j] for v in ev]) @ label_matrix.T).toarray() for j in (0,1)]
output = []
for i, item in enumerate(old):
    predictions = {}
    for mode in ("main","history"):
        use_history = mode=="history"
        weight = [.55,.25,.10,.10] if use_history else [1,0,0,0]
        score = sum(similarities[j][i]*w for j,w in enumerate(weight) if w)
        allowed = np.flatnonzero(steps==item["step"])
        best = allowed[np.argsort(-score[allowed],kind="stable")[:60]]
        vote = np.bincount(y[best],weights=score[best]**3,minlength=len(names))
        vote /= max(vote.max(),1e-12)
        lexical = direct[0][i] if not use_history else .35*direct[0][i]+.65*direct[1][i]
        combined = .55*vote+.45*lexical
        # Include candidates by direct relation matching as well as question-neighbor voting.
        primary = list(np.argsort(-combined,kind="stable")[:3])
        extra = np.argsort(-lexical,kind="stable")
        for j in extra:
            if j not in primary:
                primary.append(j)
            if len(primary)==5:
                break
        predictions[mode] = [names[j] for j in primary]
    gold = item["gold_template"]
    output.append(dict(id=item["id"],step=item["step"],question=ev[i][0],prefix=ev[i][2],
                       remaining=ev[i][1],gold=gold,in_vocab=gold in index,b=bool(item["new_b"]),
                       old=item["new_relations"],**predictions))

def status(row,key):
    return row["gold"] in row[key]

summary = {}
for key in ("old","main","history"):
    summary[key] = dict(rel=sum(status(r,key) for r in output),
                        both=sum(status(r,key) and r["b"] for r in output))
summary["miss_by_vocab"] = dict(Counter("present" if r["in_vocab"] else "absent"
                                        for r in output if not status(r,"old")))
for a,b in [("old","history"),("main","history")]:
    summary[a+"_to_"+b] = dict(Counter(str((status(r,a),status(r,b))) for r in output if r["b"]))
for name,value in [("history_cases",output),("history_summary",summary)]:
    (OUT/(name+".json")).write_text(json.dumps(value,ensure_ascii=False,indent=1),encoding="utf8")
print(summary)

# Compare with identical history weights, voting, lexical retrieval and candidate caps.
tr_pairs = [bound_history(train[c["id"]],c["step"]) for c in catalog]
ev_pairs = [bound_history(dev[c["id"]],c["step"]) for c in old]
pv = TfidfVectorizer(sublinear_tf=True,dtype=np.float32)
pt = pv.fit_transform(pair_terms(p) for p in tr_pairs)
ps = (pv.transform(pair_terms(p) for p in ev_pairs) @ pt.T).toarray()
last_t = pv.transform(pair_terms(p[-1:]) for p in tr_pairs)
ls = (pv.transform(pair_terms(p[-1:]) for p in ev_pairs) @ last_t.T).toarray()
for i,(row,pairs) in enumerate(zip(output,ev_pairs)):
    score = .55*similarities[0][i]+.25*similarities[1][i]+.10*ps[i]+.10*ls[i]
    allowed = np.flatnonzero(steps==row["step"])
    best = allowed[np.argsort(-score[allowed],kind="stable")[:60]]
    vote = np.bincount(y[best],weights=score[best]**3,minlength=len(names))
    vote /= max(vote.max(),1e-12)
    lex = .35*direct[0][i]+.65*direct[1][i]
    top = list(np.argsort(-(.55*vote+.45*lex),kind="stable")[:3])
    for j in np.argsort(-lex,kind="stable"):
        if j not in top:
            top.append(j)
        if len(top)==5:
            break
    row.update(bound=[names[j] for j in top],resolved_pairs=pairs)
(OUT/"bound_cases.json").write_text(json.dumps(output,ensure_ascii=False,indent=1),encoding="utf8")
print("bound",sum(status(r,"bound") for r in output),sum(status(r,"bound") and r["b"] for r in output))
print("joint switches",[(i,r["gold"],status(r,"bound")) for i,r in enumerate(output)
                         if r["b"] and status(r,"bound")!=status(r,"history")])
