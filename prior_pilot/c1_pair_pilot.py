"""Prepare MuSiQue dependency labels and compare E5 queries on a separate pilot."""
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "Rag_llm_policy/Data_preprocess/musique/data"
RUN = ROOT.parent / "PANDA_RAG"
OUT = Path(__file__).with_suffix("")
OUT.mkdir(exist_ok=True)


def rows(split):
    with (RAW / f"musique_ans_v1.0_{split}.jsonl").open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def save(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")


def transitions(row):
    steps = row["question_decomposition"]
    for index, step in enumerate(steps):
        template = step["question"]
        refs = [int(s) for s in re.findall(r"#(\d+)", template)]
        if not refs or any(ref < 1 or ref > index for ref in refs):
            continue
        bridges = [steps[ref - 1]["answer"] for ref in dict.fromkeys(refs)]
        relation = " ".join(re.sub(r"#\d+|>>", " ", template).split()).strip(" ?")
        if relation:
            yield dict(id=row["id"], step=index + 1, main=row["question"], bridges=bridges,
                       relation_proxy=relation, gold_idx=step["paragraph_support_idx"],
                       previous=[s["paragraph_support_idx"] for s in steps[:index]])


train = rows("train")
dev = rows("dev")
rng = random.Random(42)
cal = set(rng.sample(sorted(r["id"] for r in train), 500))
ids = sorted(r["id"] for r in dev)
rng.shuffle(ids)
save("split.json", dict(calibration=sorted(cal), reserved_dev=ids[:1000], pilot=ids[1000:1100]))
count = 0
with (OUT / "train_dependency_pairs.jsonl").open("w", encoding="utf8") as stream:
    for row in train:
        if row["id"] in cal:
            continue
        for transition in transitions(row):
            stream.write(json.dumps(transition, ensure_ascii=False) + "\n")
            count += 1
del train
docs = json.loads((RUN / "data/corpus.json").read_text(encoding="utf8"))
lookup = {(d["title"].strip(), d["text"].strip()): i for i, d in enumerate(docs)}
cases = []
skipped = 0
for row in dev:
    if row["id"] not in ids[1000:1100]:
        continue
    mapping = {p["idx"]: lookup.get((p["title"].strip(), p["paragraph_text"].strip()))
               for p in row["paragraphs"]}
    for case in transitions(row):
        gold = mapping[case["gold_idx"]]
        previous = [mapping[i] for i in case["previous"]]
        if gold is None or None in previous or gold in previous:
            skipped += 1
            continue
        cases.append(dict(**case, gold=gold, seen=previous,
                          pair=" ".join(case["bridges"] + [case["relation_proxy"]])))
torch.set_num_threads(4)
device = "cuda" if torch.cuda.is_available() else "cpu"
model_path = json.loads((RUN / "config.json").read_text(encoding="utf8"))["e5_model"]
tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
model = AutoModel.from_pretrained(model_path, local_files_only=True).to(device).eval()
matrix = torch.from_numpy(np.load(RUN / "data/e5_embeddings.npy")).to(device)
queries = list(dict.fromkeys(c[key] for c in cases for key in ("main", "pair")))
orders = {}
with torch.inference_mode():
    for start in range(0, len(queries), 16):
        batch = queries[start:start + 16]
        x = tok(["query: " + q for q in batch], padding=True, truncation=True,
                max_length=512, return_tensors="pt").to(device)
        h = model(**x).last_hidden_state.float()
        v = (h * x.attention_mask[:, :, None]).sum(1) / x.attention_mask.sum(1)[:, None]
        scores = torch.nn.functional.normalize(v) @ matrix.float().T
        orders.update(zip(batch, scores.topk(32).indices.tolist()))
for case in cases:
    for key in ("main", "pair"):
        order = [i for i in orders[case[key]] if i not in case["seen"]][:20]
        case[key + "_rank20"] = order.index(case["gold"]) + 1 if case["gold"] in order else 0
save("pilot_cases.json", cases)
summary = dict(train_dependency_states=count, pilot_questions=len({c["id"] for c in cases}),
               states=len(cases), skipped=skipped, corpus=len(docs))
for key in ("main", "pair"):
    summary[key + "_hits3"] = sum(0 < c[key + "_rank20"] <= 3 for c in cases)
save("summary.json", summary)
print(summary)
