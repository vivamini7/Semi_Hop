"""Step 4b: relation vocabulary from TRAIN relation labels (no eval leakage).

Sources: 2Wiki train triples (Wikidata labels) + MuSiQue train 'X >> rel' hops (rule).
MuSiQue LLM-extracted train relations are added once 04_build_pairs runs on train.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.candidates.relation_cands import RelEmbed  # noqa: E402
from c1.data.relations import build_vocab  # noqa: E402
from c1.io import iter_jsonl, write_json  # noqa: E402

labels = []
for ds in ("2wiki", "musique"):
    for rec in iter_jsonl(ROOT / f"data/processed/{ds}_train.jsonl"):
        labels += [h["r"] for h in rec["hops"] if h["r"]]
pairs = ROOT / "data/labels/gold_pairs.jsonl"
if pairs.exists():
    labels += [p["r"] for r in iter_jsonl(pairs) if r["split"] == "train" for p in r["pairs"]
               if p["r"] and p["r_kind"] == "llm" and p["valid"]]
v = build_vocab(labels, RelEmbed())
write_json(ROOT / "data/labels/relation_vocab.json", v)
print("labels", len(labels), "vocab", len(v["label2cluster"]), "clusters", v["n_clusters"])
top = sorted(v["counts"].items(), key=lambda x: -x[1])[:40]
print(top)
