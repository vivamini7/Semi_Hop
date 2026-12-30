"""Step 2 (+ step 5 splits, moved earlier): fix splits, then normalise to the common schema.

Splits are fixed BEFORE normalisation because the pooled corpus (01b) is built
from the paragraphs of exactly these questions.

MuSiQue reuses the earlier pilot split (prior_pilot/c1_pair_pilot/split.json):
  calib = its 500 train ids, eval = its untouched `reserved_dev` 1000 ids,
  its 100 `pilot` dev ids were inspected during development -> excluded from eval.
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.data import normalize as N  # noqa: E402
from c1.io import read_json, write_json, write_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default=str(ROOT / "data/raw"))
ap.add_argument("--out", default=str(ROOT / "data/processed"))
ap.add_argument("--splits", default=str(ROOT / "data/splits"))
ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--n_train_2wiki", type=int, default=40000)
ap.add_argument("--n_calib", type=int, default=500)
ap.add_argument("--n_eval", type=int, default=1000)
args = ap.parse_args()
raw, out = Path(args.raw), Path(args.out)


def jsonl(p):
    with open(p, encoding="utf8") as f:
        return [json.loads(line) for line in f]


splits = {}
# ---- MuSiQue
prior = read_json(ROOT / "prior_pilot/c1_pair_pilot/split.json")
mq_train = jsonl(raw / "musique/musique_ans_v1.0_train.jsonl")
mq_dev = {r["id"]: r for r in jsonl(raw / "musique/musique_ans_v1.0_dev.jsonl")}
cal = set(prior["calibration"])
splits["musique"] = dict(train=[r["id"] for r in mq_train if r["id"] not in cal],
                         calib=sorted(cal), eval=prior["reserved_dev"][:args.n_eval],
                         excluded_seen=prior["pilot"])
assert not set(splits["musique"]["eval"]) & set(prior["pilot"])
# ---- 2Wiki
wk_train = json.loads((raw / "2wiki/train.json").read_text(encoding="utf8"))
wk_dev = json.loads((raw / "2wiki/dev.json").read_text(encoding="utf8"))
rng = random.Random(args.seed)
ids = sorted(r["_id"] for r in wk_train)
pick = rng.sample(ids, args.n_train_2wiki + args.n_calib)
splits["2wiki"] = dict(calib=sorted(pick[:args.n_calib]), train=sorted(pick[args.n_calib:]),
                       eval=sorted(random.Random(args.seed).sample(sorted(r["_id"] for r in wk_dev), args.n_eval)))
# ---- HotpotQA (dev only; e2e evaluation, no relation labels)
hp_dev = json.loads((raw / "hotpotqa/hotpot_dev_distractor_v1.json").read_text(encoding="utf8"))
splits["hotpotqa"] = dict(eval=sorted(random.Random(args.seed).sample(sorted(r["_id"] for r in hp_dev), args.n_eval)))
# smoke subset for E0: first 20 eval ids of each dataset
splits["smoke"] = {ds: s["eval"][:20] for ds, s in splits.items()}
write_json(Path(args.splits) / "splits.json", splits)

# ---- normalise
tables = {"musique": ({**{r["id"]: r for r in mq_train}, **mq_dev}, N.musique),
          "2wiki": ({**{r["_id"]: r for r in wk_train}, **{r["_id"]: r for r in wk_dev}}, N.twowiki),
          "hotpotqa": ({r["_id"]: r for r in hp_dev}, N.hotpot)}
for ds, (table, fn) in tables.items():
    for split in ("train", "calib", "eval"):
        if split not in splits[ds]:
            continue
        recs = [fn(table[i], split) for i in splits[ds][split]]
        write_jsonl(out / f"{ds}_{split}.jsonl", recs)
        nh = Counter(max(h["hop"] for h in r["hops"]) for r in recs)
        miss = sum(any(h["support_text"] is None for h in r["hops"]) for r in recs)
        print(ds, split, len(recs), "levels", dict(sorted(nh.items())), "no_support_para", miss, flush=True)
