"""E3 pooled vs wiki-18 on the SAME states (questions mapped in both corpora, same t).

Differences then come from the corpus (21M distractor chunks vs 254k pooled paragraphs),
not from which questions survived the wiki-18 gold mapping.
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = {r["sid"]: r for r in json.load(open(ROOT / "runs/e3_oracle_query/per_state.json", encoding="utf8"))}
W = {r["sid"]: r for r in json.load(open(ROOT / "runs/e3_oracle_query_wiki18/per_state.json", encoding="utf8"))}
common = sorted(set(P) & set(W))
V = ["main", "b_only", "r_only", "pair", "main+pair", "main+b", "main+r"]


def ci(xs, qs, B=1000):
    by = defaultdict(list)
    for x, q in zip(xs, qs):
        by[q].append(x)
    keys, rng, m = list(by), random.Random(13), []
    for _ in range(B):
        s = [x for k in (rng.choice(keys) for _ in keys) for x in by[k]]
        m.append(sum(s) / len(s))
    m.sort()
    return round(m[25], 3), round(m[975], 3)


out = {}
for g in ("all", "musique", "2wiki", "musique_t1", "musique_t2", "2wiki_t1", "2wiki_t2"):
    ds, _, t = g.partition("_t")
    rows = [s for s in common if (g == "all" or P[s]["dataset"] == ds) and (not t or P[s]["t"] == int(t))]
    if not rows:
        continue
    qs = [s.split("#")[0] for s in rows]
    d = dict(n=len(rows))
    for v in V:
        p = [P[s][v]["recall3"] for s in rows]
        w = [W[s][v]["recall3"] for s in rows]
        d[v] = dict(pooled=round(sum(p) / len(p), 3), wiki18=round(sum(w) / len(w), 3),
                    diff_ci=ci([b - a for a, b in zip(p, w)], qs))
    pm = [W[s]["pair"]["recall3"] - W[s]["main"]["recall3"] for s in rows]
    d["wiki18_pair_minus_main"] = dict(mean=round(sum(pm) / len(pm), 3), ci=ci(pm, qs))
    out[g] = d
json.dump(out, open(ROOT / "runs/e3_oracle_query_wiki18/compare_pooled.json", "w"), indent=1)
print("common states", len(common), "pooled-only", len(set(P) - set(W)), "wiki18-only", len(set(W) - set(P)))
for g, d in out.items():
    print(g, d["n"], {v: (d[v]["pooled"], d[v]["wiki18"]) for v in V}, "w18 pair-main", d["wiki18_pair_minus_main"])
