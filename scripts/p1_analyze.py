"""P1 step 3: correction / corruption tables. The 3B-correct stratum is a 500-unit sample: its counts are
reweighted by w = n_right / 500 so rates are per all ALIGNED units. 95% CI: question-level bootstrap."""
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.io import norm  # noqa: E402

OUT = ROOT / "runs/p1_correction"
RES = OUT / (sys.argv[1] if len(sys.argv) > 1 else "results.jsonl")
METHODS = [m for m in ("A0", "B", "C")]


def hit(v, g):
    v = norm(v or "")
    return bool(v) and v not in ("none", "unknown") and any(
        v == x or (len(x) > 3 and x in v) or (len(v) > 3 and v in x) for x in g)


def is_none(v):
    return norm(v or "") in ("", "none", "unknown", "n a", "null")


U = {(u["qid"], u["slot_id"]): u for u in map(json.loads, open(OUT / "units.jsonl", encoding="utf8")) if u["align"] == "ALIGNED"}
R = {(r["qid"], r["slot_id"]): r for r in map(json.loads, open(RES, encoding="utf8"))}
rows = []
for k, r in R.items():
    u = U[k]
    g = {norm(x) for x in u["gold"] if x}
    row = dict(qid=u["qid"], grp=u["grp"], ds=u["grp"].split("_")[0], hop_pos=u["hop_pos"], remaining=u["remaining"],
               attribute=u["attribute"], ok3=hit(u["pred_3b"], g), none3=is_none(u["pred_3b"]),
               ev=("gold answer in window" if u["gold_in_window"] else
                   "gold doc shown, answer cut" if u["gold_in_docs"] else
                   "gold doc shown, answer not literal" if u["gold_doc_shown"] else "gold doc not shown"),
               in_sample=r["in_sample"], lp=r.get("lp"))
    row["out3"] = "correct" if row["ok3"] else ("NONE" if row["none3"] else "wrong value")
    c = (r.get("lp") or {}).get("conf")
    row["conf_bin"] = None if c is None else min(int(c * 5), 4)
    for m in METHODS:
        if m in r:
            row[m] = hit(r[m]["value"], g)
            row[m + "_act"] = r[m]["action"]
            row[m + "_sec"] = r[m]["sec"]
            row[m + "_none"] = is_none(r[m]["value"])
    rows.append(row)

n_right = sum(1 for x in rows if x["ok3"])
smp = [x for x in rows if x["in_sample"]]
n_right_s = sum(1 for x in smp if x["ok3"])
W = n_right / max(n_right_s, 1)
for x in rows:
    x["w"] = W if x["ok3"] else 1.0


def stats(xs, m):
    xs = [x for x in xs if x["in_sample"] and m in x]
    if not xs:
        return None
    A = sum(x["w"] for x in xs if x["ok3"] and x[m]); C = sum(x["w"] for x in xs if x["ok3"] and not x[m])
    B = sum(x["w"] for x in xs if not x["ok3"] and x[m]); D = sum(x["w"] for x in xs if not x["ok3"] and not x[m])
    N = A + B + C + D
    f = lambda a, b: round(a / b, 3) if b else None  # noqa: E731
    return dict(n_units=len(xs), N_weighted=round(N), acc_3b=f(A + C, N), acc_14b=f(A + B, N),
                correction=f(B, B + D), corruption=f(C, A + C), net_gain=f(B - C, N), oracle=f(A + B + C, N),
                n_wrong3=round(B + D), n_right3=round(A + C), B=round(B), C=round(C, 1))


def boot_gain(xs, m, it=2000):
    xs = [x for x in xs if x["in_sample"] and m in x]
    byq = defaultdict(list)
    for x in xs:
        byq[x["qid"]].append(x)
    qs = list(byq)
    rng = random.Random(0)
    vals = []
    for _ in range(it):
        s = [x for q in (qs[rng.randrange(len(qs))] for _ in qs) for x in byq[q]]
        N = sum(x["w"] for x in s)
        vals.append(sum(x["w"] * ((not x["ok3"] and x[m]) - (x["ok3"] and not x[m])) for x in s) / N)
    vals.sort()
    return [round(vals[int(it * 0.025)], 3), round(vals[int(it * 0.975)], 3)]


out = {}
summ = []
for m in METHODS:
    s = stats(rows, m)
    if s is None:
        continue
    s["net_gain_ci"] = boot_gain(rows, m)
    xs = [x for x in rows if m in x]
    s["sec_per_call"] = round(sum(x[m + "_sec"] for x in xs) / len(xs), 2)
    acts = defaultdict(int)
    for x in xs:
        acts[x[m + "_act"]] += 1
    s["actions"] = dict(acts)
    s["method"] = m
    summ.append(s)
out["overall"] = summ


def table(name, keyf):
    t = []
    groups = defaultdict(list)
    for x in rows:
        kk = keyf(x)
        if kk is not None:
            groups[kk].append(x)
    for kk in sorted(groups, key=str):
        for m in METHODS:
            s = stats(groups[kk], m)
            if s:
                t.append(dict(group=kk, method=m, **s))
    out[name] = t
    with open(OUT / f"correction_by_{name}.csv", "w", newline="", encoding="utf8") as f:
        if t:
            w = csv.DictWriter(f, fieldnames=list(t[0]))
            w.writeheader()
            w.writerows(t)


table("dataset", lambda x: x["grp"])
table("evidence", lambda x: x["ev"])
table("output3b", lambda x: x["out3"])
table("confidence", lambda x: None if x["conf_bin"] is None else f"[{x['conf_bin'] / 5:.1f},{(x['conf_bin'] + 1) / 5:.1f})")
table("hop_pos", lambda x: min(x["hop_pos"], 3))

# 3B confidence as a detector of 3B errors (all ALIGNED units, no sampling)
lp = [x for x in rows if x["lp"]]
if lp:
    def auroc(y, s):
        P = [b for a, b in zip(y, s) if a]; Nn = [b for a, b in zip(y, s) if not a]
        if not P or not Nn:
            return None
        return round(sum((p > n) + 0.5 * (p == n) for p in P for n in Nn) / (len(P) * len(Nn)), 3)
    nn = [x for x in lp if not x["none3"]]
    out["conf_auroc_3b_error_nonNONE"] = auroc([not x["ok3"] for x in nn], [-x["lp"]["conf"] for x in nn])
    nn2 = [x for x in lp if x["none3"]]
    out["pnone_auroc_answer_visible_on_NONE"] = auroc([x["ev"] == "gold answer in window" for x in nn2],
                                                     [-x["lp"]["p_none_first"] for x in nn2])
with open(OUT / "correction_summary.csv", "w", newline="", encoding="utf8") as f:
    w = csv.DictWriter(f, fieldnames=[k for k in summ[0] if k != "actions"] + ["actions"])
    w.writeheader()
    for s in summ:
        w.writerow({**s, "actions": json.dumps(s["actions"])})
json.dump(out, open(OUT / "summary.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)
print(json.dumps(dict(overall=summ, **{k: v for k, v in out.items() if k.startswith(("conf_", "pnone"))}), indent=1))
for name in ("output3b", "evidence", "confidence", "dataset"):
    print("==", name)
    for t in out[name]:
        print(f"  {str(t['group']):38s} {t['method']:3s} n={t['n_units']:4d} 3B={t['acc_3b']} 14B={t['acc_14b']} "
              f"CR={t['correction']} HR={t['corruption']} gain={t['net_gain']}")
