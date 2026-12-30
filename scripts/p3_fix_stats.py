"""P3 post-fix: exclude partial parses; labels pointing past the last gold step -> REASON (final/compare slot)."""
import json, re, collections as C
Q = json.load(open("runs/p3_plan_edits/judge_questions.json", encoding="utf8"))
OPS = {"RELATION", "RETARGET", "SPLIT", "MERGE", "DELETE"}
rows = []
for x in Q:
    if not x["parsed_all"]:
        continue
    ng = len([l for l in x["gold"].splitlines() if l.strip()])
    lab = {}
    for k, (L, i) in x["slot_labels"].items():
        if i is not None and i > ng:
            L = "REASON"
        lab[k] = L
    ops = sorted({L for L in lab.values() if L in OPS} | ({"INSERT"} if x["missing"] else set()))
    rows.append(dict(x, fixed_labels=lab, fixed_ops=ops, fixed_ok=not ops))
ok = [r for r in rows if r["fixed_ok"]]; bad = [r for r in rows if not r["fixed_ok"]]
acc = lambda R: round(sum(r["judge"] for r in R) / max(len(R), 1), 3)
S = dict(n=len(rows), excluded_partial=len(Q) - len(rows), plan_ok=len(ok), plan_ok_rate=round(len(ok) / len(rows), 3),
         acc_ok=acc(ok), acc_bad=acc(bad),
         wrong=sum(not r["judge"] for r in rows), wrong_plan_bad=sum(not r["judge"] and not r["fixed_ok"] for r in rows))
S["slot_labels"] = dict(C.Counter(L for r in rows for L in r["fixed_labels"].values()).most_common())
q = C.Counter(o for r in rows for o in r["fixed_ops"])
S["ops"] = {o: dict(n=q[o], acc=acc([r for r in rows if o in r["fixed_ops"]]),
                    only=sum(r["fixed_ops"] == [o] for r in rows)) for o, _ in q.most_common()}
g = C.defaultdict(list)
for r in rows: g[r["grp"]].append(r)
S["by_group"] = {k: dict(n=len(v), ok=round(sum(r["fixed_ok"] for r in v) / len(v), 2),
                         acc_ok=acc([r for r in v if r["fixed_ok"]]), acc_bad=acc([r for r in v if not r["fixed_ok"]]))
                 for k, v in sorted(g.items())}
json.dump(S, open("runs/p3_plan_edits/judge_summary_fixed.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)
print(json.dumps(S, indent=1, ensure_ascii=False))
