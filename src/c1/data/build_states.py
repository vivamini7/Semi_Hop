"""Teacher-forced states (runbook §1.9).

State t (1-based hop level) for a question with L levels, t = 1..L+1:
  history  = gold pairs of levels < t, each with the docs it retrieved
  evidence = per previous level: its gold chunks + the top non-gold docs retrieved by
             the same gold-pair query, up to k=3 docs per level (realistic noise)
  gold_pairs = valid pairs of level t; at t = L+1 -> [None] (the "nothing left" option)
  next_gold  = gold chunks of level t; remaining_gold = gold chunks of levels >= t
"""


def pair_text(b, r):
    b = " ".join(b) if isinstance(b, list) else (b or "")
    return b, r or ""


def build_states(rec, gold, pairs, retriever, k=3):
    levels = sorted(set(gold["hop_level"]))
    L = max(levels)
    by_level = {lv: [i for i, x in enumerate(gold["hop_level"]) if x == lv] for lv in levels}
    states, history, evidence, seen = [], [], [], []
    for t in range(1, L + 2):
        items = by_level.get(t, [])
        gp = [pair_text(pairs[i]["b"], pairs[i]["r"]) for i in items] if t <= L else [None]
        states.append(dict(
            sid=f"{rec['qid']}#t{t}", qid=rec["qid"], dataset=rec["dataset"], type=rec["type"],
            t=t, n_levels=L, question=rec["question"], answer=rec["answer"],
            history=[dict(h) for h in history], evidence=[dict(e) for e in evidence],
            gold_pairs=gp, pairs_valid=all(pairs[i]["valid"] for i in items),
            next_gold=[gold["hop_gold"][i] for i in items],
            remaining_gold=[gold["hop_gold"][i] for lv in levels if lv >= t for i in by_level[lv]],
            seen=list(seen)))
        if t > L:
            break
        # advance with the gold pairs of level t
        golds = list(dict.fromkeys(gold["hop_gold"][i] for i in items))
        ret = retriever.pair_search(gp, exclude=seen + golds, k=max(k - len(golds), 0)) if len(golds) < k else []
        docs = [retriever.doc(g) for g in golds] + [{kk: d[kk] for kk in ("id", "title", "text")} for d in ret]
        for (b, r) in gp:
            history.append(dict(b=b, r=r, retrieved=[d["id"] for d in docs]))
        evidence += docs
        seen += [d["id"] for d in docs]
    return states
