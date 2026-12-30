"""Convert MuSiQue / 2Wiki / HotpotQA to the common schema (runbook §1.6).

Record:
  qid, dataset, split, question, answer, aliases, type,
  paragraphs: [{title, text, is_support}]
  hops: [{hop, sub_question, triple, b, r, b_kind, r_kind, support_title, support_text, answer, deps}]

`hop` is the dependency level (1 + max level of the hops it depends on), so
parallel sub-questions (comparison) share a hop number.  b/r are filled by rule
where the source gives them; MuSiQue natural-language hops get r=None and are
completed by scripts/04_build_pairs.py (LLM extraction).
"""
import re

from rapidfuzz import fuzz

from c1.io import norm, norm_title


def _levels(deps):
    level = {}

    def lv(i, seen=()):
        if i in level:
            return level[i]
        if i in seen:  # cycle guard
            return 1
        level[i] = 1 + max((lv(j, seen + (i,)) for j in deps[i]), default=0)
        return level[i]

    for i in range(len(deps)):
        lv(i)
    return [level[i] for i in range(len(deps))]


# ---------------------------------------------------------------- MuSiQue
def musique(row, split):
    paras = [dict(title=p["title"], text=p["paragraph_text"], is_support=p["is_supporting"])
             for p in row["paragraphs"]]
    steps = row["question_decomposition"]
    answers = [s["answer"] for s in steps]
    hops, deps = [], []
    for i, s in enumerate(steps):
        tmpl = s["question"]
        refs = [int(k) - 1 for k in re.findall(r"#(\d+)", tmpl) if 0 < int(k) <= i]
        refs = list(dict.fromkeys(refs))
        sub = re.sub(r"#(\d+)", lambda m: answers[int(m[1]) - 1] if 0 < int(m[1]) <= i else m[0], tmpl)
        b = r = None
        b_kind = r_kind = None
        if ">>" in tmpl:
            lhs, rel = sub.rsplit(">>", 1)
            b, r = lhs.strip(), rel.strip()
            b_kind = "prev_answer" if refs else "question"
            r_kind = "rule"
        elif refs:
            b = answers[refs[0]] if len(refs) == 1 else [answers[k] for k in refs]
            b_kind = "prev_answer"
        para = row["paragraphs"][s["paragraph_support_idx"]]
        hops.append(dict(sub_question=sub, template=tmpl, triple=None, b=b, r=r,
                         b_kind=b_kind, r_kind=r_kind, support_title=para["title"],
                         support_text=para["paragraph_text"], answer=s["answer"]))
        deps.append(refs)
    for h, lv, d in zip(hops, _levels(deps), deps):
        h["hop"], h["deps"] = lv, d
    return dict(qid="musique_" + row["id"], dataset="musique", split=split,
                question=row["question"], answer=row["answer"],
                aliases=row.get("answer_aliases", []), type=row["id"].split("__")[0],
                paragraphs=paras, hops=hops)


# ---------------------------------------------------------------- 2Wiki
def _same_entity(a, b):
    a, b = norm_title(a), norm_title(b)
    return a == b or fuzz.ratio(a, b) >= 90


def twowiki(row, split):
    paras = []
    sf_titles = {t for t, _ in row["supporting_facts"]}
    for title, sents in row["context"]:
        paras.append(dict(title=title, text=" ".join(s.strip() for s in sents),
                          is_support=title in sf_titles))
    triples = row["evidences"]
    n = len(triples)
    # Hop structure from the 2Wiki question type (evidence order follows the reasoning
    # chain); string-matching object->subject misses Wikidata-label vs title mismatches.
    if row["type"] == "comparison":
        levels, deps = [1] * n, [[] for _ in range(n)]
    elif row["type"] == "bridge_comparison":
        levels = [1, 1] + [2] * (n - 2)
        deps = [[], []] + [[i for i in (0, 1) if _same_entity(triples[i][2], t[0])] or [0, 1]
                           for t in triples[2:]]
    else:  # compositional / inference: sequential chain
        levels, deps = list(range(1, n + 1)), [[]] + [[i - 1] for i in range(1, n)]
    # Support paragraph per triple: best title match; unmatched triples take the
    # leftover supporting paragraph (elimination) when exactly one is left.
    support = [p for p in paras if p["is_support"]]
    assigned = [None] * n
    for j, (s, _, _) in enumerate(triples):
        scored = sorted(((fuzz.ratio(norm_title(p["title"]), norm_title(s)), k)
                         for k, p in enumerate(support)), reverse=True)
        if scored and scored[0][0] >= 85:
            assigned[j] = scored[0][1]
    left = [k for k in range(len(support)) if k not in assigned]
    missing = [j for j in range(n) if assigned[j] is None]
    if len(missing) == 1 and len(left) == 1:
        assigned[missing[0]] = left[0]
    q = norm(row["question"])
    hops = []
    for j, ((s, rel, o), lv, d) in enumerate(zip(triples, levels, deps)):
        best = support[assigned[j]] if assigned[j] is not None else None
        b = s
        # hop-1 target must be a span of the question: prefer the surface title if the
        # Wikidata label is not in the question (e.g. 'Francesca Romana Serra Ridgway').
        if not d and norm(s) not in q and best and norm_title(best["title"]) in q:
            b = re.sub(r"\s*\([^)]*\)\s*$", "", best["title"])
        hops.append(dict(hop=lv, deps=d, sub_question=None, template=None, triple=[s, rel, o],
                         b=b, r=rel, b_kind="prev_answer" if d else "question", r_kind="rule",
                         support_title=best["title"] if best else None,
                         support_text=best["text"] if best else None, answer=o))
    return dict(qid="2wiki_" + row["_id"], dataset="2wiki", split=split,
                question=row["question"], answer=row["answer"], aliases=[],
                type=row["type"], paragraphs=paras, hops=hops)


# ---------------------------------------------------------------- HotpotQA
def hotpot(row, split):
    paras = []
    sf_titles = list(dict.fromkeys(t for t, _ in row["supporting_facts"]))
    for title, sents in row["context"]:
        paras.append(dict(title=title, text=" ".join(s.strip() for s in sents),
                          is_support=title in sf_titles))
    by_title = {p["title"]: p for p in paras}
    q = norm(row["question"])
    if row["type"] == "comparison":
        order = [(t, 1) for t in sf_titles]
    else:  # bridge: the title named in the question is hop 1
        scored = sorted(sf_titles, key=lambda t: -fuzz.partial_ratio(norm_title(t), q))
        order = [(scored[0], 1)] + [(t, 2) for t in scored[1:]]
    hops = [dict(hop=lv, deps=[] if lv == 1 else [0], sub_question=None, template=None,
                 triple=None, b=None, r=None, b_kind=None, r_kind=None, support_title=t,
                 support_text=by_title[t]["text"] if t in by_title else None, answer=None)
            for t, lv in order]
    return dict(qid="hotpot_" + row["_id"], dataset="hotpotqa", split=split,
                question=row["question"], answer=row["answer"], aliases=[],
                type=row["type"], paragraphs=paras, hops=hops)
