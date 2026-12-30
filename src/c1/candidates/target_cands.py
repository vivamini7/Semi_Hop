"""Target candidates B (runbook §1.10): spans of the question and evidence, with provenance.

spaCy NER + noun chunks -> alias-normalised by norm_title -> provenance (doc id, start, end)
-> history targets re-added -> ranked by (frequency, question overlap, entity, recency), cap 12.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

import spacy
from rapidfuzz import fuzz

from c1.io import norm, norm_title

_nlp = None
KEEP = {"PERSON", "GPE", "ORG", "WORK_OF_ART", "DATE", "LOC", "FAC", "EVENT", "NORP", "PRODUCT",
        "LAW", "LANGUAGE"}


def nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    return _nlp


@lru_cache(maxsize=100000)
def _parse(text):
    doc = nlp()(text)
    out = []
    for e in doc.ents:
        if e.label_ in KEEP:
            out.append((e.text, e.start_char, e.end_char, 1))
    for c in doc.noun_chunks:
        # drop determiners / pronoun-only chunks
        toks = [t for t in c if t.pos_ not in ("DET", "PRON")]
        if not toks:
            continue
        s, e = toks[0].idx, toks[-1].idx + len(toks[-1].text)
        out.append((text[s:e], s, e, 0))
    return tuple(out)


_titles = None
_WORD = re.compile(r"\w+(?:[-'’.]\w+)*", re.UNICODE)


def title_set(path=None):
    """Normalised titles of the corpus = entity dictionary for alias normalisation."""
    global _titles
    if _titles is None:
        path = path or Path(__file__).resolve().parents[3] / "data/corpus/pooled.jsonl"
        _titles = set()
        with open(path, encoding="utf8") as f:
            for line in f:
                t = norm_title(json.loads(line)["title"])
                if t:
                    _titles.add(t)
    return _titles


def title_spans(text, max_len=10):
    """Longest non-overlapping word n-grams whose norm_title is a corpus title.
    Handles 'James Butler, 4th Earl of Ormond's father' -> 'James Butler, 4th Earl of Ormond'."""
    titles = title_set()
    toks = []
    for m in _WORD.finditer(text):
        w, s = m.group(), m.start()
        if w.lower().endswith(("'s", "’s")):
            w = w[:-2]
        toks.append((s, s + len(w)))
    out, i = [], 0
    while i < len(toks):
        hit = None
        for j in range(min(len(toks), i + max_len), i, -1):
            s, e = toks[i][0], toks[j - 1][1]
            span = text[s:e]
            if len(norm(span)) > 2 and norm_title(span) in titles and (j - i > 1 or span[:1].isupper()):
                hit = (span, s, e, j)
                break
        if hit:
            out.append(hit[:3])
            i = hit[3]
        else:
            i += 1
    return out


def target_candidates(question, evidence, history, max_b=12):
    qn = set(norm(question).split())
    pool = {}
    sources = [("question", question, len(evidence) + 1)]
    for i, d in enumerate(evidence):  # later evidence = more recent
        sources.append((d["id"], d["text"], i + 1))
        sources.append((d["id"] + ":title", d["title"], i + 1))
    for src, text, recency in sources:
        spans = _parse(text) if not src.endswith(":title") else ((text, 0, len(text), 1),)
        if not src.endswith(":title"):
            spans = tuple((sp, s, e, 2) for sp, s, e in title_spans(text)) + spans  # 2 = title match
        for span, s, e, is_ent in spans:
            key = norm_title(span)
            if not key or len(key) < 2:
                continue
            item = pool.setdefault(key, dict(text=span, src=[], freq=0, ent=0, recency=0))
            item["src"].append(dict(doc=src.split(":")[0], start=s, end=e))
            item["freq"] += 1
            item["ent"] = max(item["ent"], is_ent)
            item["recency"] = max(item["recency"], recency)
            if is_ent and len(span) > len(item["text"]) and not item.get("_ent_text"):
                item["text"], item["_ent_text"] = span, True
    for h in history:  # re-usable previous targets
        b = h["b"]
        key = norm_title(b)
        if key and key not in pool:
            pool[key] = dict(text=b, src=[dict(doc="history", start=0, end=0)], freq=1, ent=1, recency=0)

    def score(k):
        it = pool[k]
        overlap = len(qn & set(k.split()))
        return (it["ent"] * 2 + min(it["freq"], 5) + 2 * overlap + 0.5 * it["recency"])

    ranked = sorted(pool, key=lambda k: (-score(k), k))[:max_b]
    return [dict(text=pool[k]["text"], src=pool[k]["src"][0], key=k) for k in ranked]


def same_target(a, b):
    a, b = norm_title(a), norm_title(b)
    return bool(a) and (a == b or fuzz.ratio(a, b) >= 90)
