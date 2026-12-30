"""Retriever (exclude, pair_search) and gold-mapping sanity checks."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.io import iter_jsonl, norm  # noqa: E402


@pytest.fixture(scope="module")
def ret():
    if not (ROOT / "data/corpus/pooled_e5.npy").exists():
        pytest.skip("corpus not built")
    from c1.retrieval.client import Retriever
    return Retriever()


def test_search_and_exclude(ret):
    hits = ret.search(["Berlin country"], 5)[0]
    assert len(hits) == 5
    top = hits[0]["id"]
    again = ret.search(["Berlin country"], 5, exclude=[[top]])[0]
    assert top not in [h["id"] for h in again]


def test_pair_search_returns_k_without_excluded(ret):
    docs = ret.pair_search([("Berlin", "country"), ("Paris", "country")], [0.7, 0.3], exclude=["0"], k=3)
    assert len(docs) == 3 and "0" not in [d["id"] for d in docs]


def test_gold_paragraph_retrievable_by_title(ret):
    rec = next(iter_jsonl(ROOT / "data/processed/2wiki_eval.jsonl"))
    h = rec["hops"][0]
    ids = [d["title"] for d in ret.search([h["support_title"]], 20)[0]]
    assert h["support_title"] in ids


def test_mapping_answer_in_gold_text():
    rows = [r for r in iter_jsonl(ROOT / "data/labels/gold_chunks.jsonl") if r["split"] == "eval"]
    ok = [a for r in rows if not r["mapping_failed"] for a in r["answer_in_text"] if a is not None]
    assert sum(ok) / len(ok) > 0.95
    assert norm("Żuławski") == "zuławski" or norm("Żuławski") == "zulawski"
