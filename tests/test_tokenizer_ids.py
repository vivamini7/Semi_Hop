"""Option letters must be single tokens right after the assistant prefix (runbook §1.11)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.model import prompts as P  # noqa: E402

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tok():
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", local_files_only=True)
    except OSError:
        pytest.skip("Qwen tokenizer not downloaded")


def test_letters_single_token(tok):
    for L in P.LETTERS:
        assert len(tok.encode(L, add_special_tokens=False)) == 1


def test_letter_after_prompt_is_same_token(tok):
    body, _ = P.relation_prompt("Who?", [], ["country", None])
    prefix = P.chat_text(tok, body)
    base = tok.encode(prefix, add_special_tokens=False)
    for L in P.LETTERS:
        full = tok.encode(prefix + L, add_special_tokens=False)
        assert full[:len(base)] == base, "prefix tokenisation changed"
        assert full[len(base):] == tok.encode(L, add_special_tokens=False), L
