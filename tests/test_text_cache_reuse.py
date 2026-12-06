"""scripts/precompute/build_text_cache.py: rows reused from several verified caches."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _module():
    spec = importlib.util.spec_from_file_location("build_text_cache", ROOT / "scripts/precompute/build_text_cache.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_text_cache"] = mod
    spec.loader.exec_module(mod)
    return mod


class _Rows:
    def __init__(self, value):
        self.value = value

    def row(self, i, prefix):
        return torch.full((prefix, 4), self.value * 100 + i, dtype=torch.bfloat16)


def _cache(prompts, value, manifest):
    return {"meta": {"manifest_sha256": manifest, "row_shape": [512, 4]}, "index": {p: i for i, p in enumerate(prompts)},
            "lens": np.full(len(prompts), 3, dtype=np.int32), "rows": _Rows(value)}


def test_the_first_cache_holding_a_prompt_supplies_its_row():
    mod = _module()
    reuse = mod._Reuse([_cache(["a", "b"], 1, "m1"), _cache(["b", "c"], 2, "m2")])
    assert set(reuse.index) == {"a", "b", "c"}
    assert reuse.index["b"] == (0, 1) and reuse.index["c"] == (1, 1)
    assert float(reuse.row("b", 3, 0)[0, 0]) == 101 and float(reuse.row("c", 3, 0)[0, 0]) == 201
    assert reuse.manifest == "m1+m2"
    with pytest.raises(ValueError, match="token length differs"):
        reuse.row("a", 5, 7)


def test_reuse_accepts_one_path_or_none():
    mod = _module()
    assert mod._open_reuse(None, "fp", "tok") is None and mod._open_reuse([], "fp", "tok") is None


class _Tok:
    """Counts words + 1 end token; records what it was asked to tokenize."""

    def __init__(self):
        self.seen = []

    def __call__(self, texts, return_mask, add_special_tokens, max_length, padding, truncation):
        self.seen += list(texts)
        n = [len(t.split()) + 1 for t in texts]
        mask = torch.zeros(len(texts), max(n), dtype=torch.long)
        for j, k in enumerate(n):
            mask[j, :k] = 1
        return None, mask


def test_token_lengths_come_from_the_caches_and_only_new_prompts_are_tokenized():
    mod = _module()
    cache = _cache(["a b", "c"], 1, "m1")
    cache["lens"] = np.asarray([3, 2], dtype=np.int32)
    reuse = mod._Reuse([cache])
    tok = _Tok()
    assert mod._token_lengths(["c", "new one two", "a b"], tok, reuse) == [2, 4, 3]
    assert tok.seen.count("new one two") == 1  # reused prompts are only rechecked, not counted from the tokenizer
    cache["lens"][0] = 9  # a cache whose stored counts disagree with the tokenizer is refused
    with pytest.raises(ValueError, match="token counts differ"):
        mod._token_lengths(["a b"], _Tok(), mod._Reuse([cache]))
    assert mod._token_lengths(["x y"], _Tok(), None) == [3]
