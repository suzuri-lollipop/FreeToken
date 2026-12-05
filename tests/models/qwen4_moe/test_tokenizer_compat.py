"""Qwen4 checkpoints must serve from their Jinja-compatible tokenizer tree.

A Qwen4 ``tokenizer_config.json`` names ``Qwen4Tokenizer`` through ``auto_map``: a
``tiktoken``-backed Python encoder that also imports ``xgrammar`` and renders the prompt
itself. The releases ship ``tokenizer-compat/`` beside it for Jinja-template consumers, which
is the tree the engine renders and tokenizes from (and the one the GGUF conversion embeds).
The failure this guards is silent: a release loaded through the root config would arrive
without a chat template, and every request would render without the assistant header.
"""

from __future__ import annotations

import json
import os

import pytest

from freetoken.utils.hf import load_tokenizer

pytest.importorskip("tokenizers")


def _write_checkpoint(root: str) -> str:
    from tokenizers import Tokenizer, models, pre_tokenizers

    compat = os.path.join(root, "tokenizer-compat")
    os.makedirs(compat)
    # root: the shipped shape -- a remote class this release does not carry
    with open(os.path.join(root, "tokenizer_config.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "tokenizer_class": "Qwen4Tokenizer",
                "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]},
            },
            fh,
        )
    tokenizer = Tokenizer(models.WordLevel({"hello": 0, "world": 1, "<|im_end|>": 2}, unk_token="<|im_end|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(os.path.join(compat, "tokenizer.json"))
    with open(os.path.join(compat, "tokenizer_config.json"), "w", encoding="utf-8") as fh:
        json.dump({"tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "<|im_end|>"}, fh)
    with open(os.path.join(compat, "chat_template.jinja"), "w", encoding="utf-8") as fh:
        fh.write("{{ messages[0]['content'] }}")
    return root


def test_root_tokenizer_is_unusable_without_the_remote_file(tmp_path):
    """The premise: transformers cannot build this checkpoint's root tokenizer on its own."""
    from transformers import AutoTokenizer

    root = _write_checkpoint(str(tmp_path / "model"))
    with pytest.raises(OSError):
        AutoTokenizer.from_pretrained(root, trust_remote_code=True)


def test_load_tokenizer_serves_the_compat_subtree(tmp_path):
    root = _write_checkpoint(str(tmp_path / "model"))
    tokenizer = load_tokenizer(root)
    assert tokenizer.chat_template == "{{ messages[0]['content'] }}"
    assert tokenizer("hello world").input_ids == [0, 1]
    assert tokenizer.eos_token_id == 2