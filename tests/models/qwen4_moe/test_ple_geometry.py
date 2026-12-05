"""Qwen4-35B-A3B PLE geometry against the real checkpoint's own n-gram constants.

With weights, the engine loads the checkpoint's int64 hash buffers (``layer_multipliers``,
``ngram_heads_vocab_sizes``, ``ngram_heads_offsets``) and hashes with those. It re-derives
them only when it has none (``--use-dummy-weight``), and a drifted re-derivation is silent:
the hash still lands in range and returns table rows, just not the rows the model reads.
So the re-derivation is checked against the checkpoint's stored buffers -- an independent
copy of the numbers -- for this family's geometry (10M-row base, 512 padding, one PLE layer),
which is where the exp checkpoint's 20M/128 geometry cannot cover it.

Set ``FREETOKEN_QWEN4_MOE_MODEL`` to the local checkpoint directory to run these. Only
headers and the small int64 tensors are read; the 19 GiB table itself is not.
"""

from __future__ import annotations

import json
import os
import re

import pytest
import safetensors

from freetoken.models.qwen4_exp.config import parse_config
from freetoken.models.qwen4_exp.ple import derive_ngram_hash_constants
from freetoken.models.qwen4_exp.weight import _PLE_ST_DTYPES
from freetoken.utils import cached_load_hf_config

MODEL_PATH = os.environ.get("FREETOKEN_QWEN4_MOE_MODEL")
pytestmark = [
    pytest.mark.needs_weights,
    pytest.mark.skipif(not MODEL_PATH, reason="FREETOKEN_QWEN4_MOE_MODEL is not set"),
]

LM = "model.language_model"
PLE_LAYER = 1  # zero-based: the config's ple_layer_ids is one-indexed [2]
NG_EMBED = f"{LM}.layers.{PLE_LAYER}.ple.ple_embedding"
SHARD_RE = re.compile(rf"^{re.escape(NG_EMBED)}\.ngram_embedding\.shard_(?P<shard>\d+)\.weight$")


def _config():
    return parse_config(cached_load_hf_config(MODEL_PATH))


def _weight_map() -> dict[str, str]:
    with open(os.path.join(MODEL_PATH, "model.safetensors.index.json"), encoding="utf-8") as fh:
        return json.load(fh)["weight_map"]


def _shards() -> dict[int, str]:
    return {
        int(m["shard"]): key
        for key in _weight_map()
        if (m := SHARD_RE.match(key)) is not None
    }


def _tensor(weight_map: dict[str, str], key: str):
    path = os.path.join(MODEL_PATH, weight_map[key])
    with safetensors.safe_open(path, framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def _header(weight_map: dict[str, str], key: str) -> tuple[tuple[int, ...], str]:
    path = os.path.join(MODEL_PATH, weight_map[key])
    with safetensors.safe_open(path, framework="pt", device="cpu") as f:
        sl = f.get_slice(key)
        return tuple(sl.get_shape()), sl.get_dtype()


def _derived(config):
    args = config.qwen4_args
    return derive_ngram_hash_constants(
        vocab_size=config.vocab_size,
        ngram_size=args.ngram_size,
        num_ngram_heads=args.num_ngram_heads,
        ngram_vocab_size_base=args.ngram_vocab_size_base,
        # the checkpoint's ple_layer_index is the position among PLE layers, not the decoder id
        ple_layer_index=args.ple_layer_ids.index(PLE_LAYER),
    )


def test_derived_hash_constants_match_the_checkpoint():
    multipliers, sizes, offsets = _derived(_config())
    weight_map = _weight_map()
    assert _tensor(weight_map, f"{NG_EMBED}.layer_multipliers").tolist() == multipliers
    assert _tensor(weight_map, f"{NG_EMBED}.ngram_heads_vocab_sizes").tolist() == sizes
    assert _tensor(weight_map, f"{NG_EMBED}.ngram_heads_offsets").tolist() == offsets


def test_table_geometry_matches_the_config():
    """Shard count, row width and the padded row total come from the config's PLE fields."""
    config = _config()
    args = config.qwen4_args
    _, sizes, offsets = _derived(config)
    total = offsets[-1] + sizes[-1]
    divisor = args.make_ngram_vocab_size_divisible_by
    padded = -(-total // divisor) * divisor

    shards = _shards()
    assert sorted(shards) == list(range(args.split_ngram_parts))
    weight_map = _weight_map()
    shape, dtype = _header(weight_map, shards[0])
    assert dtype in _PLE_ST_DTYPES, dtype
    assert shape == (padded // args.split_ngram_parts, args.ngram_head_dim)


def test_an_fp8_table_carries_its_scale():
    """load_ple_table refuses an fp8 table without the checkpoint's scalar weight_scale."""
    weight_map = _weight_map()
    shape, dtype = _header(weight_map, _shards()[0])
    assert shape
    if dtype != "F8_E4M3":
        pytest.skip("bf16 PLE table carries no scale")
    scale = _tensor(weight_map, f"{NG_EMBED}.ngram_embedding.weight_scale")
    assert scale.numel() == 1