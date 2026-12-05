"""Qwen4 GGUF layouts: newer llama.cpp converters merge three projection pairs.

``conversion/qwen4exp.py`` writes one ``[a | b]`` tensor when both halves read the same input:
``attn_qkv_gate`` (qkv|z), ``ssm_beta_alpha`` (beta|alpha) and ``hc_*_down_inject`` (the HC down
projection with the block-inject rows). Older files keep them apart. The name map decides which
tensor the load reads, so a regression here reads the merged rows as one half (or misses the
tensor entirely and refuses to boot) rather than failing loudly.
"""

from __future__ import annotations

import os

import pytest

from freetoken.models.qwen4_exp.gguf import to_gguf

LM = "model.language_model.layers.0."
MERGED = {
    "blk.0.attn_qkv_gate.weight": 12,
    "blk.0.ssm_beta_alpha.weight": 8,
    "blk.0.hc_attn_down_inject.weight": 8,
    "blk.0.hc_ffn_down_inject.weight": 8,
}
SPLIT = {
    "blk.0.attn_qkv.weight": 12,
    "blk.0.attn_gate.weight": 12,
    "blk.0.ssm_beta.weight": 8,
    "blk.0.ssm_alpha.weight": 8,
    "blk.0.hc_attn_down.weight": 8,
    "blk.0.hc_attn_inject.weight": 8,
    "blk.0.hc_ffn_down.weight": 8,
    "blk.0.hc_ffn_inject.weight": 8,
}


def test_merged_layout_maps_every_half_to_the_merged_tensor():
    assert to_gguf(LM + "linear_attn.in_proj_qkv", MERGED) == ("blk.0.attn_qkv_gate",)
    assert to_gguf(LM + "linear_attn.in_proj_z", MERGED) == ("blk.0.attn_qkv_gate",)
    assert to_gguf(LM + "linear_attn.in_proj_b", MERGED) == ("blk.0.ssm_beta_alpha",)
    assert to_gguf(LM + "linear_attn.in_proj_a", MERGED) == ("blk.0.ssm_beta_alpha",)
    for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
        assert to_gguf(f"{LM}{hc}.input_mix_weight_down", MERGED) == (
            f"blk.0.{'hc_attn' if hc.startswith('attn') else 'hc_ffn'}_down_inject",
        )
        assert to_gguf(f"{LM}{hc}.block_inject_weight", MERGED) == (
            f"blk.0.{'hc_attn' if hc.startswith('attn') else 'hc_ffn'}_down_inject",
        )


def test_split_layout_keeps_the_per_half_tensors():
    assert to_gguf(LM + "linear_attn.in_proj_qkv", SPLIT) == ("blk.0.attn_qkv",)
    assert to_gguf(LM + "linear_attn.in_proj_z", SPLIT) == ("blk.0.attn_gate",)
    assert to_gguf(LM + "linear_attn.in_proj_b", SPLIT) == ("blk.0.ssm_beta",)
    assert to_gguf(LM + "linear_attn.in_proj_a", SPLIT) == ("blk.0.ssm_alpha",)
    assert to_gguf(LM + "attn_hyper_connection.input_mix_weight_down", SPLIT) == ("blk.0.hc_attn_down",)
    assert to_gguf(LM + "mlp_hyper_connection.block_inject_weight", SPLIT) == ("blk.0.hc_ffn_inject",)

# ----------------------------------------------------------------------------------------------
# the reader against the model the engine builds, on a real converted file
# ----------------------------------------------------------------------------------------------

GGUF_PATH = os.environ.get("FREETOKEN_QWEN4_MOE_GGUF")


@pytest.mark.needs_weights
@pytest.mark.skipif(not GGUF_PATH, reason="FREETOKEN_QWEN4_MOE_GGUF is not set")
def test_gguf_reader_fills_exactly_the_model_state_dict():
    """Every buffer the engine builds is emitted, and nothing else.

    The oracle is the model itself, not the name table above: a converter layout this
    reader does not know shows up as a missing or extra key (the merged ``attn_qkv_gate``
    layout refused to boot at all before it was read). Set ``FREETOKEN_QWEN4_MOE_GGUF``
    to a converted Qwen4-35B-A3B ``.gguf`` (part 1 of a split, with part 2 beside it).
    """
    import torch

    from freetoken.distributed import set_tp_info, try_get_tp_info
    from freetoken.models.qwen4_exp.gguf import iter_gguf_weights

    from ..qwen4_exp.common import install_quant_config, meta_state_dict

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    install_quant_config(GGUF_PATH)
    state = meta_state_dict(GGUF_PATH)
    loaded = {
        name: tensor
        for name, tensor in iter_gguf_weights(
            GGUF_PATH, torch.device("cpu"),
            include_moe_experts=False, include_non_moe=True, include_vision=False,
        )
    }
    assert set(loaded) == set(state), (
        f"missing={sorted(set(state) - set(loaded))[:6]} extra={sorted(set(loaded) - set(state))[:6]}"
    )
    for name, tensor in loaded.items():
        assert tensor.shape == state[name].shape, name
