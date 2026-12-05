from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Tuple

import torch

from freetoken.layers.quantization import QuantConfig
from freetoken.models.config import (
    mrope_layout_from_rope_params,
    FullAttentionGroupConfig,
    LinearGatedDeltaGroupConfig,
    ModelConfig,
    RotaryConfig,
    SlotStateSpec,
)
from freetoken.models.qwen3_vl.config import parse_vision_config


# The Qwen4 releases this package serves: Qwen3.8-Flash-Next (qwen4_exp) and Qwen4-35B-A3B
# (qwen4_moe, whose transformers classes are Qwen4Exp subclasses with the same forward).
QWEN4_MODEL_TYPES = frozenset({"qwen4_exp", "qwen4_moe"})


@dataclass(frozen=True)
class Qwen4ExpArgs:
    """Qwen4 decoder geometry beyond the generic ModelConfig fields (ModelConfig.qwen4_args)."""

    hidden_size: int
    # Hyper-connections: every layer reads/writes hc_count residual streams [T, hc_count*hidden].
    hc_count: int
    hc_lowrank: int
    # PLE n-gram embedding; layer ids are zero-based decoder layers.
    ple_layer_ids: Tuple[int, ...]
    ple_embed_dim: int
    ple_conv_kernel_size: int
    ngram_size: int
    heads_per_ngram: int
    ngram_vocab_size_base: int
    make_ngram_vocab_size_divisible_by: int
    split_ngram_parts: int
    # n-gram hash windows never cross this token (the eos id); they restart after it.
    ngram_boundary_token_id: int
    # QSA indexer scoring geometry (the slab/ratio geometry lives on the attention group).
    index_n_heads: int
    index_kv_heads: int
    index_head_dim: int
    index_budget: int
    index_ratio: int
    image_token_id: int | None = None
    # GGUF stores ssm_out with its value-head columns in llama.cpp's tiled order
    gdn_out_heads_tiled: bool = False
    # MTP speculative head (text_config.mtp). Record-only: 0 layers when the block is
    # absent, and nothing is built until speculative serving opts in. The head shares
    # embed/lm_head and adds full_attention layers at indices [num_layers, ...).
    mtp_num_layers: int = 0
    mtp_rope_theta: float | None = None
    mtp_use_hidden_state_from_layer: int | None = None
    # Set by extend_config_for_mtp (--speculative mtp): the model attaches the head and
    # the loader keeps the mtp.* dense weights. Distinct from mtp_num_layers, which just
    # records the checkpoint.
    mtp_enabled: bool = False

    @property
    def index_topk_blocks(self) -> int:
        return self.index_budget // self.index_ratio

    @property
    def num_ngram_heads(self) -> int:
        # one head group per n-gram order 2..ngram_size (Qwen3.8: 8 x 2-gram + 8 x 3-gram)
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def ngram_head_dim(self) -> int:
        return self.ple_embed_dim // self.num_ngram_heads

    @property
    def ple_conv_dilation(self) -> int:
        # HF Qwen4ExpTextPLELayer sets the depthwise conv dilation to ngram_size
        return self.ngram_size

    @property
    def ple_conv_state_len(self) -> int:
        return (self.ple_conv_kernel_size - 1) * self.ple_conv_dilation

    @property
    def ple_state_width(self) -> int:
        return self.hc_count * self.hidden_size


PLE_CONV_STATE = "ple_conv"
PLE_NGRAM_STATE = "ple_ngram_ctx"


def ple_slot_states(args: Qwen4ExpArgs) -> Tuple[SlotStateSpec, ...]:
    """Per-request PLE state riding the linear-state slots (see LinearStatePool.slot_states)."""
    if not args.ple_layer_ids:
        return ()
    # ple.py imports this module
    from .ple import PLEConvVerify, PLENgramVerify

    return (
        # dilated-conv left context; replicated (not TP-sharded), model dtype
        SlotStateSpec(
            name=PLE_CONV_STATE,
            shape=(args.ple_state_width, args.ple_conv_state_len),
            layer_ids=args.ple_layer_ids,
            verify=PLEConvVerify,
        ),
        # last ngram_size-1 token ids, shared by every PLE layer; eos = hash boundary
        SlotStateSpec(
            name=PLE_NGRAM_STATE,
            shape=(args.ngram_size - 1,),
            dtype=torch.int32,
            fill_value=float(args.ngram_boundary_token_id),
            verify=PLENgramVerify,
        ),
    )


# HF's Qwen4ExpTextConfig.__post_init__ rewrites the checkpoint's full_attention to its own
# name for the sparse layers, and that name moved: qwen_sparse_attention up to transformers
# 5.17, indexed_attention from 5.18. Both are this repo's full_attention group.
_HF_FULL_ATTENTION = frozenset({"qwen_sparse_attention", "indexed_attention"})


def _layer_types(text: Any) -> list[str]:
    layer_types = getattr(text, "layer_types", None)
    if layer_types is not None:
        return ["full_attention" if t in _HF_FULL_ATTENTION else t for t in layer_types]
    # Fall back to full_attention_interval: every Nth layer (1-indexed) is full.
    interval = int(getattr(text, "full_attention_interval", 4))
    n = int(text.num_hidden_layers)
    return [
        "full_attention" if (i + 1) % interval == 0 else "linear_attention"
        for i in range(n)
    ]


def parse_config(hf_config: Any) -> ModelConfig:
    text = getattr(hf_config, "text_config", hf_config)

    head_dim = (
        getattr(text, "head_dim", None)
        or text.hidden_size // text.num_attention_heads
    )
    num_kv_heads = getattr(text, "num_key_value_heads", text.num_attention_heads)

    rope_params = getattr(text, "rope_parameters", None) or {}
    rope_theta = rope_params.get("rope_theta", getattr(text, "rope_theta", None))
    partial = (
        rope_params.get("partial_rotary_factor")
        or getattr(text, "partial_rotary_factor", None)
        or 1.0
    )
    # int(), not round(): HF configuration_qwen4_exp truncates head_dim * partial.
    rotary_dim = int(head_dim * partial)

    # Text-only serving with the default rope type: the mRoPE sections reduce to standard
    # partial rope, and the unhashable ``mrope_section`` list must not reach get_rope's
    # cache key.
    rope_type = rope_params.get("rope_type", "default")
    rope_scaling = (
        None
        if rope_type in (None, "default")
        else {k: v for k, v in rope_params.items() if not isinstance(v, (list, dict))}
    )

    layer_types = _layer_types(text)
    full_ids = tuple(i for i, t in enumerate(layer_types) if t == "full_attention")
    linear_ids = tuple(i for i, t in enumerate(layer_types) if t == "linear_attention")

    # the engine reads this flag for its MoE strategy decisions; every module takes its own scheme from the QuantConfig when it is built
    expert_scheme = QuantConfig.from_hf(hf_config).scheme_for_name("model.language_model.layers.0.mlp.experts.0.gate_proj")
    expert_quant = "none" if expert_scheme is None else str(expert_scheme.kind)

    # HF stores ple_layer_ids one-indexed (validated upstream as [1, num_layers]).
    ple_layer_ids = tuple(int(i) - 1 for i in (getattr(text, "ple_layer_ids", None) or ()))
    for lid in ple_layer_ids:
        if layer_types[lid] != "linear_attention":
            raise ValueError(f"PLE must sit on a linear_attention layer, got layer {lid}")

    vision_config = parse_vision_config(hf_config)
    full_rotary = RotaryConfig(
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        max_position=text.max_position_embeddings,
        base=rope_theta,
        scaling=rope_scaling,
        mrope_section=(
            list(rope_params["mrope_section"])
            if vision_config is not None and "mrope_section" in rope_params
            else None
        ),
        mrope_layout=mrope_layout_from_rope_params(rope_params),
    )
    full_group = FullAttentionGroupConfig(
        name="full",
        layer_ids=full_ids,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rotary_config=full_rotary,
        index_head_dim=int(text.indexer_head_dim),
        num_index_layers=len(full_ids),
        index_ratio=int(text.indexer_compress_ratio),
    )
    linear_group = LinearGatedDeltaGroupConfig(
        name="linear",
        layer_ids=linear_ids,
        num_key_heads=text.linear_num_key_heads,
        num_value_heads=text.linear_num_value_heads,
        key_head_dim=text.linear_key_head_dim,
        value_head_dim=text.linear_value_head_dim,
        conv_kernel_dim=text.linear_conv_kernel_dim,
        # HF resolves a null output_gate_type to hidden_act; mirror that instead of
        # stringifying None.
        output_gate=str(getattr(text, "output_gate_type", None) or text.hidden_act),
    )
    # Order groups by their first layer id for deterministic iteration.
    groups = tuple(
        sorted(
            (full_group, linear_group),
            key=lambda g: g.layer_ids[0] if g.layer_ids else 1 << 30,
        )
    )

    num_experts = int(getattr(text, "num_experts", 0) or 0)

    # HF accepts int | list here and uses the first entry (modeling_qwen4_exp Qwen4ExpTextNGramEmbedding)
    eos_token_id = text.eos_token_id
    if isinstance(eos_token_id, (list, tuple)):
        eos_token_id = eos_token_id[0]

    # MTP head geometry (record-only; speculative serving validates when enabled). HF may
    # hand back a dict or a nested config object.
    mtp_cfg = getattr(text, "mtp", None) or {}
    if not isinstance(mtp_cfg, dict):
        mtp_cfg = vars(mtp_cfg)
    mtp_theta = mtp_cfg.get("rope_theta")
    mtp_hidden_src = mtp_cfg.get("mtp_use_hidden_state_from_layer")

    qwen4_args = Qwen4ExpArgs(
        hidden_size=text.hidden_size,
        hc_count=int(text.hc_count),
        hc_lowrank=int(text.hc_lowrank),
        ple_layer_ids=ple_layer_ids,
        ple_embed_dim=int(text.ple_embed_dim),
        ple_conv_kernel_size=int(text.ple_conv_kernel_size),
        ngram_size=int(text.ngram_size),
        heads_per_ngram=int(text.heads_per_ngram),
        ngram_vocab_size_base=int(text.ngram_vocab_size_base),
        make_ngram_vocab_size_divisible_by=int(text.make_ngram_vocab_size_divisible_by),
        split_ngram_parts=int(text.split_ngram_parts),
        ngram_boundary_token_id=int(eos_token_id),
        index_n_heads=int(text.indexer_n_heads),
        index_kv_heads=int(text.indexer_kv_heads),
        index_head_dim=int(text.indexer_head_dim),
        index_budget=int(text.indexer_budget),
        index_ratio=int(text.indexer_compress_ratio),
        image_token_id=getattr(hf_config, "image_token_id", None),
        mtp_num_layers=int(mtp_cfg.get("num_hidden_layers", 0) or 0),
        mtp_rope_theta=float(mtp_theta) if mtp_theta is not None else None,
        mtp_use_hidden_state_from_layer=(
            int(mtp_hidden_src) if mtp_hidden_src is not None else None
        ),
    )

    return ModelConfig(
        num_layers=text.num_hidden_layers,
        num_qo_heads=text.num_attention_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        hidden_size=text.hidden_size,
        vocab_size=text.vocab_size,
        intermediate_size=getattr(text, "intermediate_size", 0) or 0,
        hidden_act=text.hidden_act,
        rms_norm_eps=text.rms_norm_eps,
        tie_word_embeddings=bool(getattr(text, "tie_word_embeddings", False)),
        rotary_config=full_rotary,
        num_experts=num_experts,
        num_experts_per_tok=int(getattr(text, "num_experts_per_tok", 0) or 0),
        moe_intermediate_size=int(getattr(text, "moe_intermediate_size", 0) or 0),
        shared_expert_intermediate_size=int(
            getattr(text, "shared_expert_intermediate_size", 0) or 0
        ),
        # Absent from the shipped config; HF Qwen4ExpTextConfig defaults it True and the
        # Qwen3_5MoE block renormalizes unconditionally -- keep the two in agreement.
        norm_topk_prob=bool(getattr(text, "norm_topk_prob", True)),
        moe_enabled=num_experts > 0,
        use_qk_norm=True,
        model_type=getattr(hf_config, "model_type", "qwen4_exp"),
        architectures=getattr(hf_config, "architectures", ["Qwen4ExpForConditionalGeneration"]),
        vision_config=vision_config,
        image_token_id=getattr(hf_config, "image_token_id", None),
        attention_groups=groups,
        expert_quant=expert_quant,
        qwen4_args=qwen4_args,
        slot_states=ple_slot_states(qwen4_args),
    )


__all__ = [
    "PLE_CONV_STATE",
    "PLE_NGRAM_STATE",
    "QWEN4_MODEL_TYPES",
    "Qwen4ExpArgs",
    "extend_config_for_mtp",
    "parse_config",
    "ple_slot_states",
]


def extend_config_for_mtp(config: ModelConfig) -> ModelConfig:
    """Add the synthetic MTP decoder layer (index ``num_layers``) to the full-attention group.

    Called by EngineConfig.model_config only under ``--speculative mtp``. The KV/index
    slab factory and the QSA backend's layer->slot map both read the group's layer_ids,
    so appending the id sizes the extra QSA layer everywhere with no further plumbing.
    The MTP head carries no GDN layer, so the linear group is untouched.
    """
    if config.model_type not in QWEN4_MODEL_TYPES:
        raise ValueError(
            f"--speculative mtp is Qwen4-only for now (model_type={config.model_type})"
        )
    args = config.qwen4_args
    if args.mtp_num_layers != 1:
        raise ValueError(
            f"--speculative mtp needs exactly one MTP layer; config carries {args.mtp_num_layers}"
        )
    mtp_id = config.num_layers
    groups = []
    extended = False
    for g in config.attention_groups:
        if g.kind == "full":
            if mtp_id in g.layer_ids:
                return config  # idempotent
            g = replace(
                g,
                layer_ids=tuple(g.layer_ids) + (mtp_id,),
                num_index_layers=g.num_index_layers + 1,
            )
            extended = True
        groups.append(g)
    if not extended:
        raise ValueError("no full-attention group to host the MTP layer")
    return replace(
        config,
        attention_groups=tuple(groups),
        qwen4_args=replace(args, mtp_enabled=True),
    )
