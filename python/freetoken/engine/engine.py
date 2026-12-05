from __future__ import annotations

import collections
import contextlib
import errno
import gc
import json
import math
import os
import shutil
import warnings
from datetime import timedelta
from typing import Any, Dict, Iterable, NamedTuple, Tuple

import torch
from freetoken.attention import AttnType, attention_backend_info, create_attention_backend
from freetoken.attention.linear import LinearAttnBackend, gdn_slot
from freetoken.core import Batch, Context, Req, set_global_ctx
from freetoken.distributed import destroy_distributed, enable_pynccl_distributed, get_tp_info, set_tp_info
from freetoken.gpu_select import gpu_identity, nvml_free_bytes
from freetoken.checkpoint.ftw import ftw_tensor_names, is_ftw_checkpoint
from freetoken.layers import OffloadMoELayer, ParallelLMHead, VocabParallelEmbedding, iter_moe_layers, iter_ops, set_rope_device
from freetoken.layers.quantization import LayerKind, QuantBackend, QuantKind, finalize_quant, set_quant_backend
from freetoken.layers.quantization.names import name_set
from freetoken.moe.offload_cache import iter_offload_moe_layers
from freetoken.mm.config import ENCODER_SECTIONS
from freetoken.models import create_model, load_weight
from freetoken.models.weight import ftw_lacks_vision
from freetoken.moe import is_offload_moe_strategy
from freetoken.moe.expert_banks import attach_resident_banks, ftw_banks_compatible, load_expert_banks, pin_probe_enabled
from freetoken.moe.host_banks import PinFailed
from freetoken.moe.locked_fetch import attach_locked_fetch, check_locked_fetch_config, locked_pool_tags, settle_banks, staging_reserve
from freetoken.moe.offload_cache import OffloadMoeCache, attach_offload_moe_cache, bank_layouts
from freetoken.moe.pool_policy import group_layers, make_pools, pool_of_layer, resolve_profile, resolve_scope, split_slots
from freetoken.utils import align_ceil, init_logger, is_sm90_family, is_sm100_family, mem_GB, torch_dtype

from .config import EngineConfig, tp_preflight_error
from .cache_budget import has_explicit_cache_sizing, headroom_growth_eligible
from .graph import GraphRunner, _determine_cuda_graph_bs, get_free_memory
from .sample import BatchSamplingArgs, Sampler
from .spec_protocol import SpecRuntime
from freetoken.kvcache import create_kv_pool, resolve_pool_class
from freetoken.kvcache.format import NONE, KVFormat
from freetoken.kvcache.base import CacheRebuildRejected
from freetoken.kvcache.cache_status import _supports_swa_ratio
from freetoken.kvcache.linear_state_pool import (
    _linear_pool_min_slots, _linear_pool_num_slots, state_pool_bytes,
)

logger = init_logger(__name__)

def _disable_unsafe_cpu_moe_graphs(config: EngineConfig, executor, dtype, tp_cpu_group) -> None:
    safe = torch.tensor([executor.graph_capture_safe(dtype)], dtype=torch.int32)
    if config.tp_info.size > 1:
        torch.distributed.all_reduce(safe, op=torch.distributed.ReduceOp.MIN, group=tp_cpu_group)
    if not safe.item():
        logger.warning_rank0("CPU MoE IO/handshake is not graph-safe on every TP rank for this dtype; disabling decode graphs")
        # Clear explicit sizes too; GraphRunner gives them priority over max_bs, including on rebuild.
        object.__setattr__(config, "cuda_graph_bs", [])
        object.__setattr__(config, "cuda_graph_max_bs", 0)


def _clamp_decode_batch_to_pools(
    config: EngineConfig,
    pool_sizes: list[int],
    tp_cpu_group=None,
    decode_target: str = "gpu",
) -> None:
    """Clamp the decode batch so every GPU-decoded layer's routed experts fit in its pool.

    The slot count is rank-local under an uneven expert shard / the per-rank budget skew,
    so the cap it implies must be agreed across ranks: max_running_req is an admission
    limit every rank's scheduler honors, and a per-rank value would compose different
    batches and wedge a collective. Each rank contributes its own GPU-pool limit (or no
    cap), and the cross-rank MIN clamps every rank to the tightest one. The reduction is
    gated by the caller on len(pools) > 1, which is rank-consistent (pool COUNT comes from
    the checkpoint layouts / layer count, not the per-rank slot bytes), so it cannot hang
    even where decode_target itself resolves differently per rank.
    """
    num_experts = config.model_config.num_experts
    small = [s for s in pool_sizes if s < num_experts]
    _NO_CAP = 1 << 30
    # a decode step routes every row of every request, decode_rows_per_req rows each
    limit = (
        min(small) // (config.model_config.num_experts_per_tok * getattr(config, "decode_rows_per_req", 1))
        if small and decode_target == "gpu"
        else _NO_CAP
    )
    if tp_cpu_group is not None and torch.distributed.get_world_size(group=tp_cpu_group) > 1:
        t = torch.tensor([limit], dtype=torch.int64)
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN, group=tp_cpu_group)
        limit = int(t[0])
    if limit >= _NO_CAP:
        return
    if config.max_running_req > limit:
        logger.warning_rank0(
            f"lowering max_running_req {config.max_running_req} -> {limit} so a decode step "
            f"fits in the smallest GPU MoE slot pool across ranks"
        )
        object.__setattr__(config, "max_running_req", limit)
    if config.cuda_graph_max_bs is None or config.cuda_graph_max_bs > limit:
        object.__setattr__(config, "cuda_graph_max_bs", limit)
    if config.cuda_graph_bs is not None:
        object.__setattr__(config, "cuda_graph_bs", [bs for bs in config.cuda_graph_bs if bs <= limit])


def _require_offload_cache_size(cache_size: int, num_experts: int) -> None:
    """The offload MoE cache needs at least one slot per expert per layer. A too-small size
    (e.g. a bare offload run with moe_cache_size unset and auto disabled) must fail loudly."""
    if cache_size < num_experts:
        raise ValueError(
            f"moe_cache_size={cache_size} is too small: need at least num_experts={num_experts} "
            f"slots. Pass --moe-cache-size/--moe-cache-rate, or use --moe-cache-auto "
            f"(the default for offload/hybrid backends when no cache-sizing flag is given; "
            f"--moe-strategy cpu always sizes its own fixed two-layer buffer and ignores "
            f"cache-sizing flags)."
        )


def _flashinfer_available() -> bool:
    from freetoken.kernel.backend import is_flashinfer_installed

    return is_flashinfer_installed()


def _sgl_flash_attn_available() -> bool:
    from freetoken.kernel.backend import is_rocm

    if is_rocm():
        return False
    try:
        from sgl_kernel.flash_attn import flash_attn_with_kvcache  # noqa: F401
    except Exception as exc:
        detail = next((line.strip() for line in str(exc).splitlines() if line.strip()), "")
        logger.warning_rank0(
            "sgl_kernel.flash_attn is unavailable; auto attention backend falls back to fi "
            f"({type(exc).__name__}: {detail})"
        )
        return False
    return True


def _startup_kv_budget(
    memory_ratio: float,
    init_free_memory: int,
    new_free_memory: int,
    *,
    device_total: int = 0,
    nonpool_overhead_bytes: int = 0,
    weights_bytes: int = 0,
) -> int:
    """Bytes available to the KV pool at startup: ratio-scaled pre-load free memory minus
    what the resident model consumed. With a device total, --memory-ratio caps the engine's
    whole footprint instead: pools get ratio x device minus this rank's resident weights and
    the non-pool CUDA overhead (the floor measured before the first allocation). Kept as a
    pure function so the composition with the pool families' ``solve_num_pages`` stays
    CPU-testable.

    ``weights_bytes`` is the cross-rank MIN reading; the legacy term keeps its historical
    cross-rank MAX delta because that path also has to survive the allocations the other
    ranks made in between. Under an asymmetric footprint only the cap may use the local view."""
    legacy = int(memory_ratio * init_free_memory) - (init_free_memory - new_free_memory)
    if device_total <= 0:
        return legacy
    capped = int(memory_ratio * device_total) - weights_bytes - nonpool_overhead_bytes
    # The cap must never enlarge the plan (co-tenant VRAM can make it the smaller figure).
    return min(legacy, capped)


def _effective_free_bytes(cuda_free: int, nvml_free: int | None) -> int:
    """Whole-device free for pool sizing: NVML wins whenever the CUDA view sees more.

    mem_get_info is per-process-namespace (under WSL2 it misses clients outside the
    namespace); NVML counts the whole device, so the stricter number is the only one a
    physical allocation is guaranteed to fit in. Kept pure so the clamp stays CPU-testable.
    """
    return cuda_free if nvml_free is None else min(cuda_free, nvml_free)


def _nonpool_overhead_bytes(device_total: int, cuda_free: int, cross_rank_min_free: int) -> int:
    """Bytes already committed on this device outside every cache pool before the weights
    load (CUDA context, NCCL buffers, allocator slack); 0 without a usable device total.

    Charged against the --memory-ratio footprint cap like any other resident byte. Clamped
    by the cross-rank MIN free memory: under TP the local reading of a shared consumer must
    never let one rank plan more than the tightest rank can hold."""
    if device_total <= 0 or cuda_free < 0:
        return 0
    return max(0, min(device_total - cuda_free, cross_rank_min_free))


def _inkling2_chunk_cap(per_token: int, headroom: int, current: int) -> int:
    """Largest prefill chunk (1024-multiple, floor 1024) whose activations fit the headroom;
    never grows ``current``. ``per_token`` prices the attention-side terms; the measured
    whole peak runs ~1.7x that (MoE intermediates, allocator retention), so the chunk may
    claim 2/5 of the headroom and the rest stays for graphs and fragmentation."""
    cap = max(1024, headroom * 2 // 5 // per_token) // 1024 * 1024
    return min(current, cap)


_VRAM_MARGIN_GIB_DEFAULT = 2.0
_VRAM_MARGIN_ENV = "FREETOKEN_VRAM_START_MARGIN_GIB"
_VRAM_OVERCOMMIT_ENV = "FREETOKEN_VRAM_ALLOW_OVERCOMMIT"


def _dense_weights_bytes(model) -> int:
    """Exact bytes of every tensor the load path materializes on the device.

    The meta-device state dict is the authoritative footprint: it is TP-sharded exactly
    the way the weights arrive, and offload models exclude the routed experts from it
    (they are served from the offload cache, not the dense weights).
    """
    return sum(int(p.numel()) * p.element_size() for p in model.state_dict().values())


def _vram_margin_gib() -> float:
    raw = os.environ.get(_VRAM_MARGIN_ENV)
    if raw is None or not raw.strip():
        return _VRAM_MARGIN_GIB_DEFAULT
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{_VRAM_MARGIN_ENV} must be a number (GiB), got {raw!r}") from None


def _vram_overcommit_allowed() -> bool:
    return os.environ.get(_VRAM_OVERCOMMIT_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def _vram_startup_refusal(dense_bytes: int, free_bytes: int, margin_gib: float) -> str | None:
    """Refuse to materialize weights when the shared device is short of dense + margin.

    Pure so the gate stays CPU-testable. Returns the error message, or None when it fits.
    """
    need = dense_bytes + int(margin_gib * 1024**3)
    if free_bytes >= need:
        return None
    return (
        f"refusing to start: the dense weights need {mem_GB(dense_bytes)} plus "
        f"{margin_gib:g} GiB of margin (CUDA context, graphs, warmup and the minimum "
        f"pools) = {mem_GB(need)}, but the device reports only {mem_GB(free_bytes)} free - "
        "another client holds the rest of this physical GPU. Continuing would drive the "
        "device past its physical limit; on WSL2 that wedges the driver's GPU sync path "
        "and takes down every client on it (including the co-tenant). Free at least "
        f"{mem_GB(need - free_bytes)} more, stop the co-tenant, lower {_VRAM_MARGIN_ENV}, "
        f"or set {_VRAM_OVERCOMMIT_ENV}=1 to start anyway at your own risk."
    )


def _slot_cache_oom_note(
    config: EngineConfig, *, plan_bytes: int, baseline_free: int, cuda_free: int, detail: str
) -> str:
    """Explain a refused expert slot cache: which free-memory reading to distrust, and the
    flags that shrink the plan. Pure so the wording stays CPU-testable.

    The sizing measured ``baseline_free`` before the weights loaded; ``cuda_free`` is what
    the device still claims at the failed allocation. A refusal with a large ``cuda_free``
    means the reading is not the physical limit -- true under WSL2, where both the CUDA and
    NVML views are per-partition and Windows-side clients of the same GPU are invisible.
    """
    return (
        f"MoE expert slot cache of {mem_GB(plan_bytes)} ({config.moe_cache_size} slots) was "
        f"refused: it was sized from {mem_GB(baseline_free)} free measured before the weights "
        f"loaded (memory_ratio={config.memory_ratio:g}), and the device still reports "
        f"{mem_GB(cuda_free)} free, so that number is not what this process may actually "
        "reserve - under WSL2 both the CUDA and NVML views are per-partition and miss "
        "clients on the Windows side, and without the CUDA VMM API each bank must come from "
        "one contiguous allocation. Stop the co-tenant, free VRAM, or shrink the plan with "
        "--moe-cache-size/--moe-cache-rate (experts), --memory-ratio (whole pool budget) or "
        f"--num-tokens (KV). Original error: {detail}"
    )


def _page_table_width(max_seq_len: int, page_size: int) -> int:
    """Column count for the page table. ``_write_page_table`` writes WHOLE trailing pages, so the
    highest column touched is ``align_ceil(max_seq_len, page_size) - 1`` -- which the 32-alignment
    alone does not cover once page_size > 32 (an unaligned --max-seq-len-override on DSV4's P=128
    or trtllm's forced 64 would index past the row)."""
    return align_ceil(align_ceil(max_seq_len, page_size), 32)


def _seq_limits(config, num_tokens: int) -> tuple[int, int]:
    """(longest request, page-table width). A decode step may widen a request by decode_rows_per_req - 1 provisional rows past its length, so requests get that much less and the table still covers the widened tail."""
    limit = min(config.max_seq_len, num_tokens)
    return limit - (config.decode_rows_per_req - 1), _page_table_width(limit, config.page_size)


def _required_attn_types(model_config) -> frozenset[AttnType]:
    """Backend-driving attention types of this model, from the group-spec walk
    (single source shared with the pool factory and the KV cost model). getattr
    fallbacks: duck-typed test configs may not implement the spec walk; for those,
    dsv4_args marks DSV4 (the real config declares a DSV4 attention group)."""
    specs_fn = getattr(model_config, "kv_cache_group_specs", None)
    if specs_fn is None:
        if getattr(model_config, "dsv4_args", None) is not None:
            return frozenset({AttnType.DSV4})
        return frozenset({AttnType.FULL})
    types = frozenset(
        spec.attn_type for spec in specs_fn() if spec.attn_type.backend_driven
    )
    return types or frozenset({AttnType.FULL})


def _backend_parts_serve(name: str, required: frozenset[AttnType], kv_format: KVFormat = NONE) -> bool:
    return all(
        required <= attention_backend_info(part).supported_types and kv_format.name in attention_backend_info(part).kv_formats
        for part in name.split(",")
    )


_ATTENTION_BACKEND_NAMES = (
    "fa", "fi", "trtllm", "triton", "dsa", "dsv4_sparse", "ernie55_sparse", "m3_sparse", "qsa_sparse",
)


def _backend_requirements_met(name: str, tp_size: int = 1) -> bool:
    infos = [attention_backend_info(part) for part in name.split(",")]
    if tp_size > 1 and any(not i.supports_tp for i in infos):
        return False
    # flashinfer first across ALL parts: the sgl probe logs a "falls back to fi" warning,
    # which would mislead when the candidate is about to fail on flashinfer anyway.
    if any(i.requires_flashinfer for i in infos) and not _flashinfer_available():
        return False
    if any(i.requires_sgl_kernel for i in infos) and not _sgl_flash_attn_available():
        return False
    if any(i.requires_sm100 for i in infos) and not is_sm100_family():
        return False
    return True


def _resolve_auto_attention_backend(
    required: frozenset[AttnType], tp_size: int = 1, kv_format: KVFormat = NONE
) -> str:
    """First candidate (in per-type priority order) whose arch condition holds,
    whose packages are installed, and whose every comma part serves ALL required
    types. Reproduces the historical hardware tree for FULL-only models:
    sm_100 -> trtllm, sm_90+sgl_kernel -> "fa,fi", flashinfer -> fi, else triton.
    Tensor parallelism narrows that to the backends that read TP-local heads."""
    fp8_kv = kv_format.quantized
    candidates: list[tuple[str, bool]] = []
    if AttnType.ERNIE55 in required:
        candidates.append(("ernie55_sparse", True))
    if AttnType.DSV4 in required:
        candidates.append(("dsv4_sparse", True))
    if AttnType.DSV41 in required:
        candidates.append(("dsv41_sparse", True))
    if required & {AttnType.MLA, AttnType.DSA}:
        candidates.append(("dsa", True))
    if AttnType.BSA in required:
        candidates.append(("m3_sparse", True))
    if AttnType.QSA in required:
        candidates.append(("qsa_sparse", True))
    if AttnType.SWA in required:
        candidates.append(("triton", True))
    if AttnType.FULL in required:
        candidates += [
            ("trtllm", is_sm100_family()),
            ("fa,fi", is_sm90_family()),
            ("fi", True),
            ("triton", True),
        ]
    for name, arch_ok in candidates:
        if not arch_ok:
            continue
        if not _backend_parts_serve(name, required, kv_format):
            continue
        if not _backend_requirements_met(name, tp_size):
            continue
        return name
    msg = "No attention backend can serve attention types "
    msg += f"{sorted(t.value for t in required)} with KV format {kv_format.name} on this machine"
    if tp_size > 1:
        msg += (
            f"; with tensor parallelism over {tp_size} ranks only backends that shard their "
            "attention heads qualify"
        )
    if fp8_kv:
        msg += " with a quantized KV cache (--kv-cache-dtype)"
    raise RuntimeError(msg + ".")


def _spec_runner():
    from freetoken.engine.spec_protocol import SPEC_RUNNER
    from freetoken.models.register import _load_attr

    return _load_attr(*SPEC_RUNNER.split(":"))


def _adjust_spec_config(config, override, windowed_kv: bool) -> None:
    """Resolve k and the method's own limits, then check what every speculative method needs of the target."""
    runner = _spec_runner()
    runner.adjust_config(config, override)
    override("spec_slot_states", runner.slot_states(config))
    if windowed_kv:
        raise ValueError(
            "speculative decoding does not support targets with sliding-window or DSV4 window-tier KV yet: "
            "their window frees would release slots a verify step still reads"
        )
    # at config time: the state pool that holds the handlers is built only after the weights load
    if unverified := [s.name for s in config.model_config.slot_states if s.verify is None]:
        raise ValueError(f"speculative decoding does not support per-request state {unverified} yet: it declares no verify handler")
    parts = [p.strip() for p in config.attention_backend.split(",")]
    graph = attention_backend_info(parts[-1]).uniform_extend_graph
    if graph == "host_plan" and len(parts) == 2 and attention_backend_info(parts[0]).uniform_extend_graph == "device":
        # verify steps run on the decode part; a prefill part that captures on device serves them better
        logger.info_rank0(f"speculative decoding: attention backend {config.attention_backend} -> {parts[0]}")
        override("attention_backend", parts[0])
    elif graph == "none":
        raise ValueError(
            f"speculative decoding needs a decode attention backend that captures multi-row graphs "
            f"(fa, triton or fi), got {config.attention_backend!r}"
        )


def _validate_kv_format(config, model_config) -> None:
    kv_format = getattr(config, "kv_format", NONE)
    if not kv_format.quantized:
        return
    pool_cls = resolve_pool_class(model_config)
    if kv_format.name not in pool_cls.kv_formats:
        raise ValueError(f"--kv-cache-dtype {kv_format.name}: {pool_cls.__name__} only stores {sorted(pool_cls.kv_formats)}")
    if config.dtype != torch.bfloat16:
        raise ValueError(f"--kv-cache-dtype {kv_format.name} needs --dtype bfloat16, got {config.dtype}")
    # fp8_e4m3 descales with one static scalar, identical on every rank (the fork's pre-#894
    # behavior). int8_per_token_head computes and reads its scales per rank on its own heads,
    # so no cross-rank agreement is needed either (Strata's int8 KV sharding works the same way).
    if config.tp_info.size != 1 and kv_format.name not in ("fp8_e4m3", "int8_per_token_head"):
        raise ValueError(f"--kv-cache-dtype {kv_format.name} does not support tensor parallelism yet")


def _validate_attention_backend_choice(config, override, required: frozenset[AttnType]) -> None:
    """Config-time type x backend capability check for the resolved (or explicit)
    backend string: every comma part must serve every required type and have its
    packages/arch available. Replaces the per-model gates; in particular this is
    where a DSV4 or MLA checkpoint rejects a generic backend before weights load,
    and where a generic model rejects dsa/dsv4_sparse."""
    from freetoken.attention import validate_attn_backend
    from freetoken.kernel.backend import is_rocm

    # Name membership first (ArgumentTypeError listing the supported names): the CLI already
    # ran this, but the programmatic EngineConfig path reaches here unvalidated and would
    # otherwise die on a bare KeyError from the info lookup below.
    validate_attn_backend(config.attention_backend, allow_auto=False)

    model_config = config.model_config
    tp_size = getattr(config, "tp_size", 1)  # duck-typed test configs omit it
    backend_parts = [p.strip() for p in config.attention_backend.split(",")]
    for part in backend_parts:
        info = attention_backend_info(part)
        missing = required - info.supported_types
        if missing:
            valid = [
                name
                for name in _ATTENTION_BACKEND_NAMES
                if required <= attention_backend_info(name).supported_types
            ]
            missing_names = "/".join(sorted(t.value for t in missing))
            raise ValueError(
                f"{getattr(model_config, 'model_type', 'model')} uses {missing_names} "
                f"attention, which backend {part!r} does not support; valid backends: "
                f"{', '.join(valid)} (or auto), got {config.attention_backend!r}."
            )
        kv_format = getattr(config, "kv_format", NONE)
        if kv_format.name not in info.kv_formats:
            raise ValueError(
                f"--kv-cache-dtype {kv_format.name}: backend {part!r} cannot read that format, "
                f"got {config.attention_backend!r}."
            )
        if AttnType.SWA in required and not info.consumes_attn_spec:
            # SWA models drive window/sinks/sm_scale through the per-call AttentionSpec;
            # a backend that drops it would attend with the wrong window silently.
            raise ValueError(
                f"backend {part!r} does not consume the per-call AttentionSpec that "
                f"SWA models require, got {config.attention_backend!r}."
            )
        if tp_size > 1 and not info.supports_tp:
            # A non-sharding backend would read global head counts against the TP-local KV
            # pool and silently attend over the wrong heads.
            tp_valid = [
                name for name in _ATTENTION_BACKEND_NAMES
                if attention_backend_info(name).supports_tp
            ]
            raise ValueError(
                f"backend {part!r} does not shard attention heads, so it cannot run with "
                f"--tensor-parallel-size {tp_size}; TP supports "
                f"{', '.join(tp_valid)} (or auto), got {config.attention_backend!r}."
            )

    # An explicitly-selected backend may require a package that isn't installed. Auto
    # never resolves to one of these when its package is missing, so this only fires for
    # explicit --attention-backend choices.
    for part in backend_parts:
        info = attention_backend_info(part)
        if info.requires_flashinfer and not _flashinfer_available():
            if is_rocm():
                raise RuntimeError(
                    f"Attention backend {part!r} uses CUDA-only FlashInfer kernels "
                    "unavailable on ROCm; use --attention-backend auto or triton."
                )
            raise RuntimeError(
                f"Attention backend {config.attention_backend!r} requires flashinfer, which is "
                "not installed. Install it with `pip install 'freetoken[fi]'` (or "
                "'freetoken[accel]'), or use --attention-backend triton."
            )
        if info.requires_sgl_kernel and not _sgl_flash_attn_available():
            if is_rocm():
                raise RuntimeError(
                    f"Attention backend {part!r} uses CUDA-only sgl_kernel kernels "
                    "unavailable on ROCm; use --attention-backend auto or triton."
                )
            raise RuntimeError(
                f"Attention backend {config.attention_backend!r} requires sgl_kernel, which is "
                "not installed. Install it with `pip install 'freetoken[sgl]'` (or "
                "'freetoken[accel]'), or use --attention-backend triton."
            )
        if info.requires_sm100 and not is_sm100_family():
            raise RuntimeError(
                f"Attention backend {config.attention_backend!r} requires a compute capability "
                "10.x GPU: flashinfer's trtllm-gen kernels ship sm_100a/103a cubins only. "
                "Use --attention-backend fi (or triton) instead."
            )

    if required & {AttnType.MLA, AttnType.DSA}:
        # Plain MLA/DSA runs on page_size 1; the kpool indexer layout needs 64.
        _kpool_ratio = max(
            (s.index_ratio for s in model_config.kv_cache_group_specs() if s.mla),
            default=1,
        )
        want_page = 64 if _kpool_ratio > 1 else 1
        if config.page_size != want_page:
            logger.warning_rank0(
                f"Page size {config.page_size} is auto-adjusted to {want_page} "
                f"for latent-KV attention."
            )
            override("page_size", want_page)

    for part in backend_parts:
        info = attention_backend_info(part)
        if info.page_sizes is not None and config.page_size not in info.page_sizes:
            override("page_size", info.page_sizes[-1])
            logger.warning_rank0(
                f"Page size is overridden to {info.page_sizes[-1]} for the {part} backend"
            )


def _host_embedding_keys(model, config: EngineConfig) -> frozenset[str]:
    """State-dict keys of the tables --embed-weights host keeps in pinned host RAM."""
    if config.embed_weights != "host":
        return frozenset()
    # a tied LM head reads its whole table every step, so that table stays on the GPU
    tied = {id(op.tied_embedding) for op in iter_ops(model) if isinstance(op, ParallelLMHead) and op.tied_embedding is not None}
    tables = {
        id(op.weight) for op in iter_ops(model) if type(op) is VocabParallelEmbedding and id(op) not in tied and not op.quant_method.online
    }
    keys = frozenset(key for key, t in model.state_dict().items() if id(t) in tables)
    if not keys and tied:
        raise ValueError(
            "--embed-weights host: this model's embedding table is tied to its LM head, which reads the whole table "
            "every step; serve it with --embed-weights gpu"
        )
    if not keys:
        raise ValueError(
            f"--embed-weights host: {type(model).__name__} has no plain embedding table to move (an --online-quant "
            "table stays on the GPU); serve it with --embed-weights gpu"
        )
    return keys


def _online_quant_keys(model, config: EngineConfig) -> frozenset[str]:
    """State-dict keys of the bf16 weights an online quant method converts in finalize; they load to host RAM so the GPU holds one of them at a time."""
    if not config.online_quant:
        return frozenset()
    to_checkpoint = config.model_config.quant.name_map.to_checkpoint
    ops = [op for op in iter_ops(model) if getattr(op, "quant_method", None) is not None and op.quant_method.online]
    names = [name for op in ops for name in to_checkpoint(op.prefix)]
    missed = [p for p in config.online_quant_modules if not any(map(name_set((p,)), names))]
    if missed:
        example = to_checkpoint(next(op.prefix for op in iter_ops(model) if getattr(op, "prefix", "")))[0]
        raise ValueError(
            f"--online-quant-modules: no layer --online-quant {config.online_quant} converts matches {', '.join(missed)}; "
            f"give the checkpoint's module names, e.g. {example!r}"
        )
    if not ops:
        raise ValueError(
            f"--online-quant {config.online_quant}: {config.model_path} has no layer it converts; the checkpoint quantizes "
            "its Linear layers and tables, or they must stay as stored"
        )
    weights = {id(op.weight) for op in ops}
    return frozenset(key for key, t in model.state_dict().items() if id(t) in weights)


def _pinned_copy(key: str, t: torch.Tensor) -> torch.Tensor:
    from freetoken.kernel.pinned import alloc_pinned_tensor

    try:
        host = alloc_pinned_tensor(*t.shape, dtype=t.dtype)
    except RuntimeError as exc:
        raise PinFailed(
            f"cudaHostAlloc refused {t.nbytes / 2**20:.0f} MiB for {key} (--embed-weights host); "
            "free host RAM or serve with --embed-weights gpu"
        ) from exc
    host.copy_(t)
    return host


def _make_dummy_weight_state_dict(
    model_state: Dict[str, torch.Tensor],
    *,
    device: torch.device,
    host_keys: frozenset[str] = frozenset(),
    staged_keys: frozenset[str] = frozenset(),
) -> Dict[str, torch.Tensor]:
    state_dict: Dict[str, torch.Tensor] = {}
    fp8_dtypes = (torch.float8_e4m3fn, torch.float8_e5m2)
    for key, param in model_state.items():
        if param.dtype in fp8_dtypes:
            # torch.randn is not implemented for fp8; fill via a uint8 view with small
            # codes (avoid NaN/inf fp8 encodings). Lets dummy-weight startup work for
            # block-fp8 models (the dense fp8 linears are fp8 regardless of moe_strategy).
            t = torch.empty(param.shape, dtype=param.dtype, device=device)
            t.view(torch.uint8).random_(0, 16)
            state_dict[key] = t
        elif param.dtype.is_floating_point or param.dtype.is_complex:
            state_dict[key] = torch.randn(param.shape, dtype=param.dtype, device=device)
        elif param.dtype == torch.uint8 and key.endswith("weight_scale_inv"):
            # MXFP8 e8m0 exponent codes: 127 encodes scale 1.0; zeros would collapse
            # every scale to 2^-127 and zero the model. Scoped BY NAME: other uint8
            # buffers are packed payloads whose bytes mean something else entirely
            # (GGUF blocks embed fp16 scales -- 0x7F7F is fp16 NaN), so they
            # keep the benign all-zeros fill below.
            state_dict[key] = torch.full(param.shape, 127, dtype=param.dtype, device=device)
        else:
            state_dict[key] = torch.zeros(param.shape, dtype=param.dtype, device=device)
        if key in host_keys:
            state_dict[key] = _pinned_copy(key, state_dict[key])
        elif key in staged_keys:
            state_dict[key] = state_dict[key].cpu()
    return state_dict


class WeightLoadError(RuntimeError):
    """The checkpoint itself could not be read. Resource and config failures keep their own type."""


def _is_resource_failure(exc: Exception) -> bool:
    if isinstance(exc, (torch.OutOfMemoryError, MemoryError, PinFailed)):
        return True
    # an anonymous mmap that does not fit raises ENOMEM, not MemoryError
    if isinstance(exc, OSError) and exc.errno == errno.ENOMEM:
        return True
    # torch has no type for a failed CPU allocation
    return isinstance(exc, RuntimeError) and "DefaultCPUAllocator" in str(exc)


@contextlib.contextmanager
def _weight_load_context():
    """Wrap a checkpoint read so the startup failure reason (log and /health) starts with WeightLoadError."""
    try:
        yield
    except Exception as exc:
        if _is_resource_failure(exc):
            raise
        raise WeightLoadError(f"{type(exc).__name__}: {exc}") from exc


def _materialize_loaded_weight_state_dict(
    model_state: Dict[str, torch.Tensor],
    weights: Iterable[Tuple[str, torch.Tensor]],
    *,
    device: torch.device,
    host_keys: frozenset[str] = frozenset(),
    staged_keys: frozenset[str] = frozenset(),
) -> Dict[str, torch.Tensor]:
    state_dict: Dict[str, torch.Tensor] = {}
    for key, weight in weights:
        expected = model_state.get(key)
        if expected is None:
            # NOTE: the quant scheme may declare no input_scale for a layer whose FTW still stores one
            if key.endswith(".input_scale"):
                continue
            state_dict[key] = weight.to(device=device)
        elif key in host_keys:
            state_dict[key] = _pinned_copy(key, weight.to(dtype=expected.dtype))
        elif key in staged_keys:
            state_dict[key] = weight.to(device="cpu", dtype=expected.dtype)
        else:
            state_dict[key] = weight.to(device=device, dtype=expected.dtype)
    return state_dict


class ForwardOutput(NamedTuple):
    next_tokens_gpu: torch.Tensor
    next_tokens_cpu: torch.Tensor
    copy_done_event: torch.cuda.Event


class Engine:
    def __init__(self, config: EngineConfig):
        assert not torch.cuda.is_initialized()
        set_tp_info(rank=config.tp_info.rank, size=config.tp_info.size)
        set_quant_backend(_adjust_ftw_quant_backend(config.model_path, QuantBackend.parse(config.quant_backend)))

        from freetoken.gpu_select import bind_assigned_gpu

        self.device = bind_assigned_gpu(config.tp_info.rank)
        # before the first CUDA allocation below: probes the VMM-backed allocator on this device
        _ensure_expandable_segments(self.device)
        # set BEFORE _adjust_config: the config pass gates the MoE staging-buffer
        # invariants (hit-D2D / decode fetch overlap) on it, and a piped chunk must
        # never share those buffers with the decode graph's fetch overlap -- concurrent
        # writers into one pinned staging region is a heap corruption, not a race.
        self.piped_prefill = os.environ.get("FREETOKEN_PIPED_PREFILL", "0") == "1"
        # Duty-cycle yield between chunk layers while decodes run (see
        # OffloadMoeCache.prefill_yield_ms); the scheduler refreshes decode_running.
        self.prefill_yield_ms = max(0.0, float(os.environ.get("FREETOKEN_PREFILL_YIELD_MS", "0") or 0))
        self.decode_running = False
        if self.piped_prefill:
            # Piped prefill runs a second NCCL comm (the pipe's torch group) concurrent
            # with the decode graph's collectives. NCCL kernels spin for their peer and
            # an uncapped comm can occupy every SM: rank A's pipe kernel then starves
            # rank A's decode kernel that rank B's decode is waiting on -- a measured
            # cross-rank deadlock (watchdog at collective #394, both streams spinning).
            # Cap each collective at 4 CTAs so a spinner always leaves the SMs open.
            # Measured cost: none (decode tps unchanged at tp2 on this model).
            os.environ.setdefault("NCCL_MAX_CTAS", "4")
            if config.tp_info.size > 1:
                # The shm one-shot AR bakes a RESIDENT spin kernel into the bs>=2 decode
                # graphs: it holds the SMs until the peer's decode arrives, so the pipe's
                # concurrent NCCL collective never gets a CTA, its host thread blocks in
                # the MoE plan's stream sync, and both ranks wedge (measured tp2, cold
                # 16k prompt). NCCL_MAX_CTAS cannot cap a kernel that is not NCCL's.
                # Plain NCCL also keeps PLE's decode fill on wait-sync instead of the
                # launch-gating path, whose blocking D2H stalls the issue loop the same way.
                from freetoken.distributed.shm_ar import shm_ar_enabled

                if shm_ar_enabled():
                    logger.info_rank0(
                        "piped prefill under TP: disabling the shm one-shot AR "
                        "(its resident decode spin kernel starves the pipe's collectives)"
                    )
                os.environ["FREETOKEN_SHM_AR"] = "0"
        _adjust_config(config)
        torch.manual_seed(42)
        # Piped prefill (FREETOKEN_PIPED_PREFILL, Strata PIPED_CONCURRENT port): prefill
        # chunks leave this stream entirely and run on engine.prefill_stream (default
        # priority) from their own thread, so THIS stream -- decode graph replays -- gets
        # the high-priority range: the GPU schedules decode kernels ahead of queued
        # prefill work, which is the whole ITL story. Without piping the priority is a
        # no-op (single stream, same order as before).
        try:
            self.stream = torch.cuda.Stream(
                device=self.device, priority=-1 if self.piped_prefill else 0
            )
        except (ValueError, RuntimeError):  # device exposes no priority range
            self.stream = torch.cuda.Stream(device=self.device)
            self.piped_prefill = False
            logger.warning_rank0(
                "FREETOKEN_PIPED_PREFILL: CUDA stream priorities unavailable on this "
                "device, piping disabled (decode replays stay on the default priority)"
            )
        self.prefill_stream = (
            torch.cuda.Stream(device=self.device) if self.piped_prefill else None
        )
        torch.cuda.set_stream(self.stream)
        self.dtype = config.dtype
        self.config = config  # retained for runtime cache rebuild (rebuild_runtime_cache)
        self._mem_view_warned = False  # one-time rank0 warning when the CUDA/NVML free views diverge
        # KV pool family fixed at construction from the model config: its classmethods own the
        # page-token geometry and cost arithmetic the engine needs BEFORE the pool exists
        # (num_pages sizing, --moe-cache-auto); the instance owns rebuild/validation after.
        self._pool_cls = resolve_pool_class(config.model_config)
        self.ctx = Context(config.page_size)
        set_global_ctx(self.ctx)

        self.tp_cpu_group = self._init_communication(config)
        if self.piped_prefill and config.tp_info.size > 1:
            # The pipe thread's chunk forwards reduce concurrently with the decode
            # replays, so they need their own comm (see enable_pipe_distributed).
            from freetoken.distributed import enable_pipe_distributed

            if enable_pipe_distributed(config.tp_info, self.tp_cpu_group,
                                       config.distributed_timeout):
                logger.info_rank0("piped prefill: dedicated torch NCCL group ready")
        if os.environ.get("FREETOKEN_LAYER_SPLIT") == "1" and config.tp_info.size > 1:
            from freetoken.distributed import split_p2p_group

            if split_p2p_group() is None:
                # gloo host-staged P2P cannot be captured; keep split decode eager
                object.__setattr__(config, "cuda_graph_bs", [])
                object.__setattr__(config, "cuda_graph_max_bs", 0)
        free_min, free_max = self._sync_get_memory()
        init_free_memory = free_max  # startup KV sizing keeps cross-rank MAX (unchanged)
        self._init_free_memory = init_free_memory  # reused by the GDN-pool budget settle
        self._baseline_free = free_min  # rebuild baseline: cross-rank MIN, deterministic across ranks
        # Whole-device VRAM this process may plan against. --memory-ratio caps the TOTAL
        # footprint against it (weights + pools + overhead), so the ratio stays meaningful
        # even though most of the device is already committed. torch's per-device total is
        # the whole card and follows the bound ordinal, so unlike NVML's physical list it
        # cannot be misindexed by a preset CUDA_VISIBLE_DEVICES or a UUID assignment.
        self._device_total = int(torch.cuda.get_device_properties(self.device).total_memory)
        # Bytes the CUDA context / NCCL / allocator hold outside every pool, measured before
        # the weights load; charged against the ratio cap like any other resident byte.
        self._nonpool_overhead_floor = _nonpool_overhead_bytes(
            self._device_total, torch.cuda.mem_get_info(self.device)[0], free_min
        )
        # Latched BEFORE _init_offload_moe_cache resolves --moe-cache-auto, which writes the
        # resolved size back into config.moe_cache_size; reading the config at the growth gate
        # instead would see that size as user-pinned and skip the growth on every auto run.
        self._moe_sizing_explicit = has_explicit_cache_sizing(
            config.moe_cache_size, config.moe_cache_rate
        )
        logger.info_rank0(f"Free memory before loading model: {mem_GB(init_free_memory)}")

        # Resolve the (possibly uneven, bandwidth-weighted) expert TP shard BEFORE the
        # model is built: MoE configs are baked at layer construction and every bank,
        # slot-cache row and kernel shape derives from them.
        self._resolve_expert_shard_weights(config)
        self._resolve_dense_shard_weights(config)

        # ======================= Model initialization ========================
        set_rope_device(self.device)
        # Embedding W8A16 default: the embedding layers read a module-level flag at
        # construction (they have no config handle), so resolve the CLI knob first.
        from freetoken.layers.embedding import set_w8a16_embed_default

        set_w8a16_embed_default(config.embed_fp8)
        with torch.device("meta"), torch_dtype(config.dtype):
            self.model = create_model(config.model_config)
        # Pre-weight gate: refuse before materializing a byte when the physical device
        # (NVML-clamped, whole-device) is short of dense + margin. On a multi-client GPU
        # (WSL2) overcommitting the device does not fail only our allocation - it wedges
        # the driver's GPU sync path and takes down every client on it, co-tenant included.
        # Refusing here costs one CUDA context; failing later costs the co-tenant.
        if _vram_overcommit_allowed():
            logger.warning_rank0(
                f"{_VRAM_OVERCOMMIT_ENV} is set: skipping the startup VRAM gate - the "
                "shared device can be driven past its physical limit and every client "
                "on it can die"
            )
        else:
            free_now, _ = self._sync_get_memory()
            refusal = _vram_startup_refusal(
                _dense_weights_bytes(self.model), free_now, _vram_margin_gib()
            )
            if refusal:
                logger.critical_rank0(refusal)
                raise RuntimeError(refusal)
        self._load_weights(config)
        if config.active_encoders:
            from freetoken.models.blocks import SupportsMultimodal

            if not isinstance(self.model, SupportsMultimodal):
                raise TypeError(
                    f"{type(self.model).__name__} has encoders registered but lacks the SupportsMultimodal hooks; "
                    "run with --text-model-only"
                )
            # before the residency snapshot, so streamed blocks are not charged as resident weights
            self.model.place_encoder_weights(config.mm.encoder_weights)
        # draft weights load before any pool is sized, so every free-memory read below counts them
        self.spec: SpecRuntime | None = _spec_runner()(config, self) if config.speculative_algorithm is not None else None
        post_weights_free = self._sync_get_memory()[0]
        self._weights_bytes = self._baseline_free - post_weights_free
        # Pool-budget baseline for the desktop cache sliders: free VRAM after the weights are
        # resident but before ANY runtime cache pool (MoE expert cache below, KV pages, GDN
        # state) is allocated. This is the stable "if all free VRAM went to one pool" budget —
        # unlike a query-time mem_get_info it doesn't drift with allocator caching, CUDA
        # graphs, or other processes. Cross-rank MIN, deterministic across ranks.
        self._post_weights_free = post_weights_free
        self.moe_offload_cache = None
        self.cpu_moe_executor = None
        # MoE slot geometry, filled by _init_offload_moe_cache; a rebuild (validate_rebuild)
        # reads it before the cache exists, so the attributes must exist.
        self._moe_layer_slot_bytes: dict = {}
        self._moe_pool_groups: list = []
        self._moe_expert_counts = None
        self._moe_slot_limit = None
        # Deferred PLE host fill from the last forward_batch; the scheduler runs it
        # post-drain (run_pending_host_fill), and the next forward flushes any leftover.
        self._pending_host_fill = None
        # Host-side auxiliary stores (--embed-weights host tables, qwen4_exp's pinned PLE table): after the weights so a
        # load failure is not masked, before the MoE offload cache so the bank residency
        # planning sees the pin quota the table already spent.
        # weight is None on a table the W8A16 embed finalize already rewrote to fp8 and dropped
        # the bf16 master of; that path runs only for CUDA tables, so None is never a host table.
        # An online-quant rewrite likewise replaces the host master, so skip those too.
        host_embeds = [
            op
            for op in iter_ops(self.model)
            if type(op) is VocabParallelEmbedding
            and op.weight is not None
            and not op.quant_method.online
            and not op.weight.is_cuda
        ]
        self._host_tables_bytes = sum(op.weight.nbytes for op in host_embeds)
        if host_embeds:
            logger.info_rank0(f"Embedding tables in pinned host RAM (--embed-weights host): {mem_GB(self._host_tables_bytes)}")
        if hasattr(self.model, "load_host_tables"):
            with _weight_load_context():
                self._host_tables_bytes += int(self.model.load_host_tables(config) or 0)
        if is_offload_moe_strategy(config.moe_strategy):
            self._init_offload_moe_cache(config)
        if hasattr(self.model, "prepare_for_runtime"):
            self.model.prepare_for_runtime()
        self.encoder_cache = None
        self.mm_processor = None
        if config.active_encoders:
            from freetoken.mm.encoder_cache import EncoderCache
            from freetoken.mm.processor import get_mm_processor

            self.mm_processor = get_mm_processor(config.model_path, config.mm)
            self.encoder_cache = EncoderCache(storage=config.mm.embed_cache_device)
            logger.info_rank0(
                f"Multimodal enabled: {type(self.mm_processor).__name__}, encoders "
                f"{[e.kind for e in config.active_encoders]} on {config.mm.encoder_weights}, serving {sorted(config.served_modalities)}"
            )
            self._warmup_encoders()
        elif any(getattr(config.hf_config, key, None) is not None for key in ENCODER_SECTIONS):
            logger.info_rank0(
                "Multimodal disabled: --text-model-only"
                if config.mm.text_model_only
                else "Multimodal disabled: --mm-disable"
                if config.mm.disabled_encoders
                else "Multimodal disabled: no encoder registered for this architecture"
            )

        # ======================= KV cache initialization ========================
        new_free = self._sync_get_memory()[1]
        # The engine measures the budget and settles the sibling GDN state pool's bytes
        # off it; the KV pool family owns every geometry-specific formula behind the rest.
        available_memory = _startup_kv_budget(
            config.memory_ratio,
            init_free_memory,
            new_free,
            device_total=self._device_total,
            nonpool_overhead_bytes=self._nonpool_overhead_floor,
            weights_bytes=self._weights_bytes,
        )
        available_memory -= state_pool_bytes(config)
        if self.spec is not None:
            # the pool solves pages from its own cost; hand it the share its pages get next to the draft's
            spec_fixed, draft_page = self._spec_budget(config)
            page_bytes, fixed_bytes = self._pool_cls.kv_cost(config)[:2]
            available_memory = fixed_bytes + (available_memory - spec_fixed - fixed_bytes) * page_bytes // (page_bytes + draft_page)
        self.num_pages = self._pool_cls.solve_num_pages(config, available_memory)
        num_tokens = self.num_pages * config.page_size
        # Split mode: KV uses full heads (model is TP1-width, layers split across GPUs)
        _split_kv = os.environ.get("FREETOKEN_LAYER_SPLIT") == "1" and config.tp_info.size > 1
        if _split_kv:
            from freetoken.distributed import DistributedInfo as _DI
            from freetoken.distributed import info as _dinfo
            _saved_cfg_tp = config.tp_info
            _saved_global_tp = _dinfo._TP_INFO
            object.__setattr__(config, "tp_info", _DI(rank=0, size=1))
            _dinfo._TP_INFO = _DI(rank=0, size=1)
        self.ctx.kv_cache = self.kv_cache = create_kv_pool(
            # A quantized pool stores below the model dtype; it takes its dtype from the
            # config so the allocation and the reported capacity can never disagree.
            config,
            self.num_pages,
            device=self.device,
            dtype=getattr(config, "kv_dtype", self.dtype),
        )

        if _split_kv:
            object.__setattr__(config, "tp_info", _saved_cfg_tp)
            _dinfo._TP_INFO = _saved_global_tp
        # ======================= Linear (GatedDeltaNet) state initialization ========================
        linear_group = config.model_config.linear_attention_group()
        if linear_group is None and config.slot_states:
            # A draft (ERNIE DSpark) keeps per-request context state on these slots even
            # though the target has no GDN tower; a zero-layer group carries just the
            # slot_states (its conv/recurrent tensors are empty).
            from freetoken.models.config import LinearGatedDeltaGroupConfig

            linear_group = LinearGatedDeltaGroupConfig(
                name="spec_state", layer_ids=(), num_key_heads=1, num_value_heads=1,
                key_head_dim=1, value_head_dim=1, conv_kernel_dim=2, output_gate="silu",
            )
        if linear_group is not None:
            from freetoken.kvcache.linear_state_pool import LinearStatePool

            self.linear_state_pool = LinearStatePool(
                group=linear_group,
                num_slots=_linear_pool_num_slots(config),
                dtype=self.dtype,
                device=self.device,
                tp_size=config.tp_info.size,
                slot_states=config.slot_states,
            )
            self.ctx.linear_state_pool = self.linear_state_pool
        else:
            self.linear_state_pool = None

        # ======================= Page table initialization ========================
        # NOTE: 1. aligned to 128 bytes; 2. store raw locations instead of pages
        self.max_seq_len, aligned_max_seq_len = _seq_limits(config, num_tokens)
        self.ctx.page_table = self.page_table = torch.zeros(  # + 1 for dummy request
            (config.max_running_req + 1, aligned_max_seq_len),
            dtype=torch.int32,
            device=self.device,
        )
        # Pools routed by the shared table but deriving reads through their own mappings (DSV4)
        # re-point here (and again on any table realloc). The graph-input snapshot that reads
        # through them belongs to the attention backend, built later in init_capture_graph.
        self.kv_cache.attach_page_table(self.page_table)

        # ======================= Attention backend initialization ========================
        self.ctx.attn_backend = self.attn_backend = create_attention_backend(
            config.attention_backend, config.model_config
        )
        self.linear_backend = LinearAttnBackend(self.device, self.linear_state_pool) if self.linear_state_pool is not None else None

        # ======================= Sampler initialization ========================
        self.sampler = Sampler(self.device, config.model_config.vocab_size)

        post_free_memory = self._sync_get_memory()[0]
        logger.info_rank0(f"Free memory after initialization: {mem_GB(post_free_memory)}")

        if headroom_growth_eligible(config.moe_cache_auto, self._moe_sizing_explicit):
            post_free_memory = self._grow_moe_cache_into_headroom(config, post_free_memory)

        # padded rows replay this request, so it carries one token per decode row
        self.dummy_req = Req(
            input_ids=torch.zeros(config.decode_rows_per_req, dtype=torch.int32, device="cpu"),
            table_idx=config.max_running_req,
            cached_len=0,
            output_len=1,
            uid=-1,
            sampling_params=None,  # type: ignore
            cache_handle=None,  # type: ignore
        )
        # padded/dummy rows index the GDN padding slot (0) so gather/scatter hits scratch.
        # Naive GDN keys state by table_idx, where slot 0 is a live request and the dummy's own row is the scratch.
        if self.linear_state_pool is not None and config.cache_type == "hybrid_radix":
            self.dummy_req.linear_slot_idx = self.linear_state_pool.padding_slot
        self.page_table[self.dummy_req.table_idx].fill_(num_tokens)  # point to dummy page

        # ======================= Verify state initialization ========================
        if config.decode_rows_per_req > 1 and self.linear_state_pool is not None:
            self.linear_state_pool.attach_verify_scratch(config.max_running_req, config.decode_rows_per_req)
        if self.spec is not None:
            self.spec.attach(self)

        # ======================= Graph capture initialization ========================
        self.graph_runner = self._make_graph_runner(config.cuda_graph_bs, init_free_memory, aligned_max_seq_len)
        # Warm the prefill path for all attention backends: Triton kernels
        # (FLA/GDN, MoE, sampling) need JIT compilation regardless of which
        # attention backend is selected. The old guard only warmed for the
        # "triton" backend, leaving qsa_sparse/fi/fa users to pay cold-start
        # latency on their first real request.
        self._warmup_prefill()

        # Optional idle clock keeper (FREETOKEN_IDLE_KEEPALIVE_MS): pulses tiny
        # matmuls on a side stream so a request after a long idle does not pay
        # the GPU clock ramp inside its prefill. Per-rank, no collectives.
        from .clock_keeper import ClockKeeper, keepalive_interval_ms

        self.clock_keeper = ClockKeeper(self.device, keepalive_interval_ms())
        self.clock_keeper.start()

    def _init_communication(self, config: EngineConfig) -> torch.distributed.ProcessGroup:
        if config.tp_info.size == 1 or config.use_pynccl:
            torch.distributed.init_process_group(
                backend="gloo",
                rank=config.tp_info.rank,
                world_size=config.tp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.group.WORLD
            assert tp_cpu_group is not None
            max_bytes = (
                config.max_forward_len * config.model_config.hidden_size * self.dtype.itemsize
            )
            enable_pynccl_distributed(config.tp_info, tp_cpu_group, max_bytes)
        else:
            torch.distributed.init_process_group(
                backend="nccl",
                rank=config.tp_info.rank,
                world_size=config.tp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.new_group(backend="gloo")
            assert tp_cpu_group is not None
        if os.environ.get("FREETOKEN_LAYER_SPLIT") == "1" and config.tp_info.size == 2:
            from freetoken.distributed import enable_split_p2p

            enable_split_p2p(config.tp_info, tp_cpu_group)
        return tp_cpu_group

    def _load_weights(self, config: EngineConfig) -> None:
        if config.active_encoders and not config.use_dummy_weight and ftw_lacks_vision(config.model_path):
            raise ValueError(
                f"{config.model_path} holds no vision encoder tensors: it was converted by a build before this "
                "family served images. Reconvert it with `ft checkpoint`, add the encoder in place with "
                "scripts/ftw_hotfix.py (docs/ftw-hotfix.md), or start with --text-model-only"
            )
        # `owns_experts`: a layer that allocates its own dense expert buffers (the MTP
        # head) is outside the bank geometry, which num_moe_layers sizes.
        resident = [
            layer for layer in iter_moe_layers(self.model)
            if not isinstance(layer, OffloadMoELayer) and not getattr(layer, "owns_experts", False)
        ]
        if resident and not config.use_dummy_weight and is_ftw_checkpoint(config.model_path) and not ftw_tensor_names(config.model_path, "experts_bank"):
            raise ValueError(f"{config.model_path} keeps its routed experts as dense weights (an older `ft checkpoint --moe-backend fused`); reconvert it with `ft checkpoint`")
        host_keys = _host_embedding_keys(self.model, config)
        staged_keys = _online_quant_keys(self.model, config)
        if config.online_quant:
            logger.info_rank0(f"--online-quant {config.online_quant}: converting {len(staged_keys)} weights at load")
        with _weight_load_context():
            self.model.load_state_dict(self._load_weight_state_dict(config, host_keys, staged_keys))
        if config.speculative_algorithm is not None:
            _spec_runner().prepare_target(config, self.model)
        finalize_quant(self.model)
        if resident:
            self._load_resident_experts(config, resident)

    def _load_weight_state_dict(
        self, config: EngineConfig, host_keys: frozenset[str], staged_keys: frozenset[str]
    ) -> Dict[str, torch.Tensor]:
        model_state = self.model.state_dict()
        if config.use_dummy_weight:
            return _make_dummy_weight_state_dict(model_state, device=self.device, host_keys=host_keys, staged_keys=staged_keys)
        # _materialize casts each loaded tensor to its model-param dtype (model_state), so
        # models declaring per-tensor dtypes (e.g. DSV4's mixed fp8/fp32/bf16) are preserved;
        # MoE models exclude routed experts (they load as expert banks, not dense weights).
        return _materialize_loaded_weight_state_dict(
            model_state,
            load_weight(
                config.model_path,
                self.device,
                include_moe_experts=not getattr(config.model_config, "is_moe", False),
                include_vision=bool(config.active_encoders),
            ),
            device=self.device,
            host_keys=host_keys,
            staged_keys=staged_keys,
        )

    def _load_resident_experts(self, config: EngineConfig, layers) -> None:
        from freetoken.kernel import ggml

        vulkan = ggml.backend_name() == "vulkan"
        tp = config.tp_info
        # EP: each rank loads only its local experts; TP>=2 always VRAM-resident (no host RAM)
        # Split mode: replicated experts (each rank holds all, runs only its layers)
        expert_slice = None
        if tp.size > 1 and os.environ.get("FREETOKEN_LAYER_SPLIT") != "1":
            ne = config.model_config.num_experts
            local = ne // tp.size
            expert_slice = (tp.rank * local, local)
        # TP>=2: VRAM-resident (fits with EP sharding); TP1 Vulkan: host banks (ik2-vk uploads)
        device = self.device if (tp.size > 1 or not vulkan) else None
        with _weight_load_context():
            banks = load_expert_banks(
                config.model_path,
                config.model_config,
                method=layers[0].quant_method,
                device=device,
                dummy=config.use_dummy_weight,
                parallel={"serial": False, "parallel": True}.get(config.expert_load, None),
                resident=True,
                layer_methods=[layer.quant_method for layer in sorted(layers, key=lambda layer: layer.layer_id)],
                expert_slice=expert_slice,
            )
        if vulkan and device is None:
            # TP1 host banks: scales to GPU, warn if VRAM is tight for the Vulkan uploads
            for role, per_layer in banks.sources.items():
                if role == "global":
                    banks.sources[role] = [t.to(self.device) for t in per_layer]
            bank_bytes = sum(t.numel() * t.element_size() for per_layer in banks.sources.values() for t in per_layer)
            free_bytes, _ = torch.cuda.mem_get_info(self.device)
            if bank_bytes + (2 << 30) > free_bytes:
                logger.warning_rank0(
                    f"vulkan resident banks need {bank_bytes / 2**30:.1f} GiB of VRAM but only "
                    f"{free_bytes / 2**30:.1f} GiB is free; reduce --num-tokens or the KV cache dtype "
                    "or the Vulkan uploads will run out of device memory"
                )
        attach_resident_banks(layers, banks)
        if vulkan:
            ggml.set_bank_mode(True)
    @torch.inference_mode()
    def _warmup_encoders(self) -> None:
        for item in self.mm_processor.dummy_items(self.dtype, self.device):
            if item.modality in self.config.served_modalities:
                self.model.encode(item)
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def _run_mm_encoder(self, batch: Batch) -> None:
        """Encode the chunk's cache-miss items and gather its embedding rows into batch.mm_embeds, right before the LM forward."""
        cache = self.encoder_cache
        jobs = batch.mm_encoder_jobs or ()
        # a job whose rows are not gathered this chunk would be encoded and freed unread
        planned = {row[1] for row in batch.mm_gather_plan}
        orphans = [item.hash for item in jobs if item.hash not in planned]
        assert not orphans, f"encoder jobs without gather rows: {orphans}"
        for item in jobs:
            if not cache.has(item.hash):
                if item.precomputed_embeddings is not None:
                    emb = item.precomputed_embeddings.to(self.device, non_blocking=True)
                else:
                    emb = self.model.encode(item)
                cache.put(item.hash, emb)
            # cached now; free the ~MiB feature buffer
            item.feature = None
            item.precomputed_embeddings = None
        parts = []
        for uid, item_hash, lo, hi, _, _ in batch.mm_gather_plan:
            parts.append(cache.get_slice(item_hash, lo, hi, self.device))
            cache.consume(item_hash, uid, hi - lo)
        if parts:
            batch.mm_embeds = torch.cat([p.to(self.dtype) for p in parts], dim=0)

    def _resolve_dense_shard_weights(self, config: EngineConfig) -> None:
        """Resolve the per-rank share of the dense (head-split) projections.

        Opt-in via FREETOKEN_DENSE_SHARD_FRAC (comma-separated positive numbers,
        one per rank, e.g. "0.375,0.625"): tilts the attention/GDN head split onto
        the rank whose decode K2 spin shows idle headroom. Every rank must resolve
        the SAME fractions, so the string is validated deterministically and the
        default (unset) keeps the historical even split. Consumers snap to heads."""
        from freetoken.layers.quantization.shard_balance import set_dense_shard_weights

        set_dense_shard_weights(None)
        env = os.getenv("FREETOKEN_DENSE_SHARD_FRAC", "").strip()
        if not env or config.tp_info.size < 2:
            return
        try:
            fracs = [float(x) for x in env.split(",") if x.strip()]
        except ValueError:
            raise ValueError(
                f"FREETOKEN_DENSE_SHARD_FRAC must be comma-separated positive "
                f"numbers, got {env!r}"
            ) from None
        if len(fracs) != config.tp_info.size or any(f <= 0 for f in fracs):
            raise ValueError(
                f"FREETOKEN_DENSE_SHARD_FRAC needs {config.tp_info.size} positive "
                f"entries, got {env!r}"
            )
        total = sum(fracs)
        norm = [f / total for f in fracs]
        set_dense_shard_weights(tuple(norm))
        logger.info_rank0(
            "dense head-split shard fractions: "
            + ", ".join(f"rank{r}={f:.3f}" for r, f in enumerate(norm))
        )

    def _resolve_expert_shard_weights(self, config: EngineConfig) -> None:
        """Resolve the per-rank share of each offloaded nvfp4 expert (uneven TP shard).

        With an even split both ranks pull the same miss bytes per decode step, so a
        rank on a slow PCIe slot (gen4 x4 ~6.6 GB/s next to gen5 x16 ~21 GB/s, measured)
        sets the step time while the fast link idles AND its slot cache holds fewer
        experts per byte budget. Weighting the intermediate split by probed bandwidth
        (fraction ~ bw**gamma, gamma default 0.4 -- a pure bw-proportional split is too
        aggressive because the fat rank's smaller slot cache raises its miss count)
        balances the per-step transfer time. Every rank MUST resolve the same fractions,
        so the probe result is all-gathered before the pure-math split.
        """
        from freetoken.layers.quantization.shard_balance import set_expert_shard_weights

        set_expert_shard_weights(None)
        if config.tp_info.size < 2 or config.moe_strategy != "offload":
            return
        try:
            cpu_layers = float(config.moe_cpu_layers or 0)
        except (TypeError, ValueError):
            cpu_layers = 1.0
        if cpu_layers:
            logger.info_rank0(
                "uneven expert TP shard: disabled (--moe-cpu-layers executors size "
                "their buffers from the even split)"
            )
            return
        weights = None
        env = os.getenv("FREETOKEN_EXPERT_SHARD_FRAC", "").strip()
        if env:
            try:
                fracs = [float(x) for x in env.split(",") if x.strip()]
            except ValueError:
                raise ValueError(
                    f"FREETOKEN_EXPERT_SHARD_FRAC must be comma-separated positive "
                    f"numbers, got {env!r}"
                ) from None
            if len(fracs) != config.tp_info.size or any(f <= 0 for f in fracs):
                raise ValueError(
                    f"FREETOKEN_EXPERT_SHARD_FRAC must hold {config.tp_info.size} "
                    f"positive per-rank fractions, got {env!r}"
                )
            weights = tuple(fracs)
        else:
            bws = self._gather_pcie_h2d_gbs()
            if bws is not None:
                gamma = float(os.getenv("FREETOKEN_EXPERT_SHARD_GAMMA", "0.4"))
                weights = tuple(bw**gamma for bw in bws)
        if weights is None:
            return
        set_expert_shard_weights(weights)
        total = sum(weights)
        fr = ", ".join(f"rank{i}={w / total:.3f}" for i, w in enumerate(weights))
        logger.info_rank0(
            f"uneven expert TP shard: bandwidth-weighted intermediate fractions ({fr})"
            + (f" from FREETOKEN_EXPERT_SHARD_FRAC={env}" if env else " from the live PCIe probe")
        )

    def _gather_pcie_h2d_gbs(self) -> "list[float] | None":
        """Every rank's probed H2D GB/s in rank order (identical list on all ranks).

        None when unprobed or when any rank failed its probe -- an uneven split needs
        unanimous agreement, so a single bad probe keeps the even split everywhere.
        """
        if not torch.distributed.is_initialized():
            return None
        size = torch.distributed.get_world_size(group=self.tp_cpu_group)
        if size < 2:
            return None
        bw = _probe_pcie_h2d_gbs(self.device)
        probe = torch.tensor([bw if bw and bw > 0 else -1.0], dtype=torch.float64)
        gathered = [torch.empty(1, dtype=torch.float64) for _ in range(size)]
        torch.distributed.all_gather(gathered, probe, group=self.tp_cpu_group)
        vals = [float(g.item()) for g in gathered]
        if any(v <= 0 for v in vals):
            logger.info_rank0(
                "uneven expert TP shard: disabled (a rank's PCIe probe failed); "
                "keeping the even split"
            )
            return None
        logger.info_rank0(
            "PCIe H2D probe: "
            + ", ".join(f"rank{i}={v:.1f} GB/s" for i, v in enumerate(vals))
        )
        return vals

    def _settle_gdn_pool_budget(self, config: EngineConfig, banks) -> None:
        """Shrink the GDN snapshot cache under VRAM pressure to protect the expert slots.

        A high --max-running-requests inflates the hybrid-radix GDN pool (2 slots per
        running request + the shared ping-pong reserve + a linear_state_cache_ratio-
        sized snapshot cache), each slot
        tens of MiB, and every one of those bytes comes off the expert slot cache's
        hide. Once the slot cache can no longer hold ~1.5x the full-batch decode
        working set (distinct experts touched per step), the LRU miss rate explodes
        -- at ~1.0x the reuse distance equals the capacity and every step re-misses
        most of it (measured on the 2x24GB NVFP4 rig at bs20: 62% miss at 1.04x vs
        20% at 1.5x) -- and every miss is a PCIe fetch inside the decode critical
        path. The snapshot cache is evictable by design (losing one costs a GDN
        prefill recompute when that conversation resumes), so it yields slots before
        the per-request working-set floor is touched. Settled HERE, before
        --moe-cache-auto resolves, and latched into config.linear_state_cache_ratio
        so every later consumer (the resolver's fixed cost, the KV-init subtraction,
        the pool allocation, runtime rebuilds) sees the same geometry.
        """
        from freetoken.engine.cache_budget import (
            expert_bytes_per_slot,
            expert_working_set_slots,
            padded_graph_rows,
            plan_linear_state_slots,
        )
        from freetoken.kvcache.linear_state_pool import (
            _linear_pp_reserve,
            linear_state_bytes_per_req,
        )

        if not (config.moe_cache_auto and not self._moe_sizing_explicit):
            return  # freed bytes only reach the expert cache under auto sizing
        if getattr(config, "num_token_override", None) is None:
            return  # an uncapped KV pool would absorb the freed bytes instead
        linear_group = config.model_config.linear_attention_group()
        if linear_group is None or config.cache_type != "hybrid_radix":
            return  # the naive GDN pool is already mr+1; nothing to yield
        mr = config.max_running_req
        desired = _linear_pool_num_slots(config)
        snapshot_floor = max(4, mr // 4)  # keep some resume points under pressure
        floor = 2 * mr + _linear_pp_reserve(config) + snapshot_floor + 1
        if desired <= floor:
            return
        per_slot = linear_state_bytes_per_req(
            linear_group,
            config.tp_info.size,
            config.dtype,
            getattr(config.model_config, "slot_states", ()),
        )
        # Mirror what the KV init sees later: the same budget formula and readings,
        # with the DESIRED pool subtracted so the KV geometry stays untouched and
        # only the GDN-vs-expert split moves.
        new_free = self._sync_get_memory()[1]
        available = _startup_kv_budget(
            config.memory_ratio,
            self._init_free_memory,
            new_free,
            device_total=self._device_total,
            nonpool_overhead_bytes=self._nonpool_overhead_floor,
            weights_bytes=self._weights_bytes,
        )
        # This path only runs with a KV pin (guarded above), and the pin is what KV init
        # allocates; read it directly so solve_num_pages' budget refusal cannot fire on
        # the hypothetical reduced budget this split is priced from.
        kv_pages = config.num_page_override
        cache_per_page = self._pool_cls.kv_cost(config)[0]
        poolable = available - kv_pages * cache_per_page
        try:
            factor = float(os.environ.get("FREETOKEN_GDN_SLOT_TARGET_WS_FACTOR", "1.5"))
        except ValueError:
            logger.warning_rank0(
                "ignoring malformed FREETOKEN_GDN_SLOT_TARGET_WS_FACTOR; using 1.5"
            )
            factor = 1.5
        mc = config.model_config
        target = expert_working_set_slots(
            mc.num_moe_layers,
            mc.num_experts,
            mc.num_experts_per_tok,
            padded_graph_rows(mr),
            factor,
        )
        chosen = plan_linear_state_slots(
            slots_desired=desired,
            slots_floor=floor,
            bytes_per_slot=per_slot,
            poolable_bytes=poolable,
            expert_slots_target=target,
            per_expert_bytes=expert_bytes_per_slot(banks.sources),
        )
        # The scheduler runs redundantly per rank: a divergent pool size would
        # diverge admission. MIN-agree so every rank allocates the same geometry.
        if (
            torch.distributed.is_initialized()
            and torch.distributed.get_world_size(group=self.tp_cpu_group) > 1
        ):
            t = torch.tensor([chosen], dtype=torch.int64)
            torch.distributed.all_reduce(
                t, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group
            )
            chosen = int(t[0])
        if chosen >= desired:
            return
        pp_reserve = _linear_pp_reserve(config)
        n_cache = chosen - (2 * mr + pp_reserve + 1)
        # +0.5 keeps int() truncation off the float edge of the sizing formula's
        # max(4, int(ratio * mr)).
        object.__setattr__(config, "linear_state_cache_ratio", (n_cache + 0.5) / mr)
        settled = _linear_pool_num_slots(config)
        assert settled == chosen, (
            f"GDN ratio override did not round-trip: {settled} != {chosen}"
        )
        logger.info_rank0(
            f"GDN state pool under VRAM pressure: {desired} -> {settled} slots "
            f"(snapshot cache {desired - 2 * mr - pp_reserve - 1} -> {n_cache}; "
            f"{mem_GB((desired - settled) * per_slot)} freed to the expert slot "
            f"cache, working-set target {target} slots)"
        )

    def _resolve_auto_moe_cache_size(self, config: EngineConfig, banks, method=None, max_slots=None) -> tuple[int, int, bool]:
        """Resolve --moe-cache-auto into (moe_cache_size, num_pages, prefill_overlap).

        Pure glue over the Phase-1 budget policy; isolated here so it is unit-testable
        without a GPU. Reused by the Phase-2 runtime rebuild.
        """
        from freetoken.engine.cache_budget import (
            expert_bytes_per_slot,
            resolve_moe_cache_auto,
            slot_cache_expert_cap,
        )

        cache_per_page, fixed_cache_size, page_tokens, min_reserve = self._pool_cls.kv_cost(config)
        fixed_cache_size += state_pool_bytes(config)  # sibling GDN state pool, engine-summed
        spec_fixed, draft_page = self._spec_budget(config)
        fixed_cache_size += spec_fixed
        cache_per_page += draft_page
        # dedicated piped staging is a fixed VRAM cost outside the slot budget; include
        # it before the cross-rank MAX so the solved KV geometry stays rank-identical
        fixed_cache_size += getattr(self, "_moe_staging_reserve_bytes", 0)
        num_experts = config.model_config.num_experts
        num_moe_layers = config.model_config.num_moe_layers
        total_experts = num_moe_layers * num_experts
        per_expert_bytes = expert_bytes_per_slot(banks.sources)
        # Under an uneven (bandwidth-weighted) expert shard the per-slot bytes are
        # rank-local. The KV geometry must stay IDENTICAL across ranks (rank 0's
        # scheduler allocates page indices every rank honors), so the plan solves the
        # shared budget with the cross-rank MAX slot bytes and each rank then re-splits
        # the same bytes into its own (cheaper) slots; see resolve_moe_cache_auto.
        per_expert_ref = per_expert_bytes
        fixed_ref = fixed_cache_size
        if (
            torch.distributed.is_initialized()
            and torch.distributed.get_world_size(group=self.tp_cpu_group) > 1
        ):
            ref = torch.tensor([per_expert_bytes, fixed_cache_size], dtype=torch.int64)
            torch.distributed.all_reduce(
                ref, op=torch.distributed.ReduceOp.MAX, group=self.tp_cpu_group
            )
            per_expert_ref, fixed_ref = int(ref[0]), int(ref[1])
        # A --moe-cpu-layers split leaves the CPU-decoded experts unreachable in the slot
        # cache; without this cap the greedy fill spends the whole budget on dead slots
        # instead of KV, and asks the driver for one bank-sized contiguous allocation.
        slot_cap = slot_cache_expert_cap(
            num_moe_layers,
            num_experts,
            getattr(banks, "layer_residency", None),
            prefill_overlap=config.moe_prefill_overlap,
            hot_layers=frozenset((getattr(banks, "hot", None) or {}).keys()),
        )
        max_slots = method.slot_limit() if method is not None else None
        if slot_cap < total_experts:
            max_slots = slot_cap if max_slots is None else min(max_slots, slot_cap)
            logger.info_rank0(
                f"--moe-cache-auto: only the PINNED and compact-backed layers' experts "
                f"can hold a GPU slot; capping the slot cache at {slot_cap} of "
                f"{total_experts} slots "
                f"({mem_GB((total_experts - slot_cap) * per_expert_bytes)} left for the KV pool)"
            )
        kv_reserve_tokens = max(config.kv_reserve_tokens, min_reserve)
        if getattr(config, "num_page_override", None) is not None:
            # solve_num_pages spends the pinned KV geometry whatever the plan says, so the
            # greedy expert fill must leave room for it, not just for kv_reserve_tokens.
            kv_reserve_tokens = max(kv_reserve_tokens, config.num_page_override * page_tokens)
        # Per-rank slot-budget tilt out of the (1 - memory_ratio) headroom. The
        # default "+512,+512" reclaims half a GiB per rank for expert slots (measured
        # on the 2x24GB NVFP4 rig: misses -3.6%/rank, greedy 4-user decode +1tps,
        # worst-case 8k-chunk prefill still leaves >1.5 GiB free). Each rank's claim
        # is clamped so an estimated headroom floor stays untouched; set the knob to
        # "0" (or run without a measured device total) to disable the reclaim.
        skew = 0
        spec = os.environ.get("FREETOKEN_SLOT_BUDGET_SKEW_MIB", "+512,+512")
        try:
            parts = [int(x) for x in spec.split(",")]
        except ValueError:
            parts = []
            logger.warning_rank0(
                f"ignoring malformed FREETOKEN_SLOT_BUDGET_SKEW_MIB={spec!r}"
            )
        rank = getattr(getattr(config, "tp_info", None), "rank", 0)
        if rank < len(parts) and parts[rank] > 0 and self._device_total > 0:
            floor = int(
                os.environ.get("FREETOKEN_SLOT_RECLAIM_FLOOR_MIB", "2048")
            ) * (1 << 20)
            headroom_est = int(
                self._device_total * (1.0 - config.memory_ratio)
            ) - self._nonpool_overhead_floor
            skew = min(parts[rank] * (1 << 20), max(0, headroom_est - floor))
        elif rank < len(parts):
            skew = parts[rank] * (1 << 20)
        size, pages, overlap = resolve_moe_cache_auto(
            slot_budget_skew_bytes=skew,
            baseline_free=self._baseline_free,
            weights_bytes=self._weights_bytes,
            memory_ratio=config.memory_ratio,
            cache_per_page=cache_per_page,
            fixed_cache_size=fixed_cache_size,
            per_expert_bytes=per_expert_bytes,
            per_expert_bytes_ref=per_expert_ref,
            fixed_cache_size_ref=fixed_ref,
            num_experts=num_experts,
            total_experts=total_experts,
            prefill_overlap=config.moe_prefill_overlap,
            kv_reserve_tokens=kv_reserve_tokens,
            page_size=page_tokens,
            max_slots=max_slots if max_slots is not None or method is None else method.slot_limit(),
            device_total=self._device_total,
            nonpool_overhead_bytes=self._nonpool_overhead_floor,
        )
        return size, pages, overlap

    def _grow_moe_cache_into_headroom(self, config: EngineConfig, post_free_memory: int) -> int:
        """--moe-cache-auto: grow the expert slot cache up to the --memory-ratio ceiling.

        The startup plan sizes the pools from measurements taken BEFORE the model loads and
        rounds down to whole slots and pages, so it normally lands a little under
        ``memory_ratio x device_total``. Once every pool is resident the real footprint is
        known, and this reclaims that rounding slack for expert slots -- every extra slot is
        one less PCIe miss in both prefill and decode. The ``(1 - ratio)`` remainder is NOT
        spendable: it is what the ratio reserves for CUDA-graph capture and the largest
        prefill chunk's activations, so the growth stops at the ceiling and a plan that
        already sits on it does not grow at all. Runs BEFORE the first graph capture, so no
        re-capture is needed. The byte budget derives from the cross-rank MIN free memory,
        so every TP rank grows by the same BYTES (with an uneven expert shard the slot
        counts differ per rank: each rank's slots cost its own per-expert bytes). Returns
        the free memory after the growth.

        TP-collective discipline: the go/no-go decision is all-reduced (MIN) AFTER a
        local probe allocation, and ``_sync_get_memory`` (itself collective) runs only
        on the unanimous-go path -- so every rank executes the identical collective
        sequence. A rank-local skip (probe OOM, cap) would desynchronize the gloo
        group and hang the scheduler's next broadcast.
        """
        cache = self.moe_offload_cache
        if cache is None or self.device.type != "cuda":
            return post_free_memory
        from freetoken.engine.cache_budget import expert_bytes_per_slot, growth_cap_bytes

        per_expert = expert_bytes_per_slot(cache.bank_sources)
        reserve = int(
            float(os.getenv("FREETOKEN_MOE_HEADROOM_RESERVE_GIB", "1.5")) * (1 << 30)
        )
        # --memory-ratio caps the WHOLE footprint, so room is what is left below that
        # ceiling (the reserve only binds for a ratio set near 1).
        if self._device_total > 0:
            room = growth_cap_bytes(
                config.memory_ratio,
                self._device_total,
                self._device_total - post_free_memory,
                reserve,
            )
            # Keep at least `reserve` free after growing, so extra <= room. Tightening the
            # reserve is also how a nearly full device declines to grow (room 0 -> extra 0):
            # a rank-local early return would desynchronize the all-reduce below.
            reserve = max(reserve, post_free_memory - room)
        go = False
        target = cache.cache_size
        extra = (post_free_memory - reserve) // per_expert
        if extra >= 64:
            target = cache.cache_size + int(extra)
            if cache.max_slots is not None:
                target = min(target, cache.max_slots)
            try:
                cache.validate_rebuild(target)
                extra = target - cache.cache_size
                go = extra >= 64
            except ValueError as e:
                logger.warning_rank0(f"MoE headroom growth skipped: {e}")
        if go:
            # Probe-allocate the growth BEFORE rebuild() frees the old cache: an OOM
            # here is a no-op, while an OOM inside rebuild (free-then-alloc) is fatal.
            try:
                probe = torch.empty(extra * per_expert, dtype=torch.uint8, device=self.device)
                del probe
            except torch.cuda.OutOfMemoryError:
                go = False
                logger.warning_rank0(
                    "MoE headroom growth skipped: the probe allocation did not fit "
                    "(fragmentation); keeping the planned cache size"
                )
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            flag = torch.tensor([1 if go else 0], dtype=torch.int64)
            torch.distributed.all_reduce(
                flag, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group
            )
            go = bool(flag.item())
        if not go:
            return post_free_memory
        cap = int(config.memory_ratio * self._device_total) if self._device_total > 0 else 0
        logger.info_rank0(
            f"--moe-cache-auto: growing expert cache {cache.cache_size} -> {target} "
            f"slots (+{extra * per_expert / 2**30:.2f} GiB of startup rounding slack, "
            f"--memory-ratio ceiling {cap / 2**30:.2f} GiB of "
            f"{self._device_total / 2**30:.2f} GiB)"
        )
        cache.rebuild(target)
        object.__setattr__(config, "moe_cache_size", target)
        free_min, _ = self._sync_get_memory()
        logger.info_rank0(f"Free memory after MoE headroom growth: {mem_GB(free_min)}")
        return free_min

    def _init_offload_moe_cache(self, config: EngineConfig) -> OffloadMoeCache:
        from freetoken.moe.expert_banks import is_mixed

        method = shared_offload_method(self.model)
        num_moe_layers = config.model_config.num_moe_layers
        # experts of several formats: one method per MoE layer, one slot pool per format
        layer_methods = offload_layer_methods(self.model)
        if not is_mixed(layer_methods):
            layer_methods = None
        elif config.moe_strategy == "cpu" or config.moe_cpu_layers:
            raise ValueError(
                "this model's experts come in several formats, which are served from per-format GPU slot pools; "
                "they do not combine with --moe-strategy cpu or --moe-cpu-layers (use offload or hybrid)"
            )
        # The disk tier runs FIRST: its layers never occupy RAM by construction, so the
        # pin-budget guard and the CPU-layer pick below reason about the pinned share.
        disk_layer_ids = _resolve_disk_layers(
            config, num_moe_layers, reserved=self._host_tables_bytes, method=method
        )
        hot_experts = _resolve_hot_experts(
            config, disk_layer_ids, num_moe_layers, method=method
        )
        # Fast path: an FTW checkpoint loads its repacked banks directly.
        # Slow path: load_expert_banks auto-picks parallel vs serial baseline by
        # expert-tensor granularity. Both pin-after-fill.
        # --expert-load: serial/parallel force the read; auto (None) lets load_expert_banks
        # pick (parallel for scattered experts, with a low-RAM fallback to serial).
        expert_parallel = {"serial": False, "parallel": True}.get(config.expert_load, None)
        check_locked_fetch_config(config)
        # --moe-cpu-layers auto without a manual pin budget: load unpinned, then pin layers until the driver refuses (settle_banks)
        # a model the CPU executor cannot serve takes the estimate path, which rejects it before the load when layers must lock
        probe = pin_probe_enabled(config, mixed_formats=layer_methods is not None) and _cpu_moe_executor_viable(config.model_config)
        if probe:
            from freetoken.moe.host_banks import HostResidency

            requested_residency = [HostResidency.DEFERRED.value] * num_moe_layers
            cpu_layer_ids, decode_target, split_residency = frozenset(), None, False
        else:
            reserved = self._host_tables_bytes + staging_reserve(config, lambda: _bank_bytes(config, method, layer_methods))
            cpu_layer_ids = _resolve_cpu_layers(config, num_moe_layers, reserved=reserved, method=method)
            # disk-tier layers are CPU-decoded and never resident, so they join the CPU set
            # and are subtracted from the pin budget below
            cpu_layer_ids = cpu_layer_ids | disk_layer_ids
            _check_pin_budget(
                config, reserved=reserved, method=method, layer_methods=layer_methods,
                disk_layer_ids=disk_layer_ids,
            )
            decode_target, split_residency = self._residency_split(
                config, cpu_layer_ids, method,
                capped=_pin_budget_bytes(reserved) is not None, disk_layer_ids=disk_layer_ids,
            )
            requested_residency = None
            if split_residency:
                from freetoken.moe.host_banks import HostResidency, set_lock_plan

                # LOCKED only where the pin quota forces it: a disk-tier split on an
                # uncapped host can still pin its resident share (the prefill double
                # buffer wants registered banks; strategy-cpu layers read pinned banks
                # through the executor the same as locked ones)
                pin_capped = _pin_budget_bytes(reserved) is not None
                requested_residency = [
                    HostResidency.DISK.value if i in disk_layer_ids
                    else (
                        HostResidency.LOCKED.value
                        if i in cpu_layer_ids and pin_capped
                        else HostResidency.PINNED.value
                    )
                    for i in range(config.model_config.num_moe_layers)
                ]
                # pinned and locked banks both stay resident, so both spend the page-lock
                # quota the raise buys; disk-tier banks do not, so their share is left out
                bank_bytes = _bank_bytes(config, method, layer_methods)
                if bank_bytes:
                    per_layer = bank_bytes / max(1, config.model_config.num_moe_layers)
                    set_lock_plan(resident_bytes=int(bank_bytes - per_layer * len(disk_layer_ids)))
        # read before the expert load, so a bad profile fails in seconds
        expert_counts = resolve_profile(
            config.moe_cache_split, config.model_path,
            config.model_config.num_moe_layers, config.model_config.num_experts,
        )
        try:
            with _weight_load_context():
                # the one-time sidecar repack reads the checkpoint like the load does,
                # so its failures surface as WeightLoadError too
                banks_path = None
                if not config.use_dummy_weight and method is not None and layer_methods is None:
                    if disk_layer_ids:
                        banks_path = _ensure_banks_sidecar(config, method, device=self.device)
                    elif (
                        is_offload_moe_strategy(config.moe_strategy)
                        and config.expert_load == "auto"
                        and os.getenv("FREETOKEN_BANKS_SIDECAR", "1").strip().lower()
                        not in ("0", "false", "no", "off")
                    ):
                        # host-resident offload: the same sidecar spares every boot the
                        # source-checkpoint repack (FREETOKEN_BANKS_SIDECAR=0 opts out)
                        banks_path = _ensure_banks_sidecar(
                            config, method, device=self.device, required=False
                        )
                banks = load_expert_banks(
                    config.model_path,
                    config.model_config,
                    method=method,
                    device=self.device,
                    dummy=config.use_dummy_weight,
                    parallel=expert_parallel,
                    layer_residency=requested_residency,
                    layer_methods=layer_methods,
                    banks_path=banks_path,
                    hot_experts=hot_experts,
                )
        except PinFailed as exc:
            raise RuntimeError(f"{exc}; {_pin_hint(self._host_tables_bytes)}") from exc
        banks, probed, staging = settle_banks(config, banks, probe=probe, has_locked=split_residency)
        if probe:
            cpu_layer_ids = probed | disk_layer_ids
            decode_target, split_residency = self._residency_split(
                config, cpu_layer_ids, method, capped=True, disk_layer_ids=disk_layer_ids,
            )
        self._settle_gdn_pool_budget(config, banks)
        from freetoken.engine.cache_budget import expert_bytes_per_slot, layer_slot_bytes

        self._moe_layer_slot_bytes = layer_slot_bytes(banks.sources)
        # piped dedicated staging reserves its own VRAM outside the slot pools; account
        # for it in every sizing path (auto budget, --moe-cache-mem fit, pool-byte targets)
        from freetoken.engine.cache_budget import dedicated_staging_bytes

        self._moe_staging_reserve_bytes = (
            dedicated_staging_bytes(banks.sources, config.model_config.num_experts)
            if self.piped_prefill
            else 0
        )
        # hybrid: locked layers keep GPU slots of their own pools and fetch part of their misses through the pinned staging (moe/locked_fetch.py)
        locked_fetch = staging is not None
        layer_tags = locked_pool_tags(banks.layer_tags, cpu_layer_ids, num_moe_layers) if locked_fetch else banks.layer_tags
        scope = resolve_scope(config.moe_cache_scope, has_cpu_layers=bool(cpu_layer_ids),
                              mixed_formats=layer_methods is not None)
        if scope != config.moe_cache_scope:
            object.__setattr__(config, "moe_cache_scope", scope)
        self._moe_pool_groups = group_layers(scope, bank_layouts(banks.sources, layer_tags), self._moe_layer_slot_bytes)
        if locked_fetch:
            # a locked refill costs a staged copy: place the locked pools after the pinned ones, which hold the prefill staging when they are big enough
            self._moe_pool_groups.sort(key=lambda layers: layers[0] in cpu_layer_ids)
        if len(self._moe_pool_groups) > 1 and cpu_layer_ids and not locked_fetch:
            raise ValueError(
                "several MoE slot pools (--moe-cache-scope per-layer, or experts in several quant formats) need every MoE "
                "layer to decode from the GPU slot cache; they combine with --moe-cpu-layers only for locked layers under "
                "--moe-strategy hybrid unless --moe-locked-fetch is 0"
            )
        self._moe_expert_counts = expert_counts if len(self._moe_pool_groups) > 1 else None
        if len(self._moe_pool_groups) == 1 and config.moe_cache_split != "equal":
            logger.warning_rank0(
                f"--moe-cache-split {config.moe_cache_split} is ignored: all MoE layers share one slot pool "
                f"(--moe-cache-scope per-layer gives each layer its own)"
            )
        self._moe_slot_limit = _slot_limit(layer_methods) if layer_methods is not None else (method.slot_limit() if method is not None else None)
        # with GPU decode, a pool below num_experts slots bounds the batch; the startup split keeps room for one request's decode step
        pools = self._moe_pools(config.decode_rows_per_req if decode_target == "gpu" else 1)
        size_cap = sum(p.max_num_slots for p in pools)
        if config.moe_cache_auto:
            size, pages, overlap = self._resolve_auto_moe_cache_size(config, banks, method, max_slots=size_cap)
            object.__setattr__(config, "moe_cache_size", size)
            object.__setattr__(config, "moe_prefill_overlap", overlap)
            if config.num_page_override is None:
                # Honor the plan's KV half too: MoE slots and KV pages were solved
                # against ONE budget (ratio x baseline - weights), so both must come
                # from it. Re-solving pages later from a fresh free-memory reading
                # double-counts everything allocated since the weights measurement
                # (this expert cache, the CPU-executor GPU buffers, allocator
                # slack) and goes negative whenever the expert fill is exact --
                # a greedy fill leaves no headroom for the measurement delta.
                object.__setattr__(config, "num_page_override", pages)
            logger.info_rank0(
                f"--moe-cache-auto resolved moe_cache_size={size} "
                f"num_pages={pages} (prefill_overlap={overlap})"
            )
        elif config.moe_cache_mem is not None:
            per_slot = expert_bytes_per_slot(banks.sources)
            size = min(config.moe_cache_mem // per_slot, size_cap)
            # per_slot is a mean over layers, so with pools of different slot sizes the split can exceed the budget: shrink until it fits
            while size > 0 and self._moe_pool_bytes(split_slots(size, pools, self._moe_expert_counts)) > config.moe_cache_mem:
                size -= 1
            overlap = config.moe_prefill_overlap and size >= 2 * config.model_config.num_experts
            object.__setattr__(config, "moe_cache_size", size)
            object.__setattr__(config, "moe_prefill_overlap", overlap)
            logger.info_rank0(
                f"--moe-cache-mem {mem_GB(config.moe_cache_mem)} resolved moe_cache_size={size} "
                f"({per_slot / 2**20:.2f} MiB per slot, prefill_overlap={overlap})"
            )
        _require_offload_cache_size(config.moe_cache_size, config.model_config.num_experts)
        pool_sizes = split_slots(config.moe_cache_size, pools, self._moe_expert_counts)
        if len(pools) > 1:
            logger.info_rank0(
                f"MoE slot pools: {config.moe_cache_scope}, {len(pools)} pools of {min(pool_sizes)}-{max(pool_sizes)} "
                f"slots ({config.moe_cache_split})"
            )
            # called on every rank whenever there is more than one pool (a rank-consistent
            # count): the cross-rank MIN inside must be reached by all ranks, so it is NOT
            # gated on the possibly rank-local decode_target (handled inside the clamp)
            _clamp_decode_batch_to_pools(config, pool_sizes, self.tp_cpu_group, decode_target)
        layout = layer_layouts = max_slots = None
        if layer_methods is not None:
            _check_layer_formats(banks, layer_methods)
            layer_layouts = [m.layout() for m in layer_methods]
            max_slots = self._moe_slot_limit
        elif method is not None:
            if banks.layer_formats is not None:
                raise ValueError(
                    f"expert banks hold experts of several formats ({sorted(set(banks.layer_formats))}) but the model "
                    f"binds {method.kind} / {method.kernel.name} on every MoE layer; reconvert the checkpoint"
                )
            if banks.kind is not None and not ftw_banks_compatible(banks, method):
                raise ValueError(
                    f"expert banks were packed for {banks.kind} / {banks.kernel} but the model "
                    f"binds {method.kind} / {method.kernel.name}; reconvert or select that kernel"
                )
            # GGUF layers keep their own ggml types, so the cache reads each layer's layout off its banks
            layout = None if method.kind is QuantKind.GGUF else method.layout()
            max_slots = method.slot_limit()
        gguf_banks = (method is not None and method.kind is QuantKind.GGUF) or (
            layer_methods is not None and any(m.kind is QuantKind.GGUF for m in layer_methods)
        )
        if (
            not config.moe_prefill_hit_d2d
            and config.moe_prefill_overlap
            and config.moe_cache_size > 2 * config.model_config.num_experts
            and not self.piped_prefill
        ):
            # Auto-enable the prefill hit/miss split whenever it can pay: cache-resident
            # experts gather device-side into the double buffer and only the misses cross
            # PCIe. The runtime re-validates per chunk (_hit_d2d_usable) and falls back to
            # full-layer copies with a warning when the machine lacks the batch memcpy.
            object.__setattr__(config, "moe_prefill_hit_d2d", True)
            logger.info_rank0(
                "MoE prefill hit-D2D auto-enabled (slot cache exceeds the double buffers): "
                "resident experts gather device-side, only misses stream over PCIe"
            )
        cache = OffloadMoeCache(
            # Models with leading dense layers (GLM-4) only have experts on the MoE
            # layers; num_moe_layers == num_layers when first_k_dense_replace == 0.
            num_layers=config.model_config.num_moe_layers,
            num_experts=config.model_config.num_experts,
            cache_size=config.moe_cache_size,
            device=self.device,
            cache_policy=config.moe_cache_policy,
            prefill_overlap=config.moe_prefill_overlap,
            prefill_hit_d2d=config.moe_prefill_hit_d2d,
            # Piped prefill keeps the staging buffers single-writer: the double buffer
            # and plan slot 1 belong to the pipe thread's chunks, so the decode graph is
            # captured WITHOUT the K-split fetch overlap (it would stage into both).
            # The on-demand setup below re-enables the SINGLE-plan overlap when every
            # chunk stages on-demand (plan 0 stays decode-only).
            decode_fetch_overlap=(
                False if self.piped_prefill else config.decode_fetch_overlap
            ),
            dedicated_staging=self.piped_prefill,
            quant_format=banks.quant_format,
            decode_target=decode_target,
            hybrid_max_fetch=config.moe_hybrid_max_fetch,
            layout=layout,
            layer_layouts=layer_layouts,
            max_slots=max_slots,
            pool_of_layer=pool_of_layer(pools, config.model_config.num_moe_layers),
            pool_sizes=pool_sizes,
        )
        # before set_bank_sources: the residency validation and the copy plan's skip of non-pinned layers key on the CPU-layer set
        cache.cpu_layer_ids = cpu_layer_ids
        if locked_fetch:
            cache.locked_hybrid = cpu_layer_ids
        try:
            cache.set_bank_sources(banks.sources, layer_residency=banks.layer_residency, layer_tags=layer_tags, row_tail_bytes=banks.row_tail_bytes)
        except torch.OutOfMemoryError as exc:
            # The driver refused what the sizing measured as free; say which number to
            # distrust and which flags shrink the plan, instead of a bare bank size.
            raise torch.OutOfMemoryError(
                _slot_cache_oom_note(
                    config,
                    plan_bytes=config.moe_cache_size * expert_bytes_per_slot(banks.sources),
                    baseline_free=self._baseline_free,
                    cuda_free=get_free_memory(self.device),
                    detail=str(exc).splitlines()[0],
                )
            ) from exc
        cache.set_alphas(banks.gate_up_alpha, banks.down_alpha)
        # Touched-only staging gathers PER ROW, which GGUF banks cannot serve: their rows
        # are packed ggml blocks whose width differs per layer, and the gather staged rows
        # the GEMM read as garbage (Qwen4-35B-A3B answered token 0 to every prompt, NaN
        # logits). Isolated on one file at one cache size, overlap and hit-D2D both on:
        # touched-only gave "!!!!!!", FREETOKEN_ONDEMAND_PREFILL_MAX=0 gave "Paris". So
        # only this path is excluded -- the double buffer and the hit/miss split stay.
        ondemand_gguf = os.getenv("FREETOKEN_ONDEMAND_PREFILL_GGUF", "0") == "1"
        if gguf_banks and not ondemand_gguf and (cache.prefill_overlap or cache._unpinned_layers):
            logger.info_rank0(
                "MoE touched-only prefill staging skipped for GGUF expert banks "
                "(packed ggml rows); streaming whole layers instead"
            )
        if (
            (cache.prefill_overlap or cache._unpinned_layers)
            and cache._copy_fused_ok
            and self.device.type == "cuda"
            and not (gguf_banks and not ondemand_gguf)
        ):
            # Touched-only staging for prefill chunks: skewed routing means a ~150-token
            # chunk selects ~30% of a layer's experts, so gathering just those (hits D2D,
            # misses over PCIe) beats streaming every non-resident row of the whole layer.
            # A disk-tier split also qualifies (prefill_overlap is off, but the file
            # layers' routed rows page across PCIe pageably; whole-layer materialize
            # moves every row of the layer from NVMe instead).
            # The streaming path also copies each layer's SMALL banks (the nvfp4 scale and
            # global rows, ~0.16 MB/expert) whole-layer even on a full hit, because a
            # sub-256KB entry makes cudaMemcpyBatchAsync degrade to a synchronous copy --
            # ~3.9 GiB per chunk here that touched-only staging never moves. That saving
            # outweighs the double-buffered GEMM overlap the streaming path gives up at
            # every chunk size this engine can build. Single-request prefills, median of 3,
            # on a 2-GPU PCIe rig (gen5 x16 beside gen4 x4, so rank1's link is the
            # straggler both ranks wait for):
            #
            #   chunk tokens    256    512   1024   2048   4096   6144   7800
            #   touched-only   2.27   2.64   3.26   3.94   5.44   6.74   7.61
            #   streaming      5.60   5.65   5.73   5.88   6.22   6.81   8.25
            #
            # No crossover: the two converge as the touched set approaches the whole layer
            # but touched-only never loses, because the small-bank waste is a constant
            # ~3.9 GiB while the overlap it trades away is bounded by the GEMM. The default
            # therefore covers the largest chunk the default --max-extend-length produces;
            # the streaming path still guards chunk sizes nobody has measured, and
            # configs that cannot stage per row (no fused copy plan, unpinned banks, no
            # double buffers) never reach this branch at all.
            cache.cpu_skip_minw = config.moe_skip_minw
            cache.cpu_skip_keep = max(0, int(config.moe_skip_keep))
            if cache.cpu_skip_minw > 0:
                logger.info_rank0(
                    "MoE expert skip: CPU routes under "
                    f"{cache.cpu_skip_minw:.2f} of the token's routed total are dropped "
                    f"(top {cache.cpu_skip_keep} always kept)"
                )
            if self.piped_prefill:
                # promotion writes the decode-owned LRU; keep it off while piping
                cache.auto_promote = False
            cache.ondemand_prefill = True
            # inline/mixed prefills carry no concurrent decode to yield for
            cache.prefill_yield_ms = self.prefill_yield_ms if self.piped_prefill else 0.0
            cache.prefill_yield_gate = lambda: self.decode_running
            if cache.prefill_yield_ms > 0:
                logger.info_rank0(
                    f"piped prefill: yielding {cache.prefill_yield_ms:.0f}ms per chunk "
                    "layer while decodes run (FREETOKEN_PREFILL_YIELD_MS)"
                )
            cache.ondemand_max_tokens = max(
                0, int(os.getenv("FREETOKEN_ONDEMAND_PREFILL_MAX", "8192"))
            )
            if cache.ondemand_max_tokens == 0:
                cache.ondemand_prefill = False
            else:
                logger.info_rank0(
                    "MoE on-demand prefill enabled for chunks <= "
                    f"{cache.ondemand_max_tokens} tokens: only routing-touched experts "
                    "cross PCIe (whole-layer streaming above that); "
                    f"miss gather {cache._prefill_h2d_bpb} blocks/bank"
                )
                if (
                    self.piped_prefill
                    and config.decode_fetch_overlap
                    and cache.ondemand_max_tokens >= config.max_extend_tokens
                    and os.getenv("FREETOKEN_PIPED_FETCH_OVERLAP", "0") == "1"
                ):
                    # Every chunk stages on-demand (its own _prefill_* tensors, never
                    # the decode plans), so plan 0 is decode-only and the fetch overlap
                    # is safe while its routes fit ONE plan; the K-split's second plan
                    # would alias the pipe's staging and stays off (decode_single_plan).
                    # Opt-in: on the 2x gen3 x8 rig the serial narrow gather matched or
                    # beat it on real-text routing (the miss fetch is link-bound, not
                    # hideable under the small hit GEMV); fast-link rigs may still win.
                    cache.decode_fetch_overlap = True
                    cache.decode_single_plan = True
                    # the constructor skipped the overlap scratch (flag was off)
                    cache._alloc_miss_scratch()
                    logger.info_rank0(
                        "piped prefill: decode fetch overlap enabled (single-plan; "
                        "batches over the K-split size stay serial)"
                    )
                # Hybrid prefill split; policy-resolved (auto) in _resolve_hybrid_fetch once the
                # decode split and live link are known. The decode fraction balances expert
                # BYTES on both sides; a chunk's CPU cost scales with ROUTES (~18 per missing
                # expert at T=150, where the weights stay in L2/L3 across an expert's tokens)
                # and its PCIe cost with experts, so the CPU side is relatively cheaper here.
                frac = os.getenv("FREETOKEN_PREFILL_FETCH_FRACTION", "").strip()
                if self.piped_prefill and frac:
                    logger.info_rank0(
                        "piped prefill: FREETOKEN_PREFILL_FETCH_FRACTION ignored "
                        "(CPU-executor split shares state with the decode loop)"
                    )
                    frac = ""
                if frac:
                    parts = [float(x) for x in frac.split(",")]
                    picked = parts[min(config.tp_info.rank, len(parts) - 1)]
                    cache.prefill_fetch_fraction = min(1.0, max(0.0, picked))
                    logger.info(
                        f"MoE hybrid prefill: staging {cache.prefill_fetch_fraction:.1%} of "
                        "each layer's missing experts over PCIe, the rest on the CPU"
                    )
                # Promotion: LRU-assign slots to a share of each layer's misses and H2D
                # them once BEFORE the on-demand plan, so repeated content stops
                # re-streaming (the plan gathers promoted rows D2D as hits). Per-rank
                # like the fetch fraction; 0 (default) keeps stream-and-discard.
                promote = os.getenv("FREETOKEN_PREFILL_PROMOTE_FRAC", "").strip()
                if self.piped_prefill and promote:
                    # promotion LRU-assigns slots: the slot cache stays decode-owned
                    # while piping, so prefill never promotes
                    logger.info_rank0(
                        "piped prefill: FREETOKEN_PREFILL_PROMOTE_FRAC forced to 0"
                    )
                    promote = ""
                if promote:
                    parts = [float(x) for x in promote.split(",")]
                    picked = parts[min(config.tp_info.rank, len(parts) - 1)]
                    cache.prefill_promote_fraction = min(1.0, max(0.0, picked))
                    if cache.prefill_promote_fraction > 0:
                        logger.info(
                            "MoE prefill promotion: slot-caching "
                            f"{cache.prefill_promote_fraction:.1%} of each layer's missing "
                            "experts for cross-request reuse"
                        )
        from freetoken.moe import _debug_stats

        # Must be set before CUDA graph capture so the (device-side) accumulation ops are
        # captured and re-run on every decode replay.
        cache.collect_stats = config.moe_collect_stats or _debug_stats.ENABLED
        if config.moe_profile_out:
            # profile collection: the histogram needs the host-side accumulation the
            # captured decode graph would skip, so collect while graphs are off
            cache.collect_stats = True
            cache.collect_decode_freq = True
            out = config.moe_profile_out
            cache._profile_out = out
            logger.info_rank0(
                f"expert profile collection: routing histogram -> {out} "
                "(checkpoint every 256 decode steps)"
            )

            def _dump_routing_profile():
                try:
                    total = cache.dump_bank_profile(out)
                    if total:
                        logger.info_rank0(
                            f"expert profile written to {out} from {total} routed "
                            "observations (feed it back via --moe-bank-profile)"
                        )
                except Exception as exc:  # never block shutdown over a dump
                    logger.warning_rank0(f"expert profile dump failed: {exc}")

            import atexit

            atexit.register(_dump_routing_profile)
        if _debug_stats.probe() is not None:
            _debug_stats.probe().attach(cache)
        layers = attach_offload_moe_cache(self.model, cache)
        assert len(layers) == config.model_config.num_moe_layers
        if cache.decode_target in ("cpu", "hybrid"):
            self._init_cpu_moe_executor(config, cache, layers)
        if decode_target == "hybrid":
            self._resolve_hybrid_fetch(config, cache)
            # Under TP each rank runs its own CPU executor over a shared RAM pool, and the
            # per-layer submit/sync handshake outweighs the tiny PCIe saving at bs=1 (a warm
            # single-row step misses ~1 expert/layer). Keep bs=1 on the GPU slot cache and
            # route bs>=2 through the CPU. Measured: bs=1 hybrid decodes ~25% slower than
            # offload here, while bs>=2 aggregate is ~1.7x faster. Single-rank keeps the
            # historical always-hybrid behavior. FREETOKEN_HYBRID_MIN_BS overrides for A/B
            # on machines where the PCIe link is slower than the CPU slice.
            if config.tp_info.size > 1:
                cache.hybrid_min_bs = max(1, int(os.getenv("FREETOKEN_HYBRID_MIN_BS", "2")))
        if locked_fetch:
            attach_locked_fetch(cache, config, staging, self._profile_layer_rows)
        if self.piped_prefill and config.decode_fetch_overlap and not cache.decode_fetch_overlap:
            logger.info_rank0(
                "piped prefill: decode fetch overlap off (single-writer staging); "
                "FREETOKEN_PIPED_FETCH_OVERLAP=1 re-enables it single-plan when every "
                "chunk stages on-demand"
            )
        self.moe_offload_cache = cache
        return cache

    def _residency_split(self, config: EngineConfig, cpu_layer_ids, method, *, capped: bool,
                         disk_layer_ids: frozenset[int] = frozenset()):
        """(decode_target, split_residency) for a CPU-layer set; turns prefill overlap off when some layers stay unpinned."""
        # the kernels were picked for model_config.decode_target; --moe-cpu-layers auto may still find that every bank fits the pin budget
        decode_target = config.model_config.decode_target
        if decode_target == "cpu" and not cpu_layer_ids:
            decode_target = "gpu"
        if disk_layer_ids and decode_target == "gpu":
            # unpinned (disk) layers decode on the CPU executor, so the cache needs the
            # executor attached even though no --moe-cpu-layers was given
            decode_target = "cpu"
        # split residency: where pinning is quota-capped (_pin_budget_bytes), pin only the GPU layers' banks and mlock the CPU layers'
        # uncapped hosts keep every bank pinned (CPU decode reads them the same; overlap prefill stays on)
        # not applied to plain --moe-strategy cpu; all-locked under a cap = --moe-strategy offload --moe-cpu-layers 1.0
        # a disk-tier split needs the same treatment on ANY host: its layers are
        # unregistered, and the disk-backed banks only exist as an FTW sidecar
        pin_capped = _pin_budget_bytes(self._host_tables_bytes) is not None
        split_residency = (
            (bool(cpu_layer_ids) and config.moe_strategy in ("offload", "hybrid") or bool(disk_layer_ids))
            and (bool(disk_layer_ids) or capped)
        )
        if config.moe_strategy == "cpu" and not split_residency:
            # cpu mode pins every bank for the prefill double buffer; over the pin cap that dies in cudaHostRegister, so lock everything instead
            from freetoken.moe.expert_banks import bank_bytes_estimate, ftw_bank_bytes

            budget = _pin_budget_bytes(self._host_tables_bytes)
            bank_bytes = None
            if budget is not None:
                bank_bytes = ftw_bank_bytes(config.model_path) or bank_bytes_estimate(config.model_config, method)
            if bank_bytes and bank_bytes > budget:
                split_residency = True
                logger.info_rank0(
                    f"--moe-strategy cpu: banks {bank_bytes / 2**30:.2f} GiB exceed the "
                    f"pin budget; OS-locking all layers instead of pinning"
                )
        if split_residency and config.moe_prefill_overlap:
            # locked (unregistered) layers cannot feed the async pinned H2D double buffer; their prefill is a synchronous pageable copy via materialize
            logger.info_rank0(
                "--moe-cpu-layers split residency: disabling MoE prefill overlap "
                "(locked/disk layers prefill via synchronous pageable copies)"
            )
            object.__setattr__(config, "moe_prefill_overlap", False)
        return decode_target, split_residency

    def _moe_pool_bytes(self, pool_sizes: list[int]) -> int:
        # the dedicated piped staging region is part of the bank footprint, not the slots
        return sum(s * self._moe_layer_slot_bytes[g[0]] for g, s in zip(self._moe_pool_groups, pool_sizes)) + getattr(
            self, "_moe_staging_reserve_bytes", 0
        )

    def _moe_pools(self, batch: int) -> list:
        """The slot pools, each with room for the routed experts of ``batch`` decode tokens."""
        model_config = self.config.model_config
        num_experts = model_config.num_experts
        min_num_slots = min(num_experts, model_config.num_experts_per_tok * batch)
        return make_pools(self._moe_pool_groups, num_experts, min_num_slots, self._moe_slot_limit)

    def _resolve_hybrid_fetch(self, config: EngineConfig, cache) -> None:
        """Resolve --moe-hybrid-max-fetch -1 (auto) into a per-layer bandwidth-matched fetch fraction.

        Perfect fetch/compute overlap wants fetched : cpu-computed misses = pcie_bw :
        (cpu_bw - pcie_bw), i.e. fetching a pcie_bw / cpu_bw fraction of each decode
        step's misses -- both sides then finish together instead of one idling. The CPU
        side comes from the cached `ft bench bw` row of each MoE layer's kind (format,
        options, expert shape, top_k, CPU worker threads); the PCIe side is measured live
        on THIS rank's link, because two cards in one box routinely sit in different slots
        and the profile's machine-wide sample cannot express that (see
        _probe_pcie_h2d_gbs). A layer without a row keeps the fixed cap of 1.
        """
        if config.moe_hybrid_max_fetch >= 0:
            return  # explicit fixed cap
        from freetoken.moe.bench_profile import cpu_hideability, cpu_share, fetch_fraction

        cache.hybrid_max_fetch = 1
        layer_rows = self._profile_layer_rows()
        if layer_rows is None:
            logger.warning_rank0("--moe-hybrid-max-fetch auto: the MoE layers bind no expert method to look up in the `ft bench bw` profile; using a fixed fetch cap of 1")
            return
        executor = self.cpu_moe_executor
        keys, labels, rows = layer_rows
        # one live link measurement per rank serves every layer (the CPU term stays per row)
        pcie_gbs = _probe_pcie_h2d_gbs(self.device)
        share = cpu_share(config.tp_info.size)
        hide = cpu_hideability(config.tp_info.size)
        fractions = [
            fetch_fraction(rows.get(key), cpu_share=share, hide=hide, pcie_gbs=pcie_gbs) for key in keys
        ]
        # A/B knob: FREETOKEN_HYBRID_FETCH_FRACTION overrides the resolved split, optionally
        # per rank ("f0,f1"). Heterogeneous PCIe links (e.g. x16 + x4) want per-rank splits
        # no profile can express, and this is the only escape hatch when the probe is off.
        override = os.getenv("FREETOKEN_HYBRID_FETCH_FRACTION", "").strip()
        if override:
            parts = [float(x) for x in override.split(",")]
            picked = parts[min(config.tp_info.rank, len(parts) - 1)]
            logger.info_rank0(
                f"FREETOKEN_HYBRID_FETCH_FRACTION: overriding the {len(fractions)} layer fetch fractions "
                f"-> {picked} (rank {config.tp_info.rank})"
            )
            fractions = [picked] * len(fractions)
        cache.hybrid_fetch_fraction = [f or 0.0 for f in fractions]
        # locked layers fetch the fetch_plan share instead; their own log line lists it
        groups = collections.Counter((labels[l], fractions[l]) for l in range(len(keys)) if l not in cache.locked_hybrid)
        fetched = [f"{f:.1%} on {n} {label} layers" for (label, f), n in groups.items() if f is not None]
        if fetched:
            link = f"measured PCIe {pcie_gbs:.1f} GB/s" if pcie_gbs else "benched PCIe/CPU ratio"
            logger.info_rank0(
                "--moe-hybrid-max-fetch auto: each decode step fetches this share of a layer's expert misses over PCIe "
                f"({link}, the CPU side benched for the layer kind) and computes the rest on the CPU: {'; '.join(fetched)}"
            )
        if missing := sorted({label for label, f in groups if f is None}):
            capped = sum(n for (_, f), n in groups.items() if f is None)
            tp = config.tp_info.size
            hint = "ft bench bw --model <checkpoint>" + (f" --tp-size {tp}" if tp > 1 else "")
            logger.warning_rank0(
                f"--moe-hybrid-max-fetch auto: no `ft bench bw` row for {capped} MoE layers ({', '.join(missing)}) at "
                f"{executor.num_threads} CPU threads; using a fixed fetch cap of 1 there. `{hint}` benches each layer kind"
            )
        benched_isas = {rows[key].get("cpu_moe_isa") for key, f in zip(keys, fractions) if f is not None} - {None}
        if other := sorted(benched_isas - set(executor.isa.split(","))):
            logger.warning_rank0(
                f"--moe-hybrid-max-fetch auto: some `ft bench bw` rows were benched on CPU kernels {other}, but this executor runs "
                f"{executor.isa}; using them anyway"
            )
        self._resolve_hybrid_prefill(cache, fractions)

    def _resolve_hybrid_prefill(self, cache, fractions: list) -> None:
        """Auto prefill split from the decode splits; a manual FREETOKEN_PREFILL_FETCH_FRACTION or 1.0 keeps all-PCIe.

        A chunk's CPU cost scales with routed expert ROUTES (the weights stay in L2/L3 across
        an expert's tokens) while its PCIe cost scales with expert BYTES, so the CPU side is
        relatively cheaper than in decode and the split leans harder onto the CPU. Halving
        the decode split drops a 128-token chunk ~10% faster on the 2-GPU PCIe rig this path
        targets (gen5 x16 ~20 GB/s beside gen4 x4 ~7 GB/s): the slow rank's ~0.86s PCIe stall
        collapses to ~0.07s and its now-CPU-bound GEMM hides under the peer rank's gather.
        Only under TP -- the win is hiding behind the peer rank's gather, so one rank keeps
        the all-PCIe default.
        """
        if not fractions or any(f is None for f in fractions):
            return
        if os.getenv("FREETOKEN_PREFILL_FETCH_FRACTION") or cache.prefill_fetch_fraction < 1.0:
            return
        if get_tp_info().size <= 1:
            return
        cache.prefill_fetch_fraction = 0.5 * (sum(fractions) / len(fractions))
        logger.info(
            f"MoE hybrid prefill: staging {cache.prefill_fetch_fraction:.1%} of each "
            "layer's missing experts over PCIe, the rest on the CPU"
        )

    def _profile_layer_rows(self):
        """(row key, (label)) of each MoE layer's kind in the `ft bench bw` profile, and the profile's rows; None without expert methods."""
        from freetoken.moe.bench_profile import layer_kind_key, load_layer_kinds
        from freetoken.moe.cpu_executor import _format_label

        methods = offload_layer_methods(self.model)
        if methods is None:
            return None
        gpu_name, gpu_uuid = _profile_gpu(self.device.index)
        rows = load_layer_kinds(gpu_name=gpu_name, gpu_uuid=gpu_uuid) or {}
        keys, labels = [], []
        for m in methods:
            fmt, opts = m.cpu_spec()
            c = m.cfg
            keys.append(layer_kind_key(fmt, opts, c.hidden, c.local_intermediate, c.top_k, self.cpu_moe_executor.num_threads))
            labels.append(f"{_format_label(fmt, tuple(sorted(opts.items())))} {c.hidden}x{c.local_intermediate}")
        return keys, labels, rows

    def _init_cpu_moe_executor(self, config: EngineConfig, cache, layers) -> None:
        """Build the persistent CPU MoE executor (decode-time expert compute).

        Must run before CUDA graph capture: the worker pool has to be live for the
        eager warmup forward, and the pinned IO block must be stable for the captured
        nodes.
        """
        from freetoken.moe.cpu_executor import CpuMoeExecutor

        sample = layers[0]
        required = ("top_k", "activation", "apply_router_weight_on_input")
        if not all(hasattr(sample, attr) for attr in required):
            raise NotImplementedError(
                "CPU MoE backend is not yet supported for this model architecture "
                f"(MoE layer {type(sample).__name__} is missing {required})."
            )
        # Decode batches never exceed max_running_req, but CUDA-graph padding can
        # round a batch up to the largest captured size; cover both.
        max_tokens = max(config.max_running_req, config.cuda_graph_max_bs or 0, *(config.cuda_graph_bs or []), 1)
        if cache.ondemand_prefill and cache.prefill_fetch_fraction < 1.0:
            # The prefill split feeds whole chunks to the same pool, so its pinned IO
            # buffers and C++ scratch must cover the largest chunk the on-demand path
            # accepts. Only paid when the split is actually on.
            max_tokens = max(max_tokens, cache.ondemand_max_tokens)
        max_tokens *= config.decode_rows_per_req
        # Match GraphRunner's explicit-size precedence, including an empty list.
        if config.cuda_graph_bs is not None:
            graph_enabled = bool(config.cuda_graph_bs)
        else:
            graph_enabled = config.cuda_graph_max_bs is None or config.cuda_graph_max_bs > 0
        by_id = sorted(layers, key=lambda layer: layer.layer_id)
        layer_formats = [layer.quant_method.cpu_spec() for layer in by_id]
        executor = CpuMoeExecutor(
            cache,
            top_k=sample.top_k,
            activation=sample.activation,
            apply_router_weight_on_input=sample.apply_router_weight_on_input,
            num_threads=config.moe_cpu_threads,
            max_tokens=max_tokens,
            device=self.device,
            activation_dtype=self.dtype,
            graph_enabled=graph_enabled,
            swiglu_alpha=float(sample.alpha),
            swiglu_limit=sample.limit,
            layer_formats=layer_formats,
        )
        cache.set_cpu_executor(executor)
        self.cpu_moe_executor = executor
        if graph_enabled:
            _disable_unsafe_cpu_moe_graphs(config, executor, self.dtype, self.tp_cpu_group)

    def _sync_get_memory(self) -> Tuple[int, int]:
        """Get the min and max free memory across TP ranks, clamped to the whole-device (NVML) free.

        The CUDA allocator view is per-process-namespace: under WSL2 it misses VRAM held by
        clients outside the namespace (e.g. a docker container on the Windows host), so an
        unclamped number over-plans the pools and the first real allocation dies with an
        opaque driver error. NVML sees the whole device, so it wins when the two disagree.
        """
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        cuda_free = get_free_memory(self.device)
        free_memory = _effective_free_bytes(cuda_free, nvml_free_bytes())
        if free_memory < cuda_free - (1 << 30) and not self._mem_view_warned:
            self._mem_view_warned = True
            logger.warning_rank0(
                f"CUDA reports {mem_GB(cuda_free)} free but NVML sees {mem_GB(free_memory)}: another "
                f"client outside this process's CUDA namespace (e.g. a WSL2-external container) "
                f"holds {mem_GB(cuda_free - free_memory)}; planning pools with the NVML value"
            )
        free_mem_tensor = torch.tensor([free_memory, -free_memory], device="cpu", dtype=torch.int64)
        torch.distributed.all_reduce(
            free_mem_tensor, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group
        )
        min_free_memory = int(free_mem_tensor[0].item())
        max_free_memory = -int(free_mem_tensor[1].item())
        if max_free_memory - min_free_memory > 2 * 1024 * 1024 * 1024:
            logger.error(
                f"Memory across TP ranks are imbalanced:"
                f" min {mem_GB(min_free_memory)}, max {mem_GB(max_free_memory)}"
            )
            raise RuntimeError("Memory across TP ranks are imbalanced")

        return min_free_memory, max_free_memory

    def _target_moe_and_expert_bytes(self, moe_cache_size: int | None, pool_sizes: list[int] | None) -> tuple[int, int]:
        cache = self.moe_offload_cache
        if cache is None:
            return moe_cache_size or 0, 0
        if moe_cache_size is None:
            target_moe = cache.cache_size
            nbytes = sum(c.numel() * c.element_size() for _, c in cache.banks)
        else:
            target_moe = moe_cache_size
            nbytes = self._moe_pool_bytes(pool_sizes)
        # pools of several bank layouts have different slot sizes; round up so target * bytes covers them
        return target_moe, -(-nbytes // target_moe)

    def _resize_kv_pool(self, config, num_pages: int, num_swa_pages: int | None) -> None:
        # IN-PLACE, identity-preserving: the CacheManager's swa_pool reference, ctx.kv_cache and
        # the model's per-access pool property all keep pointing at THIS pool, which frees its old
        # buffers before allocating the new ones. mark_for_rebind re-binds per-bind scratch on the
        # next forward (graph re-capture); the prefix tree + page bookkeeping reset is the
        # scheduler's generic cache_manager.rebuild.
        if self.kv_cache.needs_rebind_on_rebuild:
            self.model.mark_for_rebind()
        self.kv_cache.rebuild_from_config(config, num_pages, num_swa_pages=num_swa_pages)
        self.num_pages = num_pages

    def _refresh_seq_state(self, config) -> None:
        num_tokens = self.num_pages * config.page_size
        self.max_seq_len, aligned_max_seq_len = _seq_limits(config, num_tokens)
        if aligned_max_seq_len != self.page_table.shape[1]:
            # max_seq_len changed (e.g. KV grew past the startup token budget); the page table
            # columns must track it or new requests would index out of bounds. The scheduler
            # re-points its managers to engine.page_table on a num_pages rebuild.
            self.ctx.page_table = self.page_table = torch.zeros(
                (config.max_running_req + 1, aligned_max_seq_len),
                dtype=torch.int32,
                device=self.device,
            )
        self.page_table[self.dummy_req.table_idx].fill_(num_tokens)
        self.kv_cache.attach_page_table(self.page_table)

    @torch.inference_mode()
    def rebuild_runtime_cache(
        self,
        *,
        moe_cache_size: int | None = None,
        num_pages: int | None = None,
        num_mamba_slots: int | None = None,
        num_swa_pages: int | None = None,
    ) -> None:
        """Idle-only in-place resize of the MoE slot cache, KV page pool, GDN (mamba) state pool,
        and/or the window pool (num_swa_pages: an absolute pinned window), followed by CUDA-graph
        re-capture. Does NOT reload weights or host expert banks. The caller (scheduler) must
        guarantee no in-flight prefill/decode.
        """
        config = self.config
        if (moe_cache_size is None and num_pages is None and num_mamba_slots is None
                and num_swa_pages is None):
            return

        # 0a. Geometry prevalidation BEFORE any destructive free. An invalid target (moe
        #     slots on a model with no offload cache, moe below num_experts / above the
        #     marlin cap, non-positive pages, or too few GDN slots to run) must reject
        #     recoverably with the old cache intact -- NOT after teardown, which would
        #     leave the server unable to serve. These checks are model-agnostic.
        if moe_cache_size is not None:
            if self.moe_offload_cache is None:
                raise CacheRebuildRejected(
                    "moe_cache_size requested but this model has no MoE offload cache"
                )
            try:
                # a rebuild does not lower max_running_req again, so with GPU decode every pool must hold a full batch; hybrid caps its fetches instead
                batch = config.max_running_req * config.decode_rows_per_req if self.moe_offload_cache.decode_target == "gpu" else 1
                moe_pool_sizes = split_slots(moe_cache_size, self._moe_pools(batch), self._moe_expert_counts)
                self.moe_offload_cache.validate_rebuild(moe_cache_size, moe_pool_sizes)
            except ValueError as e:
                raise CacheRebuildRejected(str(e)) from e
        if num_pages is not None and num_pages <= 0:
            raise CacheRebuildRejected(f"num_pages must be positive, got {num_pages}")
        if num_mamba_slots is not None:
            if self.linear_state_pool is None:
                raise CacheRebuildRejected(
                    "num_mamba_slots requested but this model has no GDN state pool"
                )
            # num_mamba_slots is the USABLE slot count (what the user sets and the status bar
            # shows); the pool also reserves a padding sink (slot 0), so the physical pool is
            # num_mamba_slots + 1. _linear_pool_min_slots is the physical floor -> usable - 1.
            min_usable = _linear_pool_min_slots(config) - 1
            if num_mamba_slots < min_usable:
                raise CacheRebuildRejected(
                    f"num_mamba_slots {num_mamba_slots} is below the minimum {min_usable} "
                    f"(non-evictable working set for max_running_req={config.max_running_req}) "
                    f"needed to run; admission would deadlock"
                )
        if num_swa_pages is not None:
            # An absolute window pin for the radix-SWA window pool (Gemma) or the DSV4 window tier;
            # meaningless for dense/MHA models and the naive SWA path (concurrency x window).
            if not _supports_swa_ratio(config):
                raise CacheRebuildRejected(
                    "num_swa_pages requested but this model has no window pool "
                    "(needs DSV4 or a sliding-window model with --cache-type radix)"
                )
            if num_swa_pages <= 0:
                raise CacheRebuildRejected(
                    f"num_swa_pages must be positive, got {num_swa_pages}"
                )

        # 0b. Pool-family budget fit-check BEFORE any destructive free: an unfit geometry
        #     must reject (recoverable) so the old caches stay intact and serving continues,
        #     rather than freeing and then OOMing into permanent failure. The engine supplies
        #     the memory account; the pool answers whether its target geometry fits.
        target_moe, per_expert_bytes = self._target_moe_and_expert_bytes(
            moe_cache_size, moe_pool_sizes if moe_cache_size is not None else None
        )
        # Price the sibling GDN state pool at ITS target (physical slots = usable + padding
        # sink) and hand the bytes in -- the KV pool only budgets its own tiers.
        target_mamba = (
            num_mamba_slots + 1
            if num_mamba_slots is not None
            else (self.linear_state_pool.num_slots if self.linear_state_pool is not None else None)
        )
        spec_fixed, draft_page = self._spec_budget(config)
        self.kv_cache.validate_rebuild(
            config, num_pages=num_pages,
            num_swa_pages=num_swa_pages, target_moe=target_moe,
            per_expert_bytes=per_expert_bytes, baseline_free=self._baseline_free,
            weights_bytes=self._weights_bytes,
            current_num_pages=self.num_pages,
            device_total=self._device_total,
            nonpool_overhead_bytes=self._nonpool_overhead_floor,
            extra_fixed_bytes=(
                state_pool_bytes(config, target_mamba) if target_mamba is not None else 0
            ) + spec_fixed,
            extra_page_bytes=draft_page,
            extra_note=(
                f", mamba={target_mamba - 1} slots" if target_mamba is not None else ""
            ),
        )

        torch.cuda.synchronize(self.device)
        # Preserve the CUDA-graph batch-size set resolved at startup. The auto heuristic keys
        # off free memory, which is far smaller now that the caches are resident (post-cache
        # free << startup pre-load free), so re-deriving it here would silently drop large
        # batch sizes after the first rebuild. Reusing the already-resolved list keeps the
        # captured coverage identical (the fit-check above guarantees the graph headroom fits).
        prior_graph_bs = self.graph_runner.graph_bs_list
        # Point of no return for the scheduler's rollback logic: from here the live graphs and
        # pools start being freed. A failure BEFORE this flag flips leaves the engine serving
        # untouched (no rollback needed); after it, only a rebuild restores service.
        self.rebuild_teardown_started = True
        # 1. Tear down CUDA graphs + backend capture scratch (free-before-alloc).
        self.attn_backend.reset_capture()
        if self.linear_backend is not None:
            self.linear_backend.reset_capture()
        self.graph_runner.destroy_cuda_graphs()
        if self.spec is not None:
            # the draft KV is keyed by the target's slots, so it can stay only when the target KV pool does
            self.spec.detach(keep_kv=num_pages is None and num_swa_pages is None)
        # 2. Resize caches in place (each frees its old GPU tensors before allocating).
        # Pin the new window first (validated above) so any KV-pool rebuild below sizes the window
        # to it (_dsv4_pool_sizes / _swa_paged_num_tokens read config.swa_num_pages_override).
        # frozen EngineConfig — mutate in place like the moe_cache_size path; `config.x = y` raises
        # FrozenInstanceError, which here aborts the rebuild after the CUDA graphs are gone (→ 503).
        if num_swa_pages is not None:
            object.__setattr__(config, "swa_num_pages_override", num_swa_pages)
        if moe_cache_size is not None:
            assert self.moe_offload_cache is not None, "no MoE offload cache to resize"
            self.moe_offload_cache.rebuild(moe_cache_size, moe_pool_sizes)
        if num_pages is not None:
            # sets self.num_pages (rebuilds KV + window)
            self._resize_kv_pool(config, num_pages, num_swa_pages)
        elif num_swa_pages is not None:
            # Window-only change: no page-count change, but re-derive the window pool at the new
            # pin against the CURRENT page count. This re-allocs the same-size full pool and
            # the resized window, both inside the pool's own rebuild_from_config.
            self._resize_kv_pool(config, self.num_pages, num_swa_pages)
        if num_mamba_slots is not None:
            # Reallocate the GDN state pool (frees old tensors first). Must sit between graph
            # teardown and re-capture so the recaptured graphs bind the new state tensors.
            # +1 for the reserved padding sink: num_mamba_slots is the usable count.
            self.linear_state_pool.rebuild(num_mamba_slots + 1)
        # 3. Refresh max_seq_len (+ generic page table) for the new token budget.
        self._refresh_seq_state(config)
        aligned_max_seq_len = self.page_table.shape[1]
        # 4. Re-capture CUDA graphs against the new tensors (reset_capture above re-armed
        #    the backend; _sync_get_memory empties the cache so freed memory is reclaimed).
        gc.collect()
        free_min = self._sync_get_memory()[0]
        if self.spec is not None:
            self.spec.attach(self)
        # reuse the startup-resolved bs set (see above)
        self.graph_runner = self._make_graph_runner(prior_graph_bs, free_min, aligned_max_seq_len)

    def _make_graph_runner(self, cuda_graph_bs, free_memory: int, max_seq_len: int) -> GraphRunner:
        """The target's graphs: the decode family, or with speculative decoding the verify family in its place."""
        config = self.config
        rows = config.decode_rows_per_req
        verify = {}
        if rows > 1:
            # every decode step is a verify; the verify scratch has max_running_req rows
            cuda_graph_bs = [
                bs for bs in _determine_cuda_graph_bs(
                    cuda_graph_bs, config.cuda_graph_max_bs, free_memory,
                    max_running_req=config.max_running_req,
                )
                if bs <= config.max_running_req
            ]
            verify = dict(rows_per_req=rows, phase="verify", batch_hook=self._prepare_verify_batch)
        runner = GraphRunner(
            stream=self.stream,
            device=self.device,
            forward=self.model.forward,
            attn_backend=self.attn_backend,
            cuda_graph_bs=cuda_graph_bs,
            cuda_graph_max_bs=config.cuda_graph_max_bs,
            free_memory=free_memory,
            max_seq_len=max_seq_len,
            dummy_req=self.dummy_req,
            moe_offload_cache=self.moe_offload_cache,
            mrope=config.model_config.model_is_mrope,
            max_running_req=config.max_running_req,
            out_dtype=torch.float32,
            linear_backend=self.linear_backend,
            # the decode family arms dual-microbatch capture; the verify family ignores it
            model=self.model,
            **verify,
        )
        if self.spec is not None:
            self.spec.capture_graphs(runner.graph_bs_list, runner.graph_pool)
        return runner

    def run_pending_host_fill(self) -> None:
        """Run the deferred host fill stashed by the last forward_batch (if any).

        The scheduler calls this right after draining the previous batch: the fill's
        readback event sits behind that drain's point in stream order, so the wait is
        ~0 and the GPU only stalls for the fill itself (its captured memop WAIT),
        instead of the host issue loop serializing behind the whole previous replay.
        Also flushed at the next forward_batch entry so callers without the scheduler
        hook (offline loops) can never leave a WAIT unanswered."""
        fill = self._pending_host_fill
        if fill is not None:
            self._pending_host_fill = None
            from freetoken.moe import _debug_stats

            _dbg = _debug_stats.probe()
            if _dbg is not None:
                import time as _time

                _f0 = _time.perf_counter()
            fill()
            if _dbg is not None:
                _dbg.host_phase("ple.fill", _time.perf_counter() - _f0)

    def _prepare_verify_batch(self, batch: Batch) -> None:
        batch.features = self.spec.feature_sink(batch)

    def commit_verify(self, batch, counts, out: torch.Tensor) -> None:
        """Commit each verified request's first ``counts`` tokens (row i of ``out`` is reqs[i]) to the target's per-request state."""
        reqs = batch.reqs
        if self.linear_state_pool is not None and self.linear_state_pool.verify_scratch is not None:
            self.linear_state_pool.commit_verify([gdn_slot(r) for r in reqs], counts)
        # roll the HCA compressor carry ring back to the committed frontier (the rejected
        # draft rows' carry writes overwrote it during the verify forward); the compressor
        # reads the verify batch's snapshot, so run inside its forward context
        with self.ctx.forward_batch(batch):
            batch.active_table_idx = torch.tensor(
                [r.table_idx for r in batch.reqs], dtype=torch.int64, device=self.device)
            self.attn_backend.prepare_metadata(batch)
            for layer in self.model.model.layers.op_list:
                # only the HCA models name it .attn; qwen / inkling2 layers carry .self_attn
                attn = getattr(layer, "attn", None)
                if attn is not None and hasattr(attn, "rollback_carry"):
                    attn.rollback_carry(counts)
        for req, n, tokens in zip(reqs, counts, out):
            if req.output_token_counts is not None:
                req.output_token_counts.scatter_add_(0, tokens[:n], req.output_token_counts.new_ones(n))

    def _spec_budget(self, config) -> tuple[int, int]:
        """(fixed bytes, draft KV bytes per page) speculative decoding adds next to the KV pool."""
        if getattr(self, "spec", None) is None:
            return 0, 0
        fixed, per_token = self.spec.budget(config)
        return fixed, per_token * config.page_size

    def forward_logits(self, batch: Batch) -> torch.Tensor:
        """The batch's logits from its captured graph, or eagerly when none fits.

        The spec runtime's verify entry (SpecRuntime.verify_step calls this); the
        scheduler's prefill/decode path goes through forward_batch instead."""
        if torch.cuda.current_stream() is self.stream:
            self.run_pending_host_fill()
        use_graph = self.graph_runner.can_use_cuda_graph(batch)
        with self.ctx.forward_batch(batch), self.model.forward_host_ctx(batch, use_graph) as _deferred_fill:
            logits = self.graph_runner.replay(batch) if use_graph else self.model.forward()
        # PLE deferred fill: same contract as forward_batch -- a verify batch on a PLE
        # model parks at the lookup's memop WAIT until the fill signals it post-drain.
        if _deferred_fill is not None:
            if torch.cuda.current_stream() is not self.stream or os.getenv("PLE_FILL_AT_EXIT") == "1":
                _deferred_fill()
            else:
                self._pending_host_fill = _deferred_fill
        if self.cpu_moe_executor is not None:
            self.cpu_moe_executor.raise_if_unhealthy()
        return logits

    def forward_batch(self, batch: Batch, args: BatchSamplingArgs) -> ForwardOutput:
        from freetoken.moe import _debug_stats

        if torch.cuda.current_stream() is self.stream:
            # the deferred-fill slot is the main loop's; a piped chunk's eager path
            # stages PLE rows inline on its own stream and must not touch it
            self.run_pending_host_fill()
        _dbg = _debug_stats.probe()
        _ek = "p." if batch.is_prefill else "d."
        if _dbg is not None:
            import time as _time

            _te0 = _time.perf_counter()
        assert torch.cuda.current_stream() in (self.stream, self.prefill_stream)
        if _dbg is not None:
            _te1 = _time.perf_counter()
        if batch.mm_gather_plan:
            self._run_mm_encoder(batch)
        spec_prefill = self.spec is not None and batch.is_prefill
        if spec_prefill:
            batch.features = self.spec.feature_sink(batch)
        use_graph = self.graph_runner.can_use_cuda_graph(batch)
        # Prefill chunk graph (phase 1: single-req T=128 continuations, slot-direct
        # promote, qsa_sparse): a captured continuation chunk samples nothing, so its
        # replay returns a dummy ForwardOutput the ChunkedReq drain branch never reads.
        pg = None
        pg_before = None
        # the prefill-chunk graph path warms/captures on the calling thread; a piped
        # chunk must stay eager (Strata's rule: the reader thread never captures --
        # capture takes the driver lock and can wait for the device the windows use)
        if batch.is_prefill and torch.cuda.current_stream() is self.stream:
            from .prefill_graph import prefill_graph_enabled

            if prefill_graph_enabled():
                runner = getattr(self, "_prefill_graph", None)
                if runner is None:
                    from .prefill_graph import PrefillGraphRunner

                    runner = self._prefill_graph = PrefillGraphRunner(self)
                if runner.graph is not None and runner.eligible(self, batch):
                    for req in batch.reqs:
                        req.complete_one()
                    return runner.run(self, self.model, batch)
                if runner.eligible(self, batch):
                    pg = runner
                    if pg.warm + 1 >= pg.WARM_STEPS:
                        pg_before = pg.save_state(self, batch.reqs[0].linear_slot_idx)
        # NOTE: whole-forward SYNC instrumentation is only safe with PLE_FILL_AT_EXIT=1:
        # the captured decode graph parks at the PLE lookup's memop WAIT until the
        # deferred fill signals it post-drain, so a torch.cuda.synchronize around the
        # replay would deadlock the scheduler loop unless the fill ran at ctx exit.
        _profiling = (
            _dbg is not None
            and not batch.is_prefill
            and os.getenv("PLE_FILL_AT_EXIT") == "1"
            and _dbg.should_profile()
        )
        if _profiling:
            import torch.profiler as _tp

            _prof = _tp.profile(
                activities=[_tp.ProfilerActivity.CUDA],
                record_shapes=_debug_stats.PROFILE_SHAPES,
            )
            _prof.__enter__()
        if _dbg is not None:
            _tc0 = _time.perf_counter()
            _dbg.host_phase(_ek + "fe.assert", _te1 - _te0)
            _dbg.host_phase(_ek + "fe.entry", _tc0 - _te1)
        with self.ctx.forward_batch(batch), self.model.forward_host_ctx(batch, use_graph) as _deferred_fill:
            if _dbg is not None:
                _tc1 = _time.perf_counter()
            if use_graph:
                logits = self.graph_runner.replay(batch)
            else:
                logits = self.model.forward()
            if _dbg is not None:
                _tc2 = _time.perf_counter()
                _dbg.host_phase(_ek + "fb.ctxenter", _tc1 - _tc0)
                _dbg.host_phase(_ek + "fb.model", _tc2 - _tc1)
        # A failed launch skips this (exception unwinds past it): no WAIT is pending
        # for a replay that never launched, so the fill must not run -- same contract
        # the ple_disk ctx had when it ran the deferred callable at its own exit.
        if _deferred_fill is not None and torch.cuda.current_stream() is not self.stream:
            # piped chunk: run its own fill before returning (the main loop's post-drain
            # slot is single-owner and currently belongs to a decode replay)
            _deferred_fill()
        elif _deferred_fill is not None:
            if os.getenv("PLE_FILL_AT_EXIT") == "1":
                # A/B knob: the historical at-exit execution point (blocks the issue
                # loop on the readback event until the previous replay completes).
                _deferred_fill()
            else:
                self._pending_host_fill = _deferred_fill
        if _profiling:
            # safe only because AT_EXIT mode ran the fill above (see the NOTE)
            torch.cuda.synchronize(self.device)
            _prof.__exit__(None, None, None)
            _dbg.profile_dump(_prof)
        if _dbg is not None:
            _tm0 = _time.perf_counter()
        if self.cpu_moe_executor is not None:
            # One pinned read: surfaces a fired flag-handshake watchdog (dead coordinator
            # -> stale expert outputs) as a loud error instead of silent corruption.
            self.cpu_moe_executor.raise_if_unhealthy()

        for req in batch.reqs:
            req.complete_one()

        batch_logits = logits[: batch.size]
        if _dbg is not None:
            _ts = _time.perf_counter()
            _dbg.host_phase(_ek + "fb.mid", _ts - _tm0)
        next_tokens_gpu = self.sampler.sample(batch_logits, args).to(torch.int32)
        # thinking wrap-up: force the end-of-thinking tag when the remaining budget
        # runs low mid-think. Eager (post-graph) so the override reaches both the
        # token_pool feedback and the CPU reply consistently.
        _tw = getattr(self, "_think_wrap", None)
        if _tw is not None:
            _tw.apply(batch, next_tokens_gpu)
        next_tokens_cpu = next_tokens_gpu.to("cpu", non_blocking=True)
        copy_done_event = torch.cuda.Event()
        # record on the stream that RAN the forward: the drain waits this event whether
        # the batch executed on the engine stream or the piped prefill stream
        copy_done_event.record(torch.cuda.current_stream())
        if spec_prefill:
            # after the D2H is queued: the drain waits for the copy only, while the draft's work overlaps it
            self.spec.on_prefill(batch, next_tokens_gpu)
        if pg is not None:
            # Capture on THIS chunk's context after its eager result is sealed (the
            # drain consumes the eager output above; capture restores the GDN live
            # slot around warm/capture/replay and verifies the replay reproduces the
            # eager post-state, so adoption is all-or-nothing). warm counts EVERY
            # eligible eager chunk (the spec-graph pattern), not just armed ones.
            pg.warm += 1
            if pg_before is not None and pg.warm >= pg.WARM_STEPS:
                after = pg.save_state(self, batch.reqs[0].linear_slot_idx)
                pg.capture_after_chunk(
                    self, self.model, batch, batch.reqs[0], pg_before, after
                )
        if _dbg is not None:
            _te = _time.perf_counter()
            _dbg.host_phase("fb.sample", _te - _ts)
            _dbg.host_phase(_ek + "fe.ret", _time.perf_counter() - _te)
        return ForwardOutput(next_tokens_gpu, next_tokens_cpu, copy_done_event)

    @torch.inference_mode()
    def _warmup_prefill(self) -> None:
        """Compile the Triton prefill path before the first real request.

        Decode CUDA graph capture warms the decode path, but the first prefill
        can still pay Triton/cublas setup costs. Use the dummy request row and
        restore it afterwards so padded decode graph replay keeps using the
        dedicated dummy KV slot.

        Covers multiple sequence lengths to pre-compile Triton kernels across
        the shape buckets that FLA/GDN autotune keys on, and also warms the
        sampling path (softmax + top-k/top-p) so the first real request does
        not pay JIT or autotune latency.

        Tokens are seeded-random, NOT zeros: all-zero ids collapse MoE routing
        onto a degenerate expert set (~66/layer vs ~165 for real text), so the
        small-per-expert token-count kernel buckets, the CPU-executor dispatch
        for a realistic miss spread and the PLE n-gram row paths all stayed
        cold until the first real request. A fixed CPU-seeded generator keeps
        every TP rank on the identical sequence (routing and collectives must
        agree) and the run reproducible.
        """
        if self.max_seq_len < 2:
            return

        # Cover the shape buckets that Triton FLA kernels specialize on.
        # 64 tokens matches typical chat-template prompts; 256 covers longer
        # system-prompt conversations. Sampling warmup runs only at the last
        # length since those kernels are shape-independent.
        candidates = [64, 128, 256]
        if self.piped_prefill:
            # A piped chunk runs EAGER on the pipe thread at runtime, so a first-time
            # Triton specialization there loads a cubin (a device allocation) while the
            # decode graph's untimed shm rendezvous spins on the peer rank - measured
            # tp2 deadlock on a cold 16k prompt. Warm the chunk buckets here instead,
            # single-threaded. Include lengths that are NOT multiples of 16: Triton
            # specializes integer args on %16 and real prompts have arbitrary lengths
            # (the 151-token victim chunk was the one that wedged).
            budget = max(2, min(self.config.max_extend_tokens, self.max_seq_len))
            candidates += [budget, budget - 1, max(2, budget // 2), 255]
        warmup_lens = sorted({min(l, self.max_seq_len) for l in candidates if l <= self.max_seq_len and l >= 2})
        if not warmup_lens:
            warmup_lens = [min(64, self.max_seq_len)]
        if not warmup_lens or warmup_lens[0] < 2:
            return

        # One deterministic draw, sliced per length: identical on every rank.
        vocab_size = self.config.model_config.vocab_size
        gen = torch.Generator().manual_seed(0x5EED)  # fixed: rank/device independent
        warm_tokens = torch.randint(
            0, max(2, vocab_size), (max(warmup_lens),), generator=gen, dtype=torch.int32
        )

        dummy_row = self.page_table[self.dummy_req.table_idx]
        dummy_slot = int(dummy_row[0].item())
        started = torch.cuda.Event(enable_timing=True)
        ended = torch.cuda.Event(enable_timing=True)
        started.record(self.stream)
        try:
            last_logits = None
            for length in warmup_lens:
                dummy_row[:length] = torch.arange(
                    length, dtype=torch.int32, device=self.device
                )
                req_ids = warm_tokens[:length]
                warm_req = Req(
                    input_ids=req_ids,
                    table_idx=self.dummy_req.table_idx,
                    cached_len=0,
                    output_len=1,
                    uid=-1,
                    sampling_params=None,  # type: ignore[arg-type]
                    cache_handle=None,  # type: ignore[arg-type]
                )
                batch = Batch(reqs=[warm_req], phase="prefill")
                batch.padded_reqs = batch.reqs
                batch.input_ids = req_ids.to(self.device, non_blocking=True)
                batch.positions = torch.arange(length, dtype=torch.int32, device=self.device)
                if self.config.model_config.model_is_mrope:
                    batch.mrope_positions = (
                        batch.positions.unsqueeze(0).expand(3, -1).contiguous()
                    )
                batch.out_loc = dummy_row[:length]
                self.attn_backend.prepare_metadata(batch)
                with self.ctx.forward_batch(batch):
                    last_logits = self.model.forward()
            # Warm the sampling path once (shape-independent) so the first real
            # request skips JIT compilation of softmax + top-k/top-p kernels.
            if last_logits is not None and last_logits.numel() > 0:
                sample_logits = last_logits[:1].float()
                temps = torch.tensor([0.7], dtype=torch.float32, device=self.device)
                from freetoken.kernel.backend import is_flashinfer_installed
                if is_flashinfer_installed():
                    import flashinfer.sampling as _samp
                else:
                    import freetoken.kernel.triton.sampling as _samp
                from freetoken.utils import is_sm90_supported as _sm90
                probs = _samp.softmax(sample_logits, temps, enable_pdl=_sm90())
                _samp.top_k_top_p_sampling_from_probs(
                    probs,
                    torch.tensor([64], dtype=torch.int32, device=self.device),
                    torch.tensor([0.95], dtype=torch.float32, device=self.device),
                )
        finally:
            dummy_row.fill_(dummy_slot)
            if self.moe_offload_cache is not None:
                self.moe_offload_cache.reset()
        ended.record(self.stream)
        torch.cuda.synchronize(self.device)
        logger.info_rank0(
            f"Prefill warmup complete for lengths {warmup_lens} "
            f"in {started.elapsed_time(ended) / 1000.0:.3f} s"
        )

    def shutdown(self) -> None:
        keeper = getattr(self, "clock_keeper", None)
        if keeper is not None:
            keeper.stop()
        self.graph_runner.destroy_cuda_graphs()
        torch.distributed.destroy_process_group()
        destroy_distributed()


def _probe_pcie_h2d_gbs(device: torch.device, mib: int = 16, reps: int = 3) -> "float | None":
    """This rank's pinned-host -> device copy bandwidth in GB/s, or None when unmeasurable.

    The hybrid decode split needs the link THIS rank actually got: two cards in one box
    routinely sit in different slots (measured on a 2-GPU PCIe rig: gen3 x16 = 12.6 GB/s
    next to gen4 x4 = 7.1 GB/s), and a cached benchbw profile cannot express that per
    rank. ~10 ms once at startup; never raises, so any failure keeps the profile split.
    """
    if device is None or device.type != "cuda":
        return None
    nbytes = mib * 1024 * 1024
    try:
        src = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
        dst = torch.empty(nbytes, dtype=torch.uint8, device=device)
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            dst.copy_(src, non_blocking=True)  # warm up: first copy pays lazy setup
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            for _ in range(reps):
                dst.copy_(src, non_blocking=True)
            end.record(stream)
        end.synchronize()
        ms = start.elapsed_time(end)
        del src, dst
        return reps * nbytes / (ms * 1e-3) / 1e9 if ms > 0.0 else None
    except Exception:  # noqa: BLE001 -- a probe must never fail the boot
        return None


def _profile_gpu(index: "int | None" = None) -> Tuple[str | None, str | None]:
    """(name, uuid) of visible device ``index`` (default: the current, i.e. bound, device); (None, None) without CUDA."""
    if not torch.cuda.is_available():
        return None, None
    ident = gpu_identity(torch.cuda.current_device() if index is None else index)
    return ident["name"], ident["uuid"]


def _is_unified_memory_gpu(index: "int | None" = None) -> bool:
    """True when the GPU has no separate device memory (cudaDevAttrIntegrated): host
    banks and the GPU slot cache are the same DRAM, so the offload family's pinned
    staging + slot gather are DRAM-to-DRAM copies with no PCIe link to hide behind.

    The attribute is reliable on true-UMA parts (Jetson, GB10/DGX Spark) but not on
    C2C-linked discrete-HBM parts (GH200 reports integrated=0 despite coherent CPU
    memory), and it has only been verified on GB10 so far --
    FREETOKEN_UNIFIED_MEMORY=0/1 overrides the probe where the attribute lies."""
    env = os.environ.get("FREETOKEN_UNIFIED_MEMORY")
    if env is not None:
        return env.strip().lower() not in {"0", "false", "no", "off"}
    if not torch.cuda.is_available():
        return False
    try:
        dev = torch.cuda.current_device() if index is None else index
        return bool(torch.cuda.get_device_properties(dev).is_integrated)
    except Exception:
        return False


_RESIDENT_EXPERT_QUANTS = ("none", "fp8_block", "nvfp4", "gguf")


def _fused_resident_ok(model_config) -> bool:
    """Whether the resident ('fused') MoE path can hold this model's experts; DeepSeek-V4 experts stay offload."""
    if getattr(model_config, "expert_quant", "none") not in _RESIDENT_EXPERT_QUANTS:
        return False
    return getattr(model_config, "moe_weight_format", None) in (None, "bf16", "mxfp4")


def _set_allocator_settings(value: str) -> None:
    """Set the allocator config through whatever spelling this torch build exports.

    ``torch.cuda.memory._set_allocator_settings`` became a FutureWarning-emitting shim over
    ``torch._C._accelerator_setAllocatorSettings`` in torch 2.11; both take the same
    ``PYTORCH_ALLOC_CONF``-shaped string."""
    setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None)
    if setter is None:  # pragma: no cover - torch < 2.11
        torch.cuda.memory._set_allocator_settings(value)
    else:
        setter(value)


# torch builds compiled without the CUDA driver API (the native Windows wheel among them) accept
# the setting and then ignore it, warning once from the allocator config itself.
_UNSUPPORTED_ALLOCATOR_WARNING = "not supported on this platform"


def _allocator_setting_ignored(caught: list) -> bool:
    """Whether the captured probe warnings say this build took the setting and dropped it."""
    return any(
        _UNSUPPORTED_ALLOCATOR_WARNING in str(w.message) and "expandable_segments" in str(w.message)
        for w in caught
    )


def _ensure_expandable_segments(device: torch.device) -> None:
    """Default the CUDA allocator to expandable segments.

    The motivating case is the offload prefill, which repeatedly dequantizes
    variable-sized NVFP4 expert blocks to BF16 (a different size per layer as the
    active-expert count varies). Under that alloc/free churn the default caching
    allocator fragments badly -- reserved memory can balloon far past the actual peak
    allocation (observed ~78GiB reserved for a <30GiB working set).
    ``expandable_segments`` lets freed regions of any size be reused, keeping
    reserved ~= allocated, so it is applied to every run, not just offload ones.

    Env vars are parsed once at import and ignored if set afterwards, so we apply the
    setting via the runtime API instead. Must run before the first CUDA allocation (the
    caller guarantees CUDA is not yet initialized). Any user-provided allocator config
    is respected and left untouched.

    The setting is verified with a probe allocation: expandable segments ride on the CUDA
    VMM API, which some stacks (notably WSL2) do not implement -- without the probe the
    first real allocation dies with an opaque cudaErrorUnknown deep in model construction.
    A failed probe leaves the context usable, so re-setting the default allocator is a
    clean in-process fallback. A build compiled without the CUDA driver API (the native
    Windows one) never reaches the probe: it takes the setting, warns that the platform does
    not support it, and keeps the default allocator, so that warning is what settles it.
    """
    if os.environ.get("PYTORCH_ALLOC_CONF") or os.environ.get("PYTORCH_CUDA_ALLOC_CONF"):
        return
    try:
        _set_allocator_settings("expandable_segments:True")
    except Exception as exc:  # pragma: no cover - depends on torch build
        logger.info_rank0(f"Could not enable expandable_segments ({exc}); continuing")
        return
    caught: list = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            probe = torch.empty(1 << 20, dtype=torch.uint8, device=device)
            del probe
    except Exception as exc:
        _set_allocator_settings("expandable_segments:False")
        logger.warning_rank0(
            f"expandable_segments is unavailable here (probe allocation failed: {exc}); the "
            f"CUDA VMM API is not implemented by this stack (e.g. WSL2) - using the default allocator"
        )
        return
    if _allocator_setting_ignored(caught):
        _set_allocator_settings("expandable_segments:False")
        logger.info_rank0(
            "expandable_segments is compiled out of this torch build (no CUDA driver API), so the "
            "default caching allocator stays in charge and a fragmented run can reserve past its "
            "peak - PYTORCH_ALLOC_CONF=backend:cudaMallocAsync is this platform's alternative"
        )
        return
    for w in caught:  # whatever else the probe warned about keeps its normal filters
        warnings.warn(str(w.message), w.category or UserWarning)
    logger.info_rank0("Enabled expandable_segments (override via PYTORCH_ALLOC_CONF)")


def _resolve_cache_type(has_linear_attention: bool, requested: str) -> str:
    # Hybrid GDN models default to the HybridRadixCache (snapshots GDN state at chunk
    # boundaries -> cross-request prefix reuse). An explicit ``--cache-type naive`` opts out
    # to the old no-reuse path (debugging / parity baseline / lower GDN-state memory).
    if has_linear_attention:
        return "naive" if requested == "naive" else "hybrid_radix"
    return requested


def _adjust_dsv41_config(config: EngineConfig, override) -> None:
    """DeepSeek-V4.1 config reconciliation, the DSV4 policy with the replay knob: sync the
    runtime into ``dsv41_args``, page_size = the window page P, radix -> swa_radix, decode graph
    batches <= max_running_req. Unlike DSV4 the prefill chunk keeps ``max_extend_tokens`` (whole
    window pages): at a 1M ceiling the window pool alone would admit ~40K-token chunks whose
    activations (64 x 512 latent queries per token) do not fit next to the expert cache."""
    model_config = config.model_config
    args = model_config.dsv41_args
    args.max_seq_len = config.max_seq_len
    args.max_batch_size = config.max_running_req + 1  # +1 dummy
    args.swa_decoder_replay = config.swa_decoder_replay
    P = args.window_size
    override("page_size", P)
    logger.info_rank0(
        f"DSV41 KV pages are {P}-token window pages; page_size set to {P}; SWA decoder replay: {args.swa_decoder_replay}"
        + ("" if args.swa_decoder_replay == "exact" else f" (prefix hits stop {P} tokens before the prompt end)")
    )
    if getattr(config, "cache_type", "radix") != "naive":
        override("cache_type", "swa_radix")
    current = getattr(config, "max_extend_tokens", None)  # a SchedulerConfig field
    if current is not None and (extend := max(P, current // P * P)) != current:
        override("max_extend_tokens", extend)
    mr = config.max_running_req
    if config.cuda_graph_max_bs is not None and config.cuda_graph_max_bs > mr:
        logger.warning_rank0(f"cuda_graph_max_bs {config.cuda_graph_max_bs} exceeds max_running_req {mr}; clamping (larger decode batches never occur).")
        override("cuda_graph_max_bs", mr)
    if config.cuda_graph_bs is not None:
        kept = [bs for bs in config.cuda_graph_bs if bs <= mr]
        if kept != list(config.cuda_graph_bs):
            logger.warning_rank0(f"dropping cuda_graph_bs entries above max_running_req {mr}: {[bs for bs in config.cuda_graph_bs if bs > mr]}")
            override("cuda_graph_bs", kept)


def _adjust_dsv4_config(config: EngineConfig, override) -> None:
    """DSV4 engine-config reconciliation at config-resolution time (before the pool exists).
    Syncs the resolved runtime config into the opaque ``dsv4_args`` payload, sets
    page_size to the window page P, forces single-chunk prefill, and clamps cuda_graph_bs/max_bs to
    the DSV4 decode batch size.
    """
    model_config = config.model_config
    model_config.dsv4_args.max_seq_len = config.max_seq_len
    model_config.dsv4_args.max_batch_size = config.max_running_req + 1  # +1 dummy
    # config.swa_full_tokens_ratio is the DSV4 window/full ratio directly (default sizing);
    # a runtime rebuild pins an absolute window via swa_num_pages_override instead.
    # DSV4's KV page IS the P-token window page (window == radix reuse granularity == lcm of
    # the compress ratios), so max_num_tokens = num_pages * page_size holds like every model.
    P = model_config.dsv4_args.window_size
    override("page_size", P)
    logger.info_rank0(f"DSV4 KV pages are {P}-token window pages; page_size set to {P}")
    # The generic CacheManager materializes DSV4 'radix' as the shared SWARadixCache (is_swa);
    # 'naive' stays naive with the pool's swa currency riding swa_paged.
    if getattr(config, "cache_type", "radix") != "naive":
        override("cache_type", "swa_radix")
    # 'radix' (SWARadixCache on the full-loc currency, carry-aware re-prefill) is the default and is
    # honored, as is an explicit 'naive'. Don't let max_extend_tokens force a second chunk within
    # one prompt (the pool's prefill_chunk_budget still chunks prompts larger than the window
    # pool); prefill batches ragged (bs>=1), each segment resuming from its own cached_len.
    if getattr(config, "max_extend_tokens", 0) < config.max_seq_len:
        override("max_extend_tokens", config.max_seq_len)

    # DSV4 decode batches at most max_running_req rows; its full-loc snapshot is sized to that,
    # so a graph bs above it would exceed the backend's captured snapshot rows. Clamp any
    # oversized explicit list / max_bs here (before GraphRunner ever sees it).
    mr = config.max_running_req
    if config.cuda_graph_max_bs is not None and config.cuda_graph_max_bs > mr:
        logger.warning_rank0(
            f"cuda_graph_max_bs {config.cuda_graph_max_bs} exceeds DSV4 max_running_req {mr}; "
            "clamping to max_running_req (larger decode batches never occur)."
        )
        override("cuda_graph_max_bs", mr)
    if config.cuda_graph_bs is not None:
        kept = [bs for bs in config.cuda_graph_bs if bs <= mr]
        if kept != list(config.cuda_graph_bs):
            dropped = [bs for bs in config.cuda_graph_bs if bs > mr]
            logger.warning_rank0(
                f"dropping cuda_graph_bs entries {dropped} above DSV4 max_running_req {mr} "
                "(larger decode batches never occur)."
            )
            override("cuda_graph_bs", kept)


def _adjust_ernie55_config(config: EngineConfig, override) -> None:
    """ERNIE 5.5 engine-config reconciliation: the DSV4 policy (its HCA layers ARE
    DSV4 window+compressed attention), with the DSA slabs riding the same pool.
    Syncs the runtime into the Ernie55Args payload, page_size = the window page P,
    radix -> swa_radix, single-chunk prefill, graph bs <= max_running_req."""
    model_config = config.model_config
    args = model_config.dsv4_args
    args.max_seq_len = config.max_seq_len
    args.max_batch_size = config.max_running_req + 1  # +1 dummy
    P = args.window_size
    override("page_size", P)
    logger.info_rank0(f"ERNIE 5.5 KV pages are {P}-token window pages; page_size set to {P}")
    if getattr(config, "cache_type", "radix") != "naive":
        override("cache_type", "swa_radix")
    if getattr(config, "max_extend_tokens", 0) < config.max_seq_len:
        override("max_extend_tokens", config.max_seq_len)
    mr = config.max_running_req
    if config.cuda_graph_max_bs is not None and config.cuda_graph_max_bs > mr:
        logger.warning_rank0(
            f"cuda_graph_max_bs {config.cuda_graph_max_bs} exceeds ERNIE 5.5 max_running_req {mr}; "
            "clamping to max_running_req (larger decode batches never occur)."
        )
        override("cuda_graph_max_bs", mr)
    if config.cuda_graph_bs is not None:
        kept = [bs for bs in config.cuda_graph_bs if bs <= mr]
        if kept != list(config.cuda_graph_bs):
            logger.warning_rank0(
                f"dropping cuda_graph_bs entries {[bs for bs in config.cuda_graph_bs if bs > mr]} "
                f"above ERNIE 5.5 max_running_req {mr} (larger decode batches never occur)."
            )
            override("cuda_graph_bs", kept)


def _parse_cpu_layers_spec(spec: str, num_moe_layers: int) -> frozenset[int]:
    """Parse ``--moe-cpu-layers``: an explicit MoE-layer id list (``"3,7,11"``), a count
    (``"8"`` -> 8 layers evenly strided across depth), or a fraction (``"0.5"``). Ids are
    indices into the MoE layers, ``[0, num_moe_layers)``."""
    s = spec.strip()
    if not s:
        return frozenset()
    if "," in s:
        ids = {int(x) for x in s.split(",") if x.strip()}
        for i in ids:
            if not 0 <= i < num_moe_layers:
                raise ValueError(
                    f"--moe-cpu-layers id {i} out of range [0, {num_moe_layers})"
                )
        return frozenset(ids)
    if "." in s:
        frac = float(s)
        if not 0.0 <= frac <= 1.0:
            raise ValueError(f"--moe-cpu-layers fraction {frac} must be in [0, 1]")
        k = round(frac * num_moe_layers)
    else:
        k = int(s)
        if not 0 <= k <= num_moe_layers:
            raise ValueError(f"--moe-cpu-layers count {k} must be in [0, {num_moe_layers}]")
    # k layers spread evenly across depth (frozenset dedups any rounding collisions;
    # k == 0 yields an empty range, hence an empty set).
    return frozenset(round(i * num_moe_layers / k) for i in range(k))


def _resolve_cpu_layers(config: EngineConfig, num_moe_layers: int, *, reserved: int = 0, method=None) -> frozenset[int]:
    """MoE layer ids whose decode runs on the CPU executor.

    ``--moe-strategy cpu`` -> every layer. ``--moe-strategy offload`` + ``--moe-cpu-layers``
    -> the parsed subset, or the pin-budget pick for ``auto`` (the rest stay on the GPU offload/PCIe path). Otherwise none.
    """
    if config.moe_strategy == "cpu":
        return frozenset(range(num_moe_layers))
    spec = config.moe_cpu_layers
    if not spec or not is_offload_moe_strategy(config.moe_strategy):
        return frozenset()
    if spec.strip() == "auto":
        return _auto_cpu_layers(config, num_moe_layers, reserved=reserved, method=method)
    return _parse_cpu_layers_spec(spec, num_moe_layers)


def _decode_target(config: EngineConfig) -> str:
    """Where routed experts decode, from the flags alone: hybrid co-compute, the CPU executor for some or all layers, or the GPU slot cache."""
    if config.moe_strategy == "hybrid":
        return "hybrid"
    if config.moe_strategy == "cpu" or (config.moe_cpu_layers and is_offload_moe_strategy(config.moe_strategy)):
        return "cpu"
    return "gpu"


# expert activations the CPU MoE executor supports (csrc ActKind)
_CPU_MOE_ACTS = (
    "silu", "swish", "gelu", "gelu_tanh", "gelu_pytorch_tanh", "swigluoai",
    "swiglu_clamp", "situ",
)


def _cpu_moe_executor_viable(model_config) -> bool:
    """Whether an automatic CPU-decode decision may target the CPU MoE executor.

    A default boot must degrade to GPU offload instead of crashing in CpuMoeExecutor after the whole load; explicit cpu/hybrid/--moe-cpu-layers picks still fail loudly."""
    from freetoken.moe.cpu_executor import compiled_extension_supports

    try:
        from freetoken.kernel import _cpu_moe
    except ImportError:
        return False
    act = getattr(model_config, "hidden_act", "silu")
    moe_wfmt = getattr(model_config, "moe_weight_format", None)
    if act not in _CPU_MOE_ACTS and moe_wfmt != "mxfp4":
        return False
    if moe_wfmt != "mxfp4" and not compiled_extension_supports(act):
        return False
    expert_quant = getattr(model_config, "expert_quant", "none")
    fmt = expert_quant if expert_quant != "none" else (moe_wfmt or "bf16")
    if fmt == "gguf":
        from freetoken.kernel import ggml_cpu

        return fmt in _cpu_moe.weight_formats() and ggml_cpu.select() is not None
    return fmt == "mxfp4" or fmt in _cpu_moe.weight_formats()


def _host_ram_bytes() -> int | None:
    """Physical RAM: sysconf on POSIX, GlobalMemoryStatusEx on Windows (no sysconf there)."""
    if os.name == "nt":
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return int(status.ullTotalPhys)
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def _pin_budget_bytes(reserved: int = 0) -> int | None:
    """Bytes this process can still safely cudaHostRegister, or None when the platform does not cap pinning (plain Linux).

    WDDM-backed CUDA caps pinning near half of RAM, shared across processes: WSL budgets 40%, native
    Windows 45% (measured: the driver refused at 63 of 127 GiB). FREETOKEN_PIN_BUDGET_GB overrides
    anywhere. ``reserved`` subtracts host bytes already pinned outside the expert banks (qwen4_exp's PLE table)."""
    if env := os.environ.get("FREETOKEN_PIN_BUDGET_GB"):
        return max(0, int(float(env) * 2**30) - reserved)
    wsl = hasattr(os, "uname") and "microsoft" in os.uname().release.lower()  # WSL kernel tag
    if os.name != "nt" and not wsl:
        return None
    ram = _host_ram_bytes()
    if ram is None:
        return None
    return max(0, int(ram * (0.45 if os.name == "nt" else 0.4)) - reserved)


def _bank_bytes(config: EngineConfig, method=None, layer_methods=None) -> int | None:
    from freetoken.moe.expert_banks import bank_bytes_estimate, ftw_bank_bytes

    return ftw_bank_bytes(config.model_path) or bank_bytes_estimate(config.model_config, method, layer_methods)


def _pin_hint(reserved: int) -> str:
    if _pin_budget_bytes(reserved) is None:
        return "the expert banks need more page-locked host RAM than this host has; free host RAM or serve a smaller model"
    return (
        "pass --moe-cpu-layers auto to lock the layers over the pin budget for CPU decode, "
        "or --moe-cpu-layers <count|fraction|ids> to choose them yourself"
    )


def _check_pin_budget(config: EngineConfig, *, reserved: int, method=None, layer_methods=None,
                      disk_layer_ids: frozenset[int] = frozenset()) -> None:
    """Stop a plain offload boot whose banks exceed a known pin budget before any bank is read.

    The disk tier's layers never occupy RAM, so their bytes are subtracted first: a
    boot that spills cannot also refuse to start."""
    if config.moe_cpu_layers or config.moe_strategy not in ("offload", "hybrid"):
        return
    if disk_layer_ids:
        return  # the disk tier absorbed the excess (the RAM check ran in _resolve_disk_layers)
    budget = _pin_budget_bytes(reserved)
    bank_bytes = _bank_bytes(config, method, layer_methods) if budget is not None else None
    if bank_bytes and bank_bytes > budget:
        raise ValueError(
            f"expert banks need {bank_bytes / 2**30:.1f} GiB of pinned host RAM but the pin budget is "
            f"{budget / 2**30:.1f} GiB (WDDM caps CUDA pinning; FREETOKEN_PIN_BUDGET_GB overrides); {_pin_hint(reserved)}"
        )


def _disk_ram_budget(reserved: int = 0, *, config: EngineConfig | None = None, size: int = 1) -> int | None:
    """Bytes of host RAM this rank may pin for expert banks, or None when unmeasurable.

    The tighter of what the OS could still give back (MemAvailable) and the CUDA pin
    quota where one applies (WDDM), minus headroom for everything else that grows on
    top of the banks during and after the load: the process itself (dense host staging,
    CUDA context, tokenizer), the reader's in-flight chunks, pin-lag banks the settle
    thread has not registered yet, and a page-cache floor for the disk tier. A flat
    headroom was measured too tight on a 121 GiB box (banks 6 GiB under MemAvailable
    still OOMed: the load's working set is several GiB on top of the banks), so it
    scales with RAM and never drops below 10 GiB.

    ``config.moe_ram_budget`` (GiB) overrides the MemAvailable heuristic outright: the
    caller asked for a deterministic ceiling, so the heuristic's headroom is not
    subtracted again (the number must already leave room for everything else). The
    override and MemAvailable are both machine-wide, so each TP rank takes a ``size``
    share -- ranks that each sized themselves against the whole box pinned 2x the RAM
    and OOMed. The pin quota is per-process and caps the share as-is."""
    from freetoken.moe.host_banks import mem_available_bytes

    cap = float(getattr(config, "moe_ram_budget", 0.0) or 0.0) if config is not None else 0.0
    quota = _pin_budget_bytes(reserved)
    share = max(1, size)
    if cap > 0:
        total = int(cap * (1 << 30))
        return total // share if quota is None else max(0, min(total // share, quota))

    avail = mem_available_bytes()
    if avail is None and quota is None:
        return None
    ram = _host_ram_bytes()
    headroom = max(10 << 30, int(ram * 0.10)) if ram else (10 << 30)
    candidates = []
    if avail is not None:
        # headroom is PER-RANK overhead (dense staging, CUDA context, reader buffers,
        # mamba host cache), so reserve it for every rank instead of once machine-wide.
        # Dividing it by share left only ~12 GiB total at TP=2 on a 121 GiB box: the
        # aggregate pin hit ~105 GiB, the driver's cudaHostRegister failed under the
        # pressure ("Cannot map memory" in dmesg) and the whole session got killed.
        candidates.append(max(0, (avail - reserved) // share - headroom))
    if quota is not None:
        candidates.append(quota)
    return max(0, min(candidates))


def _tp_size_for_budget() -> int:
    from freetoken.distributed import try_get_tp_info

    info = try_get_tp_info()
    return info.size if info is not None else 1


def _resolve_disk_layers(config: EngineConfig, num_moe_layers: int, *, reserved: int = 0,
                         method=None) -> frozenset[int]:
    """MoE layer ids whose banks spill to the NVMe disk tier instead of host RAM.

    ``--moe-disk-tier auto`` (the default) engages when the banks exceed what this host
    could pin: those layers' banks are memory-mapped from a repacked FTW sidecar (never
    read into RAM at load), their decode runs on the CPU executor, and their prefill is
    a whole-layer pageable copy with kernel readahead one layer ahead. The layers that
    still fit stay pinned and decode on the GPU offload path. ``all`` forces every layer
    onto the disk (nothing pinned); ``off`` restores the always-pinned behavior.

    The spill set is head+tail (the same shape ``--moe-cpu-layers`` uses), which keeps
    the surviving GPU block run contiguous in the middle of the model.
    """
    from freetoken.moe import is_offload_moe_strategy

    mode = getattr(config, "moe_disk_tier", "auto")
    if mode == "off" or num_moe_layers <= 0:
        return frozenset()
    if not is_offload_moe_strategy(config.moe_strategy):
        return frozenset()  # fused keeps its experts on the GPU; there are no banks
    bank_bytes = _bank_bytes(config, method)
    if not bank_bytes:
        return frozenset()
    if mode == "all":
        logger.info_rank0(
            f"--moe-disk-tier all: all {num_moe_layers} MoE layers' banks "
            f"({bank_bytes / 2**30:.2f} GiB) mapped from the disk tier, nothing pinned"
        )
        return frozenset(range(num_moe_layers))
    budget = _disk_ram_budget(reserved, config=config, size=_tp_size_for_budget())
    if budget is None or bank_bytes <= budget:
        return frozenset()
    # an expert profile moves a slice of the budget from whole-layer pinning to the
    # hottest experts of the file layers (uniform coverage is a wash; the profile's
    # measured ranking is the win), so the pinned-layer count shrinks by that slice
    hot_budget = 0
    profile_path = getattr(config, "moe_bank_profile", None)
    if profile_path:
        frac = float(getattr(config, "moe_hot_frac", 0.25))
        hot_budget = int(budget * frac)
    n = min(num_moe_layers, math.ceil(num_moe_layers * (1 - (budget - hot_budget) / bank_bytes)))
    head = (n + 1) // 2
    ids = frozenset(range(head)) | frozenset(range(num_moe_layers - (n - head), num_moe_layers))
    per_layer = bank_bytes / num_moe_layers
    logger.info_rank0(
        f"MoE disk tier: banks {bank_bytes / 2**30:.2f} GiB exceed the {budget / 2**30:.2f} GiB "
        f"host RAM budget; mapping {n} head+tail MoE layers from the NVMe sidecar "
        f"({per_layer * len(ids) / 2**30:.2f} GiB, CPU decode, readahead prefetch), pinning the "
        f"other {num_moe_layers - len(ids)} layers ({per_layer * (num_moe_layers - len(ids)) / 2**30:.2f} GiB)"
    )
    return ids


def _load_bank_profile(config: EngineConfig, num_moe_layers: int) -> list[tuple[int, int]] | None:
    """The configured expert profile, validated against this model, or None.

    A profile whose (layers, experts) do not match the model is a hard error, not a
    warning: it would pin the WRONG experts' rows (every id still in range) and
    silently serve cold banks from RAM.
    """
    from freetoken.moe.expert_profile import load_profile

    path = getattr(config, "moe_bank_profile", None)
    if not path:
        return None
    ranked, num_layers, num_experts = load_profile(path)
    want_experts = int(getattr(config.model_config, "num_experts", 0) or 0)
    if num_layers != num_moe_layers or (want_experts and num_experts != want_experts):
        raise ValueError(
            f"--moe-bank-profile {path} ranks {num_layers} layers x {num_experts} "
            f"experts; this model has {num_moe_layers} x {want_experts}"
        )
    return ranked


def _resolve_hot_experts(
    config: EngineConfig, disk_layer_ids: frozenset[int], num_moe_layers: int, *, method=None,
) -> dict[int, list[int]] | None:
    """The disk layers' hot expert lists from the profile, or None without one.

    Walks the ranking in order and takes the pairs of the DISK layers while the hot
    budget (``moe_hot_frac`` of the host RAM budget) lasts; each layer's list keeps
    profile order, which is the compact bank's row order. Pinned layers are skipped:
    their experts are all resident already.
    """
    if not disk_layer_ids:
        return None
    ranked = _load_bank_profile(config, num_moe_layers)
    if not ranked:
        return None
    budget = _disk_ram_budget(config=config, size=_tp_size_for_budget())
    if budget is None:
        return None
    hot_budget = int(budget * float(getattr(config, "moe_hot_frac", 0.25)))
    if hot_budget <= 0:
        return None
    num_experts = int(getattr(config.model_config, "num_experts", 0) or 1)
    per_expert = _bank_bytes(config, method) // (num_moe_layers * num_experts)
    hot: dict[int, list[int]] = {}
    used = 0
    n_hot = 0
    for l, e in ranked:
        if l not in disk_layer_ids or e in hot.setdefault(l, []):
            continue
        if used + per_expert > hot_budget:
            break
        hot[l].append(e)
        used += per_expert
        n_hot += 1
    hot = {l: ids for l, ids in hot.items() if ids}
    if not hot:
        return None
    logger.info_rank0(
        f"expert profile: {used / 2**30:.2f} GiB of hot experts ({n_hot} of the disk "
        f"layers' pairs, by rank) pinned in compact host banks; cold rows stay mapped"
    )
    return hot


def _disk_banks_dir(model_path: str, *, rank: int = 0, size: int = 1) -> str:
    """Where the banks-only FTW sidecar of ``model_path`` lives: a sibling directory.

    Next to the model (never inside an HF cache revision the hub tooling owns), so the
    big file lands on the same volume as the checkpoint; FREETOKEN_BANKS_DIR overrides
    the base. At TP>1 each rank's banks are a distinct slice and the FTW format records
    no TP layout, so the sidecar is rank-specific (``-tp{size}r{rank}``)."""
    override = os.environ.get("FREETOKEN_BANKS_DIR")
    base = override if override else model_path.rstrip("/\\") + "-ftw-banks"
    return base if size <= 1 else f"{base}-tp{size}r{rank}"


def _ensure_banks_sidecar(config: EngineConfig, method, *, device, required: bool = True) -> str | None:
    """The FTW the offload banks come from: the model's own FTW, or a banks-only sidecar.

    Building the sidecar is a one-time repack of the routed experts (the dense weights
    are not duplicated); subsequent boots read the repacked banks instead of re-reading
    and repacking the source checkpoint. The disk tier mmaps them file-backed; the
    host-resident offload loads them into its pinned banks. A stale sidecar (checkpoint
    fingerprint or expert shard layout mismatch) is rebuilt; the FTW writer only lists
    the shards it wrote, so stale extra shards are removed with the directory.

    ``required=False`` (the host-resident case) skips the sidecar when the disk cannot
    hold it and returns None -- the caller falls back to the source-checkpoint build.
    """
    from freetoken.checkpoint.convert import convert_banks_sidecar
    from freetoken.checkpoint.ftw import is_ftw_checkpoint
    from freetoken.distributed import try_get_tp_info
    from freetoken.moe.expert_banks import ftw_shard_compatible
    from freetoken.utils import download_hf_weight

    if config.use_dummy_weight:
        return config.model_path
    from freetoken.models.gguf.reader import gguf_config_source

    if gguf_config_source(config.model_path) is not None:
        # a GGUF file is its own bank source; the HF sidecar repack does not apply
        return None
    local = download_hf_weight(config.model_path)
    if is_ftw_checkpoint(local):
        return local
    tp = try_get_tp_info()
    rank = getattr(tp, "rank", 0) if tp is not None else 0
    size = tp.size if tp is not None else 1
    sidecar = _disk_banks_dir(local, rank=rank, size=size)
    index_path = os.path.join(sidecar, "freetoken_weight.json")
    if os.path.isfile(index_path):
        from freetoken.checkpoint.convert import _source_fingerprint

        try:
            with open(index_path) as f:
                meta = json.load(f)
            if meta.get("fingerprint") == _source_fingerprint(
                local, config.model_config, device=device
            ) and ftw_shard_compatible(meta, method):
                return sidecar
        except (OSError, ValueError):
            pass  # unreadable index: rebuild
        logger.info_rank0(
            "MoE banks: the sidecar is stale (source checkpoint or expert shard layout "
            "changed); rebuilding"
        )
        if "-ftw-banks" in os.path.basename(sidecar):
            shutil.rmtree(sidecar, ignore_errors=True)  # our own sidecar naming, never the model
    if not required:
        need = _bank_bytes(config, method) or 0
        free = shutil.disk_usage(os.path.dirname(sidecar) or ".").free
        if free < need + (8 << 30):
            logger.warning_rank0(
                f"MoE banks: sidecar skipped ({need / 2**30:.1f} GiB needed, "
                f"{free / 2**30:.1f} GiB free); loading from the source checkpoint"
            )
            return None
    # At TP>1 each rank builds its OWN rank-local sidecar (a distinct expert slice); the
    # builds are staggered by the bank fence inside convert_banks_sidecar's load. This is
    # a one-time repack per rank -- subsequent boots read it instead of repacking the
    # source checkpoint (the disk tier mmaps it file-backed instead of holding anonymous
    # (swappable) banks in RAM, which is what made TP=2 thrash).
    logger.info_rank0(
        f"MoE banks: repacking the routed experts into {sidecar} (one-time"
        + (f", rank {rank}/{size}" if size > 1 else "")
        + "; ~the size of the expert banks, dense weights are not copied)"
    )
    convert_banks_sidecar(
        local, sidecar, model_config=config.model_config, method=method, device=device
    )
    # Record the shard layout the rows were repacked for: a later boot replays the
    # sidecar only while its local intermediate range still matches (the bandwidth-
    # weighted split can move the boundary between boots).
    try:
        with open(index_path) as f:
            meta = json.load(f)
        meta["shard_range"] = list(method.cfg.local_intermediate_range)
        meta["tp"] = [rank, size]
        tmp = index_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(meta, f, indent=1)
        os.replace(tmp, index_path)
    except (OSError, ValueError, AttributeError):
        pass  # unrecorded layout: the next boot treats it as legacy (even-split only)
    return sidecar


def _auto_cpu_layers(config: EngineConfig, num_moe_layers: int, *, reserved: int = 0, method=None) -> frozenset[int]:
    """Pick CPU (locked) MoE layers for ``--moe-cpu-layers auto``: none while the banks fit the pin budget.

    Locks just enough head+tail layers: per-layer decode miss rates are U-shaped, so the ends are the cheapest to move off the slot cache."""
    bank_bytes = _bank_bytes(config, method)
    if not bank_bytes:
        return frozenset()
    budget = _pin_budget_bytes(reserved)
    if budget is None or bank_bytes <= budget:
        return frozenset()
    if not _cpu_moe_executor_viable(config.model_config):
        raise ValueError(
            f"--moe-cpu-layers auto: banks {bank_bytes / 2**30:.2f} GiB exceed the "
            f"pin budget {budget / 2**30:.2f} GiB, but the CPU MoE executor cannot "
            f"serve this model (see --moe-strategy cpu requirements)"
        )
    n = min(num_moe_layers, math.ceil(num_moe_layers * (1 - budget / bank_bytes)))
    head = (n + 1) // 2
    ids = frozenset(range(head)) | frozenset(range(num_moe_layers - (n - head), num_moe_layers))
    logger.info_rank0(
        f"--moe-cpu-layers auto: banks {bank_bytes / 2**30:.2f} GiB > pin budget "
        f"{budget / 2**30:.2f} GiB; locking {n} head+tail MoE layers for CPU decode "
        f"({sorted(ids)})"
    )
    return ids


# MoE-only knobs and the value each resolves to on a dense model. moe_strategy is handled
# separately (its dense value is 'fused', but 'auto' resolves there without a warning).
_DENSE_MOE_SETTINGS = {
    "moe_cache_size": 0,
    "moe_cache_rate": None,
    "moe_cache_auto": False,
    "moe_cache_mem": None,
    "moe_cache_scope": "auto",
    "moe_cache_split": "equal",
    "moe_cpu_layers": None,
    "moe_cpu_threads": 0,
    "moe_disk_tier": "off",
    "moe_bank_profile": None,
    "moe_hybrid_max_fetch": -1,
    "moe_locked_fetch": -1.0,
    "moe_locked_max_fetch": 8,
    "moe_prefill_overlap": True,
    "moe_prefill_hit_d2d": False,
    "expert_load": "auto",
}


def _adjust_ftw_quant_backend(model_path: str, quant_backend: QuantBackend) -> QuantBackend:
    """--quant-backend with an FTW checkpoint's packed expert kernel filled in where the flag leaves that table automatic.

    An entry that names another kernel is refused here, before any bank is read."""
    from freetoken.checkpoint.ftw import ftw_quant_format
    from freetoken.moe.legacy_format import kind_kernel_for

    with _weight_load_context():
        fmt = ftw_quant_format(model_path) if model_path else None
    if fmt is None:
        return quant_backend
    try:
        kind, kernel = kind_kernel_for(fmt)
    except KeyError:
        return quant_backend
    requested = quant_backend.select(LayerKind.MOE, kind)
    if requested == kernel:
        return quant_backend
    if requested != "auto":
        raise ValueError(
            f"the FTW checkpoint's expert banks were packed for {kind} / {kernel} but --quant-backend asks for "
            f"{requested}; drop the entry, or reconvert with ft checkpoint --quant-backend moe.{kind}={requested}"
        )
    return QuantBackend(quant_backend.items + (((LayerKind.MOE, kind), kernel),))


def offload_layer_methods(model) -> list | None:
    """The expert method of each offload MoE layer of ``model``, by MoE-layer id; None for models whose MoE layers carry none (GGUF)."""
    layers = [l for l in iter_offload_moe_layers(model) if getattr(l, "quant_method", None) is not None]
    if not layers:
        return None
    layers.sort(key=lambda layer: layer.layer_id)
    assert [layer.layer_id for layer in layers] == list(range(len(layers))), [layer.layer_id for layer in layers]
    return [layer.quant_method for layer in layers]


def shared_offload_method(model):
    """The expert method the offload MoE layers of ``model`` use, or None for models whose MoE layers carry none (GGUF).

    With experts of several formats (a checkpoint that keeps some layers unquantized) this is the format of the most
    layers; the cache then takes every layer's method (``offload_layer_methods``) and keeps one slot pool per format."""
    from freetoken.moe.expert_banks import method_groups

    methods = offload_layer_methods(model)
    if methods is None:
        return None
    groups = method_groups(methods)
    found = ", ".join(f"{m.kind} via {m.kernel.name}" + (f" on {len(ids)} layers" if len(groups) > 1 else "") for m, ids in groups)
    logger.info_rank0(f"MoE experts: {found}")
    return groups[0][0]


def _slot_limit(layer_methods) -> int | None:
    """The tightest slot cap of the layers' expert kernels (a pool never mixes kernels, but the limit is checked per pool against the largest)."""
    limits = [limit for limit in (m.slot_limit() for m in layer_methods) if limit is not None]
    return min(limits) if limits else None


def _check_layer_formats(banks, layer_methods) -> None:
    from freetoken.moe.legacy_format import legacy_format_for

    want = [legacy_format_for(m.kind, m.kernel.name) for m in layer_methods]
    have = banks.layer_formats or [banks.quant_format] * len(want)
    bad = [layer for layer, (w, h) in enumerate(zip(want, have)) if w != h]
    if bad:
        raise ValueError(
            f"expert banks of MoE layers {bad[:8]} were packed as {[have[l] for l in bad[:8]]} but the model binds "
            f"{[want[l] for l in bad[:8]]}; reconvert the checkpoint or select those kernels"
        )


def _meta_model(config: EngineConfig, decode_target: str):
    from freetoken.models import create_model
    from freetoken.utils.torch_utils import torch_dtype

    set_quant_backend(_adjust_ftw_quant_backend(config.model_path, QuantBackend.parse(config.quant_backend)))
    object.__setattr__(config.model_config, "moe_strategy", config.moe_strategy)
    object.__setattr__(config.model_config, "decode_target", decode_target)
    with torch.device("meta"), torch_dtype(config.dtype):
        return create_model(config.model_config)


def offload_expert_methods(config: EngineConfig) -> tuple:
    """``(method, layer_methods)`` of ``config``'s model, from a meta-device build: the most common expert method and,
    for experts of several formats, one per MoE layer (else None).

    For tools that load expert banks without an engine (the FTW converter); they pack for GPU decode."""
    from freetoken.moe.expert_banks import is_mixed

    model = _meta_model(config, "gpu")
    layer_methods = offload_layer_methods(model)
    return shared_offload_method(model), (layer_methods if is_mixed(layer_methods) else None)


def meta_offload_layer_methods(config: EngineConfig, decode_target: str) -> list | None:
    """The expert method of each offload MoE layer of ``config``'s model, from a meta-device build for ``decode_target``; see ``offload_layer_methods``."""
    return offload_layer_methods(_meta_model(config, decode_target))


def offload_expert_method(config: EngineConfig):
    """The (most common) offload expert method of ``config``'s model; see ``offload_expert_methods``."""
    return offload_expert_methods(config)[0]


def _adjust_config(config: EngineConfig):
    def override(attr: str, value: Any):  # this is dangerous, use with caution
        object.__setattr__(config, attr, value)

    model_config = config.model_config
    # Duck-typed test configs omit tp_info; absent means the single-rank view.
    tp_size = getattr(config, "tp_size", 1)
    single_stream_only = getattr(model_config, "single_stream_only", False)
    is_ernie55 = getattr(model_config, "model_type", None) == "ernie5_5_moe"
    is_dsv4 = getattr(model_config, "dsv4_args", None) is not None and not is_ernie55
    is_dsv41 = getattr(model_config, "dsv41_args", None) is not None
    has_swa_attention = getattr(model_config, "has_swa_attention", False)
    has_linear_attention = getattr(model_config, "has_linear_attention", False)
    is_moe = getattr(model_config, "is_moe", False)
    expert_quant = getattr(model_config, "expert_quant", "none")

    if not is_moe:
        # A dense model has no routed experts: the MoE knobs are inert, and the offload family
        # is worse than inert -- engine init would build an expert cache for a model that has
        # none and abort startup (weights already resident) on an unrelated expert-source
        # error. Drop them at this one choke point, which the CLI and the programmatic
        # LLM(...) path both pass through. 'auto'/'fused' is the silent dense resolution;
        # anything else was asked for explicitly, so report what is being ignored.
        dropped = [
            f"{name}={getattr(config, name)!r}"
            for name, dense_value in _DENSE_MOE_SETTINGS.items()
            if getattr(config, name, dense_value) != dense_value
        ]
        if config.moe_strategy not in ("auto", "fused"):
            dropped.insert(0, f"moe_strategy={config.moe_strategy!r}")
        override("moe_strategy", "fused")
        for name, dense_value in _DENSE_MOE_SETTINGS.items():
            override(name, dense_value)
        if dropped:
            logger.warning_rank0(
                f"{getattr(model_config, 'model_type', 'model')} is a dense model (no routed "
                f"experts); ignoring MoE settings: {', '.join(dropped)}"
            )

    if single_stream_only:
        # The model runs one sequence at a time: it collapses the batch to one row and the
        # decode CUDA graph is captured at bs=1. Force the runtime knobs so the KV pool, page
        # table and graph capture all stay bs=1.
        if config.max_running_req != 1:
            override("max_running_req", 1)
        if config.cuda_graph_max_bs is None or config.cuda_graph_max_bs >= 1:
            override("cuda_graph_bs", [1])
            override("cuda_graph_max_bs", 1)

    if config.cuda_graph_max_bs is None:
        override("cuda_graph_max_bs", config.max_running_req)

    if is_dsv4:
        _adjust_dsv4_config(config, override)
    if is_ernie55:
        _adjust_ernie55_config(config, override)
    if is_dsv41:
        _adjust_dsv41_config(config, override)

    if has_swa_attention:
        # Both SWA cache paths use the global-paged swa pool (page_size==1 only for now).
        if config.page_size != 1:
            raise ValueError(
                f"SWA models currently support only page_size=1, got {config.page_size}."
            )
        # naive keeps cache_type='naive' (NaivePrefixCache, no reuse) on the paged pool (==
        # sglang SWAChunkCache); radix materializes as swa_radix (SWARadixCache, cross-request
        # reuse == sglang SWARadixCache). Both allocate from the same swa pool + free out-of-window.
        if getattr(config, "cache_type", "radix") != "naive":
            if not 0.0 < config.swa_full_tokens_ratio <= 1.0:
                raise ValueError(
                    f"swa_full_tokens_ratio must be in (0, 1], got {config.swa_full_tokens_ratio}"
                )
            override("cache_type", "swa_radix")

    if has_linear_attention:
        override(
            "cache_type",
            _resolve_cache_type(True, getattr(config, "cache_type", "radix")),
        )

    if has_swa_attention and has_linear_attention:
        # No radix cache serves both SWA window slots and linear-state snapshots yet
        # (swa_radix and hybrid_radix are separate mechanisms); the naive cache drives
        # both lifecycles -- the inkling2_loop combination runs without prefix reuse.
        if getattr(config, "cache_type", "radix") != "naive":
            logger.warning_rank0(
                f"{getattr(model_config, 'model_type', 'model')}: SWA + linear state runs on the naive "
                "prefix cache (no cross-request reuse); forcing cache_type=naive"
            )
        override("cache_type", "naive")

    if getattr(model_config, "inkling2_args", None) is not None:
        # The loop revisits the core MoE layers (visit order 0..17, 6..17, 6..17, 18..23);
        # the overlap prefetch stages layer_id+1, which is not the next visit after the
        # core's last layer -- the double buffer then serves the wrong experts. Disable
        # the overlap until the prefetch learns the visit schedule.
        if config.moe_prefill_overlap or config.decode_fetch_overlap:
            logger.warning_rank0(
                "inkling2_loop: disabling MoE fetch overlap (the loop revisits expert layers; "
                "the prefetch assumes sequential layer order)"
            )
        override("moe_prefill_overlap", False)
        override("decode_fetch_overlap", False)
        # A chunk's activations scale with its tokens: the rel-bias table alone is
        # nh x (extent+1) fp32 per token, plus short-conv windows, fp32 residuals and MoE
        # intermediates (measured ~1.7x the attention-side terms, ~2.3 GiB at 8192 tokens
        # on Mini). Cap the chunk inside the (1 - memory_ratio) headroom the budget
        # promises, or the first long prompt OOMs the scheduler.
        args = model_config.inkling2_args
        per_token = (
            args.num_qo_heads * (max(args.rel_extent, args.sliding_window) + 1) * 4
            + 2 * args.hidden_size * args.conv_kernel * 2
            + 2 * args.hidden_size * 4
            + (2 * args.num_qo_heads * args.head_dim
               + 2 * args.num_kv_heads * args.head_dim
               + args.num_qo_heads * args.d_rel) * 2
        )
        ratio = getattr(config, "memory_ratio", None)
        if ratio is not None and torch.cuda.is_initialized():
            total = int(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory)
            headroom = int((1.0 - ratio) * total)
            current = getattr(config, "max_extend_tokens", 8192)
            cap = _inkling2_chunk_cap(per_token, headroom, current)
            if cap < current:
                logger.warning_rank0(
                    f"inkling2_loop: prefill chunk {current} -> {cap} tokens to keep its "
                    f"activations inside the {mem_GB(headroom)} headroom at memory_ratio={ratio:g}"
                )
                override("max_extend_tokens", cap)

    # layer-split P2P over NCCL is CUDA-graph capturable; the gloo fallback is not, and
    # is gated after _init_communication builds (or declines) the split P2P group

    if os.environ.get("FREETOKEN_GGML_BACKEND", "").strip().lower() == "vulkan":
        # the Vulkan ggml ops stage activations through the host and submit Vulkan work
        # outside the CUDA stream; a decode CUDA graph cannot capture that
        if config.cuda_graph_max_bs is None or config.cuda_graph_max_bs > 0 or config.cuda_graph_bs:
            logger.warning_rank0(
                "FREETOKEN_GGML_BACKEND=vulkan: disabling decode CUDA graphs "
                "(host-staged Vulkan ops are not capturable)"
            )
        override("cuda_graph_bs", [])
        override("cuda_graph_max_bs", 0)
        # the KV pool would otherwise take nearly all free VRAM; the Vulkan backend
        # needs device memory of its own for the resident embedding cache and the
        # per-call staging buffers
        if config.memory_ratio is None or config.memory_ratio > 0.8:
            logger.warning_rank0(
                "FREETOKEN_GGML_BACKEND=vulkan: clamping memory_ratio to 0.8 to leave VRAM for the Vulkan backend"
            )
            override("memory_ratio", 0.8)

    # Type x backend capability matrix: resolve auto from the per-type priority
    # lists, then validate whatever is now selected (explicit or auto) -- every
    # comma part must serve every required type, with packages/arch available.
    required_attn_types = _required_attn_types(model_config)
    _dtype = getattr(config, "dtype", None)  # duck-typed test configs omit it
    if (
        required_attn_types & {AttnType.BSA, AttnType.QSA}
        and _dtype is not None
        and _dtype.itemsize != 2
    ):
        # Reject at config time: the BSA/QSA pool's own assert only fires after the
        # model is resident (and not at all under `python -O`).
        raise ValueError(
            f"--dtype {config.dtype}: block-sparse attention serves 16-bit "
            "compute only (the index slab budgets 2 bytes/token); use bfloat16 "
            "or float16."
        )
    if _dtype == torch.float16 and "mxfp8" in (
        getattr(model_config, "attn_quant", "none"),
        getattr(model_config, "dense_quant", "none"),
    ):
        # The MXFP8 GEMV folds the pow2-descaled fp8 weight into the activation
        # dtype; fp16's narrow exponent can overflow/flush what bf16 represents
        # exactly, and the combination was never numerically validated.
        raise ValueError(
            "--dtype float16 with MXFP8 resident weights is unsupported (the "
            "W8A16 fold is only validated exact in bfloat16); use bfloat16."
        )
    if _dtype == torch.float16 and getattr(getattr(model_config, "quant", None), "weight_scales", False):
        # GGUF NVFP4 results are stored in the activation dtype before weight_scale_2 (~1e-4) multiplies them, which overflows fp16.
        raise ValueError("--dtype float16 with NVFP4 GGUF weight scales is unsupported (the unscaled results overflow float16); use bfloat16.")
    _validate_kv_format(config, model_config)
    if config.attention_backend == "auto":
        override(
            "attention_backend",
            _resolve_auto_attention_backend(
                required_attn_types,
                tp_size,
                kv_format=getattr(config, "kv_format", NONE),
            ),
        )
        logger.info_rank0(f"Auto-selected attention backend: {config.attention_backend}")
    _validate_attention_backend_choice(config, override, required_attn_types)
    if getattr(config, "speculative_algorithm", None) is not None:
        # inkling2's SWA eviction frees below the COMMITTED frontier under spec (cache.py), so a
        # verify's reads stay live at any draft width; other SWA families keep the ban until their
        # eviction is audited the same way, and the DSV4 window tiers stay banned outright.
        # ERNIE's HCA window tier is audited the same way: it is a WindowTierPagedPool (swa_paged),
        # so the CacheManager's maybe_free_swa_out_of_window floors its frees at req.cached_len
        # under spec (scheduler/cache.py), keeping every verify read live at any draft width.
        swa_spec_ok = getattr(model_config, "inkling2_args", None) is not None or is_ernie55
        _adjust_spec_config(config, override, is_dsv4 or is_dsv41 or (has_swa_attention and not swa_spec_ok))

    if config.moe_cache_rate is not None:
        total_experts = config.model_config.num_moe_layers * config.model_config.num_experts
        override("moe_cache_size", math.ceil(total_experts * config.moe_cache_rate))

    # The CPU MoE executor supports the silu/gelu family plus the clamped
    # swigluoai (csrc ActKind; "gpt_oss_swiglu" rides inside the mxfp4 kernel and
    # swigluoai the generic GEMV epilogue). A model with any other expert
    # activation cannot decode on the CPU: reject an explicit cpu/hybrid pick at
    # config time.
    # hidden_act (the dense activation) stands proxy for the expert activation --
    # true for every in-tree model. mxfp4 experts pass regardless: their act runs
    # inside the mxfp4 kernel, not the generic epilogue.
    _cpu_moe_act_ok = getattr(model_config, "hidden_act", "silu") in _CPU_MOE_ACTS or (
        getattr(model_config, "moe_weight_format", None) == "mxfp4"
    )
    if (
        is_moe
        and not _cpu_moe_act_ok
        and (config.moe_strategy in ("cpu", "hybrid") or config.moe_cpu_layers)
    ):
        asked = (
            f"--moe-cpu-layers={config.moe_cpu_layers!r}"
            if config.moe_strategy not in ("cpu", "hybrid")
            else f"--moe-strategy {config.moe_strategy!r}"
        )
        raise ValueError(
            f"{asked}: the CPU MoE executor does not support this model's expert "
            f"activation {getattr(model_config, 'hidden_act', None)!r}; drop the flag "
            "and let every layer decode on the GPU offload path instead."
        )

    if is_moe and config.moe_strategy == "auto":
        # A MoE model always defaults to the offload family: experts stream from pinned host
        # banks into an auto-sized GPU slot cache, which is the only default that serves a model
        # bigger than the GPU. The resident 'fused' path (every expert format but
        # DeepSeek-V4's) is still reachable, but only when asked for explicitly
        # -- auto never picks it, because nothing here knows whether the experts would fit in
        # HBM and a wrong guess is a weight-load OOM rather than a slower-but-working run.
        default_backend = "offload"
        # Unified memory (GB10/DGX Spark, Jetson): there is no host/device boundary, so
        # the offload family stages and gathers between two names for the same DRAM (on
        # GB10 this added a measured ~130 s stall to every request, #369). Resident
        # experts are the safe default here, not the risky one: the model and its banks
        # page from the same pool, so the "wrong guess = weight-load OOM" rationale above
        # does not apply. Only formats the resident path
        # can actually hold take this branch; the rest stay on offload as before.
        unified_memory = _is_unified_memory_gpu()
        if unified_memory and _fused_resident_ok(model_config):
            default_backend = "fused"
            logger.info_rank0(
                "Unified-memory GPU detected; auto-selecting 'fused' MoE strategy "
                "(resident experts) instead of offload"
            )
            # the cache sizing flags get their own warning in the 'fused' block below
            inert = [flag for flag, on in (
                (f"--moe-cpu-layers={config.moe_cpu_layers}", config.moe_cpu_layers),
                ("--moe-prefill-hit-d2d", config.moe_prefill_hit_d2d),
                ("--disable-moe-prefill-overlap", not config.moe_prefill_overlap),
            ) if on]
            if inert:
                logger.warning_rank0(
                    f"Unified-memory GPU serves MoE experts resident; ignoring {', '.join(inert)} "
                    "(use --moe-strategy offload to keep the offload flags)"
                )
                override("moe_cpu_layers", None)
        # --moe-strategy auto resolves to offload only: hybrid and cpu need an explicit pick,
        # so a profile earning a "hybrid" verdict never switches a run onto CPU compute.
        override("moe_strategy", default_backend)
        logger.info_rank0(f"Auto-selected MoE strategy: {config.moe_strategy}")

        if (
            is_offload_moe_strategy(config.moe_strategy)
            and config.moe_cache_size <= 0
            and config.moe_cache_rate is None
            and config.moe_cache_mem is None
            and not config.moe_cache_auto
        ):
            # args.py's "no sizing flag -> default --moe-cache-auto" only fires when the
            # backend is already offload-family at *parse* time. A bare `ft serve <FTW MoE
            # checkpoint>` (no --moe-strategy, no cache flags) still has moe_strategy=="auto" at
            # parse time -- the auto -> offload/cpu/hybrid resolution above is the first point
            # the concrete backend is known, so mirror the same default here: no sizing flag
            # was given, so let the scheduler resolve the cache size from free VRAM instead of
            # failing the _require_offload_cache_size guard with size=0.
            override("moe_cache_auto", True)
            logger.info_rank0(
                "No MoE cache sizing flag given; defaulting to --moe-cache-auto for "
                f"auto-selected strategy {config.moe_strategy!r}"
            )
        elif is_offload_moe_strategy(config.moe_strategy) and not config.moe_cache_auto:
            # An explicit --moe-cache-size / --moe-cache-rate suppresses both the auto fallback
            # and the post-init headroom growth (below), so the slot cache stays inside the
            # memory_ratio pool budget and --memory-ratio alone caps the footprint.
            logger.info_rank0(
                f"MoE slot cache pinned at moe_cache_size={config.moe_cache_size}: keeping it "
                f"inside the memory_ratio={config.memory_ratio:g} pool budget (no headroom growth)"
            )

    if (
        is_moe
        and config.moe_strategy == "offload"
        and _is_unified_memory_gpu()
        and _fused_resident_ok(model_config)
    ):
        # An explicit offload pick is honored, but on unified memory the user is paying
        # for copies between two names for the same DRAM; say so once at config time.
        logger.warning_rank0(
            "--moe-strategy offload on a unified-memory GPU: expert 'streaming' copies "
            "DRAM to DRAM (there is no PCIe link to overlap it with). If the model fits, "
            "--moe-strategy fused avoids the slot-cache machinery entirely."
        )

    if is_moe and config.moe_strategy == "fused":
        # An explicit 'fused' keeps the experts resident, so there is no slot cache to size. The
        # sizing flags no longer redirect the backend, so ignore them here and say so -- the
        # geometry the user asked for is what runs. Report the flag actually passed: --moe-cache-
        # rate was already folded into moe_cache_size above, and the sizing flags are mutually exclusive.
        if config.moe_cache_rate:
            inert = f"--moe-cache-rate={config.moe_cache_rate}"
        elif config.moe_cache_size:
            inert = f"--moe-cache-size={config.moe_cache_size}"
        elif config.moe_cache_mem is not None:
            inert = f"--moe-cache-mem={config.moe_cache_mem}"
        elif config.moe_cache_auto:
            inert = "--moe-cache-auto"
        else:
            inert = None
        if inert:
            logger.warning_rank0(
                f"MoE backend 'fused' keeps its experts resident; ignoring {inert} "
                "(use --moe-strategy offload to serve experts from a slot cache)"
            )
            override("moe_cache_size", 0)
            override("moe_cache_rate", None)
            override("moe_cache_mem", None)
            override("moe_cache_auto", False)

    if is_moe and config.moe_strategy == "cpu":
        # CPU-compute decode keeps experts in host RAM and computes them on the CPU;
        # the GPU only holds the two-layer prefill double buffer. So the slot cache is
        # fixed at exactly two expert layers (prefill overlap requires >= 2*num_experts)
        # and --moe-cache-size / --moe-cache-auto / --moe-cache-rate do not apply.
        num_experts = config.model_config.num_experts
        if config.moe_cache_auto:
            override("moe_cache_auto", False)
        override("moe_cache_mem", None)
        override("moe_cache_size", 2 * num_experts)
        override("moe_prefill_overlap", True)
        logger.info_rank0(
            f"MoE backend 'cpu': decode computes experts on CPU; GPU keeps a "
            f"two-layer prefill buffer (moe_cache_size={2 * num_experts})"
        )

    if (
        is_moe
        and expert_quant not in _RESIDENT_EXPERT_QUANTS
        and not is_offload_moe_strategy(config.moe_strategy)
    ):
        raise ValueError(
            f"{expert_quant} experts require --moe-strategy offload or cpu, "
            f"got {config.moe_strategy!r}"
        )

    if is_moe and config.moe_cpu_layers and config.moe_strategy not in ("offload", "hybrid"):
        # the layer split needs the offload host banks + slot cache; 'cpu' already runs every layer on CPU, 'fused' keeps experts resident on the GPU (no host banks)
        raise ValueError(
            "--moe-cpu-layers requires --moe-strategy offload or hybrid (got "
            f"{config.moe_strategy!r}); use --moe-strategy cpu to run all layers on CPU"
        )

    if is_moe and config.moe_cpu_layers and config.moe_cpu_layers.strip() != "auto":
        if not _parse_cpu_layers_spec(config.moe_cpu_layers, model_config.num_moe_layers):
            override("moe_cpu_layers", None)

    if is_moe:
        object.__setattr__(model_config, "moe_strategy", config.moe_strategy)
        object.__setattr__(model_config, "decode_target", _decode_target(config))

    # TP pre-flight, once the strategy is final: 'auto' on a MoE model means the offload
    # family, which no rank can price yet. parse_args -> launch_server screens this first for
    # the CLI; this also covers the programmatic LLM(...) path.
    tp_error = tp_preflight_error(config)
    if tp_error is not None:
        raise ValueError(tp_error)

    # Must stay LAST: page_size is only final here (_adjust_dsv4_config sets P=128, the
    # TRTLLM block sets 64). Also covers the programmatic LLM(...) path that bypasses parse_args.
    if config.num_token_override is not None:
        if config.num_page_override is not None:
            raise ValueError("--num-tokens and --num-pages are mutually exclusive")
        if config.num_token_override % config.page_size != 0:
            raise ValueError(
                f"--num-tokens {config.num_token_override} is not a multiple of the resolved "
                f"page size {config.page_size}; nearest valid values: "
                f"{config.num_token_override // config.page_size * config.page_size} or "
                f"{(config.num_token_override // config.page_size + 1) * config.page_size}"
            )
        override("num_page_override", config.num_token_override // config.page_size)

    # The rope cos/sin table covers rotary_config.table_positions, and neither rope kernel
    # bounds-checks the position it gathers with -- a longer ceiling reads past the table.
    # DSV4 / ERNIE 5.5 are exempt: they size their own tables from the resolved max_seq_len
    # (_adjust_dsv4_config / _adjust_ernie55_config).
    rotary = getattr(model_config, "rotary_config", None)
    seq_override = getattr(config, "max_seq_len_override", None)
    if seq_override is not None and rotary is not None and not (is_dsv4 or is_dsv41 or is_ernie55):
        if seq_override > rotary.table_positions:
            raise ValueError(
                f"--max-seq-len-override {seq_override} exceeds the model's "
                f"rope table ({rotary.table_positions} positions). Serving past it would read "
                "out of bounds; extend the rope with --hf-overrides (YaRN rope_parameters) instead."
            )

    # The startup ServerArgs dump is the *requested* config, printed in the frontend process
    # before any of the resolution above ran -- so "moe_strategy='auto'" is all it can say. This
    # is the one line that reports what actually runs, for every path (explicit backends never
    # hit an "Auto-selected ..." log at all).
    resolved = [
        f"attention_backend={config.attention_backend!r}",
        f"cache_type={getattr(config, 'cache_type', 'radix')!r}",
        f"page_size={config.page_size}",
        f"tp_size={tp_size}",
    ]
    if is_moe:
        resolved.insert(0, f"moe_strategy={config.moe_strategy!r}")
    logger.info_rank0(f"Resolved config: {', '.join(resolved)}")
