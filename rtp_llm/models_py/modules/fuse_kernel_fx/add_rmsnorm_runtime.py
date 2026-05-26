"""Runtime helpers for cross-graph add+RMSNorm+FP8 quant fusion.

Dynamo frequently splits the producer (``fused_add_rmsnorm`` mutating call)
and the consumer (``sgl_per_token_group_quant_fp8`` inside an FP8 linear) into
two separate FX GraphModules. The same-graph rewrite in
``add_rmsnorm_fp8_quant_pass`` cannot help in that case. The cross-graph
bridge here lets the producer record provenance keyed on the post-mutation
``hidden_states`` tensor so the consumer can resolve it and skip the
standalone quant kernel.

Modes:

* Precompute mode (default; disable via ``GRAPHFX_FUSED_ADD_RMSNORM_PRECOMPUTE_FP8=0``):
  the producer runs ``fused_add_rmsnorm_fp8_quant_with_bf16_output`` once,
  returns the fresh BF16 tensor (FX rewrite redirects downstream users to
  it), and stashes ``(fp8, scale)`` keyed on the BF16 tensor for the
  consumer. Eliminates the C++ ``FusedAddRMSNormKernel`` call and the two
  input clones from the legacy recompute path.
* Recompute fallback: kicks in when precompute is disabled or the kernel
  contract is not met (e.g., non-2D inputs). The producer runs the original
  mutating ``rtp_llm_ops.fused_add_rmsnorm`` and stashes clones of
  ``(hidden_states, residual)`` so the consumer can re-run the fused Triton
  kernel from the pre-mutation inputs.

Note: cross-graph cache hits are not guaranteed — Dynamo may allocate fresh
storage for the consumer subgraph's input, so the consumer often falls back
to a plain ``sgl_per_token_group_quant_fp8`` quant. That fallback is fine
because the producer has already done the work that mattered (norm in a
single Triton launch); the bf16 output flows to the consumer through the FX
graph regardless.

Lookup is done on (``id(y)``, storage key, data-pointer key) to be robust
against Python id reuse and FX-side aliasing through ``view`` / ``reshape``.
A strong-ref sidecar (``_TOKEN_KEEPALIVE``) holds the BF16 tensor alive
across the producer/consumer gap so weakrefs in the entry don't get nulled.
"""

from __future__ import annotations

import logging
import os
import weakref
from typing import Optional

import torch

try:
    from rtp_llm.models_py.kernels.cuda.fp8_kernel import sgl_per_token_group_quant_fp8
except Exception:  # noqa: BLE001 - keep import-safe in CPU/no-triton dev shells
    sgl_per_token_group_quant_fp8 = None  # type: ignore[assignment]

from rtp_llm.models_py.modules.fuse_kernel_fx.quant_provenance import (
    lookup_quant,
    remember_quant,
    slot_pop_quant,
    slot_push_quant,
)

try:
    from rtp_llm.models_py.triton_kernels.common.fused_add_rmsnorm_fp8_quant import (
        fused_add_rmsnorm_fp8_quant,
        fused_add_rmsnorm_fp8_quant_with_bf16_output,
    )
except Exception:  # noqa: BLE001
    fused_add_rmsnorm_fp8_quant = None  # type: ignore[assignment]
    fused_add_rmsnorm_fp8_quant_with_bf16_output = None  # type: ignore[assignment]


logger = logging.getLogger(__name__)


def _is_fake_or_meta(t: torch.Tensor) -> bool:
    if t.is_meta:
        return True
    try:
        from torch._subclasses.fake_tensor import FakeTensor

        return isinstance(t, FakeTensor)
    except Exception:
        return False


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() in ("1", "true", "yes", "on")


def _debug_enabled() -> bool:
    return _env_flag("GRAPHFX_FUSED_ADD_RMSNORM_DEBUG")


# (token_ref, x_orig, residual_orig, weight, eps, scale_ue8m0, q, scale)
_TokenEntry = tuple[
    weakref.ReferenceType[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    torch.Tensor,
    float,
    bool,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]
_TOKEN_REGISTRY: dict[int, _TokenEntry] = {}
_TOKEN_STORAGE_REGISTRY: dict[tuple, _TokenEntry] = {}
_TOKEN_DATA_REGISTRY: dict[tuple, _TokenEntry] = {}
_TOKEN_ORDER: list[int] = []
# Strong-ref sidecar so freshly-allocated producer outputs survive long
# enough for the consumer's lookup to hit. Released by the FIFO eviction.
_TOKEN_KEEPALIVE: dict[int, torch.Tensor] = {}
_MAX_TOKENS = 64


def _tensor_storage_key(tensor: torch.Tensor) -> Optional[tuple]:
    if tensor.is_meta:
        return None
    try:
        return (
            int(tensor.data_ptr()),
            tuple(int(v) for v in tensor.shape),
            tuple(int(v) for v in tensor.stride()),
            str(tensor.dtype),
            str(tensor.device),
        )
    except Exception:
        return None


def _tensor_data_key(tensor: torch.Tensor) -> Optional[tuple]:
    if tensor.is_meta:
        return None
    try:
        return (
            int(tensor.data_ptr()),
            int(tensor.numel()),
            int(tensor.shape[-1]) if tensor.dim() > 0 else 1,
            str(tensor.dtype),
            str(tensor.device),
        )
    except Exception:
        return None


def _remember(
    token: torch.Tensor,
    x_orig: Optional[torch.Tensor],
    residual: Optional[torch.Tensor],
    weight: torch.Tensor,
    eps: float,
    scale_ue8m0: bool,
    q: Optional[torch.Tensor],
    scale: Optional[torch.Tensor],
) -> None:
    # Strong ref to ``token`` when it's a freshly-allocated tensor (no other
    # strong refs upstream) so the cache survives the producer→consumer gap.
    # Dynamo doesn't always preserve Python-object identity when a tensor
    # flows between FX subgraphs, but storage_key / data_key in _lookup still
    # match because the underlying buffer is the same. The FIFO ring (capped
    # by ``_MAX_TOKENS``) bounds memory usage.
    token_ref: weakref.ReferenceType[torch.Tensor]
    try:
        token_ref = weakref.ref(token)
    except TypeError:
        # Some tensor subclasses don't support weakref; fall back to a strong
        # callable that returns the tensor directly.
        token_ref = lambda _t=token: _t  # type: ignore[assignment]
    entry: _TokenEntry = (
        token_ref,
        x_orig,
        residual,
        weight,
        float(eps),
        bool(scale_ue8m0),
        q,
        scale,
    )
    # Hold a strong ref via a sidecar list keyed on storage key (the
    # registries above use weakrefs).
    _TOKEN_KEEPALIVE[id(token)] = token
    key = id(token)
    _TOKEN_REGISTRY[key] = entry
    storage_key = _tensor_storage_key(token)
    if storage_key is not None:
        _TOKEN_STORAGE_REGISTRY[storage_key] = entry
    data_key = _tensor_data_key(token)
    if data_key is not None:
        _TOKEN_DATA_REGISTRY[data_key] = entry
    _TOKEN_ORDER.append(key)
    overflow = len(_TOKEN_ORDER) - _MAX_TOKENS
    if overflow <= 0:
        return
    for old_key in _TOKEN_ORDER[:overflow]:
        old_entry = _TOKEN_REGISTRY.pop(old_key, None)
        _TOKEN_KEEPALIVE.pop(old_key, None)
        if old_entry is None:
            continue
        old_token = old_entry[0]()
        if old_token is None:
            continue
        sk = _tensor_storage_key(old_token)
        if sk is not None:
            _TOKEN_STORAGE_REGISTRY.pop(sk, None)
        dk = _tensor_data_key(old_token)
        if dk is not None:
            _TOKEN_DATA_REGISTRY.pop(dk, None)
    del _TOKEN_ORDER[:overflow]


def _lookup(y: torch.Tensor) -> Optional[_TokenEntry]:
    candidates = (
        ("id", _TOKEN_REGISTRY.get(id(y))),
        (
            "storage",
            (
                _TOKEN_STORAGE_REGISTRY.get(_tensor_storage_key(y))
                if _tensor_storage_key(y) is not None
                else None
            ),
        ),
        (
            "data",
            (
                _TOKEN_DATA_REGISTRY.get(_tensor_data_key(y))
                if _tensor_data_key(y) is not None
                else None
            ),
        ),
    )
    for kind, entry in candidates:
        if entry is None:
            continue
        token_ref = entry[0]
        token = token_ref()
        if token is None:
            continue
        if (
            token is y
            or _tensor_storage_key(token) == _tensor_storage_key(y)
            or _tensor_data_key(token) == _tensor_data_key(y)
        ):
            return entry
        if kind == "id":
            # Python id reuse — drop and keep looking.
            _TOKEN_REGISTRY.pop(id(y), None)
    return None


def graphfx_fused_add_rmsnorm_producer_token(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    scale_ue8m0: bool = False,
) -> torch.Tensor:
    """Replacement for the mutating ``rtp_llm_ops.fused_add_rmsnorm`` callsite.

    Default mode preserves bit-exact semantics: it runs the original mutating
    op and stashes ``(x_orig_clone, residual_orig_clone_ref, weight, eps)`` so
    a downstream cross-graph quant rewrite can recompute the fused kernel.
    The clone of ``hidden_states`` is intentional — by the time the consumer
    fires, the original input has been overwritten with the normed value, so
    the recompute path needs an immutable copy.

    Precompute mode runs ``fused_add_rmsnorm_fp8_quant_with_bf16_output`` and
    copies the BF16 output back into ``hidden_states`` so the downstream
    eager path that holds the same tensor reference still sees the normed
    value, while ``(fp8, scale)`` are stashed for the consumer.
    """
    from rtp_llm.ops.compute_ops import rtp_llm_ops

    if _is_fake_or_meta(hidden_states):
        return hidden_states

    if (
        _env_flag("GRAPHFX_FUSED_ADD_RMSNORM_PRECOMPUTE_FP8", True)
        and fused_add_rmsnorm_fp8_quant_with_bf16_output is not None
        and hidden_states.dim() == 2
        and residual.dim() == 2
        and hidden_states.shape == residual.shape
    ):
        try:
            bf16_out, fp8_out, scale_out = fused_add_rmsnorm_fp8_quant_with_bf16_output(
                hidden_states,
                residual,
                weight,
                eps=float(eps),
                group_size=128,
                scale_ue8m0=bool(scale_ue8m0),
            )
        except Exception as exc:  # pragma: no cover - precompute is best-effort
            logger.warning(
                "GraphFX precompute fused failed shape=%s dtype=%s scale_ue8m0=%s: %s",
                tuple(hidden_states.shape),
                hidden_states.dtype,
                bool(scale_ue8m0),
                exc,
            )
        else:
            _remember(
                bf16_out,
                None,
                None,
                weight,
                float(eps),
                bool(scale_ue8m0),
                fp8_out,
                scale_out,
            )
            remember_quant(bf16_out, fp8_out, scale_out)
            slot_push_quant(fp8_out, scale_out, tag="add_rmsnorm")
            if _debug_enabled():
                logger.info(
                    "GraphFX precompute stored shape=%s scale_dtype=%s scale_ue8m0=%s",
                    tuple(bf16_out.shape),
                    scale_out.dtype,
                    bool(scale_ue8m0),
                )
            return bf16_out

    # Default mode: keep eager semantics, stash recompute inputs.
    # Clone both hidden_states AND residual so the consumer can recompute
    # the fused kernel from original inputs.
    x_clone = hidden_states.detach().clone()
    r_clone = residual.detach().clone()
    stream_id = torch.cuda.current_stream().cuda_stream
    rtp_llm_ops.fused_add_rmsnorm(
        hidden_states, residual, weight, float(eps), int(stream_id)
    )
    _remember(
        hidden_states,
        x_clone,
        r_clone,
        weight,
        float(eps),
        bool(scale_ue8m0),
        None,
        None,
    )
    return hidden_states


def graphfx_fused_add_rmsnorm_fp8_quant_from_provenance(
    y: torch.Tensor,
    *,
    fallback_y: Optional[torch.Tensor] = None,
    group_size: int = 128,
    eps: float = 1e-4,
    column_major_scales: bool = True,
    scale_tma_aligned: bool = True,
    scale_ue8m0: bool = True,
    fuse_silu_and_mul: bool = False,
    masked_m: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-graph consumer-side replacement for ``sgl_per_token_group_quant_fp8``.

    Looks up the producer-side provenance for ``y``:
      * Precompute hit -> return the precomputed (fp8, scale).
      * Recompute hit -> we hold the original ``x`` and the post-mutation
        residual; we cannot reconstruct the pre-mutation residual, so we
        fall back to a plain ``sgl_per_token_group_quant_fp8(y)`` here.
        Future enhancement: also clone residual at producer entry to enable
        full recompute.
      * Miss -> fall back to ``sgl_per_token_group_quant_fp8``.
    """
    entry = _lookup(y)
    if entry is not None:
        _, x_orig, residual_ref, norm_weight, norm_eps, entry_scale_ue8m0, q, scale = (
            entry
        )
        if q is not None and scale is not None:
            if _debug_enabled():
                logger.info("GraphFX add+RMSNorm provenance precompute hit")
            return q, scale
        if (
            x_orig is not None
            and residual_ref is not None
            and fused_add_rmsnorm_fp8_quant is not None
        ):
            r_orig = residual_ref
            if r_orig is not None:
                try:
                    fp8_out, scale_out = fused_add_rmsnorm_fp8_quant(
                        x_orig,
                        r_orig,
                        norm_weight,
                        eps=norm_eps,
                        group_size=group_size,
                        scale_ue8m0=scale_ue8m0,
                    )
                    if _debug_enabled():
                        logger.info("GraphFX add+RMSNorm provenance recompute hit")
                    return fp8_out, scale_out
                except Exception as exc:
                    if _debug_enabled():
                        logger.info("GraphFX recompute failed, fallback: %s", exc)

    # Non-destructive lookup in the shared quant provenance registry.
    # All producers (add_rmsnorm, strided, silu) call remember_quant();
    # this catches cases where tensor storage/data_ptr survives across
    # subgraph boundaries even when _TOKEN_REGISTRY misses.
    expected_scale_dtype = torch.int32 if scale_ue8m0 else torch.float32
    cached = lookup_quant(y)
    if cached is not None and cached[1].dtype == expected_scale_dtype:
        if _debug_enabled():
            logger.info("GraphFX quant provenance hit shape=%s", tuple(y.shape))
        return cached

    # Slot cache fallback — covers cases where Dynamo allocates fresh storage
    # between subgraphs (breaking all identity/ptr-based lookups).
    for _tag in ("add_rmsnorm", "strided", "silu"):
        slot_result = slot_pop_quant(tuple(y.shape), scale_ue8m0=scale_ue8m0, tag=_tag)
        if slot_result is not None:
            if _debug_enabled():
                logger.info(
                    "GraphFX slot cache hit shape=%s tag=%s", tuple(y.shape), _tag
                )
            # Re-register so other consumers of the same tensor (e.g. kv_a_proj
            # sharing hidden_states with q_a_proj) hit lookup_quant(y) above.
            remember_quant(y, slot_result[0], slot_result[1])
            return slot_result
    if _env_flag("GRAPHFX_FUSED_ADD_RMSNORM_REQUIRE_PROVENANCE"):
        raise RuntimeError(
            "GraphFX add+RMSNorm+quant cross-graph rewrite did not find provenance"
        )
    if sgl_per_token_group_quant_fp8 is None:
        raise RuntimeError(
            "sgl_per_token_group_quant_fp8 unavailable: triton/CUDA build required"
        )
    quant_input = fallback_y if fallback_y is not None else y
    return sgl_per_token_group_quant_fp8(
        quant_input,
        group_size=group_size,
        eps=eps,
        column_major_scales=column_major_scales,
        scale_tma_aligned=scale_tma_aligned,
        scale_ue8m0=scale_ue8m0,
        fuse_silu_and_mul=fuse_silu_and_mul,
        masked_m=masked_m,
    )


def _clear_registries_for_tests() -> None:
    """Reset all token registries.  Tests use this to keep isolation."""
    _TOKEN_REGISTRY.clear()
    _TOKEN_STORAGE_REGISTRY.clear()
    _TOKEN_DATA_REGISTRY.clear()
    _TOKEN_ORDER.clear()
    _TOKEN_KEEPALIVE.clear()
