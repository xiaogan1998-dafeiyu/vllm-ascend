# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check the optional FlashInfer-Ascend ABI before allocating packed KV pages."""

import os
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from functools import cache, partial
from importlib import import_module
from importlib.metadata import version
from importlib.util import find_spec
from inspect import signature
from pathlib import Path

import torch
from vllm import envs as vllm_envs
from vllm.config import VllmConfig

from ..cache_config import uses_a5_packed_cache


@cache
def load_sparse_mla(*, require_window_masks: bool = False) -> Callable:
    try:
        op = import_module("flashinfer.deepseek_v4_1").mixed_quant_sparse_flash_mla
        abi = signature(op)
        abi.bind(
            *([None] * 14),
            cmp_ratio=1,
            ori_mask_mode=4,
            cmp_mask_mode=0,
            ori_win_left=127,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="PA_BBND",
            softmax_scale=1.0,
            backend="catlass_dsl",
            return_softmax_lse=False,
        )
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "FLASHINFER_MLA_SPARSE_DSV41 requires a compatible flashinfer-ascend-a5 wheel with "
            "flashinfer.deepseek_v4_1.mixed_quant_sparse_flash_mla"
        ) from exc
    # The original CATLASS DSL ABI only handles ordinary causal windows.
    # Never silently widen a bounded replay window or make a draft causal.
    if require_window_masks and "ori_topk_length" not in abi.parameters:
        raise RuntimeError(
            "FlashInfer DSpark and bounded replay require a newer mixed_quant_sparse_flash_mla "
            "with ori_topk_length and DSpark ori_mask_mode=5 support. For older wheels use "
            "--no-swa-bounded-replay without DSpark."
        )
    return op


def validate_flashinfer_config(config: VllmConfig) -> None:
    if not uses_a5_packed_cache():
        raise ValueError("FLASHINFER_MLA_SPARSE_DSV41 requires Ascend 950 packed KV caches")
    parallel = config.parallel_config
    # The CP gather and PP transport paths still assume BF16-scale packed rows.
    if (
        parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
    ):
        raise ValueError("FLASHINFER_MLA_SPARSE_DSV41 currently requires PCP=DCP=PP=1")
    # Pull-mode MooncakeConnectorV2 validates exact per-layer block byte lengths
    # during peer handshake, rejecting 544/320 vs 528/288 mismatches while
    # allowing wire-compatible 528/288 peers (RFC #28718).
    transfer = config.kv_transfer_config
    if transfer is not None:
        extra = getattr(transfer, "kv_connector_extra_config", None) or {}
        if getattr(transfer, "kv_connector", None) != "MooncakeConnectorV2" or extra.get("use_layerwise", False):
            raise ValueError("FLASHINFER_MLA_SPARSE_DSV41 currently requires local KV or pull-mode MooncakeConnectorV2")
    speculative = getattr(config, "speculative_config", None)
    bounded_replay = getattr(config.cache_config, "swa_bounded_replay", False)
    load_sparse_mla(require_window_masks=bounded_replay or getattr(speculative, "method", None) == "dspark")
    if find_spec("catlass") is None:
        raise RuntimeError("FlashInfer sparse MLA requires ascend-catlass. Install the wheel's catlass-dsl extra.")


@dataclass(frozen=True)
class _MLACacheRoot(os.PathLike[str]):
    """CATLASS 2.3 resolves cache_dir / cache_key before its first cache read."""

    root: Path
    locks: ExitStack

    def __fspath__(self) -> str:
        return str(self.root)

    def __truediv__(self, cache_key: str) -> Path:
        import fcntl

        # Keep the inode across releases. Closing the fd also unlocks on
        # exceptions and worker death. The returned path is an ordinary Path.
        fd = self.locks.enter_context((self.root / f"{cache_key}.lock").open("a"))
        fcntl.flock(fd, fcntl.LOCK_EX)
        return self.root / cache_key


def _compile_mla(kernel, *, type_args=None, **kwargs):
    """Serialize the disk-cache transaction only on an MLA executor miss."""
    from catlass import runtime

    options = runtime.compile_option_from_kwargs(kwargs)
    root = Path(options.cache_dir or vllm_envs.VLLM_CACHE_ROOT) / "dsv41_mla"
    root.mkdir(parents=True, exist_ok=True)
    # TODO(#28718): Drop this adapter once CATLASS locks JIT artifacts.
    # Its BC template builder already locks and rechecks the shared BC cache.
    # Let CATLASS compute the real key and check its manifest under our lock,
    # including extern dependency validation and forced rebuilds.
    with ExitStack() as locks:
        return runtime.compile_and_cache(
            kernel.fn,
            kind=kernel.kind,
            options=kernel.options,
            compile_option=replace(options, cache_dir=_MLACacheRoot(root, locks)),
            type_args=type_args,
            decorator_location=kernel.decorator_location,
        )


def _guard_mla_kernels(kernels, jit_type) -> None:
    # Only wrap kernels defined by this operator. Never replace tla.compile,
    # TlaJitFunction.compile, or the cache directory of unrelated operators.
    local = [k for k in vars(kernels).values() if isinstance(k, jit_type) and k.fn.__module__ == kernels.__name__]
    if not local:
        raise RuntimeError("FlashInfer sparse MLA did not expose its CATLASS JIT kernels")
    for kernel in local:
        kernel.compile = partial(_compile_mla, kernel)


@cache
def _kernel_module():
    # This is the version pinned by flashinfer-ascend's catlass-dsl extra.
    # The cache path resolution order is an internal API of that release.
    if version("ascend-catlass") != "2.3.0":
        raise RuntimeError("FlashInfer sparse MLA JIT locking requires ascend-catlass==2.3.0")
    from catlass.dsl import TlaJitFunction

    kernels = import_module("flashinfer.catlass_dsl.models.deepseek_v4_1.mixed_quant_sparse_flash_mla.kernels")
    _guard_mla_kernels(kernels, TlaJitFunction)
    return kernels


@cache
def _reserve_window_buffers(device: torch.device, max_tokens: int, max_reqs: int) -> None:
    reserve = getattr(_kernel_module(), "_swa_cmp_zeros", None)
    if reserve is not None and max_tokens and max_reqs:
        # Avoid replacing the default 2048-row SWA buffers when a long
        # chunked prefill follows decode graph capture (RFC #28718).
        reserve(max_tokens, max_reqs, device)


class SparseMLARuntime:
    """Keep captured workspaces alive for the lifetime of their attention layer."""

    def __init__(self, config: VllmConfig):
        scheduler = getattr(config, "scheduler_config", None)
        self.max_tokens = getattr(scheduler, "max_num_batched_tokens", 0)
        self.max_reqs = getattr(scheduler, "max_num_seqs", 0)
        self._pinned: dict[int, object] = {}

    @contextmanager
    def execution(self, device: torch.device) -> Iterator[None]:
        if device.type != "npu":
            yield
            return
        kernels = _kernel_module()
        capturing = torch.npu.is_current_stream_capturing()
        if not capturing:
            _reserve_window_buffers(device, self.max_tokens, self.max_reqs)
        try:
            yield
        finally:
            if capturing:
                # The wheel clears bounded pools when a new shape exceeds
                # their capacity. Retain their values, not the mutable pools.
                for name in (
                    "_SWA_CMP_ZERO",
                    "_SCRATCH",
                    "_SMALL_HEAD_SCRATCH",
                    "_OUT_POOL",
                    "_LSE_POOL",
                    "_TOPK_FULL",
                    "_DUMMY_CACHE",
                    "_EXECUTOR_CACHE",
                    "_LAUNCH_PLAN",
                ):
                    for value in getattr(kernels, name, {}).values():
                        self._pinned[id(value)] = value
            else:
                # DLPack bindings hold strong references to prefill activations.
                # Only touch the private cache of this FlashInfer operator.
                bindings = getattr(kernels, "_BINDING_CACHE", None)
                if bindings is not None:
                    bindings.clear()
