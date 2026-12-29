# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Eager Ascend 950 index selection on shared MXFP4 pages."""

from dataclasses import dataclass
from functools import cache
from importlib import import_module
from importlib.metadata import version
from inspect import signature
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from vllm.logger import logger

from vllm_ascend.worker.device_metadata import DeviceMetadataStage, wait_for_device_metadata

from ..indexer import page_view
from ..operator_backend import IndexerResult

if TYPE_CHECKING:
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Metadata

_BLOCKS = 2048
_BLOCK_SIZE = 8
_KV_ALIGNMENT = 16384
# A QSLI plan owns roughly 1 MiB of KV per row, even for short contexts.
# Bound the live snapshot to one group within the fused planner's row limit.
_QSLI_CHUNK_ROWS = 384


@dataclass(frozen=True)
class IndexerRequest:
    """Only the configured candidate source publishes into shared buffers."""

    cache: "AscendDSAV41Metadata"
    topk: int
    compress_ratio: int
    is_candidate_source: bool
    candidate_block_size: int
    candidate_topk_blocks: int
    candidates: torch.Tensor | None
    candidate_lengths: torch.Tensor | None


@cache
def _load_ops():
    # A wheel supporting sparse MLA alone is still a valid WS-1 installation.
    try:
        ops = import_module("flashinfer.deepseek_v4_1")
        signature(ops.quant_lightning_indexer_metadata).bind(*([None] * 6))
        signature(ops.quant_sparse_lightning_indexer_metadata).bind(*([None] * 7), compact_lens=None)
        for op in (ops.quant_lightning_indexer, ops.quant_sparse_lightning_indexer):
            signature(op).bind(None, None, None, None, topk=512)
    except (ImportError, AttributeError, OSError, TypeError, ValueError) as exc:
        logger.warning("FlashInfer QLI/QSLI unavailable, using the A5 indexer: %s", exc)
        return None
    return ops


@cache
def _guard_indexer_kernels(sparse: bool) -> bool:
    """Install the MLA runtime's per-artifact lock on local indexer kernels once."""
    # TODO(#28718): Remove this when CATLASS serializes concurrent JIT cache
    # writes. Ranks compiling the same kernel otherwise unlink each other's
    # extern depfiles. The public runners lazily import several kernel modules.
    if sparse:
        operator = "quant_sparse_lightning_indexer"
        modules = ("_reference_sparse_metadata_tla", "kernels", "_deepselect_reference_tla", "_restore_tla")
    else:
        operator = "quant_lightning_indexer"
        modules = ("_pack", "_score", "_select")

    try:
        from catlass.dsl import TlaJitFunction

        from .runtime import _guard_mla_kernels

        if version("ascend-catlass") != "2.3.0":
            logger.warning("FlashInfer indexer JIT locking requires ascend-catlass==2.3.0, using the A5 indexer")
            return False
        prefix = f"flashinfer.catlass_dsl.models.deepseek_v4_1.{operator}"
        kernels = [import_module(f"{prefix}.{name}") for name in modules]
    except (ImportError, OSError) as exc:
        logger.warning("FlashInfer %s JIT kernels unavailable, using the A5 indexer: %s", operator, exc)
        return False

    for module in kernels:
        _guard_mla_kernels(module, TlaJitFunction)
    return True


def _in_capture(device):
    # TODO(#28718): Remove the eager guard once both indexers support ACLGraph
    # capture and their per-step metadata is safe to replay.
    return device.type == "npu" and torch.npu.is_current_stream_capturing()


def _supported(req: IndexerRequest, tokens: int, sparse: bool) -> bool:
    meta = req.cache
    page = meta.storage_block_size
    if (
        req.topk not in (512, 2048)
        or page not in (64, 128)
        or req.compress_ratio not in (1, 2)
        or meta.compress_ratio != req.compress_ratio
        or meta.causal is not True
        or meta.qli_metadata is None
        or meta.cache_seq_lens is None
        or not 0 < meta.max_cache_seq_len <= meta.block_table.shape[1] * page
        or not 0 < meta.num_actual_reqs <= meta.num_reqs
        or tokens != meta.num_actual_tokens
        or tokens > meta.num_input_tokens
        or meta.num_actual_reqs + 1 > meta.query_start_loc.numel()
        or meta.num_actual_reqs > min(meta.block_table.shape[0], meta.cache_seq_lens.numel())
    ):
        return False
    if not (req.is_candidate_source or sparse):
        return True
    compact = meta.indexer_compact_lens
    if sparse and (
        compact is None
        or compact.shape != (tokens,)
        or compact.dtype != torch.int32
        or compact.device != meta.cache_seq_lens.device
        or not compact.is_contiguous()
    ):
        return False
    # As in run_a5_indexer, layer roles select the operator. Causality is
    # expressed per query row for prefill, decode and mixed batches alike.
    return (
        not (req.is_candidate_source and sparse)
        and req.candidate_topk_blocks == _BLOCKS
        and req.candidate_block_size == _BLOCK_SIZE
        and req.candidates is not None
        and req.candidates.shape == (tokens, 1, _BLOCKS)
        and req.candidates.dtype == torch.int32
        and req.candidate_lengths is not None
        and req.candidate_lengths.shape == (tokens, 1)
        and req.candidate_lengths.dtype == torch.int32
    )


def _row_inputs(req: IndexerRequest, positions: torch.Tensor):
    """Map request-level metadata to the FI per-query ABI, in index-cache coordinates."""
    meta = req.cache
    assert meta.cache_seq_lens is not None
    # Attention passes only the live query prefix, but the scheduler can
    # still pad request metadata. Exclude those rows from request lookup.
    num_reqs = meta.num_actual_reqs
    ends = meta.query_start_loc[1 : num_reqs + 1].contiguous()
    rows = torch.arange(positions.numel(), device=positions.device, dtype=ends.dtype)
    owners = torch.searchsorted(ends, rows, right=True, out_int32=True)
    live = owners < num_reqs
    ids = owners.clamp_max(num_reqs - 1).long()
    used = meta.cache_seq_lens.index_select(0, ids)
    # C2 lengths are already compressed. A query between writes can still see
    # history, so the compressed slot mapping cannot be used as a live mask.
    limit = (positions + 1) // req.compress_ratio
    visible = torch.minimum(used, limit).clamp(0, meta.max_cache_seq_len).int()
    visible.masked_fill_(~live, 0)
    capacity = ((meta.max_cache_seq_len + _KV_ALIGNMENT - 1) // _KV_ALIGNMENT) * _KV_ALIGNMENT
    width = capacity // meta.storage_block_size
    table = meta.block_table[:, :width].index_select(0, ids).int().contiguous()
    if table.shape[1] < width:
        table = F.pad(table, (0, width - table.shape[1]))
    return visible, table, owners, capacity


def _compact(indices: torch.Tensor, visible: torch.Tensor, topk: int) -> IndexerResult:
    """Keep the FI ordering while removing even internal positive sentinel holes."""
    if indices.shape != (visible.numel(), topk) or indices.dtype != torch.int32:
        raise RuntimeError("Unexpected FlashInfer Top-K ABI")
    valid = (indices >= 0) & (indices < visible[:, None])
    rank = valid.cumsum(1, dtype=torch.int32)
    lengths = rank[:, -1:].contiguous()
    cols = torch.arange(topk, dtype=torch.int32, device=indices.device)
    # Each input slot has a distinct destination, including padding.
    dst = torch.where(valid, rank - 1, lengths + cols - rank)
    out = torch.empty_like(indices).scatter_(1, dst.long(), indices.masked_fill(~valid, -1))
    return IndexerResult(out, lengths)


def _publish(req: IndexerRequest, blocks: torch.Tensor, compact: torch.Tensor, visible: torch.Tensor):
    """Keep shared lengths in blocks for fallback. FI expects the exact token count."""
    assert req.candidates is not None and req.candidate_lengths is not None
    if (
        blocks.shape != (visible.numel(), _BLOCKS)
        or blocks.dtype != torch.int32
        or compact.shape != visible.shape
        or compact.dtype != torch.int32
    ):
        raise RuntimeError("Unexpected FlashInfer candidate ABI")
    # QLI always retains the last visible block, including a partial final block.
    n = (visible + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    counts = n.clamp_max(_BLOCKS)
    col = torch.arange(_BLOCKS, dtype=torch.int32, device=visible.device)
    prefix = col < counts[:, None]
    valid = (blocks >= 0) & (blocks < n[:, None])
    valid[:, 1:] &= blocks[:, 1:] > blocks[:, :-1]
    last = blocks.gather(1, (counts - 1).clamp_min(0).long()[:, None]).squeeze(1)
    ok = (valid | ~prefix).all(1) & ((counts == 0) | (last == n - 1))
    ok &= compact == visible - (n - counts) * _BLOCK_SIZE
    # Never pass a corrupt block ID to a gather. An invalid row has no sparse history.
    req.candidates[:, 0].copy_(blocks.masked_fill(~(prefix & ok[:, None]), -1))
    req.candidate_lengths[:, 0].copy_(counts.masked_fill(~ok, 0))
    req.cache.indexer_compact_lens = compact.masked_fill(~ok, 0)


def run_indexer(source_cache, query, weights, positions, metadata, *, sparse: bool) -> IndexerResult | None:
    """Return None before publishing anything if the original A5 path must run."""
    if not isinstance(metadata, IndexerRequest) or _in_capture(positions.device):
        return None
    req = metadata
    tokens = positions.numel()
    if not tokens or positions.ndim != 1 or not _supported(req, tokens, sparse):
        return None
    q, scale = query
    if (
        q.shape != (tokens, 32, 64)
        or q.dtype not in (torch.int8, torch.uint8)
        or scale.dtype != torch.uint8
        or scale.shape not in ((tokens, 32, 4), (tokens, 32, 2, 2))
        or weights.shape != (tokens, 32)
    ):
        return None
    page = req.cache.storage_block_size
    try:
        # The optional third view is the folded cache for CANN QSLI fallback.
        kv = page_view(source_cache[:2], page)
    except ValueError:
        return None
    if kv.data_ptr() % 4 or scale.storage_offset() % 2:
        return None
    ops = _load_ops()
    if ops is None or (positions.device.type == "npu" and not _guard_indexer_kernels(sparse)):
        return None
    wait_for_device_metadata(DeviceMetadataStage.INDEXER, id(req.cache.qli_metadata))
    visible, table, owners, capacity = _row_inputs(req, positions)
    # Reinterpret the packed bytes, including four E8M0 exponents per head.
    data = q.contiguous().view(torch.int8).unsqueeze(1)
    sf = scale.contiguous().view(tokens, 1, 32, 4).view(torch.int16)
    w = weights.to(torch.bfloat16).contiguous()
    try:
        if sparse:
            assert req.candidates is not None
            compact = req.cache.indexer_compact_lens
            assert compact is not None
            visible = visible.masked_fill(compact == 0, 0)
            chunks = []
            for start in range(0, tokens, _QSLI_CHUNK_ROWS):
                rows = slice(start, start + _QSLI_CHUNK_ROWS)
                plan = ops.quant_sparse_lightning_indexer_metadata(
                    visible[rows],
                    table[rows],
                    owners[rows],
                    page,
                    req.candidates[rows, 0].contiguous(),
                    torch.int8,
                    _BLOCK_SIZE,
                    compact_lens=compact[rows],
                )
                chunks.append(
                    ops.quant_sparse_lightning_indexer((data[rows], sf[rows]), kv, w[rows], plan, topk=req.topk)
                )
                # Release the snapshot before building the next plan. Only
                # publish Top-K once every chunk has completed successfully.
                del plan
            selected = chunks[0] if len(chunks) == 1 else torch.cat(chunks)
        else:
            plan = ops.quant_lightning_indexer_metadata(visible, table, owners, page, torch.int8, capacity)
            selected, _, blocks, compact = ops.quant_lightning_indexer((data, sf), kv, w, plan, topk=req.topk)
    except NotImplementedError:
        # The wheel can further restrict supported shapes. Kernel failures propagate.
        return None
    result = _compact(selected, visible, req.topk)
    if not sparse and req.is_candidate_source:
        _publish(req, blocks, compact, visible)
    return result
