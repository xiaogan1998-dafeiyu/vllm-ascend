# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""FlashInfer-Ascend paged sparse MLA for DeepSeek V4.1 on Ascend 950."""

import torch
import torch_npu

from ..cache_config import MLA_HEAD_DIM, MX_1B_SCALE_KV
from ..operator_backend import BackendCapabilities, DSV41OperatorBackend, IndexerRequest, IndexerResult
from .runtime import SparseMLARuntime, load_sparse_mla


def _check_cache(cache: torch.Tensor, width: int) -> None:
    if cache.dtype != torch.uint8 or cache.ndim != 4 or cache.shape[1] == 0 or cache.shape[2:] != (1, width):
        raise ValueError(f"FlashInfer requires uint8 KV pages with shape [pages, rows, 1, {width}]")


def write_attention_cache(cache: torch.Tensor, flat_slots: torch.Tensor, values: torch.Tensor, *, kind: str) -> None:
    """Write MXFP8/E8M0 windows or FP4/E4M3 compressed rows without loading FlashMLA."""
    from vllm_ascend.hisparse.cache_ops import scatter_packed_kv

    if kind not in ("win", "cmp"):
        raise ValueError(f"Unsupported FlashInfer cache kind: {kind}")
    window = kind == "win"
    _check_cache(cache, MX_1B_SCALE_KV.swa_bytes if window else MX_1B_SCALE_KV.long_bytes)
    if flat_slots.ndim != 1 or values.shape != (flat_slots.numel(), MLA_HEAD_DIM):
        raise ValueError("FlashInfer needs one physical slot per 512-element KV row")
    if not flat_slots.numel():
        return
    # DynamicMxQuantV3 scale_alg=1 rounds MXFP8 scales up to powers of two.
    # Its NVFP4 mode (3) stores one E4M3 scale per group of sixteen values.
    data, scales = torch_npu.npu_dynamic_mx_quant(
        values.contiguous(),
        dst_type=torch.float8_e4m3fn if window else torch_npu.float4_e2m1fn_x2,
        block_size=32 if window else 16,
        scale_alg=1 if window else 3,
    )
    payload = data.view(torch.uint8)
    scale_bytes = scales.view(torch.uint8).reshape(values.shape[0], -1)
    if payload.shape[1] + scale_bytes.shape[1] != cache.shape[-1]:
        raise RuntimeError("DynamicMxQuant returned an incompatible FlashInfer KV record width")
    # The A5 scatter_cache_sk large-address path loses the row offset on
    # byte caches spanning 2 GiB. This writer uses int64 page offsets and
    # stores both byte fields directly, skipping padding and invalid slots.
    scatter_packed_kv(payload, scale_bytes, cache.squeeze(-2), flat_slots.contiguous())


def _cumulative(lengths: torch.Tensor) -> torch.Tensor:
    offsets = lengths.new_zeros(lengths.numel() + 1)
    torch.cumsum(lengths, 0, dtype=torch.int32, out=offsets[1:])
    return offsets


def qsmla(
    q,
    ori_kv,
    cmp_kv,
    metadata,
    compressed_indices,
    *,
    window_size,
    sinks,
    softmax_scale,
    compressed_lengths=None,
):
    swa = metadata.swa
    tokens, requests = q.shape[0], swa.num_reqs
    draft = swa.ori_mask_mode == 0
    visible = None if draft else swa.ori_topk_length
    if draft and cmp_kv is not None:
        raise ValueError("FlashInfer DSpark only supports the sliding window cache")
    _check_cache(ori_kv, MX_1B_SCALE_KV.swa_bytes)
    op = load_sparse_mla(require_window_masks=draft or visible is not None)

    # Use device offsets on each invocation so mixed batches and replay use
    # the current per-request query lengths, including padded requests.
    cu_q = swa.query_start_loc[: requests + 1].to(device=q.device).int().contiguous()
    ori_lens = torch.maximum(swa.seq_lens[:requests].to(device=q.device).int(), cu_q[1:] - cu_q[:-1])
    cmp_table = cu_cmp = cmp_lens = indices = topk = None
    ratio = 1
    if cmp_kv is not None:
        _check_cache(cmp_kv, MX_1B_SCALE_KV.long_bytes)
        if compressed_indices is None:
            raise ValueError("FlashInfer compressed KV requires sparse indices")
        meta = metadata.attention
        ratio = meta.compress_ratio
        cmp_table = meta.block_table[:requests].to(device=q.device).int().contiguous()
        cmp_lens = meta.cache_seq_lens[:requests].to(device=q.device).int().contiguous()
        cu_cmp = _cumulative(cmp_lens)
        # The indexer compacts valid entries first. Never modify its shared
        # output buffer or send padding sentinels as physical cache accesses.
        indices = compressed_indices[:tokens].reshape(tokens, -1).to(device=q.device).int()
        limit = (metadata.positions[:tokens].to(device=q.device).reshape(tokens, 1) + 1) // ratio
        indices = indices.masked_fill((indices < 0) | (indices >= limit), -1).contiguous()
        if compressed_lengths is not None:
            topk = compressed_lengths[:tokens].reshape(tokens).to(device=q.device).int().clamp(0, indices.shape[1])

    extra = {}
    if visible is not None:
        extra["ori_topk_length"] = visible[:tokens].reshape(tokens, 1).to(device=q.device).int().contiguous()
    output, _ = op(
        q.contiguous(),
        ori_kv,
        cmp_kv,
        indices,
        swa.block_table[:requests].to(device=q.device).int().contiguous(),
        cmp_table,
        cu_q,
        _cumulative(ori_lens),
        cu_cmp,
        None,
        ori_lens,
        cmp_lens,
        topk,
        sinks.detach().float().contiguous(),
        cmp_ratio=ratio,
        ori_mask_mode=5 if draft else 4,
        cmp_mask_mode=3 if cmp_kv is not None and topk is None else 0,
        ori_win_left=window_size if draft else window_size - 1,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
        softmax_scale=softmax_scale,
        backend="catlass_dsl",
        return_softmax_lse=False,
        **extra,
    )
    return output


class FlashInferPackedCacheOps(DSV41OperatorBackend):
    kv_format = MX_1B_SCALE_KV
    capabilities = BackendCapabilities(mla=True, qli=True, qsli=True)
    write_attention_cache = staticmethod(write_attention_cache)

    def __init__(self, config):
        self.runtime = SparseMLARuntime(config)

    def qsmla(self, q, *args, **kwargs):
        return self.run_sparse_mla(q, *args, **kwargs)

    def run_sparse_mla(self, q, *args, **kwargs) -> torch.Tensor:
        with self.runtime.execution(q.device):
            return qsmla(q, *args, **kwargs)

    def run_indexer(
        self, source_cache, query, weights, positions, metadata: IndexerRequest, *, sparse: bool
    ) -> IndexerResult | None:
        from .indexer import run_indexer

        return run_indexer(source_cache, query, weights, positions, metadata, sparse=sparse)
