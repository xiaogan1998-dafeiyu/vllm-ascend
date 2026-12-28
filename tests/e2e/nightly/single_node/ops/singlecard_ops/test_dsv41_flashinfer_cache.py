# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu

from vllm_ascend.models.deepseek_v41.cache_config import uses_a5_packed_cache
from vllm_ascend.models.deepseek_v41.flashinfer.mla import write_attention_cache


@pytest.mark.skipif(not uses_a5_packed_cache(), reason="Requires Ascend 950 packed KV")
@pytest.mark.parametrize("kind,rows,width,group,algorithm", [("win", 128, 528, 32, 1), ("cmp", 64, 288, 16, 3)])
def test_large_strided_cache_preserves_row_offsets(kind, rows, width, group, algorithm):
    # The first two and last two pages straddle the signed 32-bit addressing
    # limit. Touch only these pages of the shared, padded allocation.
    stride = 128 * 1024
    high = (1 << 31) // stride
    storage = torch.empty((high + 2, stride), dtype=torch.uint8, device="npu")
    storage[:2].fill_(77)
    storage[high:].fill_(77)
    cache = storage[:, : rows * width].view(-1, rows, 1, width)
    indices = [1, 17, rows - 1, rows, high * rows + 1, high * rows + 17, (high + 1) * rows, -1, cache.size(0) * rows]
    values = torch.randn(len(indices), 512, generator=torch.Generator().manual_seed(41)).bfloat16().npu()
    write_attention_cache(cache, torch.tensor(indices, device="npu"), values, kind=kind)

    data, scales = torch_npu.npu_dynamic_mx_quant(
        values,
        dst_type=torch.float8_e4m3fn if kind == "win" else torch_npu.float4_e2m1fn_x2,
        block_size=group,
        scale_alg=algorithm,
    )
    records = torch.cat((data.view(torch.uint8), scales.view(torch.uint8).flatten(1)), dim=1).cpu()
    for start in (0, high):
        expected = torch.full((2, stride), 77, dtype=torch.uint8)
        for i, slot in enumerate(indices):
            page, row = divmod(slot, rows)
            if start <= page < start + 2:
                expected[page - start, row * width : (row + 1) * width] = records[i]
        torch.testing.assert_close(storage[start : start + 2].cpu(), expected)
