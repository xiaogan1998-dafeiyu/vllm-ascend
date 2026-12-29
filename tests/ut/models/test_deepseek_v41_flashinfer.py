# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import os
from collections.abc import Callable
from dataclasses import FrozenInstanceError, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from vllm_ascend import platform
from vllm_ascend.models.deepseek_v41 import operator_backend
from vllm_ascend.models.deepseek_v41.cache_config import (
    BF16_SCALE_KV,
    MX_1B_SCALE_KV,
    is_e8m0_swa_cache_dtype,
    resolve_packed_kv_format,
)
from vllm_ascend.models.deepseek_v41.flashinfer import mla, runtime


class TestFlashInferSelection(TestCase):
    def setUp(self):
        self.config = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v41")),
            attention_config=SimpleNamespace(backend=AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV41),
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=1, decode_context_parallel_size=1, pipeline_parallel_size=1
            ),
            cache_config=None,
            compilation_config=None,
            observability_config=None,
            scheduler_config=None,
            speculative_config=None,
            kv_transfer_config=None,
        )
        runtime.load_sparse_mla.cache_clear()
        self.addCleanup(runtime.load_sparse_mla.cache_clear)

    def test_existing_routes_never_require_flashinfer(self):
        for backend in (None, AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41):
            self.config.attention_config.backend = backend
            with (
                self.subTest(backend=backend),
                patch.object(platform, "_force_fx_aot_cache"),
                patch.object(runtime, "import_module", side_effect=AssertionError("unexpected FlashInfer import")),
                patch("vllm_ascend.device.device_op.DeviceOperator.get_dsv41_packed_cache_ops") as original,
            ):
                platform._fix_incompatible_config(self.config)
                self.assertIs(self.config.attention_config.backend, backend)
                self.assertIs(operator_backend.resolve_packed_cache_ops(self.config), original.return_value)

    def test_explicit_route_and_missing_wheel(self):
        with (
            patch.object(platform, "_force_fx_aot_cache"),
            patch.object(runtime, "uses_a5_packed_cache", return_value=True),
            patch.object(runtime, "import_module", side_effect=ImportError),
            self.assertRaisesRegex(RuntimeError, "flashinfer-ascend-a5"),
        ):
            platform._fix_incompatible_config(self.config)
        with (
            patch.object(platform, "_force_fx_aot_cache"),
            patch.object(runtime, "load_sparse_mla"),
            patch.object(runtime, "find_spec", return_value=object()),
            patch.object(runtime, "uses_a5_packed_cache", return_value=True),
        ):
            platform._fix_incompatible_config(self.config)
        self.assertIsInstance(operator_backend.resolve_packed_cache_ops(self.config), mla.FlashInferPackedCacheOps)

    def test_flashinfer_keeps_framework_stages(self):
        backend = operator_backend.resolve_packed_cache_ops(self.config)
        self.assertIs(backend.kv_format, resolve_packed_kv_format(self.config))
        self.assertEqual({name for name, enabled in vars(backend.capabilities).items() if enabled}, {"mla"})
        with self.assertRaises(FrozenInstanceError):
            backend.capabilities.qli = True
        self.assertIsNone(backend.prepare_weights(None))
        self.assertIsNone(backend.run_prolog(None, None, None, None, None))
        self.assertIsNone(backend.run_epilogue(None, None, None, None))
        self.assertIsNone(backend.run_indexer(None, None, None, None, None, sparse=False))
        self.assertIsNone(backend.run_indexer(None, None, None, None, None, sparse=True))
        self.assertIsNone(backend.run_compressor(None, None, None))
        self.assertTrue(is_e8m0_swa_cache_dtype(MX_1B_SCALE_KV.swa_cache_dtype))
        self.assertTrue(is_e8m0_swa_cache_dtype("dsv41_flashmla_swa_fp8_e8m0"))
        self.assertFalse(is_e8m0_swa_cache_dtype(BF16_SCALE_KV.swa_cache_dtype))
        self.assertFalse(is_e8m0_swa_cache_dtype(None))
        prolog_res = operator_backend.PrologResult(q_nope=torch.zeros(1), q_rope=torch.zeros(1))
        self.assertIsNone(prolog_res.qr_out)
        idx_res = operator_backend.IndexerResult(topk_indices=torch.zeros(1, dtype=torch.int32))
        self.assertIsNone(idx_res.topk_lengths)

    def test_missing_catlass(self):
        with (
            patch.object(runtime, "uses_a5_packed_cache", return_value=True),
            patch.object(runtime, "load_sparse_mla"),
            patch.object(runtime, "find_spec", return_value=None),
            self.assertRaisesRegex(RuntimeError, "ascend-catlass"),
        ):
            runtime.validate_flashinfer_config(self.config)

    def test_mla_compiler_locks_only_the_final_key(self):
        import fcntl

        @dataclass(frozen=True)
        class Options:
            cache_dir: Path

        class Kernel:
            compile: Callable[..., Path]
            kind = "kernel"
            options = {"core_ratio": 2}
            decorator_location = object()

            def __init__(self, module: str):
                self.fn = Mock(__module__=module)

        kernel = Kernel(__name__)
        foreign = Kernel("other_operator")
        kernels = SimpleNamespace(__name__=__name__, local=kernel, foreign=foreign)
        runtime._guard_mla_kernels(kernels, Kernel)
        self.assertFalse(hasattr(foreign, "compile"))
        self.assertFalse(hasattr(Kernel, "compile"))

        def try_lock(path):
            with path.open("a") as fd:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def compile_and_cache(fn, **kwargs):
            self.assertIs(fn, kernel.fn)
            self.assertIs(kwargs["options"], kernel.options)
            self.assertIs(kwargs["decorator_location"], kernel.decorator_location)
            self.assertEqual(kwargs["type_args"], ("sample",))
            directory = kwargs["compile_option"].cache_dir
            self.assertEqual(Path(directory), root)
            # CATLASS derives the key after lowering, before its cache read.
            artifact = directory / "abcd"
            self.assertEqual(artifact, root / "abcd")
            with self.assertRaises(BlockingIOError):
                try_lock(root / "abcd.lock")
            try_lock(root / "dcba.lock")
            if fail:
                raise RuntimeError("compiler failed")
            return artifact

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "dsv41_mla"
            compiler = SimpleNamespace(
                compile_option_from_kwargs=Mock(return_value=Options(Path(tmp))),
                compile_and_cache=compile_and_cache,
            )
            env = os.environ.get("CATLASS_DSL_CACHE_DIR")
            with patch.dict("sys.modules", {"catlass": SimpleNamespace(runtime=compiler)}):
                for fail in (True, False):
                    with self.subTest(fail=fail):
                        if fail:
                            with self.assertRaisesRegex(RuntimeError, "compiler failed"):
                                kernel.compile(type_args=("sample",), options="--npu-arch 3510")
                        else:
                            artifact = kernel.compile(type_args=("sample",), options="--npu-arch 3510")
                            self.assertEqual(artifact, root / "abcd")
                        compiler.compile_option_from_kwargs.assert_called_with({"options": "--npu-arch 3510"})
                        self.assertEqual(os.environ.get("CATLASS_DSL_CACHE_DIR"), env)
                        try_lock(root / "abcd.lock")

    def test_mla_jit_guard_rejects_incompatible_compiler(self):
        with patch.object(runtime, "version", return_value="2.2.0"), self.assertRaisesRegex(RuntimeError, "2.3.0"):
            runtime._kernel_module.__wrapped__()
        with self.assertRaisesRegex(RuntimeError, "JIT kernels"):
            runtime._guard_mla_kernels(SimpleNamespace(), Mock)

    def test_prewarm_capture_and_eager_lifetimes(self):
        self.config.scheduler_config = SimpleNamespace(max_num_batched_tokens=4096, max_num_seqs=256)
        state = runtime.SparseMLARuntime(self.config)
        kernels = SimpleNamespace(_swa_cmp_zeros=Mock(), _BINDING_CACHE={}, _SCRATCH={})
        device = Mock(type="npu")
        self.addCleanup(runtime._reserve_window_buffers.cache_clear)
        with (
            patch.object(runtime, "_kernel_module", return_value=kernels),
            patch.object(torch, "npu", create=True) as npu,
        ):
            npu.is_current_stream_capturing.return_value = False
            with state.execution(device):
                kernels._BINDING_CACHE["input"] = object()
            self.assertFalse(kernels._BINDING_CACHE)
            npu.is_current_stream_capturing.return_value = True
            scratch = object()
            with state.execution(device):
                kernels._SCRATCH[0] = scratch
                kernels._BINDING_CACHE["capture"] = object()
            kernels._SCRATCH.clear()
            self.assertIs(state._pinned[id(scratch)], scratch)
            self.assertIn("capture", kernels._BINDING_CACHE)
            npu.is_current_stream_capturing.return_value = False
            with self.assertRaisesRegex(RuntimeError, "launch"), state.execution(device):
                raise RuntimeError("launch")
            kernels._swa_cmp_zeros.assert_called_once_with(4096, 256, device)
            self.assertFalse(kernels._BINDING_CACHE)
            self.assertIs(state._pinned[id(scratch)], scratch)

    def test_legacy_abi_only_allows_plain_windows(self):
        def legacy(*args, **kwargs):
            pass

        module = SimpleNamespace(mixed_quant_sparse_flash_mla=legacy)
        with (
            patch.object(runtime, "import_module", return_value=module),
            patch.object(runtime, "uses_a5_packed_cache", return_value=True),
        ):
            self.assertIs(runtime.load_sparse_mla(), legacy)
            self.config.cache_config = SimpleNamespace(swa_bounded_replay=True)
            with self.assertRaisesRegex(RuntimeError, "no-swa-bounded-replay"):
                runtime.validate_flashinfer_config(self.config)
            self.config.cache_config.swa_bounded_replay = False
            self.config.speculative_config = SimpleNamespace(method="dspark")
            with self.assertRaisesRegex(RuntimeError, "ori_topk_length"):
                runtime.validate_flashinfer_config(self.config)

    def test_reject_incompatible_configuration_before_import(self):
        with (
            patch.object(runtime, "uses_a5_packed_cache", return_value=False),
            self.assertRaisesRegex(ValueError, "Ascend 950"),
        ):
            runtime.validate_flashinfer_config(self.config)
        with patch.object(runtime, "uses_a5_packed_cache", return_value=True):
            self.config.parallel_config.decode_context_parallel_size = 2
            with self.assertRaisesRegex(ValueError, "PCP=DCP=PP=1"):
                runtime.validate_flashinfer_config(self.config)
            self.config.parallel_config.decode_context_parallel_size = 1
            self.config.kv_transfer_config = SimpleNamespace(kv_connector="AscendStoreConnector")
            with self.assertRaisesRegex(ValueError, "MooncakeConnectorV2"):
                runtime.validate_flashinfer_config(self.config)
            self.config.kv_transfer_config = SimpleNamespace(
                kv_connector="MooncakeConnectorV2", kv_connector_extra_config={"use_layerwise": True}
            )
            with self.assertRaisesRegex(ValueError, "MooncakeConnectorV2"):
                runtime.validate_flashinfer_config(self.config)
            self.config.kv_transfer_config = SimpleNamespace(
                kv_connector="MooncakeConnectorV2", kv_connector_extra_config={}
            )
            with (
                patch.object(runtime, "load_sparse_mla"),
                patch.object(runtime, "find_spec", return_value=object()),
            ):
                runtime.validate_flashinfer_config(self.config)


class TestFlashInferWriter(TestCase):
    def test_packed_rows_in_strided_pages(self):
        slots = torch.tensor([3, -1, 5, 6])
        values = torch.zeros(4, 512, dtype=torch.bfloat16)
        for kind, size, group, algorithm in (("win", 512, 32, 1), ("cmp", 256, 16, 3)):
            scales = 512 // group
            pages = torch.zeros(2, 4, 1, size + scales, dtype=torch.uint8)[:, :3]
            data = torch.full((4, size), 13, dtype=torch.uint8)
            scale = torch.full((4, scales // 2, 2), 23, dtype=torch.uint8)
            with (
                self.subTest(kind=kind),
                patch.object(mla.torch_npu, "npu_dynamic_mx_quant", return_value=(data, scale), create=True) as quant,
                patch("vllm_ascend.hisparse.cache_ops.scatter_packed_kv") as scatter,
            ):
                mla.write_attention_cache(pages, slots, values, kind=kind)
                self.assertEqual(quant.call_args.kwargs["scale_alg"], algorithm)
                self.assertEqual(quant.call_args.kwargs["block_size"], group)
                payload, scale_bytes, target, physical_slots = scatter.call_args.args
                self.assertEqual(target.data_ptr(), pages.data_ptr())
                self.assertEqual(target.shape, pages.squeeze(-2).shape)
                self.assertEqual(target.stride(0), pages.stride(0))
                torch.testing.assert_close(physical_slots, slots)
                torch.testing.assert_close(payload, data)
                torch.testing.assert_close(scale_bytes, scale.flatten(1))

    def test_wrong_cache_rejected_before_write(self):
        for kind, width in (("win", 544), ("cmp", 320), ("win", 288)):
            cache = torch.empty(1, 128, 1, width, dtype=torch.uint8)
            with self.subTest(kind=kind, width=width), self.assertRaisesRegex(ValueError, "uint8 KV pages"):
                mla.write_attention_cache(cache, torch.tensor([0]), torch.zeros(1, 512), kind=kind)


class TestFlashInferSparseMLA(TestCase):
    def setUp(self):
        self.q = torch.zeros(3, 2, 512, dtype=torch.bfloat16)
        self.cache = torch.empty(2, 128, 1, 528, dtype=torch.uint8)
        self.swa = SimpleNamespace(
            num_reqs=2,
            block_table=torch.tensor([[1], [0]], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 2, 3], dtype=torch.int32),
            seq_lens=torch.tensor([7, 11], dtype=torch.int32),
            positions=torch.tensor([5, 6, 10]),
            ori_mask_mode=4,
            causal=True,
            # A replay floor can shorten the window without changing absolute positions.
            ori_topk_length=torch.tensor([[3], [4], [8]], dtype=torch.int32),
        )
        self.metadata = SimpleNamespace(swa=self.swa, attention=None, positions=self.swa.positions)

    def _run(self, long_cache=None, indices=None, lengths=None):
        output = torch.ones_like(self.q)
        op = Mock(return_value=(output, None))
        backend = mla.FlashInferPackedCacheOps(SimpleNamespace())
        with (
            patch.object(mla, "load_sparse_mla", return_value=op),
            patch.object(backend, "run_sparse_mla", wraps=backend.run_sparse_mla) as dispatch,
        ):
            result = backend.qsmla(
                self.q,
                self.cache,
                long_cache,
                self.metadata,
                indices,
                window_size=128,
                sinks=torch.zeros(2),
                softmax_scale=512**-0.5,
                compressed_lengths=lengths,
            )
        self.assertIs(result, output)
        dispatch.assert_called_once()
        args, kwargs = op.call_args
        self.assertEqual(args[6].tolist(), [0, 2, 3])
        self.assertEqual(args[10].tolist(), [7, 11])
        self.assertEqual(self.swa.positions.tolist(), [5, 6, 10])
        self.assertEqual(self.swa.ori_topk_length.tolist(), [[3], [4], [8]])
        return args, kwargs

    def test_swa_and_draft_windows(self):
        for draft in (False, True):
            with self.subTest(draft=draft):
                self.swa.causal = not draft
                self.swa.ori_mask_mode = 0 if draft else 4
                args, kwargs = self._run()
                self.assertIsNone(args[2])
                self.assertEqual(kwargs["ori_mask_mode"], 5 if draft else 4)
                self.assertEqual(kwargs["ori_win_left"], 128 if draft else 127)
                self.assertEqual(kwargs["ori_win_right"], 0)
                if draft:
                    self.assertIsNone(kwargs.get("ori_topk_length"))
                else:
                    torch.testing.assert_close(kwargs["ori_topk_length"], self.swa.ori_topk_length)

    def test_ordinary_window_uses_original_abi(self):
        self.swa.ori_topk_length = None
        with patch.object(mla, "load_sparse_mla", return_value=Mock(return_value=(self.q, None))) as load:
            mla.qsmla(
                self.q, self.cache, None, self.metadata, None, window_size=128, sinks=torch.zeros(2), softmax_scale=0.1
            )
            load.assert_called_once_with(require_window_masks=False)
            self.assertNotIn("ori_topk_length", load.return_value.call_args.kwargs)
            self.assertEqual(load.return_value.call_args.args[7].tolist(), [0, 7, 18])

    def test_csa_sanitizes_sentinels_and_respects_compaction(self):
        self.metadata.attention = SimpleNamespace(
            block_table=torch.tensor([[0], [1]], dtype=torch.int32),
            compress_ratio=2,
            cache_seq_lens=torch.tensor([3, 5], dtype=torch.int32),
        )
        long_cache = torch.empty(2, 64, 1, 288, dtype=torch.uint8)
        sentinel = torch.iinfo(torch.int32).max
        selected = torch.tensor([[0, 2, sentinel], [sentinel, -1, -1], [1, 3, 4]], dtype=torch.int32)
        for compacted in (True, False):
            with self.subTest(compacted=compacted):
                lengths = torch.tensor([[2], [0], [3]], dtype=torch.int32) if compacted else None
                indices = selected.clone()
                args, kwargs = self._run(long_cache, indices, lengths)
                torch.testing.assert_close(indices, selected)
                self.assertEqual(kwargs["cmp_ratio"], 2)
                self.assertEqual(kwargs["cmp_mask_mode"], 0 if compacted else 3)
                self.assertEqual(args[3].tolist(), [[0, 2, -1], [-1, -1, -1], [1, 3, 4]])
                self.assertEqual(args[11].tolist(), [3, 5])
                if compacted:
                    self.assertEqual(args[12].tolist(), [2, 0, 3])
                else:
                    self.assertIsNone(args[12])
