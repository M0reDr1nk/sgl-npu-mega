# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Capture contracts use the actual group and Torch tensor geometry."""

from contextlib import nullcontext
from importlib.util import module_from_spec, spec_from_file_location
import sys
from pathlib import Path
import subprocess
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch


def _cpu_collectives():
    """Load the real capture and provider code with isolated SDK import stubs."""
    path = Path(__file__).resolve().parents[2] / "sgl_npu_mega/operators/collectives/__init__.py"
    spec = spec_from_file_location("_cpu_ops.collectives", path)
    module = module_from_spec(spec)
    stubs = {
        spec.name: module,
        "_cpu_ops.native._helpers": NS(register=lambda name, handler: handler),
        "_cpu_ops.native.toolkit": NS(_vector_core_count=Mock()),
        "torch_npu": NS(),
        "fcntl": NS(),
        "bladert.graph.capture.node": NS(OpNode=NS(from_capture=Mock())),
        "bladert.graph.capture.registry": NS(UnsupportedNativeCapture=type("UnsupportedNativeCapture", (RuntimeError,), {})),
        "bladert.graph.compile.native_child": NS(native_kernel_bundle=Mock()),
        "bladert.graph.compile.cache_paths": NS(CACHE_ROOT=Path(".")),
        "bladert.graph.compile.native_resources": NS(child_vector_resources=Mock()),
        "bladert.graph.compile.tiled_arguments": NS(tensor_layout=Mock()),
        "bladert.graph.ops.tiled": NS(_toolkit=Mock()),
    }
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


try:
    import bladert  # noqa: F401
    import torch_npu  # noqa: F401
except ImportError:
    collectives = _cpu_collectives()
else:
    from sgl_npu_mega.operators import collectives

collectives_provider = collectives.provider
CollectiveKernel = collectives_provider.CollectiveKernel
NativeCollectives = collectives_provider.NativeCollectives


class CollectiveCaptureTests(unittest.TestCase):
    def test_control_plane_requires_identical_rank_order(self):
        cpu, world = object(), object()
        parallel = NS(tp_group=NS(cpu_group=cpu))
        dist = collectives_provider.dist
        with (patch.dict("sys.modules", {"sglang.srt.runtime_context": NS(get_parallel=lambda: parallel)}),
              patch.object(dist, "group", NS(WORLD=world)),
              patch.object(dist, "get_backend", return_value="gloo") as backend,
              patch.object(dist, "get_process_group_ranks", side_effect=[[0, 1], [0, 1], [1, 0], [0, 1]])):
            self.assertIs(collectives_provider._control_group(world), cpu)
            self.assertIs(collectives_provider._control_group(world), world)
            backend.return_value = "hccl"
            self.assertIs(collectives_provider._control_group(world), world)
            other = object()
            self.assertIs(collectives_provider._control_group(other), other)

    def test_provider_does_not_warm_reference_communicator(self):
        reference = Mock()
        with (patch.object(collectives_provider.dist, "get_world_size", return_value=8),
              patch.object(collectives_provider.dist, "all_reduce") as reduce,
              patch.object(torch, "npu", NS(current_device=lambda: 0), create=True),
              patch.object(collectives_provider, "_library"),
              patch.object(collectives_provider, "build_sdk_hccl"),
              patch.object(collectives_provider, "_toolkit")):
            provider = NativeCollectives(reference)
        self.assertIs(provider.reference_group, reference)
        reference._get_backend.assert_not_called()
        reduce.assert_not_called()

    def test_twoshot_compile_failure_retains_sdk_log(self):
        build_p2p_twoshot = collectives_provider.build_p2p_twoshot

        def fail(command, *, stdout, **kwargs):
            stdout.write("compiler diagnostic")
            raise subprocess.CalledProcessError(1, command)

        with tempfile.TemporaryDirectory() as tmp, patch.object(subprocess, "run", side_effect=fail):
            with self.assertRaises(subprocess.CalledProcessError) as caught:
                build_p2p_twoshot(tmp, tmp)
            diagnostic, = (Path(tmp) / "native_hccl_twoshot").glob("*.failed.log")
            self.assertEqual(caught.exception.stderr, diagnostic.read_text())
            if hasattr(caught.exception, "add_note"):
                self.assertIn(f"SDK build log: {diagnostic}", caught.exception.__notes__[0])

    def test_unsupported_sdk_preparation_declines_capture(self):
        group = object()
        tensor = NS(device=NS(type="npu"), ndim=2, shape=(2, 3), dtype=torch.int64)
        schema = NS(arguments=[NS(name="input")])
        provider = Mock()
        provider.prepare_all_gather.side_effect = NotImplementedError("unsupported tensor")
        provider.prepare_all_reduce.side_effect = NotImplementedError("unsupported policy")
        for op in (collectives.HcclAllGather, collectives.HcclAllReduce):
            with (patch("torch.distributed.is_initialized", return_value=True),
                  patch("torch.distributed.get_world_size", return_value=2),
                  patch("torch.distributed.distributed_c10d._resolve_process_group", return_value=group),
                  patch.object(NativeCollectives, "create", return_value=provider)):
                with self.assertRaises(collectives.UnsupportedNativeCapture):
                    op.capture_torch(Mock(), NS(_schema=schema), (tensor,),
                                     dict(group_size=2, group_name="subgroup", reduce_op="sum"))

    def test_legacy_blade_cannot_silently_drop_peer_placement(self):
        kernel = CollectiveKernel(
            entry="peer", artifact="peer.o", blocks=64, resources={}, domain=object(),
            inputs=[], input_names=[], outputs=[("sum", (64,), torch.bfloat16)], fixed_vector_lanes=True,
        )
        capture = Mock()
        with patch.object(collectives, "native_kernel_bundle", return_value=NS()) as bundle:
            with self.assertRaisesRegex(collectives.UnsupportedNativeCapture, "matching Blade"):
                collectives._emit_collective_node(capture, "peer", "cpu", None, None, kernel)
            self.assertTrue(bundle.call_args.args[1]["kernel"]["fixed_vector_lanes"])
            capture.record_collective.assert_not_called()

    def test_all_gather_preserves_subgroup_and_non_glm_shapes(self):
        group = object()
        schema = NS(arguments=[NS(name=name) for name in ("input", "group_size", "group_name")])
        function = NS(_schema=schema)
        domain = NS(entry="gather", artifact="gather.o", facts={}, owner=object(),
                    context=torch.zeros(1), tiling=torch.zeros(1))
        empty = torch.empty
        for shape in ((7,), (2, 3), (2, 3, 4)):
            tensor = NS(device=NS(type="npu"), shape=shape, ndim=len(shape), dtype=torch.float32)
            expected = (2 * shape[0], *shape[1:])
            kernel = CollectiveKernel(
                entry=domain.entry, artifact=domain.artifact, blocks=1, resources=domain.facts, domain=domain,
                inputs=[tensor, domain.context, domain.tiling, torch.ones(1)],
                input_names=["source", "context", "tiling", "count"],
                outputs=[("gathered", expected, torch.float32), ("status", (4,), torch.int32)],
                workspace=(1,), service=domain.owner,
            )
            provider = NS(prepare_all_gather=Mock(return_value=kernel))
            capture = Mock()
            with (patch("torch.distributed.is_initialized", return_value=True),
                  patch("torch.distributed.get_world_size", return_value=2),
                  patch("torch.distributed.distributed_c10d._resolve_process_group", return_value=group) as resolve,
                  patch.object(NativeCollectives, "create", return_value=provider),
                  patch.object(collectives, "native_kernel_bundle") as bundle,
                  patch.object(collectives.OpNode, "from_capture"),
                  patch.object(collectives.torch, "empty", side_effect=lambda shape, dtype, device: empty(shape, dtype=dtype))):
                result = collectives.HcclAllGather.capture_torch(capture, function, (tensor, 2, "subgroup"), {})
            self.assertEqual(result.shape, expected)
            self.assertNotIn("fixed_vector_lanes", bundle.call_args.args[1]["kernel"])
            resolve.assert_called_once_with("subgroup")
            self.assertIs(provider.prepare_all_gather.call_args.args[1], group)
            self.assertEqual(bundle.call_args.args[1]["tile_plan"]["outputs"][0]["shape"], expected)
            self.assertIs(capture.record_collective.call_args.args[1], group)
            self.assertIs(capture.record_collective.call_args.args[2], domain)

    def _make_provider(self, query_mode_value, root):
        provider = object.__new__(NativeCollectives)
        provider.world = 8
        provider._graph_owners = set()
        provider.device = 0
        provider._root = root
        provider.domains = {}
        provider._aiv_group = None
        provider._aiv_parameters = {}
        provider.aiv_allreduce = None

        def query_mode(_comm, out_mode):
            out_mode._obj.value = query_mode_value
            return 0

        def prepare_allreduce(_comm, _count, _bf16, _blocks, algorithm, out_ctx, out_size):
            algorithm.value = b"AivAllReduceSoleMeshTwoShot"
            out_ctx._obj.value = 0x1000
            out_size._obj.value = 16
            return 0

        provider._library = NS(
            mk_sdk_hccl_query_mode=Mock(side_effect=query_mode),
            mk_sdk_prepare_allreduce=Mock(side_effect=prepare_allreduce),
            aclrtMemcpy=Mock(return_value=0),
            aclrtFree=Mock(return_value=0),
        )
        return provider

    def test_select_ccu_buffer_mib_tiers(self):
        mib = collectives_provider._MIB
        cases = (
            (1, 32),
            (32 * mib, 32),
            (32 * mib + 1, 64),
            (64 * mib, 64),
            (64 * mib + 1, 128),
            (128 * mib, 128),
            (128 * mib + 1, 200),
            (200 * mib, 200),
            (200 * mib + 1, 256),
            (256 * mib, 256),
        )
        for transfer_bytes, expected_mib in cases:
            with self.subTest(transfer_bytes=transfer_bytes):
                self.assertEqual(collectives_provider._select_ccu_buffer_mib(transfer_bytes), expected_mib)
        with self.assertRaises(NotImplementedError):
            collectives_provider._select_ccu_buffer_mib(256 * mib + 1)

    def test_all_gather_sizes_domain_by_tier_and_rejects_oversized_followup(self):
        group = object()
        provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, Path("."))
        provider._eligible = Mock(return_value=True)
        provider._new_group = Mock(return_value=group)
        elems_8m = (8 << 20) // (8 * 2)
        small = NS(dtype=torch.bfloat16, shape=(elems_8m,), device="cpu",
                   element_size=lambda: 2, numel=lambda: elems_8m)
        elems_32m = (32 << 20) // (8 * 2)
        fit = NS(dtype=torch.bfloat16, shape=(elems_32m,), device="cpu",
                 element_size=lambda: 2, numel=lambda: elems_32m)
        over = NS(dtype=torch.bfloat16, shape=(elems_32m + 1,), device="cpu",
                  element_size=lambda: 2, numel=lambda: elems_32m + 1)

        def fake_domain(_lib, _bin, _grp, _dtype, _dev, buffer_mib=32):
            return NS(entry="gather", artifact=Path("gather.bin"), facts={},
                      context=torch.zeros(1), tiling=torch.zeros(1), owner=object(),
                      counts={}, buffer_mib=buffer_mib)

        with patch.object(collectives_provider, "_Domain", side_effect=fake_domain):
            first = provider.prepare_all_gather(small, group)
            second = provider.prepare_all_gather(fit, group)
            self.assertIs(second.domain, first.domain)
            provider._new_group.assert_called_once_with(
                group, collectives_provider._CCU_SCHED_EXPANSION, 32
            )
            upgraded = provider.prepare_all_gather(over, group)
            self.assertEqual(upgraded.domain.buffer_mib, 64)
            self.assertEqual(provider._new_group.call_count, 2)
            provider._new_group.assert_called_with(
                group, collectives_provider._CCU_SCHED_EXPANSION, 64
            )
            too_big = NS(
                dtype=torch.bfloat16,
                shape=((256 << 20) // (8 * 2) + 1,),
                device="cpu",
                element_size=lambda: 2,
                numel=lambda: (256 << 20) // (8 * 2) + 1,
            )
            with self.assertRaises(NotImplementedError):
                provider.prepare_all_gather(too_big, group)

    def test_all_gather_large_first_call_picks_higher_tier(self):
        group = object()
        provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, Path("."))
        provider._eligible = Mock(return_value=True)
        provider._new_group = Mock(return_value=group)
        elems = (56 << 20) // (8 * 2)
        source = NS(dtype=torch.bfloat16, shape=(elems,), device="cpu",
                    element_size=lambda: 2, numel=lambda: elems)

        def fake_domain(_lib, _bin, _grp, _dtype, _dev, buffer_mib=32):
            return NS(entry="gather", artifact=Path("gather.bin"), facts={},
                      context=torch.zeros(1), tiling=torch.zeros(1), owner=object(),
                      counts={}, buffer_mib=buffer_mib)

        with patch.object(collectives_provider, "_Domain", side_effect=fake_domain):
            kernel = provider.prepare_all_gather(source, group)
        self.assertEqual(kernel.domain.buffer_mib, 64)
        provider._new_group.assert_called_once_with(
            group, collectives_provider._CCU_SCHED_EXPANSION, 64
        )

    def test_agree_domain_tier_coordinates_ranks_and_aborts_on_asymmetric_reject(self):
        class _FakeGroup:
            pass

        group = _FakeGroup()
        provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, Path("."))
        provider._reference_group = lambda: group

        with (
            patch.object(collectives_provider.dist, "is_initialized", return_value=True),
            patch.object(collectives_provider.dist, "ProcessGroup", _FakeGroup),
        ):
            def agree_max(tensor, op, group):
                self.assertEqual(op, collectives_provider.dist.ReduceOp.MIN)
                # Simulate another rank requesting 64 MiB while local only needs 32 MiB.
                tensor[1] = -64

            with patch.object(collectives_provider.dist, "all_reduce", side_effect=agree_max):
                tier = provider._agree_domain_tier(
                    group, torch.bfloat16, True, 8 << 20, "cpu",
                )
            self.assertEqual(tier, 64)

            def another_rank_ineligible(tensor, op, group):
                tensor[0] = 0

            with (
                patch.object(collectives_provider.dist, "all_reduce", side_effect=another_rank_ineligible),
                self.assertRaises(NotImplementedError),
            ):
                provider._agree_domain_tier(group, torch.bfloat16, True, 8 << 20, "cpu")

    def test_prepare_all_reduce_queries_dedicated_aiv_group(self):
        group = object()
        aiv_group = Mock()
        aiv_group._get_backend.return_value.get_hccl_comm.return_value = 0x2000
        source = NS(dtype=torch.bfloat16, shape=(1, 6144), device=NS(type="npu", index=0),
                    numel=lambda: 6144, element_size=lambda: 2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / "allreduce_twoshot_bfloat16.bin"
            artifact.write_bytes(b"bin")
            provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, root)
            provider._eligible = Mock(return_value=True)
            provider._new_group = Mock(return_value=aiv_group)
            empty = torch.empty
            fake_npu = NS(device=lambda _dev: nullcontext())
            with (patch.object(collectives_provider, "_vector_core_count", return_value=64),
                  patch.object(collectives_provider, "child_vector_resources", return_value={"regs": 1}),
                  patch.object(collectives_provider.torch, "npu", fake_npu, create=True),
                  patch.object(collectives_provider.torch, "empty",
                               side_effect=lambda shape, dtype, device: empty(shape, dtype=dtype))):
                kernel = provider.prepare_all_reduce(source, group)
        self.assertTrue(provider.aiv_allreduce)
        self.assertIs(kernel.domain, aiv_group)
        self.assertEqual(kernel.entry, "mk_sdk_allreduce_twoshot_bfloat16")
        self.assertEqual(kernel.blocks, 64)
        self.assertEqual(kernel.artifact, artifact)
        self.assertEqual(kernel.resources, {"regs": 1})
        self.assertEqual(kernel.inputs[0].numel(), 16)
        self.assertTrue(kernel.sync_all)
        provider._new_group.assert_called_once_with(group, collectives_provider._AIV_EXPANSION, 32)
        provider._library.mk_sdk_hccl_query_mode.assert_called_once()

    def test_prepare_all_reduce_disables_and_destroys_non_aiv_group(self):
        group = object()
        aiv_group = Mock()
        aiv_group._get_backend.return_value.get_hccl_comm.return_value = 0x2000
        source = NS(dtype=torch.bfloat16, shape=(1, 6144), device=NS(type="npu", index=0),
                    numel=lambda: 6144, element_size=lambda: 2)
        with tempfile.TemporaryDirectory() as tmp:
            provider = self._make_provider(0, Path(tmp))
            provider._eligible = Mock(return_value=True)
            provider._new_group = Mock(return_value=aiv_group)
            fake_npu = NS(device=lambda _dev: nullcontext())
            with (patch.object(collectives_provider, "_vector_core_count", return_value=64),
                  patch.object(collectives_provider.torch, "npu", fake_npu, create=True),
                  patch.object(collectives_provider.dist, "destroy_process_group") as destroy):
                with self.assertRaises(NotImplementedError):
                    provider.prepare_all_reduce(source, group)
                with self.assertRaises(NotImplementedError):
                    provider.prepare_all_reduce(source, group)
        self.assertFalse(provider.aiv_allreduce)
        self.assertIsNone(provider._aiv_group)
        provider._new_group.assert_called_once()
        destroy.assert_called_once_with(aiv_group)

    def test_prepare_all_reduce_uses_p2p_for_small_bf16_and_falls_back_when_large(self):
        group = object()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p2p_bin = root / "p2p_allreduce_bfloat16.bin"
            p2p_bin.write_bytes(b"p2p")
            provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, root)
            provider._eligible = Mock(return_value=True)
            provider._p2p_domain = object()
            provider._p2p_metas = {}
            provider._p2p_state = {
                "rank": 0,
                "local_ptr": None,
                "peer_ptrs": [0x1000 + i * 0x100 for i in range(8)],
                "imported_keys": [],
                "artifact": p2p_bin,
                "entry": "mk_p2p_allreduce_bfloat16",
                "resources": {"regs": 2},
            }
            small = NS(dtype=torch.bfloat16, shape=(8, 6144), device=torch.device("cpu"),
                       numel=lambda: 49152, element_size=lambda: 2)
            with patch.object(collectives_provider, "_vector_core_count", return_value=64):
                kernel = provider.prepare_all_reduce(small, group)
            self.assertEqual(kernel.entry, "mk_p2p_allreduce_bfloat16")
            self.assertEqual(kernel.artifact, p2p_bin)
            self.assertEqual(kernel.input_names, ["meta", "source"])
            self.assertIs(kernel.domain, provider._p2p_domain)
            self.assertFalse(kernel.sync_all)

            self.assertFalse(kernel.fixed_vector_lanes)
            with patch.object(collectives_provider, "_vector_core_count", return_value=64):
                with collectives_provider.use_prepared_collectives(p2p_fixed_lanes=True):
                    peer = provider.prepare_all_reduce(small, group)
                    self.assertTrue(peer.fixed_vector_lanes)
                    self.assertFalse(peer.sync_all)
                    with collectives_provider.use_prepared_collectives():
                        self.assertFalse(provider.prepare_all_reduce(small, group).fixed_vector_lanes)
                    self.assertTrue(provider.prepare_all_reduce(small, group).fixed_vector_lanes)
                self.assertFalse(provider.prepare_all_reduce(small, group).fixed_vector_lanes)

            # Oversized (>768 KB) skips P2P and falls back to SDK path.
            provider.aiv_allreduce = False
            large = NS(dtype=torch.bfloat16, shape=(128, 6144), device=torch.device("cpu"),
                       numel=lambda: 128 * 6144, element_size=lambda: 2)
            with patch.object(collectives_provider, "_vector_core_count", return_value=64):
                with self.assertRaises(NotImplementedError):
                    provider.prepare_all_reduce(large, group)

    def test_ensure_p2p_falls_back_uniformly_when_peer_fails_and_cleans_up(self):
        import ctypes

        group = object()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "p2p_allreduce_bfloat16.bin").write_bytes(b"p2p")
            provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, root)
            provider._p2p_state = None
            provider._p2p_domain = object()
            provider._p2p_metas = {}

            def fake_malloc(_size, out_ptr):
                out_ptr._obj.value = 0x5000
                return 0

            def fake_export(_ptr, _size, key_buf, _cap):
                key_buf.value = b"key0"
                return 0

            def fake_tgid(out_bare):
                out_bare._obj.value = 1234
                return 0

            provider._library.mk_p2p_malloc = Mock(side_effect=fake_malloc)
            provider._library.mk_p2p_memset = Mock(return_value=0)
            provider._library.mk_p2p_export = Mock(side_effect=fake_export)
            provider._library.mk_p2p_get_bare_tgid = Mock(side_effect=fake_tgid)
            provider._library.mk_p2p_free = Mock(return_value=0)
            provider._library.mk_p2p_close = Mock(return_value=0)

            def gather_with_peer_failure(out_list, local_item, group=None):
                out_list[0] = local_item
                out_list[1] = None  # peer rank failed init

            fake_npu = NS(device=lambda _dev: nullcontext())
            with (
                patch.object(collectives_provider, "child_vector_resources", return_value={"regs": 2}),
                patch.object(collectives_provider.dist, "get_rank", return_value=0),
                patch.object(collectives_provider.dist, "all_gather_object", side_effect=gather_with_peer_failure),
                patch.object(collectives_provider.torch, "npu", fake_npu, create=True),
            ):
                result = provider._ensure_p2p(group)

            self.assertIsNone(result)
            self.assertFalse(provider._p2p_state)
            provider._library.mk_p2p_free.assert_called_once()

    def test_ensure_p2p_falls_back_when_resource_metadata_fails(self):
        group = object()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "p2p_allreduce_bfloat16.bin").write_bytes(b"p2p")
            provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, root)
            provider._p2p_state = None
            provider._p2p_domain = object()
            provider._p2p_metas = {}
            provider._library.mk_p2p_malloc = Mock(return_value=0)
            provider._library.mk_p2p_free = Mock(return_value=0)
            provider._library.mk_p2p_close = Mock(return_value=0)

            def gather_self(out_list, local_item, group=None):
                for i in range(len(out_list)):
                    out_list[i] = local_item

            fake_npu = NS(device=lambda _dev: nullcontext())
            with (
                patch.object(collectives_provider, "child_vector_resources", side_effect=RuntimeError("bad elf")),
                patch.object(collectives_provider.dist, "get_rank", return_value=0),
                patch.object(collectives_provider.dist, "all_gather_object", side_effect=gather_self),
                patch.object(collectives_provider.torch, "npu", fake_npu, create=True),
            ):
                result = provider._ensure_p2p(group)

            self.assertIsNone(result)
            self.assertFalse(provider._p2p_state)
            provider._library.mk_p2p_malloc.assert_not_called()

    def test_close_cleans_up_p2p_handles(self):
        import ctypes

        provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, Path("."))
        provider._library.mk_p2p_free = Mock(return_value=0)
        provider._library.mk_p2p_close = Mock(return_value=0)
        provider._p2p_metas = {"k": "v"}
        local_ptr = ctypes.c_void_p(0x5000)
        provider._p2p_state = {
            "rank": 0,
            "local_ptr": local_ptr,
            "peer_ptrs": [0x5000],
            "imported_keys": [b"peer1", b"peer2"],
            "artifact": Path("p2p.bin"),
            "entry": "mk_p2p_allreduce_bfloat16",
            "resources": {},
        }
        provider.close()
        self.assertFalse(provider._p2p_state)
        self.assertEqual(provider._p2p_metas, {})
        self.assertEqual(provider._library.mk_p2p_close.call_count, 2)
        provider._library.mk_p2p_free.assert_called_once_with(local_ptr)

    def test_prepare_all_reduce_caps_p2p_blocks_and_guards_ub_and_epoch_lockstep(self):
        group = object()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p2p_bin = root / "p2p_allreduce_bfloat16.bin"
            p2p_bin.write_bytes(b"p2p")
            provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, root)
            provider._eligible = Mock(return_value=True)
            provider._p2p_domain = object()
            provider._p2p_metas = {}
            provider.aiv_allreduce = False
            provider._p2p_state = {
                "rank": 0,
                "local_ptr": None,
                "peer_ptrs": [0x1000 + i * 0x100 for i in range(8)],
                "imported_keys": [],
                "artifact": p2p_bin,
                "entry": "mk_p2p_allreduce_bfloat16",
                "resources": {"regs": 2},
            }
            # 72-AIV chip must cap P2P launch blocks at 64 to avoid flag-slot aliasing.
            normal = NS(dtype=torch.bfloat16, shape=(8, 6144), device=torch.device("cpu"),
                        numel=lambda: 8 * 6144, element_size=lambda: 2)
            with patch.object(collectives_provider, "_vector_core_count", return_value=72):
                kernel = provider.prepare_all_reduce(normal, group)
            self.assertEqual(kernel.blocks, 64)
            self.assertEqual(int(kernel.inputs[0][10].item()), 64)

            # 54-AIV chip with BS16+MTP5 (96*6144 BF16) exceeds 248 KiB UB -> falls back.
            bs16_mtp5 = NS(dtype=torch.bfloat16, shape=(96, 6144), device=torch.device("cpu"),
                           numel=lambda: 96 * 6144, element_size=lambda: 2)
            with patch.object(collectives_provider, "_vector_core_count", return_value=54):
                with self.assertRaises(NotImplementedError):
                    provider.prepare_all_reduce(bs16_mtp5, group)

            # Tiny message (< p2p_blocks * 16) declines P2P so epochs stay lockstep.
            tiny = NS(dtype=torch.bfloat16, shape=(1, 256), device=torch.device("cpu"),
                      numel=lambda: 256, element_size=lambda: 2)
            with patch.object(collectives_provider, "_vector_core_count", return_value=64):
                with self.assertRaises(NotImplementedError):
                    provider.prepare_all_reduce(tiny, group)

    def test_oneshot_ub_budget_uses_largest_chunk_and_world(self):
        provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, Path("."))
        provider._eligible, provider.aiv_allreduce = Mock(return_value=True), False
        provider._p2p_domain, provider._p2p_metas = object(), {}
        provider._ensure_p2p, provider._p2p_kernel = Mock(return_value={}), Mock(return_value="oneshot")
        for blocks, kib, world, fits in ((32, 1280, 8, False), (8, 192, 8, False), (64, 1280, 8, True), (8, 192, 4, True)):
            with (
                self.subTest(blocks=blocks, kib=kib, world=world),
                patch.object(collectives_provider, "_vector_core_count", return_value=blocks),
                collectives_provider.override_p2p_max_bytes(1280 * 1024),
            ):
                provider.world = world
                provider._ensure_p2p.reset_mock()
                source = torch.empty(kib * 512, dtype=torch.bfloat16)
                if fits:
                    self.assertEqual(provider.prepare_all_reduce(source, object()), "oneshot")
                    provider._ensure_p2p.assert_called_once()
                else:
                    with self.assertRaises(NotImplementedError):
                        provider.prepare_all_reduce(source, object())
                    provider._ensure_p2p.assert_not_called()

    def test_shared_graph_owners_wait_for_all_ranks_before_close(self):
        for peer in (None, (False, True, True), (True, True, False)):
            provider = self._make_provider(1, Path("."))
            group = object()
            provider._reference_group = lambda: group
            provider._p2p_state, provider._p2p_twoshot_state = {}, {}
            first, last = (collectives_provider.P2PGraphOwner() for _ in range(2))
            for owner in (first, first, last):
                with owner.capture():
                    provider._retain_graph_owner()
            self.assertEqual(len(provider._graph_owners), 2)
            events = []

            def gather(out, status, group):
                events.append("agree")
                out[:] = [status] * len(out)
                out[-1] = peer or status

            npu = NS(device=lambda _: nullcontext(), synchronize=lambda: events.append("sync"))
            with (
                self.subTest(peer=peer), patch.object(torch, "npu", npu, create=True),
                patch.object(collectives_provider.dist, "is_initialized", return_value=True),
                patch.object(collectives_provider.dist, "all_gather_object", side_effect=gather),
                patch.object(provider, "close_p2p_channels", side_effect=lambda group: events.append("close")) as close,
            ):
                first.release()
                first.release()
                close.assert_not_called()
                last.release()
                last.release()
                self.assertEqual(events, ["agree", "sync", "agree"] + (["close"] if peer is None else []))
                if peer is None:
                    close.assert_called_once_with(group)

    def test_failed_synchronization_votes_against_release(self):
        provider = self._make_provider(1, Path("."))
        group = object()
        provider._reference_group = lambda: group
        provider._p2p_state, provider._p2p_twoshot_state = {}, {}
        owner = collectives_provider.P2PGraphOwner()
        with owner.capture():
            provider._retain_graph_owner()
        npu = NS(device=lambda _: nullcontext(), synchronize=Mock(side_effect=RuntimeError("sync")))
        with (
            patch.object(torch, "npu", npu, create=True),
            patch.object(collectives_provider.dist, "is_initialized", return_value=True),
            patch.object(collectives_provider.dist, "all_gather_object") as gather,
            patch.object(provider, "close_p2p_channels") as close,
            self.assertLogs(collectives_provider.logger, level="ERROR"),
        ):
            owner.release()
            self.assertEqual(gather.call_args.args[1], (False, True, True))
            close.assert_not_called()

    def test_backend_releases_only_after_strategy_and_native_cleanup(self):
        from importlib import import_module

        class Parent:
            def __init__(self, runner):
                self._decode_runner = runner

            def cleanup(self):
                events.append("native")

        events = []
        modules = {
            "sglang.srt.runtime_context": NS(get_parallel=Mock()),
            "sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend": NS(NPUCudaGraphBackend=Parent),
            "sglang.srt.model_executor.forward_context": NS(ForwardContext=NS, forward_context=nullcontext, get_forward_context=Mock()),
            "sgl_npu_mega.operators.collectives.provider": collectives_provider,
        }
        provider = self._make_provider(1, Path("."))
        provider.release_graph_owner = Mock(side_effect=lambda owner: events.append("release"))
        strategy = NS(capture_one=lambda *args: provider._retain_graph_owner(), cleanup=lambda backend: events.append("sessions"))
        with patch.dict(sys.modules, modules), patch.dict(vars(import_module("sgl_npu_mega.integration"))):
            sys.modules.pop("sgl_npu_mega.integration.graph_backend", None)
            backend_type = import_module("sgl_npu_mega.integration.graph_backend").MegaGraphBackend
            backend = backend_type(NS(), NS(role="target"), strategy=strategy)
            backend.capture_one(1, None)
            backend.capture_one(2, None)
            backend.cleanup()
        self.assertEqual(events, ["sessions", "native", "release"])

    def test_inactive_group_retains_peer_mappings(self):
        provider = self._make_provider(1, Path("."))
        provider._reference_group = lambda: None
        owner = collectives_provider.P2PGraphOwner()
        with owner.capture():
            provider._retain_graph_owner()
        with patch.object(provider, "close_p2p_channels") as close:
            owner.release()
            close.assert_not_called()

    def test_p2p_release_exception_keeps_handles_and_continues(self):
        provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, Path("."))
        first, second = {"imported_keys": [b"one"]}, {"imported_keys": [b"two"]}
        provider._p2p_state, provider._p2p_twoshot_state = first, second
        provider._p2p_metas, provider._p2p_twoshot_metas = {1: 1}, {2: 2}
        group = object()
        with patch.object(provider, "_release_p2p_channel", side_effect=[KeyError("failure"), True]) as release:
            with self.assertLogs(collectives_provider.logger, level="ERROR") as logs:
                provider.close_p2p_channels(group)
            provider.close_p2p_channels(group)
        self.assertEqual([c.args[0] for c in release.call_args_list], [first, second])
        self.assertIs(provider._p2p_state, False)
        self.assertIsNone(provider._p2p_twoshot_state)
        self.assertEqual(provider._leaked_p2p_channels, [("_p2p_state", first)])
        self.assertFalse(provider._p2p_metas or provider._p2p_twoshot_metas)
        self.assertTrue(all(record.getMessage().startswith("[sgl_npu_mega] ") for record in logs.records))

    def test_p2p_native_exceptions_preserve_tp_votes_and_live_handles(self):
        import ctypes

        for failure in ("close", "free"):
            provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, Path("."))
            state = {"imported_keys": [b"one", b"two"], "local_ptr": ctypes.c_void_p(0x5000)}
            provider._p2p_state = state
            lib = provider._library
            lib.mk_p2p_close = Mock(side_effect=[OSError("close") if failure == "close" else 0, 0])
            lib.mk_p2p_free = Mock(side_effect=OSError("free"))
            votes = []

            def gather(out, value, group=None):
                votes.append(value)
                out[:] = [value] * len(out)

            with (
                self.subTest(failure=failure),
                patch.object(torch, "npu", NS(device=lambda _: nullcontext()), create=True),
                patch.object(collectives_provider.dist, "is_initialized", return_value=True),
                patch.object(collectives_provider.dist, "all_gather_object", side_effect=gather),
                self.assertLogs(collectives_provider.logger, level="ERROR"),
            ):
                provider.close_p2p_channels(object())
            self.assertEqual(votes, [failure == "free", False])
            self.assertEqual(lib.mk_p2p_free.call_count, int(failure == "free"))
            self.assertEqual(state["imported_keys"], [b"one"] if failure == "close" else [])
            self.assertEqual(state["local_ptr"].value, 0x5000)
            self.assertEqual(provider._leaked_p2p_channels, [("_p2p_state", state)])
            self.assertIs(provider._p2p_state, False)

    def test_disjoint_p2p_twoshot_policy_alignment_and_rollback(self):
        import ctypes

        group = object()
        mk_msg = lambda r, c=4096: NS(dtype=torch.bfloat16, shape=(r, c), device=torch.device("cpu"), numel=lambda: r * c, element_size=lambda: 2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b1, b2 = root / "p2p_allreduce_bfloat16.bin", root / "isolated" / "p2p_allreduce_push_twoshot_bfloat16.bin"
            b2.parent.mkdir(parents=True)
            b1.write_bytes(b"1"); b2.write_bytes(b"2")
            provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, root)
            provider._eligible, provider.aiv_allreduce = Mock(return_value=True), False
            provider._p2p_domain, provider._p2p_metas = object(), {}
            provider._p2p_twoshot_domain, provider._p2p_twoshot_metas = object(), {}
            provider._p2p_state = {"rank": 0, "local_ptr": None, "peer_ptrs": [0x1000 + i * 0x100 for i in range(8)], "imported_keys": [], "artifact": b1, "entry": "mk_p2p_allreduce_bfloat16", "resources": {"regs": 2}}
            provider._p2p_twoshot_state = {"rank": 0, "local_ptr": None, "peer_ptrs": [0x9000 + i * 0x100 for i in range(8)], "imported_keys": [], "artifact": b2, "entry": "mk_p2p_allreduce_push_twoshot_bfloat16", "resources": {"regs": 3}}
            m192, m384, m768 = mk_msg(24), mk_msg(48), mk_msg(96)
            with patch.object(collectives_provider, "_vector_core_count", return_value=64):
                self.assertEqual(provider.prepare_all_reduce(m768, group).entry, "mk_p2p_allreduce_bfloat16")
                with collectives_provider.override_p2p_max_bytes(192 * 1024, p2p_twoshot_max_bytes=2 * 1024 * 1024):
                    k1, k2 = provider.prepare_all_reduce(m192, group), provider.prepare_all_reduce(m768, group)
                    self.assertEqual((k1.entry, k2.entry, k2.fixed_vector_lanes, k2.sync_all), ("mk_p2p_allreduce_bfloat16", "mk_p2p_allreduce_push_twoshot_bfloat16", True, False))
                    self.assertEqual(provider.prepare_all_reduce(m384, group).entry, "mk_p2p_allreduce_push_twoshot_bfloat16")
                    self.assertIsNot(k2.domain, k1.domain)
                    for bad in (mk_msg(96, 4080), mk_msg(320)):
                        with self.assertRaises(NotImplementedError):
                            provider.prepare_all_reduce(bad, group)
                    # Unavailable OneShot must not spill <=192 KiB payloads into TwoShot.
                    saved, provider._p2p_state = provider._p2p_state, False
                    with self.assertRaises(NotImplementedError):
                        provider.prepare_all_reduce(m192, group)
                    provider._p2p_state = saved
            # Core-count-aware 32 KiB/core cap (32 cores => max 1 MiB) and TP4 1536 KiB stride.
            with patch.object(collectives_provider, "_vector_core_count", return_value=32), collectives_provider.override_p2p_max_bytes(512 * 1024, p2p_twoshot_max_bytes=2 * 1024 * 1024):
                with self.assertRaises(NotImplementedError):
                    provider.prepare_all_reduce(mk_msg(256), group)
                self.assertEqual(provider.prepare_all_reduce(mk_msg(128), group).entry, "mk_p2p_allreduce_push_twoshot_bfloat16")
            provider.world = 4
            with patch.object(collectives_provider, "_vector_core_count", return_value=64), collectives_provider.override_p2p_max_bytes(512 * 1024, p2p_twoshot_max_bytes=2 * 1024 * 1024):
                self.assertEqual(provider.prepare_all_reduce(mk_msg(192), group).entry, "mk_p2p_allreduce_push_twoshot_bfloat16")

            # No per-model limit may leak into the default path.
            with patch.object(collectives_provider, "_vector_core_count", return_value=64):
                self.assertEqual(collectives_provider.current_p2p_policy(), (None, 0, False))
                self.assertEqual(provider.prepare_all_reduce(m768, group).entry, "mk_p2p_allreduce_bfloat16")

            # OneShot must reject devices with >64 AIV cores (72-AIV flag slot aliasing guard).
            with (patch.object(collectives_provider, "_vector_core_count", return_value=72),
                  collectives_provider.override_p2p_max_bytes(192 * 1024)):
                with self.assertRaises(NotImplementedError):
                    provider.prepare_all_reduce(m192, group)

            # Phase-3 import failure coordinates close -> all_gather(close_ok) -> free; close_p2p_channels is idempotent.
            events, idx = [], [0]
            provider.world, provider._p2p_twoshot_state = 2, None
            provider._library.mk_p2p_malloc = Mock(side_effect=lambda sz, out: (setattr(out._obj, "value", 0x5000), 0)[1])
            provider._library.mk_p2p_memset = provider._library.mk_p2p_set_import_pids = provider._library.mk_p2p_enable_peer = Mock(return_value=0)
            provider._library.mk_p2p_export = Mock(side_effect=lambda p, s, b, n: (setattr(b, "value", b"key0"), 0)[1])
            provider._library.mk_p2p_get_bare_tgid = Mock(side_effect=lambda out: (setattr(out._obj, "value", 1234), 0)[1])
            provider._library.mk_p2p_import = Mock(side_effect=lambda k, out: (setattr(out._obj, "value", 0x6000), 0)[1])
            provider._library.mk_p2p_close = Mock(side_effect=lambda k: (events.append("close"), 0)[1])
            provider._library.mk_p2p_free = Mock(side_effect=lambda p: (events.append("free"), 0)[1])
            def fake_ag(out, obj, group=None):
                i = idx[0]; idx[0] += 1
                if i == 0:
                    out[0], out[1] = obj, (True, 1235, 1, b"key1")
                elif i == 1:
                    out[0], out[1] = obj, True
                elif i == 2:
                    out[0], out[1] = obj, False
                else:
                    events.append("ag_close")
                    out[0], out[1] = obj, True
            fake_npu = NS(device=lambda _d: nullcontext())
            with (
                patch.object(collectives_provider, "build_p2p_twoshot", return_value=b2),
                patch.object(collectives_provider, "_toolkit", return_value=root),
                patch.object(collectives_provider, "child_vector_resources", return_value={"aiv_type": 1}),
                patch.object(collectives_provider.torch, "npu", fake_npu, create=True),
                patch.object(collectives_provider.dist, "get_rank", return_value=0),
                patch.object(collectives_provider.dist, "all_gather_object", side_effect=fake_ag),
            ):
                self.assertIsNone(provider._ensure_p2p_twoshot(group))
                self.assertTrue(provider._p2p_twoshot_state is False and events == ["close", "ag_close", "free"])
                for failure in ("close", "free"):
                    idx[0], provider._p2p_twoshot_state = 0, None
                    with (
                        patch.object(provider._library, "mk_p2p_" + failure, side_effect=OSError(failure)),
                        self.assertLogs(collectives_provider.logger, level="ERROR"),
                    ):
                        self.assertIsNone(provider._ensure_p2p_twoshot(group))
                    self.assertIs(provider._p2p_twoshot_state, False)
                    self.assertEqual(idx[0], 4)
                    attr, leaked = provider._leaked_p2p_channels[-1]
                    self.assertEqual(attr, "_p2p_twoshot_state")
                    self.assertEqual(leaked["imported_keys"], [b"key1"] if failure == "close" else [])
                    self.assertEqual(leaked["local_ptr"].value, 0x5000)
            events.clear()
            provider._p2p_state = None
            provider._p2p_twoshot_state = {"local_ptr": ctypes.c_void_p(0x7000), "imported_keys": [b"peer1"]}
            def fake_release_ag(out, obj, group=None):
                events.append("ag")
                out[0], out[1] = obj, True
            with (
                patch.object(collectives_provider.torch, "npu", fake_npu, create=True),
                patch.object(collectives_provider.dist, "is_initialized", return_value=True),
                patch.object(collectives_provider.dist, "all_gather_object", side_effect=fake_release_ag),
            ):
                provider.close_p2p_channels(group); provider.close_p2p_channels(group)
            self.assertTrue(provider._p2p_twoshot_state is None and events == ["close", "ag", "free", "ag"])

            # Close failure on any rank must skip mk_p2p_free, mark channel permanently unusable (False), and record leak.
            events.clear()
            provider._leaked_p2p_channels = []
            provider._p2p_twoshot_state = {"local_ptr": ctypes.c_void_p(0x8000), "imported_keys": [b"peer1"]}
            provider._library.mk_p2p_close = Mock(side_effect=lambda k: (events.append("close"), 0)[1])
            def fake_peer_close_fail(out, obj, group=None):
                events.append("ag")
                out[0], out[1] = obj, False
            with (
                patch.object(collectives_provider.torch, "npu", fake_npu, create=True),
                patch.object(collectives_provider.dist, "is_initialized", return_value=True),
                patch.object(collectives_provider.dist, "all_gather_object", side_effect=fake_peer_close_fail),
            ):
                provider.close_p2p_channels(group)
            self.assertIs(provider._p2p_twoshot_state, False)
            self.assertEqual(events, ["close", "ag", "ag"])
            self.assertEqual(len(provider._leaked_p2p_channels), 1)
            self.assertEqual(provider._leaked_p2p_channels[0][1]["local_ptr"].value, 0x8000)

    def test_use_prepared_collectives_blocks_rank_local_initialization(self):
        group = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, Path(tmp))
            provider._eligible, provider._new_group, provider._p2p_state = Mock(return_value=True), Mock(), None
            src = NS(dtype=torch.bfloat16, shape=(64, 6144), device=NS(type="npu", index=0), numel=lambda: 64 * 6144, element_size=lambda: 2)
            with patch.object(collectives_provider, "_vector_core_count", return_value=64), patch.object(collectives_provider.torch, "npu", NS(device=lambda _d: nullcontext(), current_device=lambda: 0), create=True), collectives_provider.use_prepared_collectives():
                self.assertIsNone(NativeCollectives.create(group))
                with self.assertRaises(NotImplementedError):
                    provider.prepare_all_reduce(src, group)
                with self.assertRaises(NotImplementedError):
                    provider.prepare_all_gather(src, group)
            provider._new_group.assert_not_called()


if __name__ == "__main__":
    unittest.main()
