# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Capture contracts use the actual group and Torch tensor geometry."""

import subprocess
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, call, patch

import torch

from tests.unit.fixtures import enter_context
from tests.unit.fixtures.graph_backend import collectives_module

collectives = collectives_module()
collectives_provider = collectives.provider
CollectiveKernel, NativeCollectives = collectives_provider.CollectiveKernel, collectives_provider.NativeCollectives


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

    def test_collective_creation_votes_before_hccl_warmup(self):
        group, agree, warmup = Mock(), Mock(return_value=False), Mock()
        with (
            patch.object(NativeCollectives, "supports_group", return_value=True),
            patch.object(torch, "npu", NS(current_device=lambda: 0), create=True),
            patch.multiple(torch, device=Mock(), zeros=Mock()),
            patch.multiple(collectives_provider, _toolkit=Mock(), _library=Mock(),
                           build_sdk_hccl=Mock(side_effect=[OSError("SDK missing"), Path(".")])),
            patch.multiple(torch.distributed, get_world_size=Mock(return_value=2), all_reduce=warmup),
        ):
            for error in (OSError, NotImplementedError):
                with self.subTest(error=error), self.assertRaises(error):
                    NativeCollectives.create(group, agree=agree)
            assert agree.call_args_list == [call("failed"), call("new")]
            warmup.assert_not_called()
            cached = NS(_aiv_group=None, domains={}, _p2p_state=None, _p2p_twoshot_state=None)
            with patch.object(collectives_provider, "_PROVIDERS", {group: {0: cached}}):
                assert NativeCollectives.create(group, agree=agree) is None
                agree.return_value = True
                assert NativeCollectives.create(group, agree=agree) is cached
                assert NativeCollectives.create(group) is cached

    def test_twoshot_cache_revalidates_dependencies_and_artifacts(self):
        build = collectives_provider.build_p2p_twoshot
        locks = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp).resolve()
            compiler = home / "tools/bisheng_compiler/bin"
            compiler.mkdir(parents=True)
            for tool in ("ccec", "ld.lld"):
                (compiler / tool).touch()
            header = home / "input.h"
            header.write_text("version 1")

            def compile_unit(command, **kwargs):
                if "-MF" in command:
                    path = Path(command[command.index("-MF") + 1])
                    dependency = header.as_posix().replace(" ", "\\ ")
                    path.write_text(f"mk_sdk: {dependency}")
                if "-o" in command:
                    Path(command[-1]).write_bytes(b"compiled")

            with (patch.dict(build.__globals__, fcntl=locks, _lockfree_cache=lambda: False),
                  patch.object(subprocess, "run", side_effect=compile_unit) as invoke):
                binary = build(tmp, tmp)
                assert binary.parent.parent == home / "native_hccl_twoshot"
                assert build(tmp, tmp) == binary and invoke.call_count == 4
                binary.write_bytes(b"corrupt")
                assert build(tmp, tmp).read_bytes() == b"compiled" and invoke.call_count == 7
                header.write_text("version 2")
                assert build(tmp, tmp) != binary and invoke.call_count == 10
                locks.flock.side_effect = lambda *_: header.write_text("version 3")
                with self.assertRaisesRegex(RuntimeError, "TwoShot compilation dependencies changed while waiting"):
                    build(tmp, tmp)
                assert not (home / "native_hccl").exists()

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
                # The builder reports the resolved cache path, which differs
                # from the globbed one wherever the temporary root is a symlink.
                self.assertIn(
                    f"SDK build log: {diagnostic.resolve()}", caught.exception.__notes__[0]
                )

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

    def test_tier_vote_uses_host_control_group_without_device_allocation(self):
        dist = collectives_provider.dist
        world, cpu = NS(), NS()
        provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, Path("."))
        provider._reference_group = lambda: world
        with (patch.object(dist, "is_initialized", return_value=True),
              patch.object(dist, "ProcessGroup", NS),
              patch.object(collectives_provider, "_control_group", return_value=cpu),
              patch.object(dist, "all_reduce") as reduce):
            tier = provider._agree_domain_tier(world, torch.bfloat16, True, 8 << 20, "meta")
        self.assertEqual(tier, 32)
        self.assertIs(reduce.call_args.kwargs["group"], cpu)
        self.assertEqual(reduce.call_args.args[0].device.type, "cpu")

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
                patch.object(collectives_provider.dist, "all_gather_object") as gather,
                patch.object(collectives_provider.torch, "npu", fake_npu, create=True),
            ):
                for exchange in (gather_with_peer_failure, RuntimeError("exchange failed")):
                    with self.subTest(exchange=exchange):
                        provider._p2p_state = None
                        provider._library.mk_p2p_free.reset_mock()
                        gather.side_effect = exchange
                        self.assertIsNone(provider._ensure_p2p(group))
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
        library = provider._library = Mock()
        library.mk_p2p_free.return_value = library.mk_p2p_close.return_value = 0
        for state_attr, metas_attr in (("_p2p_state", "_p2p_metas"), ("_p2p_twoshot_state", "_p2p_twoshot_metas")):
            with self.subTest(channel=state_attr):
                local_ptr = ctypes.c_void_p(0x5000)
                setattr(provider, state_attr, {"local_ptr": local_ptr, "imported_keys": [b"peer1", b"peer2"]})
                setattr(provider, metas_attr, {"k": "v"})
                library.reset_mock()

                provider.close()
                provider.close()

                self.assertIs(getattr(provider, state_attr), False)
                self.assertEqual(getattr(provider, metas_attr), {})
                self.assertEqual(library.mock_calls, [
                    call.mk_p2p_close(b"peer1"), call.mk_p2p_close(b"peer2"), call.mk_p2p_free(local_ptr),
                ])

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

    def _p2p_provider(self, root=Path(".")):
        provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, root)
        provider._eligible, provider.aiv_allreduce = Mock(return_value=True), False
        return provider

    def test_oneshot_ub_budget_uses_largest_chunk_and_world(self):
        provider = self._p2p_provider()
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

    def test_disjoint_p2p_twoshot_policy_alignment(self):
        root = Path(enter_context(self, tempfile.TemporaryDirectory()))
        provider, group = self._p2p_provider(root), object()
        cores = enter_context(self, patch.object(collectives_provider, "_vector_core_count", return_value=64))
        override = collectives_provider.override_p2p_max_bytes

        def channel(path, address, regs):
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"kernel")
            return dict(rank=0, local_ptr=None, peer_ptrs=[address + i * 256 for i in range(8)],
                        imported_keys=[], artifact=path, entry="mk_" + path.stem, resources={"regs": regs})

        def reduce(rows, width=4096):
            return provider.prepare_all_reduce(torch.empty(rows, width, dtype=torch.bfloat16), group)

        one, two = "mk_p2p_allreduce_bfloat16", "mk_p2p_allreduce_push_twoshot_bfloat16"
        provider._p2p_domain, provider._p2p_metas = object(), {}
        provider._p2p_twoshot_domain, provider._p2p_twoshot_metas = object(), {}
        provider._p2p_state = channel(root / "p2p_allreduce_bfloat16.bin", 0x1000, 2)
        provider._p2p_twoshot_state = channel(root / "isolated/p2p_allreduce_push_twoshot_bfloat16.bin", 0x9000, 3)
        self.assertEqual(reduce(96).entry, one)
        with override(192 << 10, p2p_twoshot_max_bytes=2 << 20):
            k1, k2 = reduce(24), reduce(96)
            self.assertEqual((k1.entry, reduce(48).entry, k2.entry), (one, two, two))
            self.assertEqual((k2.fixed_vector_lanes, k2.sync_all), (True, False))
            self.assertIsNot(k2.domain, k1.domain)
            for shape in ((96, 4080), (320, 4096)):
                with self.assertRaises(NotImplementedError):
                    reduce(*shape)
            with patch.object(provider, "_p2p_state", False), self.assertRaises(NotImplementedError):
                reduce(24)  # Unavailable OneShot cannot spill into TwoShot.
        with override(512 << 10, p2p_twoshot_max_bytes=2 << 20):
            cores.return_value = 32
            with self.assertRaises(NotImplementedError):
                reduce(256)  # 32 KiB per core caps this device at 1 MiB.
            self.assertEqual(reduce(128).entry, two)
            provider.world, cores.return_value = 4, 64
            self.assertEqual(reduce(192).entry, two)
        self.assertEqual(collectives_provider.current_p2p_policy(), (None, 0, False))
        self.assertEqual(reduce(96).entry, one)
        cores.return_value = 72
        with override(192 << 10), self.assertRaises(NotImplementedError):
            reduce(24)
        provider.aiv_allreduce = True
        with (
            override(192 << 10, p2p_twoshot_max_bytes=2 << 20),
            patch.object(torch, "npu", NS(device=lambda _: nullcontext()), create=True),
            patch.object(provider, "_ensure_p2p") as oneshot,
            patch.object(provider, "_ensure_p2p_twoshot") as twoshot,
        ):
            for rows in (24, 90):
                provider._aiv_parameters[torch.bfloat16, rows * 4096, 72, 72] = (None, "sdk", 72, None, None, None)
                with self.subTest(rows=rows), self.assertLogs(collectives_provider.logger, "DEBUG") as logs:
                    kernel = reduce(rows)
                    self.assertEqual((kernel.entry, kernel.blocks), ("sdk", 72))
                    self.assertIn("blocks=72 exceeds fixed lane limit=64", logs.output[0])
            oneshot.assert_not_called()
            twoshot.assert_not_called()

    def test_twoshot_import_rollback(self):
        root = Path(enter_context(self, tempfile.TemporaryDirectory()))
        artifact = root / "p2p_allreduce_push_twoshot_bfloat16.bin"
        artifact.write_bytes(b"kernel")
        provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, root)
        provider.world, provider._p2p_state = 2, None
        group, events, lib = object(), [], provider._library
        for name, value in (("malloc", 0x5000), ("get_bare_tgid", 1234), ("import", 0x6000)):
            def store(*args, value=value):
                args[-1]._obj.value = value
                return 0
            setattr(lib, f"mk_p2p_{name}", Mock(side_effect=store))
        for name in ("memset", "set_import_pids", "enable_peer"):
            setattr(lib, f"mk_p2p_{name}", Mock(return_value=0))
        lib.mk_p2p_export = Mock(side_effect=lambda p, s, b, n: setattr(b, "value", b"key0") or 0)
        for name in ("close", "free"):
            setattr(lib, f"mk_p2p_{name}", Mock(side_effect=lambda arg, name=name: events.append(name) or 0))

        in_device = False

        @contextmanager
        def device(_):
            nonlocal in_device
            in_device = True
            try:
                yield
            finally:
                in_device = False

        def gather(out, local, group=None):
            events.append("vote" if not in_device else "vote inside device context")
            peer = next(peers)
            if isinstance(peer, Exception):
                raise peer
            out[:] = [local, peer]

        with (
            patch.multiple(collectives_provider, build_p2p_twoshot=Mock(return_value=artifact),
                           _toolkit=Mock(return_value=root), child_vector_resources=Mock(return_value={"aiv_type": 1})),
            patch.object(torch, "npu", NS(device=device, is_initialized=lambda: True), create=True),
            patch.multiple(collectives_provider.dist, get_rank=Mock(return_value=0), all_gather_object=Mock(side_effect=gather)),
        ):
            failure = RuntimeError("exchange failed for key1")
            for stage, votes, tail in (
                (None, (False, True), ["vote", "free"]),
                ("import_exchange", (failure,), []),
                ("close_exchange", (False, failure), ["vote"]),
                ("close_exchange", (False, False), ["vote"]),
            ):
                peers = iter(((True, 1235, 1, b"key1"), True, *votes))
                events.clear()
                provider._p2p_twoshot_state = None
                capture = self.assertLogs(collectives_provider.logger, "INFO") if stage else nullcontext()
                with self.subTest(stage=stage), capture as logs:
                    assert provider._ensure_p2p_twoshot(group) is None
                    assert provider._p2p_twoshot_state is False
                    assert provider._ensure_p2p_twoshot(group) is None
                    assert events == ["vote"] * 3 + ["close"] + tail
                    if stage:
                        warning, = [record.getMessage() for record in logs.records if record.levelname == "WARNING"]
                        for field in (
                            "channel disabled", "retaining export", "rank=0", "device=0",
                            "channel=mk_p2p_allreduce_push_twoshot_bfloat16", "buffer_bytes=9437184",
                            f"stage={stage}", "imported_peers=1", "local_closed=True", "close_confirmed=False",
                        ):
                            self.assertIn(field, warning)
                        self.assertNotRegex(" ".join(logs.output), "key0|key1")

    def test_hccl_comm_handle_requires_integer(self):
        fake_group = Mock()
        device = NS(type="npu", index=0)
        fake_group._get_backend.return_value.get_hccl_comm.return_value = 0x1234
        self.assertEqual(collectives_provider._hccl_comm_handle(fake_group, device), 0x1234)
        fake_group._get_backend.return_value.get_hccl_comm.return_value = "not-an-int"
        with self.assertRaises(NotImplementedError):
            collectives_provider._hccl_comm_handle(fake_group, device)

    def test_aiv_probe_peer_failure_destroys_group_and_falls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            group = object()
            provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, root)
            provider.world = 2
            provider._reference_group = lambda: group
            provider._p2p_state = False
            provider._p2p_twoshot_state = False
            aiv_group = NS(
                _get_backend=lambda _dev: NS(get_hccl_comm=lambda _d: 0x1234)
            )
            provider._new_group = Mock(return_value=aiv_group)

            def fake_query(_comm, mode_ptr):
                mode_ptr._obj.value = collectives_provider._AIV_QUERY_MODE
                return 0

            provider._library.mk_sdk_hccl_query_mode = Mock(side_effect=fake_query)
            source = NS(
                dtype=torch.bfloat16,
                shape=(8, 6144),
                device=NS(type="npu", index=0),
                numel=lambda: 8 * 6144,
                element_size=lambda: 2,
            )

            def peer_failed(out_list, local_item, group=None):
                out_list[:] = [local_item, "peer probe failed"]

            fake_npu = NS(device=lambda _dev: nullcontext())
            with (
                patch.object(provider, "_eligible", return_value=True),
                patch.object(collectives_provider, "_vector_core_count", return_value=64),
                patch.object(collectives_provider.dist, "is_initialized", return_value=True),
                patch.object(collectives_provider.dist, "ProcessGroup", object),
                patch.object(collectives_provider.dist, "get_world_size", return_value=2),
                patch.object(collectives_provider.dist, "all_gather_object", side_effect=peer_failed),
                patch.object(collectives_provider.dist, "destroy_process_group") as destroy,
                patch.object(collectives_provider.torch, "npu", fake_npu, create=True),
            ):
                with self.assertRaises(NotImplementedError):
                    provider.prepare_all_reduce(source, group)
            destroy.assert_called_once_with(aiv_group)
            self.assertIsNone(provider._aiv_group)
            self.assertFalse(provider.aiv_allreduce)

    def test_use_prepared_collectives_blocks_rank_local_initialization(self):
        group = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, Path(tmp))
            provider._eligible, provider._new_group, provider._p2p_state = Mock(return_value=True), Mock(), None
            src = NS(dtype=torch.bfloat16, shape=(64, 6144), device=NS(type="npu", index=0), numel=lambda: 64 * 6144, element_size=lambda: 2)
            with patch.object(collectives_provider, "_vector_core_count", return_value=64), patch.object(collectives_provider.torch, "npu", NS(device=lambda _d: nullcontext(), current_device=lambda: 0), create=True), collectives_provider.use_prepared_collectives():
                self.assertIsNone(NativeCollectives.create(group))
                for prepare in (provider.prepare_all_reduce, provider.prepare_all_gather):
                    with self.subTest(prepare=prepare.__name__), self.assertRaises(NotImplementedError):
                        prepare(src, group)
            provider._new_group.assert_not_called()


if __name__ == "__main__":
    unittest.main()
