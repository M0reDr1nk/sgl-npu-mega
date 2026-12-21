# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Capture contracts for HCCL/AIV/P2P collective providers."""

import ctypes
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

try:  # NPU-only dependencies: the CPU unit gate must skip, not fail
    import bladert  # noqa: F401
    import torch_npu  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires bladert, torch_npu: {exc}") from exc

from sgl_npu_mega.operators import collectives
from sgl_npu_mega.operators.collectives import provider as collectives_provider
from sgl_npu_mega.operators.collectives.provider import CollectiveKernel, NativeCollectives


def _fake_tensor(shape, *, elems=None, dtype=torch.bfloat16, device="cpu"):
    count = elems if elems is not None else int(torch.tensor(shape).prod().item())
    return NS(dtype=dtype, shape=shape, device=device, element_size=lambda: 2, numel=lambda: count)


def _fake_domain(_lib, _bin, _grp, _dtype, _dev, buffer_mib=32):
    return NS(
        entry="gather", artifact=Path("gather.bin"), facts={},
        context=torch.zeros(1), tiling=torch.zeros(1), owner=object(),
        counts={}, buffer_mib=buffer_mib,
    )


class CollectiveCaptureTests(unittest.TestCase):
    def _make_provider(self, query_mode_value, root, *, with_p2p=False):
        provider = object.__new__(NativeCollectives)
        provider.world, provider.device, provider._root = 8, 0, root
        provider.domains, provider._aiv_group, provider._aiv_parameters, provider.aiv_allreduce = {}, None, {}, None

        def query_mode(_comm, out_mode):
            out_mode._obj.value = query_mode_value
            return 0

        def prepare_ar(_comm, _count, _bf16, _blocks, alg, out_ctx, out_size):
            alg.value, out_ctx._obj.value, out_size._obj.value = b"AivAllReduceSoleMeshTwoShot", 0x1000, 16
            return 0

        provider._library = NS(
            mk_sdk_hccl_query_mode=Mock(side_effect=query_mode),
            mk_sdk_prepare_allreduce=Mock(side_effect=prepare_ar),
            aclrtMemcpy=Mock(return_value=0), aclrtFree=Mock(return_value=0),
        )
        if with_p2p:
            p2p_bin = root / "p2p_allreduce_bfloat16.bin"
            p2p_bin.write_bytes(b"p2p")
            provider._eligible = Mock(return_value=True)
            provider._p2p_domain, provider._p2p_metas = object(), {}
            provider._p2p_state = {
                "rank": 0, "local_ptr": None, "peer_ptrs": [0x1000 + i * 0x100 for i in range(8)],
                "imported_keys": [], "artifact": p2p_bin, "entry": "mk_p2p_allreduce_bfloat16", "resources": {"regs": 2},
            }
        return provider

    def test_control_plane_rank_order_and_no_reference_warmup(self):
        cpu, world, other = object(), object(), object()
        dist = collectives_provider.dist
        with (
            patch.dict("sys.modules", {"sglang.srt.runtime_context": NS(get_parallel=lambda: NS(tp_group=NS(cpu_group=cpu)))}),
            patch.object(dist, "group", NS(WORLD=world)),
            patch.object(dist, "get_backend", return_value="gloo") as backend,
            patch.object(dist, "get_process_group_ranks", side_effect=[[0, 1], [0, 1], [1, 0], [0, 1]]),
        ):
            self.assertIs(collectives_provider._control_group(world), cpu)
            self.assertIs(collectives_provider._control_group(world), world)
            backend.return_value = "hccl"
            self.assertIs(collectives_provider._control_group(world), world)
            self.assertIs(collectives_provider._control_group(other), other)

        reference = Mock()
        with (
            patch.object(dist, "get_world_size", return_value=8),
            patch.object(dist, "all_reduce") as ar,
            patch.object(torch.npu, "current_device", return_value=0),
            patch.object(collectives_provider, "_library"),
            patch.object(collectives_provider, "build_sdk_hccl"),
            patch.object(collectives_provider, "_toolkit"),
        ):
            provider = NativeCollectives(reference)
        self.assertIs(provider.reference_group, reference)
        reference._get_backend.assert_not_called()
        ar.assert_not_called()

    def test_capture_torch_decline_and_all_gather_shapes(self):
        group = object()
        tensor = NS(device=NS(type="npu"), ndim=2, shape=(2, 3), dtype=torch.int64)
        schema = NS(arguments=[NS(name="input")])
        bad = Mock()
        bad.prepare_all_gather.side_effect = bad.prepare_all_reduce.side_effect = NotImplementedError("unsupported")
        for op in (collectives.HcclAllGather, collectives.HcclAllReduce):
            with (
                patch("torch.distributed.is_initialized", return_value=True),
                patch("torch.distributed.get_world_size", return_value=2),
                patch("torch.distributed.distributed_c10d._resolve_process_group", return_value=group),
                patch.object(NativeCollectives, "create", return_value=bad),
                self.assertRaises(collectives.UnsupportedNativeCapture),
            ):
                op.capture_torch(Mock(), NS(_schema=schema), (tensor,), dict(group_size=2, group_name="sub", reduce_op="sum"))

        gather_fn = NS(_schema=NS(arguments=[NS(name=n) for n in ("input", "group_size", "group_name")]))
        domain = NS(entry="gather", artifact="gather.o", facts={}, owner=object(), context=torch.zeros(1), tiling=torch.zeros(1))
        empty = torch.empty
        for shape in ((7,), (2, 3), (2, 3, 4)):
            t = NS(device=NS(type="npu"), shape=shape, ndim=len(shape), dtype=torch.float32)
            expected = (2 * shape[0], *shape[1:])
            kernel = CollectiveKernel(
                entry=domain.entry, artifact=domain.artifact, blocks=1, resources={}, domain=domain,
                inputs=[t, domain.context, domain.tiling, torch.ones(1)],
                input_names=["source", "context", "tiling", "count"],
                outputs=[("gathered", expected, torch.float32), ("status", (4,), torch.int32)],
                workspace=(1,), service=domain.owner,
            )
            capture = Mock()
            with (
                patch("torch.distributed.is_initialized", return_value=True),
                patch("torch.distributed.get_world_size", return_value=2),
                patch("torch.distributed.distributed_c10d._resolve_process_group", return_value=group) as resolve,
                patch.object(NativeCollectives, "create", return_value=NS(prepare_all_gather=Mock(return_value=kernel))),
                patch.object(collectives, "native_kernel_bundle") as bundle,
                patch.object(collectives.OpNode, "from_capture"),
                patch.object(collectives.torch, "empty", side_effect=lambda s, dtype, device: empty(s, dtype=dtype)),
            ):
                res = collectives.HcclAllGather.capture_torch(capture, gather_fn, (t, 2, "sub"), {})
            self.assertEqual(res.shape, expected)
            resolve.assert_called_once_with("sub")
            self.assertEqual(bundle.call_args.args[1]["tile_plan"]["outputs"][0]["shape"], expected)
            self.assertIs(capture.record_collective.call_args.args[2], domain)

    def test_ccu_buffer_tiers_domain_upgrade_and_rank_agreement(self):
        mib = collectives_provider._MIB
        for size_b, exp in ((1, 32), (32 * mib, 32), (32 * mib + 1, 64), (64 * mib + 1, 128), (128 * mib + 1, 200), (200 * mib + 1, 256), (256 * mib, 256)):
            self.assertEqual(collectives_provider._select_ccu_buffer_mib(size_b), exp)
        with self.assertRaises(NotImplementedError):
            collectives_provider._select_ccu_buffer_mib(256 * mib + 1)

        group = object()
        provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, Path("."))
        provider._eligible, provider._new_group = Mock(return_value=True), Mock(return_value=group)
        elems = lambda mb, extra=0: (mb << 20) // 16 + extra
        with patch.object(collectives_provider, "_Domain", side_effect=_fake_domain):
            first = provider.prepare_all_gather(_fake_tensor((elems(8),)), group)
            second = provider.prepare_all_gather(_fake_tensor((elems(32),)), group)
            self.assertIs(second.domain, first.domain)
            upgraded = provider.prepare_all_gather(_fake_tensor((elems(32, 1),)), group)
            self.assertEqual((upgraded.domain.buffer_mib, provider._new_group.call_count), (64, 2))
            with self.assertRaises(NotImplementedError):
                provider.prepare_all_gather(_fake_tensor((elems(256, 1),)), group)

        # Rank agreement picks max requested tier and aborts on asymmetric reject.
        class _FakeGroup:
            pass

        fg = _FakeGroup()
        provider._reference_group = lambda: fg
        with patch.object(collectives_provider.dist, "is_initialized", return_value=True), patch.object(collectives_provider.dist, "ProcessGroup", _FakeGroup):
            with patch.object(collectives_provider.dist, "all_reduce", side_effect=lambda t, op, group: t.__setitem__(1, -64)):
                self.assertEqual(provider._agree_domain_tier(fg, torch.bfloat16, True, 8 << 20, "cpu"), 64)
            with patch.object(collectives_provider.dist, "all_reduce", side_effect=lambda t, op, group: t.__setitem__(0, 0)), self.assertRaises(NotImplementedError):
                provider._agree_domain_tier(fg, torch.bfloat16, True, 8 << 20, "cpu")

    def test_aiv_all_reduce_query_and_non_aiv_cleanup(self):
        group, aiv_group = object(), Mock()
        aiv_group._get_backend.return_value.get_hccl_comm.return_value = 0x2000
        src = _fake_tensor((1, 6144), device=NS(type="npu", index=0))
        empty = torch.empty
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / "allreduce_twoshot_bfloat16.bin"
            artifact.write_bytes(b"bin")
            provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, root)
            provider._eligible, provider._new_group = Mock(return_value=True), Mock(return_value=aiv_group)
            with (
                patch.object(collectives_provider, "_vector_core_count", return_value=64),
                patch.object(collectives_provider, "child_vector_resources", return_value={"regs": 1}),
                patch.object(collectives_provider.torch, "npu", NS(device=lambda _: nullcontext()), create=True),
                patch.object(collectives_provider.torch, "empty", side_effect=lambda s, dtype, device: empty(s, dtype=dtype)),
            ):
                kernel = provider.prepare_all_reduce(src, group)
            self.assertEqual((provider.aiv_allreduce, kernel.entry, kernel.blocks, kernel.artifact, kernel.sync_all),
                             (True, "mk_sdk_allreduce_twoshot_bfloat16", 64, artifact, True))

            # Non-AIV mode destroys group once and caches negative result.
            bad_p = self._make_provider(0, root)
            bad_p._eligible, bad_p._new_group = Mock(return_value=True), Mock(return_value=aiv_group)
            with (
                patch.object(collectives_provider, "_vector_core_count", return_value=64),
                patch.object(collectives_provider.torch, "npu", NS(device=lambda _: nullcontext()), create=True),
                patch.object(collectives_provider.dist, "destroy_process_group") as destroy,
            ):
                for _ in range(2):
                    with self.assertRaises(NotImplementedError):
                        bad_p.prepare_all_reduce(src, group)
            self.assertEqual((bad_p.aiv_allreduce, bad_p._aiv_group), (False, None))
            destroy.assert_called_once_with(aiv_group)

    def test_p2p_selection_guards_peer_failure_and_close_cleanup(self):
        group = object()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, root, with_p2p=True)
            provider.aiv_allreduce = False
            # 72-AIV chip caps P2P launch blocks at 64.
            with patch.object(collectives_provider, "_vector_core_count", return_value=72):
                k = provider.prepare_all_reduce(_fake_tensor((8, 6144), device=torch.device("cpu")), group)
            self.assertEqual((k.entry, k.blocks, int(k.inputs[0][10].item()), k.sync_all), ("mk_p2p_allreduce_bfloat16", 64, 64, False))
            # Oversized (>768 KB), 54-AIV UB overflow (96x6144), and tiny (<blocks*16) decline P2P.
            for shape, cores in (((128, 6144), 64), ((96, 6144), 54), ((1, 256), 64)):
                with patch.object(collectives_provider, "_vector_core_count", return_value=cores), self.assertRaises(NotImplementedError):
                    provider.prepare_all_reduce(_fake_tensor(shape, device=torch.device("cpu")), group)

            # Peer init failure & ELF resource failure fall back cleanly without leaking memory.
            for fail_res in (False, True):
                p = self._make_provider(collectives_provider._AIV_QUERY_MODE, root)
                p._p2p_state, p._p2p_domain, p._p2p_metas = None, object(), {}
                p._library.mk_p2p_malloc = Mock(side_effect=lambda _s, out: (setattr(out._obj, "value", 0x5000), 0)[1])
                p._library.mk_p2p_memset = Mock(return_value=0)
                p._library.mk_p2p_export = Mock(side_effect=lambda _p, _s, buf, _c: (setattr(buf, "value", b"key0"), 0)[1])
                p._library.mk_p2p_get_bare_tgid = Mock(side_effect=lambda out: (setattr(out._obj, "value", 1234), 0)[1])
                p._library.mk_p2p_free, p._library.mk_p2p_close = Mock(return_value=0), Mock(return_value=0)
                res_patch = patch.object(collectives_provider, "child_vector_resources", side_effect=RuntimeError("bad elf")) if fail_res else patch.object(collectives_provider, "child_vector_resources", return_value={"regs": 2})
                gather = (lambda out, item, group=None: out.__setitem__(slice(None), [item] * len(out))) if fail_res else (lambda out, item, group=None: (out.__setitem__(0, item), out.__setitem__(1, None)))
                with res_patch, patch.object(collectives_provider.dist, "get_rank", return_value=0), patch.object(collectives_provider.dist, "all_gather_object", side_effect=gather), patch.object(collectives_provider.torch, "npu", NS(device=lambda _: nullcontext()), create=True):
                    self.assertIsNone(p._ensure_p2p(group))
                self.assertFalse(p._p2p_state)
                p._library.mk_p2p_malloc.assert_not_called() if fail_res else p._library.mk_p2p_free.assert_called_once()

            # close() releases imported peer handles and local allocation.
            local_ptr = ctypes.c_void_p(0x5000)
            provider._library.mk_p2p_free, provider._library.mk_p2p_close = Mock(return_value=0), Mock(return_value=0)
            provider._p2p_metas = {"k": "v"}
            provider._p2p_state["local_ptr"] = local_ptr
            provider._p2p_state["imported_keys"] = [b"peer1", b"peer2"]
            provider.close()
            self.assertEqual((provider._p2p_state, provider._p2p_metas, provider._library.mk_p2p_close.call_count), (False, {}, 2))
            provider._library.mk_p2p_free.assert_called_once_with(local_ptr)


if __name__ == "__main__":
    unittest.main()
