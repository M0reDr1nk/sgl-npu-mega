"""Unit tests for GLM-5.3-Flash Draft runtime/staging, native MoE contracts, and P2P lane policy."""

from __future__ import annotations

import ast
from contextlib import ExitStack, contextmanager, nullcontext
from copy import copy
from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, call, patch

import torch
try:
    import triton  # noqa: F401  # Keep native Triton backend loaded outside temporary sys.modules patches.
except ImportError:  # pragma: no cover
    pass

from sgl_npu_mega.integration.tensor_bind import AddressChangedError
from sgl_npu_mega.models.glm53_flash import glm53_flash_compat as compat, glm53_flash_session as sess

if __package__:
    from . import glm53_flash_fixtures as fixtures
else:
    import glm53_flash_fixtures as fixtures


def _patch_modules(mods: dict[str, object]):
    """Patch ``sys.modules`` and protect already-loaded parent package attributes."""
    @contextmanager
    def _scope():
        with ExitStack() as stack:
            seen: set[int] = set()
            for name in mods:
                parent_name = name.rpartition(".")[0]
                while parent_name:
                    parent = sys.modules.get(parent_name)
                    if parent is not None and hasattr(parent, "__dict__") and id(parent) not in seen:
                        seen.add(id(parent))
                        stack.enter_context(patch.dict(vars(parent)))
                    parent_name = parent_name.rpartition(".")[0]
            stack.enter_context(patch.dict(sys.modules, mods))
            yield

    return _scope()


def _stub_bladert_capture():
    if find_spec("bladert") is not None:
        return nullcontext()
    return _patch_modules({"bladert.graph.capture": NS(UnsupportedNativeCapture=NotImplementedError)})


class _HostBackend:
    def cleanup(self):
        pass


class _HostDraft:
    def bind_draft_graphs(self, runner):
        return frozenset()


def _draft_host(case, drt):
    """Keep SGLang stand-ins local while running real plugin dispatch."""
    enter = case.enterContext
    package = import_module("sgl_npu_mega.models.glm53_flash")
    enter(patch.dict(vars(package)))
    enter(patch.dict(vars(import_module("sgl_npu_mega.integration"))))
    enter(_patch_modules({
        "sglang.srt.runtime_context": NS(get_parallel=MagicMock()),
        "sglang.srt.speculative.eagle_megakernel": NS(EagleDraftRuntime=_HostDraft),
        "sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend": NS(NPUCudaGraphBackend=_HostBackend),
        "sglang.srt.model_executor.forward_context": NS(
            ForwardContext=NS, forward_context=MagicMock(side_effect=lambda *a, **kw: nullcontext()),
            get_forward_context=MagicMock(),
        ),
        f"{package.__name__}.glm53_flash_mtp_runtime": drt,
    }))
    for name in ("draft", "graph_backend"):
        sys.modules.pop("sgl_npu_mega.integration." + name, None)
    draft = import_module("sgl_npu_mega.integration.draft")
    graph = import_module("sgl_npu_mega.integration.graph_backend")
    return draft, graph.MegaGraphBackend


def _binding(mode="fused", steps=5, **kwargs):
    from sgl_npu_mega.models.glm53_flash.glm53_flash_sglang_bridge import Glm53FlashNextNBridge

    return NS(
        role="nextn", draft_mode=mode, steps=steps, pd_decode=False, runtime=object(), hit=MagicMock(),
        bridge=Glm53FlashNextNBridge(None, object()), constraints=NS(page_size=512, max_window=262144),
        vote_mode=kwargs.get("vote_mode", "replicated"),
    )


def _runner(worker, backend, key, rows, **kwargs):
    return NS(
        eagle_worker=worker, backend=backend, raw_bs=rows, capture_bs=[rows],
        _make_graph_key=lambda *a, **kw: key, _sampling_variant=lambda b: None,
        _resolve_attention_variant=lambda b, n: None, can_run_graph=lambda b: True,
        draft_attn_backend=worker.draft_attn_backend, **kwargs,
    )


class TestFlashP2PLanes(unittest.TestCase):
    def test_draft_top1_packed_gather_matches_two_gathers(self):
        from sgl_npu_mega.models.glm53_flash.glm53_flash_target_logits import tp_local_top1

        drt = self._draft_module()
        head = NS(tp_size=8, num_embeddings_per_partition=19360)
        worker = NS(draft_runner=NS(model=NS(lm_head=head, logits_processor=NS(vocab_size=154880))))
        for rows in (5, 8, 16):
            hidden = torch.empty(rows, 4096, dtype=torch.bfloat16)
            with patch.object(sess, "prepare_collectives") as prepare:
                drt._prepare_glm53_flash_draft_collectives(worker, hidden)
            plan = prepare.call_args.kwargs
            self.assertFalse(plan["include_gather"])
            logits = torch.full((8, rows, 19360), -torch.inf, dtype=torch.bfloat16)
            logits[0, 0, :2] = logits[7, 0, -1] = 42
            logits[7, 1, -1] = torch.inf
            logits[2, 2, 6] = logits[5, 2, 0] = float("nan")
            logits[1, 3, 9] = logits[3, 3, 5] = torch.inf
            # Row four is all -inf. Exercise an index whose low word is a BF16 NaN.
            if rows > 5:
                logits[1, 5, 0x7FC1 - 19360] = 1
            vals, ids = logits.max(dim=2)
            ids += torch.arange(8).view(8, 1) * 19360
            old = MagicMock(side_effect=[vals.reshape(-1, 1), ids.view(torch.bfloat16).reshape(-1, 4)])
            by_rank = torch.permute_copy(old(vals[0, :, None]).view(8, rows, 1), (1, 0, 2)).view(rows, 8)
            words = old(ids[0].view(torch.bfloat16).view(rows, 4))
            tokens = torch.permute_copy(words.view(8, rows, 4), (1, 0, 2)).view(torch.int64).view(rows, 8)
            expected = tokens.gather(1, by_rank.argmax(dim=1, keepdim=True)).flatten()
            self.assertEqual(old.call_count, 2)
            self.assertEqual(expected[:5].tolist(), [0, 154879, 38726, 19369, 0])
            packed = torch.cat((vals, ids.view(torch.bfloat16)), dim=1)
            for rank in range(8):
                gather = MagicMock(return_value=packed)
                offset = torch.full((16, 1), rank * 19360, dtype=torch.int64)
                actual = tp_local_top1(logits[rank], offset, gather, 8)
                gather.assert_called_once()
                sent, = gather.call_args.args
                self.assertTrue(sent.is_contiguous())
                self.assertEqual(plan["extra_gather_shapes"], ((tuple(sent.shape), sent.dtype),))
                self.assertTrue(torch.equal(sent.view(torch.int16), packed[rank:rank + 1].view(torch.int16)))
                self.assertTrue(torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)))

    @unittest.skipUnless(find_spec("bladert") and find_spec("torch_npu"), "requires native operator dependencies")
    def test_draft_top1_capture_split_and_slice_fallback(self):
        from sgl_npu_mega.models.glm53_flash.operators import glm53_flash_target_ops as ops
        from sgl_npu_mega.operators.ascendc import split_last_dim

        for rows in (5, 8, 16):
            values, indices = (torch.zeros((1, w), dtype=torch.bfloat16) for w in (rows, 4 * rows))
            packed = torch.cat((values, indices), dim=1)
            gather = MagicMock(return_value=packed.repeat(8, 1))
            parts = (object(), object())
            with (
                patch.object(ops, "_Top1Concat") as concat,
                patch.object(split_last_dim, "try_split_last_dim", return_value=parts if rows != 5 else None) as dma,
                patch.object(ops._SHARED_SPLITTER, "_cann_slices", return_value=parts) as slices,
            ):
                concat.capture_inputs.return_value = (packed,)
                result = ops.record_draft_top1_gather(object(), values, indices, gather, 8)
                self.assertIs(result, parts)
                gather.assert_called_once_with(packed)
                self.assertEqual(dma.call_args.args[1].shape, (8, 5 * rows))
                self.assertEqual(dma.call_args.args[2], (rows, 4 * rows))
                self.assertEqual(slices.call_count, int(rows == 5))

    def test_top1_preflight_declines_small_or_padded_vocab(self):
        drt = self._draft_module()
        model = NS(lm_head=NS(tp_size=8, num_embeddings_per_partition=19360), logits_processor=NS())
        for rows, vocab in ((4, 154880), (8, 154879)):
            model.logits_processor.vocab_size = vocab
            with patch.object(sess, "prepare_collectives") as prepare:
                drt._prepare_glm53_flash_draft_collectives(NS(draft_runner=NS(model=model)), torch.empty(rows, 4096))
            self.assertTrue(prepare.call_args.kwargs["include_gather"])
            self.assertEqual(prepare.call_args.kwargs["extra_gather_shapes"], ())

    def test_flash_p2p_lanes_and_capture_wiring(self):
        provider = ModuleType("sgl_npu_mega.operators.collectives.provider")
        provider.use_prepared_collectives = MagicMock()
        with patch.dict(sys.modules, {provider.__name__: provider}), compat.use_flash_prepared_collectives():
            provider.use_prepared_collectives.assert_called_once_with(p2p_fixed_lanes=True, p2p_max_bytes=196608, p2p_twoshot_max_bytes=2097152)

        root = Path(compat.__file__).parent
        for mod_name in ("target_graph", "mtp_runtime"):
            source = (root / f"glm53_flash_{mod_name}.py").read_text(encoding="utf-8")
            ctxs = [
                item.context_expr.func.id for node in ast.walk(ast.parse(source)) if isinstance(node, ast.With)
                for item in node.items if isinstance(item.context_expr, ast.Call) and isinstance(item.context_expr.func, ast.Name)
            ]
            self.assertEqual(ctxs.count("use_flash_prepared_collectives"), 1)
            self.assertNotIn("use_prepared_collectives", ctxs)

    def test_verify_oneshot_ceiling_matches_preflight_and_capture(self):
        provider = ModuleType("sgl_npu_mega.operators.collectives.provider")
        provider.use_prepared_collectives = MagicMock()
        provider.override_p2p_max_bytes = MagicMock()
        provider._vector_core_count = MagicMock()
        head = NS(weight=NS(shape=(19360, 4096)))
        with patch.dict(sys.modules, {provider.__name__: provider}):
            for rows, tp, cores, limit in ((6, 8, 64, 192), (24, 8, 64, 128), (24, 8, 56, 192),
                                            (24, 4, 64, 192), (48, 8, 64, 192), (96, 8, 64, 192)):
                head.tp_size, provider._vector_core_count.return_value = tp, cores
                ids = NS(device=NS(type="npu", index=3), numel=lambda: rows)
                device = compat.verify_p2p_device(head, ids)
                with compat.flash_p2p_policy(verify_device=device), compat.use_flash_prepared_collectives(verify_device=device):
                    provider.override_p2p_max_bytes.assert_called_with(limit * 1024, p2p_twoshot_max_bytes=2097152)
                    provider.use_prepared_collectives.assert_called_with(
                        p2p_fixed_lanes=True, p2p_max_bytes=limit * 1024, p2p_twoshot_max_bytes=2097152,
                    )
                self.assertEqual(provider._vector_core_count.call_args_list, [call(3)] * (2 if tp == 8 and rows == 24 else 0))
                provider._vector_core_count.reset_mock()

    def test_preflight_import_and_local_failures_vote_before_exit(self):
        head = NS(tp_size=2, num_embeddings_per_partition=64)
        provider = MagicMock()
        provider.NativeCollectives.supports_group.side_effect = KeyError("unexpected")
        with (
            fixtures.tp_group(),
            patch("sgl_npu_mega.integration.routing.all_admit", side_effect=bool) as vote,
            patch.dict(sys.modules, {"sgl_npu_mega.operators.native.toolkit": NS(_vector_core_count=MagicMock())}),
            patch("importlib.import_module", side_effect=[ImportError("missing provider"), provider]),
        ):
            def prepare():
                return sess.prepare_collectives(head, torch.zeros(1), (2, 8), torch.bfloat16, torch.bfloat16, role="Draft")

            self.assertFalse(prepare())
            self.assertEqual(vote.call_args_list, [call(True), call(False)])
            vote.reset_mock()
            with self.assertRaisesRegex(RuntimeError, "preflight failed on a TP rank") as error:
                prepare()
            self.assertIsInstance(error.exception.__cause__, KeyError)
            vote.assert_called_once_with(False)
            provider.NativeCollectives.supports_group.assert_called_once()
            provider.NativeCollectives.create.assert_not_called()

    @unittest.skipUnless(find_spec("bladert") and find_spec("torch_npu"), "requires native collectives")
    def test_collective_creation_votes_before_hccl_warmup(self):
        from sgl_npu_mega.operators.collectives import provider

        group, agree = MagicMock(), MagicMock(return_value=False)
        with (
            patch.object(provider.NativeCollectives, "supports_group", return_value=True),
            patch.object(torch, "npu", NS(current_device=lambda: 0), create=True),
            patch.object(torch, "device"), patch.object(torch, "zeros"),
            patch.object(provider, "_toolkit"), patch.object(provider, "_library"),
            patch.object(provider, "build_sdk_hccl", side_effect=[OSError("SDK missing"), Path(".")]),
            patch("torch.distributed.get_world_size", return_value=2),
            patch("torch.distributed.all_reduce") as warmup,
        ):
            with self.assertRaises(OSError):
                provider.NativeCollectives.create(group, agree=agree)
            with self.assertRaises(NotImplementedError):
                provider.NativeCollectives.create(group, agree=agree)
            self.assertEqual(agree.call_args_list, [call("failed"), call("new")])
            warmup.assert_not_called()
            cached = NS(_aiv_group=None, domains={}, _p2p_state=None, _p2p_twoshot_state=None)
            with patch.object(provider, "_PROVIDERS", {group: {0: cached}}):
                self.assertIsNone(provider.NativeCollectives.create(group, agree=agree))
                agree.return_value = True
                self.assertIs(provider.NativeCollectives.create(group, agree=agree), cached)
                self.assertIs(provider.NativeCollectives.create(group), cached)

    def test_tuning_and_hook_failures_prevent_publication_on_both_ranks(self):
        for phase in ("tuning", "hook"):
            for local_failure in (False, True):
                backend = NS(_sessions={}, _device_module=MagicMock())
                owned, close, runtime, hook = set(), MagicMock(), MagicMock(), MagicMock()
                if local_failure:
                    (hook if phase == "hook" else runtime.run_with_static_tuning).side_effect = RuntimeError(phase)
                vote = MagicMock(side_effect=[True, True, True, phase != "tuning", False])
                with (
                    self.subTest(phase=phase, local_failure=local_failure),
                    fixtures.tp_group(), patch.object(sess, "_tp_hashes_match", return_value=True),
                    self.assertRaises(RuntimeError),
                    sess.publish_session(backend, 1, runtime, owned, close, vote),
                ):
                    sess.run_static_tuning(1, runtime, post_warmup_hook=hook, admit=vote)
                self.assertFalse(backend._sessions or owned)
                close.assert_called_once_with()
                backend._device_module.synchronize.assert_called_once_with()
                self.assertEqual(hook.call_count, int(phase == "hook"))
                self.assertEqual(vote.call_count, 5)

    def test_dynamic_scheduler_skips_tuning_and_warmup(self):
        runtime = NS(_static_scheduling=False, run_with_static_tuning=MagicMock())
        hook = MagicMock()
        with fixtures.tp_group():
            self.assertFalse(sess.run_static_tuning("bs16", runtime, enabled=hook, post_warmup_hook=hook, admit=bool))
        runtime.run_with_static_tuning.assert_not_called()
        hook.assert_not_called()

    def test_static_tuning_votes_on_config_and_capability(self):
        runtime = NS(run_with_static_tuning=MagicMock())
        with (
            fixtures.tp_group(),
            patch.object(sess, "_tp_hashes_match") as match,
        ):
            for local in (False, True):
                vote = MagicMock(side_effect=[True, True, False])
                self.assertFalse(sess.run_static_tuning("bs2", runtime, enabled=lambda: local, admit=vote))
                self.assertEqual(vote.call_args_list, [call(True), call(True), call(local)])
            for value in ("invalid", "1"):
                vote = MagicMock(side_effect=[True, False])
                with patch.dict(os.environ, {"SGLANG_GLM53_FLASH_MK_STATIC_TUNING": value}):
                    with self.assertRaisesRegex(ValueError, "static tuning configuration"):
                        sess.run_static_tuning("bs2", runtime, enabled=compat.static_tuning_enabled, admit=vote)
                self.assertEqual(vote.call_args_list, [call(True), call(value == "1")])
            match.assert_not_called()
            runtime.run_with_static_tuning.assert_not_called()

    @staticmethod
    def _draft_module():
        mods = {
            "sglang.srt.runtime_context": NS(get_parallel=MagicMock()),
            "sglang.srt.speculative.eagle_megakernel": NS(EagleDraftRuntime=object),
        }
        # Keep imports using a stand-in host base class local to this test.
        package = import_module("sgl_npu_mega.models.glm53_flash")
        with _patch_modules(mods), patch.dict(vars(package)):
            return import_module(f"{package.__name__}.glm53_flash_mtp_runtime")

    @unittest.skipUnless(find_spec("bladert") and find_spec("torch_npu"), "requires native collective dependencies")
    def test_suffix_twoshot_is_scoped_to_aligned_tp8_bs16(self):
        from sgl_npu_mega.operators.collectives import provider

        drt = self._draft_module()
        head = NS(tp_size=8)
        worker = NS(draft_runner=NS(model=NS(lm_head=head)))
        hidden = NS(shape=(16, 4096), dtype=torch.bfloat16, device=NS(type="npu", index=0))
        channel = provider.NativeCollectives.__new__(provider.NativeCollectives)
        channel.device, channel.world = 0, 8
        channel._eligible = lambda *args: True
        channel._ensure_p2p, channel._ensure_p2p_twoshot = lambda group: "one", lambda group: "two"
        channel._p2p_metas = channel._p2p_domain = channel._p2p_twoshot_metas = channel._p2p_twoshot_domain = None
        channel._p2p_kernel = lambda kind, *args, **kw: (kind, kw["fixed_vector_lanes"])
        group = object()
        with patch.object(provider, "_vector_core_count", return_value=64) as cores:
            for rows, tp, blocks, expected in ((16, 8, 64, "two"), (16, 8, 56, "one"), (16, 4, 64, "one"),
                                               (1, 8, 64, "one"), (4, 8, 64, "one"), (8, 8, 64, "one")):
                hidden.shape, head.tp_size, cores.return_value = (rows, 4096), tp, blocks
                device = drt._suffix_p2p_device(worker, hidden)
                sample = torch.empty(hidden.shape, dtype=torch.bfloat16)
                with patch.object(sess, "prepare_collectives") as prepare:
                    drt._prepare_glm53_flash_draft_collectives(worker, hidden, suffix_device=device)
                with prepare.call_args.kwargs["p2p_policy"]():
                    self.assertEqual(channel.prepare_all_reduce(sample, group)[0], expected)
                with drt._draft_capture_scope(device):
                    self.assertEqual(channel.prepare_all_reduce(sample, group), (expected, True))
            hidden.shape, hidden.dtype = (16, 4096), torch.float32
            self.assertIsNone(drt._suffix_p2p_device(worker, hidden))
            head.weight = NS(shape=(19360, 4096))
            for rows, blocks, expected in ((6, 64, "one"), (24, 64, "two"), (24, 56, "one"),
                                            (48, 64, "two"), (96, 64, "two")):
                cores.return_value = blocks
                device = compat.verify_p2p_device(head, NS(device=hidden.device, numel=lambda: rows))
                sample = torch.empty((rows, 4096), dtype=torch.bfloat16)
                with compat.flash_p2p_policy(verify_device=device):
                    self.assertEqual(channel.prepare_all_reduce(sample, group)[0], expected)
                with compat.use_flash_prepared_collectives(verify_device=device):
                    self.assertEqual(channel.prepare_all_reduce(sample, group), (expected, True))

    def test_suffix_seed_binding_requires_exact_runner_views(self):
        drt = self._draft_module()
        buffers = NS(topk_index=torch.zeros(8, 1), hidden_states=torch.zeros(8, 16), dsa_seed_topk=torch.zeros(8, 32))
        worker = NS(cuda_graph_runner=NS(buffers=buffers))
        batch = fixtures.draft_batch(buffers, rows=4)
        seed = batch.spec_info
        self.assertTrue(drt._can_bind_draft_seed(worker, batch))
        for field, value in vars(seed).items():
            with patch.object(seed, field, value.clone()):
                self.assertFalse(drt._can_bind_draft_seed(worker, batch))
        with patch.object(seed, "hidden_states", buffers.hidden_states[1:5]):
            self.assertFalse(drt._can_bind_draft_seed(worker, batch))

        q = torch.arange(4, dtype=torch.int32)
        for bind in (True, False):
            with patch.object(sess, "_capture_recorded_graph", return_value=(NS(), ())):
                session = sess.capture_draft_suffix(
                    None, None, None, None, seed.topk_index.flatten(), seed.hidden_states, (q,),
                    step_inputs=((q, q, q),), borrowed=(), cache_writes=(), carried_indices=seed.dsa_topk_indices,
                    bind_seed=bind,
                )
            self.assertEqual(session.bound_inputs, {0, 1, 6} if bind else set())
            for idx in (0, 1, 6):
                changed = list(session.inputs)
                changed[idx] = changed[idx].clone()
                if bind:
                    with self.assertRaises(AddressChangedError):
                        session.accepts(*changed)
                else:
                    self.assertTrue(session.accepts(*changed))

    def test_full_bucket_staging_reuses_the_original_batch(self):
        drt = self._draft_module()
        bufs = NS(topk_index=torch.zeros(4, 1), hidden_states=torch.zeros(4, 16), dsa_seed_topk=torch.zeros(4, 32),
                  seq_lens=torch.zeros(4), req_pool_indices=torch.zeros(4), positions=torch.zeros(4), out_cache_loc=torch.zeros(20))
        batch = fixtures.draft_batch(bufs, num_padding=0)
        seed = batch.spec_info

        def stage():
            return drt._host_staged_draft_batch(NS(buffers=bufs), batch, 4, 4, steps=5)

        with patch.object(drt, "_storage", side_effect=AssertionError("redundant storage lookup")):
            self.assertIs(stage(), batch)
            session = NS(inputs=(seed.topk_index, seed.hidden_states) + (None,) * 17,
                         bound_inputs={7, 10, 13, 16, 18})
            unit = drt.Glm53FlashDraftSuffixSession(session, 5, None, (3,) * 4)
            unit._stage_seed_and_tail(seed.topk_index, seed.hidden_states, None, None, 4)
        bufs.hidden_states = torch.zeros(8, 16)
        seed.hidden_states = bufs.hidden_states[2:6]
        self.assertIsNone(drt._host_staged_tensor(seed.hidden_states, bufs.hidden_states, 4))
        self.assertIsNone(stage())
        seed.hidden_states = bufs.hidden_states[:4]
        self.assertIs(stage(), batch)
        for owner, field, value in ((seed, "topk_index", seed.topk_index.clone()),
                                    (batch, "positions", batch.positions.clone())):
            with patch.object(owner, field, value):
                staged = stage()
                self.assertIsNot(staged, batch)
                self.assertEqual(staged.num_padding, 0)
                self.assertIs(staged.spec_info.hidden_states, seed.hidden_states)
                self.assertEqual(staged.positions.data_ptr(), bufs.positions.data_ptr())
                self.assertEqual(staged.spec_info.topk_index.data_ptr(), bufs.topk_index.data_ptr())
        with patch.object(batch, "num_padding", 1):
            self.assertIsNone(stage())
        with patch.object(batch, "seq_lens", None):
            self.assertIsNone(stage())

    def test_cache_slot_staging_only_accepts_the_host_conversion(self):
        stage = self._draft_module()._host_staged_tensor
        src, buf = torch.arange(20), torch.arange(40, dtype=torch.int32)
        self.assertIsNone(stage(src, buf, 20))
        self.assertIsNone(stage(buf[::2], buf, 20))
        self.assertEqual(stage(src, buf, 20, cache_loc=True).data_ptr(), buf.data_ptr())
        for live, static in (
            (src.float(), buf), (src, buf.short()), (src, buf[1:]), (src, buf[:19]),
            (src, buf[::2]), (torch.arange(40)[::2], buf), (src[:, None], buf[:, None]),
            (src, buf.to("meta")), (None, buf), (src, None),
        ):
            self.assertIsNone(stage(live, static, 20, cache_loc=True))

    def test_bound_suffix_routes_full_and_padded_host_batches(self):
        drt = self._draft_module()
        draft, backend_type = _draft_host(self, drt)
        cases = [(n, n, "ok") for n in (16, 8, 4, 1)] + [(n - 1, n, "tail") for n in (16, 8, 4)]
        cases += [(8, 8, "logical"), (8, 8, "peer"), (8, 8, "unstaged"), (8, 8, "invalid_carry")]
        for raw, rows, case in cases:
            with self.subTest(raw=raw, rows=rows, case=case), patch.object(draft, "is_plain_greedy", return_value=True):
                q = torch.arange(1, rows + 1, dtype=torch.int32)
                bufs = fixtures.draft_buffers(rows, out_cache_loc=torch.arange(rows * 5, dtype=torch.int32),
                                              seq_lens=q, req_pool_indices=q - 1, positions=q)
                batch = fixtures.draft_batch(
                    bufs, clone=True, num_padding=rows - raw, out_cache_loc_is_physical=case != "logical",
                    forward_mode=NS(is_idle=lambda: False, is_decode=lambda: True),
                    out_cache_loc=bufs.out_cache_loc.long() if raw == rows else bufs.out_cache_loc,
                )
                seed = batch.spec_info
                if case == "invalid_carry":
                    seed.dsa_topk_indices = seed.dsa_topk_indices[:, :-1]
                pool = NS(req_to_token=torch.zeros(rows, 16, dtype=torch.int32))
                backends = [NS(page_size=4, req_to_token_pool=pool, speculative_step_id=i) for i in range(4)]
                worker = fixtures.draft_worker(
                    index_share_for_mtp_iteration=True, draft_runner=NS(token_to_kv_pool=pool), draft_attn_backend=NS(attn_backends=backends),
                    _topk1_parents_prealloc=q, _topk1_score_indices_prealloc=q,
                )
                attn = drt.Glm53FlashDraftCarriedAttentionInputs(worker, NS(should_run_indexer=lambda _: False), fixed_page_table_type=NS)
                attn._static_query_lengths[rows, q.device] = q
                metadata = (pool.req_to_token[:, ::4], q, q) * 4
                targets = (bufs.topk_index.flatten(), bufs.hidden_states, *([q] * 4), *metadata, bufs.dsa_seed_topk)
                session = sess.StaticSession(targets, (), None, bound_inputs=frozenset((0, 1, 7, 10, 13, 16, 18)))
                unit = drt.Glm53FlashDraftSuffixSession(session, 5, attn, (3,) * 4)
                unit.cache_guard = MagicMock()
                unit.replay_fast = MagicMock(return_value=torch.arange(rows * 5).view(rows, 5))
                binding = _binding(vote_mode="always" if case == "peer" else "replicated")
                worker.hot_token_id = None
                backend = object.__new__(backend_type)
                backend._strategy = drt.Glm53FlashDraftDecodeStrategy(object(), binding)
                backend.npu_binding = binding
                key = type("Key", (), {"size": rows})()
                backend._sessions, backend._short_sessions = {key: unit}, {}
                backend.replay_native = MagicMock(return_value="native")
                runner = backend._decode_runner = _runner(worker, backend, key, rows, buffers=None if case == "unstaged" else bufs)
                runner.raw_bs = raw
                runtime = draft.NpuEagleDraftRuntime(worker, binding)
                runtime.bind_draft_graphs(runner)
                runner.can_run_graph(batch)
                with patch.object(draft, "all_admit", side_effect=bool):
                    runtime.begin_draft_round(
                        runner=runner, batch=NS(seq_lens_cpu=[100] * raw, reqs=[None] * raw), draft_input=seed,
                    )
                # Keep the slow path's metadata valid so only the changed seed addresses disqualify it.
                live = (seed.topk_index.flatten(), seed.hidden_states, *([q] * 4))
                vote_mock = MagicMock(side_effect=lambda local: case != "peer" and local)
                with patch.object(drt, "_glm53_flash_draft_inputs", return_value=live), patch.object(drt, "all_admit", vote_mock):
                    if case in ("unstaged", "invalid_carry", "logical"):
                        expected = RuntimeError if case == "logical" else AddressChangedError
                        with self.assertRaises(expected):
                            backend.replay(key, batch)
                        backend.replay_native.assert_not_called()
                        vote_mock.assert_not_called()
                        continue
                    result = backend.replay(key, batch)
                if case == "peer":
                    vote_mock.assert_called_once_with(True)
                else:
                    vote_mock.assert_not_called()
                if case == "ok":
                    backend.replay_native.assert_not_called()
                    self.assertEqual(result[2].shape, (raw, 5))
                    self.assertEqual(unit.replay_fast.call_args.args[0][10].data_ptr(), bufs.out_cache_loc.data_ptr())
                else:
                    unit.replay_fast.assert_not_called()
                    self.assertEqual(result, "native")
                    if case == "peer":
                        binding.hit.assert_called_once_with("host_draft_decode", shape=key)

    def test_bound_draft_query_lengths_require_captured_views(self):
        drt = self._draft_module()
        rows, device = 16, torch.device("cpu")
        q = torch.arange(1, rows + 1, dtype=torch.int32)
        pages = torch.zeros(rows, 64, dtype=torch.int32)
        seed = NS(topk_index=q[:, None], hidden_states=pages, dsa_topk_indices=pages)
        batch = NS(batch_size=rows, positions=q, out_cache_loc=q.repeat(5), spec_info=seed)
        attn = NS(
            accepts=lambda *a, **kw: True, worker=NS(draft_attn_backend=NS(attn_backends=[NS()] * 4)),
            _fast_linear_decode_context=lambda *a: (pages, 512, q, q, (1, 2, 3, 4)),
            _static_query_lengths={(rows, device): q},
        )
        targets = [q, pages, *([q] * 4), *([pages, q, q] * 4), pages]
        session = sess.StaticSession(targets, (), None, {7, 10, 13, 16})
        unit = drt.Glm53FlashDraftSuffixSession(session, 5, attn, (3,) * 4)
        self.assertIsNotNone(unit.fast_stage_plan(batch))
        unit.session = session = sess.StaticSession(targets, (), None, {0, 1, 7, 10, 13, 16, 18})
        self.assertIsNotNone(unit.fast_stage_plan(batch))
        with patch.object(torch.Tensor, "copy_", side_effect=AssertionError("redundant seed copy")):
            unit._stage_seed_and_tail(q, pages, q, pages, 4)
        for field, value in vars(seed).items():
            with patch.object(seed, field, value.clone()), self.assertRaises(AddressChangedError):
                unit.fast_stage_plan(batch)
        targets[13] = q.view_as(q)
        self.assertIsNotNone(unit.fast_stage_plan(batch))
        with patch.dict(attn._static_query_lengths, {(rows, device): q.clone()}), self.assertRaises(AddressChangedError):
            unit.fast_stage_plan(batch)
        targets[13] = q.long()
        unit.session = sess.StaticSession(targets, (), None, {0, 1, 7, 10, 16, 18})
        self.assertIsNone(unit.fast_stage_plan(batch))

    def test_unstable_stage_signatures_stop_probing_but_keep_existing_graphs(self):
        drt = self._draft_module()
        unit = drt.Glm53FlashDraftSuffixSession(NS(), 5, None, (3,) * 4)
        unit._stage_signature = MagicMock(side_effect=range(8))
        unit._stage_fast_body = MagicMock()
        for plan in range(12):
            unit._stage_fast(plan)
        self.assertTrue(unit._stage_graph_disabled)
        self.assertFalse(unit._stage_warmup_sigs)
        self.assertEqual(unit._stage_signature.call_count, 8)
        self.assertEqual(unit._stage_fast_body.call_args_list, [call(i) for i in range(12)])

        unit = drt.Glm53FlashDraftSuffixSession(NS(), 5, None, (3,) * 4)
        unit._stage_warmup_sigs.update(range(8))
        unit._stage_graphs[3] = graph = MagicMock()
        unit._stage_signature = MagicMock(return_value=3)
        unit._stage_fast("stable")
        graph.replay.assert_called_once_with()
        self.assertFalse(unit._stage_graph_disabled)

    def test_draft_suffix_capture_fatal_vote_and_decline(self):
        self.enterContext(_stub_bladert_capture())
        drt = self._draft_module()
        _draft_host(self, drt)
        worker, batch = NS(speculative_num_steps=5), NS(spec_info=NS(hidden_states=torch.zeros(2, 8)))
        for failure in ("local", "peer", "decline"):
            old, candidate = MagicMock(), NS(steps=5, close=MagicMock())
            backend = NS(_sessions={"bs2": old})
            strategy = drt.Glm53FlashDraftDecodeStrategy(object(), _binding())
            strategy._owned_keys.add("bs2")
            error = {"local": KeyError("broken"), "peer": None, "decline": ValueError("unsupported")}[failure]
            votes = [True, True] + ([True, False] if failure == "decline" else [False])
            with (
                self.subTest(failure=failure),
                patch.object(drt, "_prepare_glm53_flash_draft_collectives", return_value=True),
                patch.object(drt, "static_tuning_enabled", return_value=True),
                patch.object(drt, "use_flash_prepared_collectives", return_value=nullcontext()),
                patch.object(drt.Glm53FlashDraftSuffixSession, "capture_native_carried", side_effect=error, return_value=candidate) as capture,
                patch.object(drt, "all_admit", side_effect=votes) as vote,
            ):
                if failure == "decline":
                    strategy._capture_suffix(backend, NS(eagle_worker=worker), worker, "bs2", batch)
                    self.assertEqual(vote.call_args_list[2:], [call(True), call(False)])
                else:
                    with self.assertRaisesRegex(RuntimeError, "Draft suffix capture failed on a TP rank for bs2") as caught:
                        strategy._capture_suffix(backend, NS(eagle_worker=worker), worker, "bs2", batch)
                    self.assertIs(caught.exception.__cause__, error)
                    self.assertEqual(vote.call_args_list[2:], [call(failure == "peer")])
                self.assertTrue(capture.call_args.kwargs["tuning_enabled"])
                old.close.assert_called_once_with()
                self.assertEqual(candidate.close.call_count, int(failure == "peer"))
                self.assertFalse(backend._sessions or strategy._owned_keys)

    def test_suffix_tuning_failure_does_not_publish(self):
        self.enterContext(_stub_bladert_capture())
        drt = self._draft_module()
        _draft_host(self, drt)
        strategy = drt.Glm53FlashDraftDecodeStrategy(object(), _binding())
        backend = NS(_sessions={}, _device_module=MagicMock())
        runtime = MagicMock()
        session = sess.StaticSession((torch.zeros(1),), (), runtime)
        candidate = drt.Glm53FlashDraftSuffixSession(session, 5, None, (3,) * 4)
        candidate.warmup_triton_stage = MagicMock()
        batch = NS(spec_info=NS(hidden_states=torch.zeros(2, 8)))

        def fail(*args, **kwargs):
            self.assertFalse(backend._sessions or strategy._owned_keys)
            raise RuntimeError("tuning failed")

        with (
            patch.object(drt, "_prepare_glm53_flash_draft_collectives", return_value=True),
            patch.object(drt, "use_flash_prepared_collectives", return_value=nullcontext()),
            patch.object(drt.Glm53FlashDraftSuffixSession, "capture_native_carried", return_value=candidate),
            patch.object(drt, "all_admit", side_effect=bool),
            patch.object(sess, "run_static_tuning", side_effect=fail),
            self.assertRaisesRegex(RuntimeError, "tuning failed"),
        ):
            worker = NS(speculative_num_steps=5)
            strategy._capture_suffix(backend, NS(eagle_worker=worker), worker, "bs2", batch)
        self.assertFalse(backend._sessions or strategy._owned_keys)
        backend._device_module.synchronize.assert_called_once_with()
        candidate.warmup_triton_stage.assert_called_once_with(batch)
        runtime.close.assert_called_once_with()

    @unittest.skipUnless(find_spec("bladert") and find_spec("torch_npu"), "requires native collectives")
    def test_prepare_collectives_declines_on_plan_kernel_or_backend_mismatch(self):
        from sgl_npu_mega.operators.collectives.provider import NativeCollectives

        head, tpl = NS(tp_size=2, num_embeddings_per_partition=64), torch.zeros(1, dtype=torch.int64)

        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        artifact = Path(tmp.name) / "k.bin"
        artifact.write_bytes(b"kernel")

        def run_case(*, mismatch: str | None = None, backend: str = "gloo", include_gather=False, prepare_error=None, gather_error=None):
            kern = NS(entry="mk_p2p_allreduce_push_twoshot_bfloat16", artifact=artifact, blocks=64, sync_all=False, fixed_vector_lanes=True, outputs=[("sum", (96, 4096), torch.bfloat16)])
            prep_ar = MagicMock(side_effect=prepare_error) if prepare_error is not None else MagicMock(return_value=kern)
            inst = MagicMock(spec=NativeCollectives)
            inst.prepare_all_reduce = prep_ar
            inst.prepare_all_gather.return_value = kern
            inst.prepare_all_gather.side_effect = gather_error
            calls = [0]
            def fake_ag(peers, local, group=None):
                idx = calls[0]; calls[0] += 1
                peers[0].copy_(local); peers[1].copy_(local)
                if (mismatch == "plan" and idx == 0) or (mismatch == "kernel" and idx == 1):
                    peers[1][0] ^= 0xFF
            admit = MagicMock(side_effect=bool)
            with (
                fixtures.tp_group(backend),
                patch.object(NativeCollectives, "supports_group", return_value=True) as supports,
                patch.object(NativeCollectives, "create", return_value=inst) as create,
                patch("sgl_npu_mega.integration.routing.all_admit", admit),
                patch("torch.distributed.all_gather", side_effect=fake_ag),
            ):
                ok = sess.prepare_collectives(head, tpl, (96, 4096), torch.bfloat16, torch.bfloat16, role="Verify", include_gather=include_gather)
            if backend == "gloo":
                supports.assert_called_once()
                if mismatch == "plan":
                    create.assert_not_called()
                else:
                    create.assert_called_once()
                    self.assertIs(create.call_args.args[0], supports.call_args.args[0])
            return ok, inst, admit

        ok, inst, _ = run_case()
        self.assertTrue(ok); inst.prepare_all_reduce.assert_called_once()
        ok_p, inst_p, _ = run_case(mismatch="plan")
        self.assertFalse(ok_p); inst_p.prepare_all_reduce.assert_not_called()
        ok_k, inst_k, _ = run_case(mismatch="kernel")
        self.assertFalse(ok_k); inst_k.prepare_all_reduce.assert_called_once()
        ok_ng, inst_ng, admit_ng = run_case(backend="hccl")
        self.assertFalse(ok_ng); admit_ng.assert_not_called(); inst_ng.prepare_all_reduce.assert_not_called()
        ok, inst, _ = run_case(include_gather=True)
        self.assertTrue(ok)
        self.assertEqual(inst.prepare_all_gather.call_args.args[0].shape, (96, 64))
        ok, inst, _ = run_case(include_gather=True, gather_error=NotImplementedError("CCU limit"))
        self.assertFalse(ok)
        inst.prepare_all_gather.assert_called_once()
        # OSError / ValueError from ELF/resource parsing decline cleanly through TP voting.
        for err in (OSError("missing elf"), ValueError("bad elf header")):
            ok_err, inst_err, _ = run_case(prepare_error=err)
            self.assertFalse(ok_err); inst_err.prepare_all_reduce.assert_called_once()
        # Unexpected errors synchronize via all_admit(False) and re-raise uniformly.
        with self.assertRaisesRegex(RuntimeError, "collective preparation failed"):
            run_case(prepare_error=KeyError("unexpected"))


class TestFlashDraftSteps(unittest.TestCase):
    def setUp(self):
        enter = self.enterContext
        package = import_module("sgl_npu_mega.models.glm53_flash")
        enter(patch.dict(vars(package)))
        enter(patch.dict(vars(import_module("sgl_npu_mega.integration"))))
        self.drt = TestFlashP2PLanes._draft_module()
        self.draft, _ = _draft_host(self, self.drt)
        self.active = None
        self.capturing = MagicMock(return_value=False)
        mods = {
            "sglang.srt.model_executor.runner_utils.capture_mode": NS(get_is_capture_mode=self.capturing),
            "sglang.srt.runtime_context": NS(get_parallel=MagicMock()),
            "sglang.srt.hardware_backend.npu.attention.ascend_dsa_backend": NS(AscendDSAAttnBackend=NS),
            "sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend": NS(NPUCudaGraphBackend=_HostBackend),
            "sglang.srt.model_executor.forward_context": NS(
                ForwardContext=NS, forward_context=nullcontext, get_forward_context=MagicMock(), get_attn_backend=lambda: self.active,
            ),
            "sglang.srt.model_executor.model_runner": NS(ModelRunnerOutput=NS),
            "sglang.srt.layers.logits_processor": NS(LogitsProcessorOutput=NS),
            "sglang.srt.speculative.eagle_draft_cuda_graph_runner": NS(EAGLEDraftCudaGraphRunner=NS),
            f"{package.__name__}.glm53_flash_mtp_runtime": self.drt,
            f"{package.__name__}.operators.glm53_flash_native_contracts": NS(glm53_flash_default_native_ops=lambda: {}),
        }
        if find_spec("bladert") is None:
            mods["bladert.graph.capture"] = NS(UnsupportedNativeCapture=type("UnsupportedNativeCapture", (RuntimeError,), {}))
        enter(_patch_modules(mods))
        from sgl_npu_mega.integration.graph_backend import MegaGraphBackend

        self.backend = bk = object.__new__(MegaGraphBackend)
        bk._step_sessions, bk._output_copies, bk._device_module = {}, {}, MagicMock()
        bk.capture_native, bk.replay_native = MagicMock(), MagicMock(return_value="native")
        bk.can_run_native = MagicMock(return_value=True)
        self.latent = torch.zeros(2, 512, 1, 512, dtype=torch.bfloat16)
        pool = NS(get_kv_buffer=lambda _: (self.latent, None))
        req = NS(req_to_token=torch.arange(2048, dtype=torch.int32).view(2, 1024))
        self.backends = [NS(token_to_kv_pool=pool, req_to_token_pool=req, page_size=512, speculative_step_id=i) for i in range(2)]
        attn = NS(layer_id=0, should_run_indexer=lambda _: False)
        dr = NS(model=NS(model=NS(decoder=NS(self_attn=attn))), token_to_kv_pool=pool, forward=MagicMock())
        dr.model.lm_head = object()
        dr.model.logits_processor = MagicMock(side_effect=lambda ids, hidden, head, live, extra: NS(
            next_token_logits=hidden[:, :8].float(), hidden_states=hidden,
        ))
        self.outputs, self.staged = [], []
        self.worker = fixtures.draft_worker(
            steps=3, draft_runner=dr, draft_forward=self.host_loop, hot_token_id=None,
            index_share_for_mtp_iteration=True, draft_attn_backend=NS(attn_backends=self.backends),
        )
        self.native_forward = dr.forward
        bk._decode_runner = NS(eagle_worker=self.worker, raw_bs=2)
        seed = NS(topk_index=torch.tensor([[1], [2]]), topk_p=torch.ones(2, 1),
                  hidden_states=torch.zeros(2, 4096, dtype=torch.bfloat16), dsa_topk_indices=torch.ones(2, 2051, dtype=torch.int32))
        self.batch = NS(
            batch_size=2, spec_info=seed, positions=torch.tensor([11, 21]), forward_mode=NS(is_decode=lambda: True),
            seq_lens=torch.tensor([11, 21]), seq_lens_cpu=[11, 21], req_pool_indices=torch.tensor([1, 0]),
            out_cache_loc=torch.arange(6, dtype=torch.int32), out_cache_loc_is_physical=True,
            sampling_info=NS(facts=NS(all_greedy=False)),
        )
        self.binding = bk.npu_binding = _binding("stepwise", steps=3)
        self.binding.constraints.max_window = 1024
        self.worker.draft_attn_backend.init_forward_metadata = MagicMock()
        dr.canary_manager = None
        bk._decode_runner = _runner(self.worker, bk, 2, 2)
        self.worker.draft_runtime = self.draft.NpuEagleDraftRuntime(self.worker, self.binding)
        self.worker.draft_runtime.bind_draft_graphs(bk._decode_runner)
        projection = MagicMock(borrowed=(), side_effect=lambda embedding, hidden: embedding + hidden)
        embed = MagicMock(borrowed=(), side_effect=lambda ids: ids[:, None].bfloat16())
        decoder = MagicMock(borrowed=(), side_effect=lambda hidden, *args: hidden)
        self.head = MagicMock(borrowed=(), side_effect=lambda hidden: hidden[:, :8].clone())
        mla = NS(borrowed=(), latent=self.latent, cache_writes=(self.latent,))
        self.assemble = enter(patch.object(self.drt, "_assemble_glm53_flash_draft_components",
                                           return_value=(attn, NS(borrowed=()), mla, decoder, self.head, embed, {})))
        self.vote = enter(patch.object(self.drt, "all_admit", side_effect=bool))
        enter(patch.object(self.draft, "all_admit", self.vote))
        self.prepare_collectives = self.drt._prepare_glm53_flash_draft_collectives
        self.prepare = enter(patch.object(self.drt, "_prepare_glm53_flash_draft_collectives", return_value=True))
        enter(patch.object(self.drt, "use_flash_prepared_collectives", side_effect=nullcontext))
        self.tune = enter(patch.object(sess, "run_static_tuning"))
        self.runtime = MagicMock()
        enter(patch.object(sess, "_capture_recorded_graph", side_effect=self.record))
        bk._strategy = self.drt.Glm53FlashDraftStepStrategy(projection, self.binding)
        self.addCleanup(bk._strategy.cleanup, bk)

    def record(self, record, roots, output_tensors, **kwargs):
        self.assertIs(kwargs["required_writes"][0], self.latent)
        self.assertEqual(kwargs["shape"], {"batch_size": 2, "input_ids": [2], "num_spec_steps": 1})
        outputs = record(None)

        def run():
            self.staged.append(tuple(t.clone() for t in roots[:7]))
            for dst, src in zip(outputs, record(None)):
                dst.copy_(src)

        self.runtime.run.side_effect = run
        return self.runtime, outputs

    def run_round(self, batch):
        # SGLang owns the live batch and calls can_run_graph before padding.
        live = copy(batch)
        live.spec_info, live.positions = copy(batch.spec_info), batch.positions.clone()
        if self.backend._decode_runner.can_run_graph(live):
            return self.backend.replay(2, live)
        return self.worker.draft_forward(live, greedy=False)

    def host_loop(self, batch, *, greedy):
        self.assertFalse(greedy)
        slots = batch.out_cache_loc.view(2, 3).t().contiguous()
        ids = batch.spec_info.topk_index.flatten()
        for i, self.active in enumerate(self.backends):
            batch.input_ids, batch.out_cache_loc = ids, slots[i]
            output = self.worker.draft_runner.forward(batch).logits_output
            self.outputs.append(output)
            batch.spec_info.hidden_states = output.hidden_states
            ids = ids + 1
            batch.positions.add_(1)
        batch.spec_info.dsa_topk_indices = None
        return "host-sampled"

    def test_step_leaves_vocab_gather_to_host(self):
        self.worker.draft_runner.model.lm_head = NS(tp_size=8, num_embeddings_per_partition=19360)
        self.worker.draft_runner.model.logits_processor.vocab_size = 154880
        hidden = torch.empty(16, 4096, dtype=torch.bfloat16)
        with patch.object(sess, "prepare_collectives", return_value=True) as prepare:
            self.prepare_collectives(self.worker, hidden, stepwise=True)
            self.assertFalse(prepare.call_args.kwargs["include_gather"])
            self.assertEqual(prepare.call_args.kwargs["extra_gather_shapes"], ())
            self.prepare_collectives(self.worker, hidden)
            self.assertFalse(prepare.call_args.kwargs["include_gather"])
            self.assertEqual(prepare.call_args.kwargs["extra_gather_shapes"], (((1, 80), torch.bfloat16),))

    def test_step_capture_replay_and_cleanup(self):
        bk, batch = self.backend, self.batch
        hook = MagicMock()
        bk.capture_one(2, self.host_loop, batch, hook)
        bk.capture_native.assert_called_once_with(2, self.host_loop, batch, hook)
        self.assertTrue(bk.can_run(batch, 2))
        self.assertTrue(self.prepare.call_args.kwargs["stepwise"] and self.assemble.call_args.kwargs["stepwise"])
        self.tune.assert_called_once_with(2, self.runtime, enabled=compat.static_tuning_enabled, post_warmup_hook=hook, tag="Draft step")
        session, _ = bk.get_draft_step_graph(2)
        self.assertEqual(session.bound_inputs, {4})
        batch.out_cache_loc = batch.out_cache_loc.long()
        self.vote.reset_mock()
        self.assertEqual(self.run_round(batch), "host-sampled")
        self.vote.assert_not_called()
        self.native_forward.assert_not_called()
        self.head.assert_not_called()
        processor = self.worker.draft_runner.model.logits_processor
        self.assertEqual(processor.call_count, 2)
        for args, _ in processor.call_args_list:
            self.assertIs(args[2], self.worker.draft_runner.model.lm_head)
            self.assertIsNone(args[4])
        self.assertEqual(self.runtime.run.call_count, 2)
        for i, ((ids, previous, slots, pages, query, lengths, carry), out) in enumerate(zip(self.staged, self.outputs)):
            self.assertEqual(ids.tolist(), [1 + i, 2 + i])
            self.assertEqual(previous[:, 0].tolist(), [i, 2 * i])
            self.assertEqual(slots.tolist(), [i, 3 + i])
            self.assertEqual(pages.tolist(), [[2, 3], [0, 1]])
            self.assertEqual(query.tolist(), [1, 2])
            self.assertEqual(lengths.tolist(), [12 + i, 22 + i])
            self.assertTrue(torch.equal(carry, batch.spec_info.dsa_topk_indices))
            self.assertEqual(out.next_token_logits.shape, (2, 8))
            self.assertEqual(out.next_token_logits.dtype, torch.float32)
            self.assertEqual(out.next_token_logits[:, 0].tolist(), [[1, 2], [3, 5]][i])
            self.assertEqual(out.hidden_states.shape, (2, 4096))
            self.assertNotEqual(out.next_token_logits.data_ptr(), session.outputs[0].data_ptr())
            self.assertNotEqual(out.hidden_states.data_ptr(), session.outputs[0].data_ptr())
        self.assertEqual(batch.positions.tolist(), [11, 21])
        self.assertEqual(batch.out_cache_loc.numel(), 6)
        self.assertFalse(batch.spec_info.hidden_states.any())
        bk.cleanup()
        self.assertIs(self.worker.draft_runner.forward, self.native_forward)
        self.assertEqual(self.worker.draft_forward, self.host_loop)
        self.assertEqual(self.run_round(batch), "native")
        self.assertFalse(bk._step_sessions)
        self.runtime.close.assert_called_once_with()

    def test_step_uses_bound_physical_page_size(self):
        self.latent = self.latent.view(-1, 128, 1, 512)
        self.assemble.return_value[2].latent = self.latent
        self.assemble.return_value[2].cache_writes = (self.latent,)
        for attention in self.backends:
            attention.page_size = 128
        self.backend.capture_one(2, self.host_loop, self.batch)
        self.assertEqual(self.run_round(self.batch), "host-sampled")
        self.assertEqual(self.staged[0][3].tolist(), [list(range(8, 16)), list(range(8))])
        for attention in self.backends:
            attention.page_size = 512
        with patch.object(self.binding, "vote_mode", "always"):
            self.assertEqual(self.run_round(self.batch), "native")

    def test_capture_tail_hook_and_host_logits(self):
        bk, batch = self.backend, self.batch
        runner = bk._decode_runner
        runner.model_runner = NS(capture_tail_hooks=[])

        def capture(*args):
            (hook,) = runner.model_runner.capture_tail_hooks
            hook(runner, None, batch, 2)
            hook(object(), None, None, 0)

        bk.capture_native.side_effect = capture
        bk.capture_one(2, self.host_loop, None)
        self.assertFalse(runner.model_runner.capture_tail_hooks)
        self.assertEqual(len(bk.get_draft_step_graph(2)[0].outputs), 1)
        self.capturing.return_value = True
        self.assertEqual(self.run_round(batch), "native")
        self.runtime.run.assert_not_called()
        self.capturing.return_value = False
        self.assertEqual(self.run_round(batch), "host-sampled")
        self.assertEqual(self.worker.draft_runner.model.logits_processor.call_count, 2)
        bk.capture_native.side_effect = RuntimeError("native capture")
        with self.assertRaisesRegex(RuntimeError, "native capture"):
            bk.capture_one(2, self.host_loop, None)
        self.assertFalse(runner.model_runner.capture_tail_hooks)

    def test_round_declines_before_any_step(self):
        bk, batch = self.backend, self.batch
        bk.capture_one(2, self.host_loop, batch)
        for obj, field, bad in (
            (batch, "batch_size", 1), (batch, "out_cache_loc_is_physical", False),
            (batch, "out_cache_loc", torch.arange(2)), (batch, "seq_lens_cpu", [1024, 1]),
            (batch.spec_info, "dsa_topk_indices", None), (batch.spec_info, "hidden_states", torch.zeros(2, 8)),
            (self.backends[1], "speculative_step_id", 0), (self.backends[1], "page_size", 128),
        ):
            with self.subTest(field=field), patch.object(obj, field, bad), patch.object(self.binding, "vote_mode", "auto", create=True):
                self.assertEqual(self.run_round(batch), "native")
        self.vote.side_effect = lambda ready: False
        with patch.object(self.binding, "vote_mode", "always", create=True):
            self.assertEqual(self.run_round(batch), "native")
        self.runtime.run.assert_not_called()
        self.native_forward.assert_not_called()

    def test_asymmetric_step_readiness_and_address_errors(self):
        bk = self.backend
        bk.capture_one(2, self.host_loop, self.batch)
        session, guard = bk.get_draft_step_graph(2)
        self.vote.reset_mock()
        with patch.object(session, "accepts", return_value=False), self.assertRaisesRegex(RuntimeError, "local inputs"):
            self.run_round(self.batch)
        error = AddressChangedError("storage drift")
        with patch.object(guard, "verify", side_effect=error), self.assertRaises(AddressChangedError) as caught:
            self.run_round(self.batch)
        self.assertIs(caught.exception, error)
        with patch.object(self, "latent", self.latent.clone()), self.assertRaises(AddressChangedError):
            self.run_round(self.batch)
        bk.replay_native.assert_not_called()
        self.vote.assert_not_called()
        for ready in (False, True):
            self.vote.side_effect = lambda local: False
            with patch.object(session, "accepts", return_value=ready), patch.object(self.binding, "vote_mode", "auto", create=True):
                self.assertEqual(self.run_round(self.batch), "native")
        self.assertEqual(self.vote.call_args_list, [call(False), call(True)])
        self.runtime.run.assert_not_called()

    def test_peer_tuning_failure_discards_candidate_and_old_bucket(self):
        bk = self.backend
        bk.capture_one(2, self.host_loop, self.batch)
        self.vote.side_effect = [True, True, True, False]
        with self.assertRaisesRegex(RuntimeError, "publication failed on a TP rank"):
            bk.capture_one(2, self.host_loop, self.batch)
        self.assertFalse(bk._step_sessions)
        self.assertEqual(self.runtime.close.call_count, 2)

    def test_recapture_decline_and_peer_failure_release_sessions(self):
        bk = self.backend
        bk.capture_one(2, self.host_loop, self.batch)
        self.assemble.side_effect = ValueError("unsupported layout")
        bk.capture_one(2, self.host_loop, self.batch)
        self.runtime.close.assert_called_once_with()
        self.assertEqual(self.run_round(self.batch), "native")
        self.assemble.side_effect = None
        self.vote.side_effect = [True, False]
        with self.assertRaisesRegex(RuntimeError, "TP rank"):
            bk.capture_one(2, self.host_loop, self.batch)
        self.assertFalse(bk._step_sessions)
        self.assertEqual(self.runtime.close.call_count, 2)

    def test_step_capture_logs_timing_and_decline(self):
        self.backend._device_module.memory_allocated.side_effect = [0, 2 * 1024 * 1024]
        self.assemble.side_effect = ValueError("unsupported layout")
        with self.assertLogs(self.drt.logger, level="INFO") as logs:
            self.backend.capture_one(2, self.host_loop, self.batch)
        self.assertIn("WARNING", logs.output[0])
        self.assertIn("admitted=False capture_ms=", logs.output[-1])
        self.assertIn("mem_delta_mb=2.0", logs.output[-1])

    def test_step_tuning_error_does_not_publish_or_leak(self):
        self.tune.side_effect = ValueError("invalid tuning configuration")
        with self.assertRaisesRegex(ValueError, "invalid tuning"):
            self.backend.capture_one(2, self.host_loop, self.batch)
        self.assertFalse(self.backend._step_sessions)
        self.runtime.close.assert_called_once_with()
        self.assertEqual(self.run_round(self.batch), "native")

    def test_bridge_modes_and_seed_only_fallback(self):
        from sgl_npu_mega.models.glm53_flash import glm53_flash_sglang_bridge as bridge

        model = NS(model=NS(_project_with_target_hidden=MagicMock(), embed_tokens=fixtures.replicated_embedding(),
                            decoder=NS(self_attn=NS(layer_id=0))))
        runner = self.backend._decode_runner
        for mode in ("stepwise", "fused"):
            self.binding.draft_mode = mode
            with patch.object(bridge, "draft_mode", return_value=mode), patch.object(bridge, "DraftProjection"):
                reasons, handle = bridge.accept(model, self.worker.draft_runner.token_to_kv_pool, draft=True, steps=3)
                self.assertFalse(reasons)
                if mode == "fused":
                    self.worker.draft_runtime = NS(npu_binding=self.binding)
                    self.assertIsInstance(handle.graph_strategy(runner, self.binding), self.drt.Glm53FlashDraftDecodeStrategy)
                    self.binding.steps = 1
                    self.assertIsNone(handle.graph_strategy(runner, self.binding))
                    self.assertIsNone(bridge.accept(model, None, draft=True, steps=1)[1])
                else:
                    self.assertIsInstance(handle.graph_strategy(runner, self.binding), self.drt.Glm53FlashDraftStepStrategy)


class TestDraftRuntimeStagingAndContracts(unittest.TestCase):
    def test_draft_round_vote_exact_bucket_and_admit(self):
        drt = TestFlashP2PLanes._draft_module()
        draft, backend_type = _draft_host(self, drt)
        worker = fixtures.draft_worker(hot_token_id=None, draft_attn_backend=NS())
        binding = _binding()
        rt = draft.NpuEagleDraftRuntime(worker, binding)
        bk = object.__new__(backend_type)
        key = type("Key", (), {"size": 4})()
        bk._sessions = {key: MagicMock()}
        bk.npu_binding, bk.replay_native = binding, MagicMock(return_value="native")
        runner = bk._decode_runner = _runner(worker, bk, key, 4)
        runner.raw_bs = 3
        rt.bind_draft_graphs(runner)
        fb = NS(batch_size=3, spec_info=object(), forward_mode=NS(is_idle=lambda: False))
        with patch.object(draft, "is_plain_greedy", return_value=True), patch.object(draft, "all_admit", side_effect=bool) as vote:
            for mode in ("replicated", "always"):
                binding.vote_mode = mode
                runner.can_run_graph(fb)
                rt.begin_draft_round(runner=runner, batch=NS(seq_lens_cpu=[100] * 3), draft_input=fb.spec_info)
                self.assertEqual(bk.replay(key, fb), "native")
                self.assertIsNone(rt._prepared_batch)
                if mode == "replicated":
                    vote.assert_not_called()
                else:
                    vote.assert_called_once_with(False)
            bk._sessions[key].replay.assert_not_called()
            fb.batch_size = 1
            for seqs, exp in (([100], True), ([262140], True), ([0], False), ([262141], False), (None, False)):
                self.assertEqual(draft.can_decode(binding, NS(seq_lens_cpu=seqs, reqs=[None]), fb, None), exp)

        # Full-bucket staging rejects shifted aliases and short tensors.
        rows, steps = 4, 5
        bufs = fixtures.draft_buffers(8, topk=32, seq_lens=torch.zeros(8, dtype=torch.int64), req_pool_indices=torch.zeros(8, dtype=torch.int64),
                                      positions=torch.zeros(8, dtype=torch.int64), out_cache_loc=torch.zeros(8 * steps, dtype=torch.int64))
        s_in = NS(topk_index=torch.ones((rows, 1), dtype=torch.int64), hidden_states=bufs.hidden_states[2:2 + rows], dsa_topk_indices=torch.ones((rows, 32), dtype=torch.int32))
        fb4 = NS(batch_size=rows, spec_info=s_in, seq_lens=torch.ones(rows, dtype=torch.int64), req_pool_indices=torch.arange(rows, dtype=torch.int64), positions=torch.arange(rows, dtype=torch.int64), out_cache_loc=torch.arange(rows * steps, dtype=torch.int64))
        staged = drt._host_staged_draft_batch(NS(buffers=bufs, speculative_num_steps=steps), fb4, rows, rows, steps=steps)
        self.assertIsNone(staged)
        self.assertIsNone(drt._host_staged_tensor(torch.zeros((1, 16), dtype=torch.bfloat16), bufs.hidden_states, rows))

        # Re-capture of an existing shape_key that fails eligibility must evict and close the stale session.
        stale = MagicMock()
        dev_mod = MagicMock()
        bk2 = NS(_sessions={4: stale}, _decode_runner=NS(eagle_worker=None, model_runner=None), _device_module=dev_mod, capture_native=MagicMock())
        st2 = drt.Glm53FlashDraftDecodeStrategy(object())
        st2._owned_keys.add(4)
        with patch.object(drt, "all_admit", return_value=False):
            st2.capture_one(bk2, 4, lambda: None, capture_inputs=None)
        self.assertNotIn(4, bk2._sessions)
        self.assertNotIn(4, st2._owned_keys)
        dev_mod.synchronize.assert_called_once()
        stale.close.assert_called_once()

    def test_draft_triton_staging_npu_graph_and_native_contracts(self):
        fixtures.require_host_deps(self)
        from sgl_npu_mega.models.glm53_flash import glm53_flash_layer as layer_mod, glm53_flash_moe as moe_mod, glm53_flash_mtp_runtime as drt
        from sgl_npu_mega.models.glm53_flash.operators.glm53_flash_native_contracts import Glm53FlashDraftBF16MatMul, Glm53FlashQuantBatchMatmulV3, Glm53FlashRouterMatMul, glm53_flash_default_native_ops
        from sgl_npu_mega.operators.ascendc.moe_init_routing import DIRECT_ROUTE_MAX_ROUTES

        rows, steps, page_cols = 4, 5, 8
        token_pages = torch.zeros((16, 4096), dtype=torch.int32)[:, ::512]
        q_len = torch.arange(1, rows + 1, dtype=torch.int32)
        targets = (torch.zeros(rows, dtype=torch.int64), torch.zeros((rows, 16), dtype=torch.bfloat16), *(torch.zeros(rows, dtype=torch.int32) for _ in range(4)), *(x for _ in range(4) for x in (torch.zeros((rows, page_cols), dtype=torch.int32), q_len.clone(), torch.zeros(rows, dtype=torch.int32))), torch.zeros((rows, 32), dtype=torch.int32))
        unit = drt.Glm53FlashDraftSuffixSession(NS(inputs=targets, bound_inputs={7, 10, 13, 16}), steps, None, (3, 3, 3, 3))
        plan = (rows, rows, NS(type="npu"), token_pages, 512, torch.arange(rows, dtype=torch.int32), torch.full((rows,), 100, dtype=torch.int32), (1, 2, 3, 4), torch.arange(rows, dtype=torch.int64), torch.zeros((rows, 16), dtype=torch.bfloat16), torch.arange(1, rows * steps + 1, dtype=torch.int64), torch.ones((rows, 32), dtype=torch.int32), q_len)

        called = []
        class _FakeK:
            def __getitem__(self, g): return lambda *a: called.append(("run", g, a[-5:]))
            def warmup(self, *a, grid=None): called.append(("warmup", grid, a[-5:]))
        with patch.object(drt, "triton", object()), patch.object(drt, "_stage_draft_suffix_4step_kernel", _FakeK(), create=True):
            self.assertTrue(unit._try_stage_fast_triton(plan, warmup=True) and int(targets[0].sum()) == 0)
            self.assertTrue(unit._try_stage_fast_triton(plan) and called[-1] == ("run", (rows,), (page_cols, 512, steps, 8, False)))
            torch.testing.assert_close(targets[0], plan[8])
            unit.session.bound_inputs.add(2); self.assertFalse(unit._try_stage_fast_triton(plan)); unit.session.bound_inputs.remove(2)
            eager_hits = []
            unit._stage_fast_eager = lambda p: eager_hits.append(p)
            class _FailK:
                def __getitem__(self, g):
                    def _f(*_a): raise RuntimeError("boom")
                    return _f
            with patch.object(drt, "_stage_draft_suffix_4step_kernel", _FailK(), create=True):
                unit._stage_fast_body(plan); unit._stage_fast_body(plan)
            self.assertTrue(unit._triton_stage_disabled and len(eager_hits) == 2)

        # Native contracts: QuantBatchMatmulV3, Router pure-Cube, direct route, tile guard.
        self.assertIs(glm53_flash_default_native_ops()["npu::npu_quant_matmul"], Glm53FlashQuantBatchMatmulV3)
        self.assertEqual((DIRECT_ROUTE_MAX_ROUTES, moe_mod._DIRECT_ROUTE_MAX_ROUTES), (128, 512))
        for op in Glm53FlashRouterMatMul:
            cv = op.variants[0][1]
            self.assertEqual((cv.core_num, cv.contract.get("workspace_count"), cv.contract.get("independent_cube")), (18, 0, True))
        self.assertTrue(all(op.variants[0][1].contract["workspace_count"] == 0 for op in Glm53FlashDraftBF16MatMul))
        for cores in (56, 64, 72):
            with patch("sgl_npu_mega.operators.native.toolkit._vector_core_count", return_value=cores) as query:
                self.assertEqual([layer_mod._dense_rms_mx_quant_tile_supported(r, NS(index=3))
                                  for r in (48, cores, 96, cores * 2)], [True, True, False, True])
                query.assert_called_with(3)
        with patch("sgl_npu_mega.operators.native.toolkit._vector_core_count", side_effect=OSError):
            self.assertFalse(layer_mod._dense_rms_mx_quant_tile_supported(16, NS(index=0)))


if __name__ == "__main__":
    unittest.main()
