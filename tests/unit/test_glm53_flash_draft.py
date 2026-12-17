"""Unit tests for GLM-5.3-Flash Draft runtime/staging, steps, and P2P lane policy."""

from __future__ import annotations

import os
import sys
import unittest
from contextlib import ExitStack, contextmanager, nullcontext
from copy import copy
from importlib import import_module
from importlib.util import find_spec
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import torch

try:
    import triton  # noqa: F401  # Keep native Triton backend loaded outside temporary sys.modules patches.
except ImportError:  # pragma: no cover
    pass

from sgl_npu_mega.integration.tensor_bind import AddressChangedError
from sgl_npu_mega.models.glm53_flash import glm53_flash_bridge as bridge
from sgl_npu_mega.models.glm53_flash import glm53_flash_session as sess

fixtures = import_module(".graph_backend_fixtures", __package__) if __package__ else import_module("graph_backend_fixtures")


@contextmanager
def _patch_modules(mods):
    """Restore parent package attributes as well as the module table."""
    with ExitStack() as stack:
        parents = {name[:i] for name in mods for i, char in enumerate(name) if char == "."}
        for name in parents:
            if (parent := sys.modules.get(name)) is not None:
                stack.enter_context(patch.dict(vars(parent)))
        with patch.dict(sys.modules, mods):
            yield


def _stub_bladert_capture():
    if find_spec("bladert") is not None:
        return nullcontext()
    return _patch_modules({"bladert.graph.capture": NS(UnsupportedNativeCapture=NotImplementedError)})


def _load_draft():
    if find_spec("sglang") is not None:
        return import_module("sgl_npu_mega.models.glm53_flash.glm53_flash_mtp_runtime")
    with (
        patch.dict(vars(import_module("sgl_npu_mega.integration"))),
        patch.dict(vars(import_module("sgl_npu_mega.models.glm53_flash"))),
        patch.dict(sys.modules, {"sglang.srt.runtime_context": NS(get_parallel=MagicMock())}),
    ):
        return import_module("sgl_npu_mega.models.glm53_flash.glm53_flash_mtp_runtime")


drt = _load_draft()


class _HostBackend:
    def cleanup(self):
        pass


class _HostDraft:
    def bind_draft_graphs(self, runner):
        return frozenset()


def _draft_host(case):
    """Keep SGLang stand-ins local while running real plugin dispatch."""
    enter = case.enterContext
    package = import_module("sgl_npu_mega.models.glm53_flash")
    enter(patch.dict(vars(package)))
    enter(patch.dict(vars(import_module("sgl_npu_mega.integration"))))
    enter(_patch_modules({
        drt.__name__: drt,
        "sglang.srt.runtime_context": NS(get_parallel=MagicMock()),
        "sglang.srt.speculative.eagle_megakernel": NS(EagleDraftRuntime=_HostDraft),
        "sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend": NS(NPUCudaGraphBackend=_HostBackend),
        "sglang.srt.model_executor.forward_context": NS(
            ForwardContext=NS, forward_context=MagicMock(side_effect=lambda *a, **kw: nullcontext()),
            get_forward_context=MagicMock(),
        ),
    }))
    for name in ("draft", "graph_backend"):
        sys.modules.pop("sgl_npu_mega.integration." + name, None)
    draft = import_module("sgl_npu_mega.integration.draft")
    graph = import_module("sgl_npu_mega.integration.graph_backend")
    return draft, graph.MegaGraphBackend


def _binding(mode="fused", steps=5, **kwargs):
    return NS(
        role="nextn", draft_mode=mode, steps=steps, pd_decode=False, runtime=object(), hit=MagicMock(),
        bridge=bridge.Glm53FlashNextNBridge(None, object()), constraints=NS(page_size=512, max_window=262144),
        vote_mode=kwargs.get("vote_mode", "replicated"),
    )


def _runner(worker, backend, key, rows, **kwargs):
    return NS(
        eagle_worker=worker, backend=backend, raw_bs=rows, capture_bs=[rows],
        _make_graph_key=lambda *a, **kw: key, _sampling_variant=lambda b: None,
        _resolve_attention_variant=lambda b, n: None, can_run_graph=lambda b: True,
        draft_attn_backend=worker.draft_attn_backend, **kwargs,
    )


def _draft_worker(steps=5, **kwargs):
    return NS(speculative_num_steps=steps, speculative_num_draft_tokens=steps + 1, topk=1,
              seed_dsa_topk_from_draft_extend=True, **kwargs)


def _draft_buffers(rows, *, hidden=16, topk=2051, **metadata):
    return NS(topk_index=torch.zeros(rows, 1, dtype=torch.int64), hidden_states=torch.zeros(rows, hidden, dtype=torch.bfloat16),
              dsa_seed_topk=torch.zeros(rows, topk, dtype=torch.int32), **metadata)


def _draft_batch(buffers, *, rows=None, clone=False, **metadata):
    def select(t):
        if rows is not None:
            t = t[:rows]
        return t.clone() if clone else t

    seed = NS(topk_index=select(buffers.topk_index), hidden_states=select(buffers.hidden_states),
              dsa_topk_indices=select(buffers.dsa_seed_topk))
    fields = {k: v for k, v in vars(buffers).items() if k not in ("topk_index", "hidden_states", "dsa_seed_topk")}
    return NS(batch_size=seed.topk_index.shape[0], spec_info=seed, **(fields | metadata))


class TestFlashDraftP2PLanes(unittest.TestCase):
    def test_draft_top1_packed_gather_matches_full_vocab(self):
        from sgl_npu_mega.models.glm53_flash.glm53_flash_target_graph import tp_local_top1

        head = NS(tp_size=8, num_embeddings_per_partition=19360)
        worker = NS(draft_runner=NS(model=NS(lm_head=head, logits_processor=NS(vocab_size=154880))))
        for rows in range(1, 17):
            hidden = torch.empty(rows, 4096, dtype=torch.bfloat16)
            with patch.object(sess, "prepare_collectives") as prepare:
                drt._prepare_glm53_flash_draft_collectives(worker, hidden)
            plan = prepare.call_args.kwargs
            self.assertFalse(plan["include_gather"])
            logits = torch.full((8, rows, 19360), -torch.inf, dtype=torch.bfloat16)
            logits[0, 0, :2] = logits[7, 0, -1] = 42
            if rows > 1:
                logits[7, 1, -1] = torch.inf
            if rows > 2:
                logits[2, 2, 6] = logits[5, 2, 0] = float("nan")
            if rows > 3:
                logits[1, 3, 9] = logits[3, 3, 5] = torch.inf
            # Row four is all -inf. Exercise an index whose low word is a BF16 NaN.
            if rows > 5:
                logits[1, 5, 0x7FC1 - 19360] = 1
            vals, ids = logits.max(dim=2)
            ids += torch.arange(8).view(8, 1) * 19360
            expected = logits.transpose(0, 1).reshape(rows, -1).argmax(1)
            self.assertEqual(expected[:5].tolist(), [0, 154879, 38726, 19369, 0][:rows])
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

    def test_top1_preflight_declines_when_disabled_or_vocab_is_padded(self):
        model = NS(lm_head=NS(tp_size=8, num_embeddings_per_partition=19360), logits_processor=NS())
        for enabled, rows, vocab in (("0", 4, 154880), ("1", 8, 154879)):
            model.logits_processor.vocab_size = vocab
            with patch.dict(os.environ, {"SGLANG_GLM53_FLASH_MK_DRAFT_LOCAL_TOP1": enabled}), patch.object(sess, "prepare_collectives") as prepare:
                drt._prepare_glm53_flash_draft_collectives(NS(draft_runner=NS(model=model)), torch.empty(rows, 4096))
            self.assertTrue(prepare.call_args.kwargs["include_gather"])
            self.assertEqual(prepare.call_args.kwargs["extra_gather_shapes"], ())

    def test_small_draft_select_uses_packed_collective_and_can_fall_back(self):
        from sgl_npu_mega.models.glm53_flash.glm53_flash_target_graph import DraftLogits

        head = NS(tp_size=2, num_embeddings_per_partition=8, embedding_dim=8,
                  weight=torch.eye(8, dtype=torch.bfloat16),
                  shard_indices=NS(org_vocab_start_index=0, org_vocab_end_index=8,
                                   added_vocab_start_index=0, added_vocab_end_index=0))
        for rows in (1, 4):
            hidden = torch.arange(rows * 8, dtype=torch.bfloat16).view(rows, 8)
            peer = hidden.flip(1)
            peer[:, 0] += 1
            full = torch.cat((hidden, peer), dim=1)
            for enabled in (True, False):
                def gather(local):
                    if enabled:
                        self.assertEqual(local.shape, (1, 5 * rows))
                        value, index = peer.max(1)
                        return torch.cat((local, torch.cat((value, (index + 8).view(torch.bfloat16))).view(1, -1)))
                    self.assertEqual(local.shape, (rows, 8))
                    return torch.cat((local, peer))

                logits = DraftLogits(head, rank=0, vocab_size=16, gather=gather, segmented_vocab_size=16,
                                     local_top1_enabled=enabled, local_top1_shard_width=8)
                self.assertTrue(torch.equal(logits.select(hidden), full.argmax(1)))

    def test_draft_page_storage_aliases_require_same_live_readonly_view(self):
        pages = torch.arange(8, dtype=torch.int32).view(2, 4)
        q = torch.arange(1, 3, dtype=torch.int32)
        kv = torch.ones_like(q)
        slots = tuple(torch.empty_like(q) for _ in range(4))
        hidden = torch.zeros((2, 8), dtype=torch.bfloat16)
        args = (None, None, None, None, q.to(torch.int64), hidden, slots)
        metadata = tuple((pages, q, kv + i) for i in range(4))
        with patch.object(sess, "_capture_recorded_graph", return_value=(None, ())):
            shared = sess.capture_draft_suffix(*args, step_inputs=metadata, borrowed=(), cache_writes=(),
                                               share_pages=True, static_query_lengths=q)
            separate = sess.capture_draft_suffix(*args, step_inputs=metadata, borrowed=(), cache_writes=(),
                                                 share_pages=False, static_query_lengths=q)
        self.assertEqual(shared.input_aliases, ((9, 6), (12, 6), (15, 6)))
        self.assertEqual(len({shared.inputs[i].data_ptr() for i in (6, 9, 12, 15)}), 1)
        self.assertEqual(len({separate.inputs[i].data_ptr() for i in (6, 9, 12, 15)}), 4)
        inputs = (*args[4:6], *slots, *(item for step in metadata for item in step))
        original_copy = sess.copy_into
        with patch.object(sess, "copy_into", wraps=original_copy) as copies:
            shared.stage(*inputs)
            self.assertEqual(sum(call.args[1] is pages for call in copies.call_args_list), 1)
        self.assertTrue(torch.equal(pages, shared.inputs[15]))
        different = list(inputs)
        different[12] = pages.clone()
        self.assertFalse(shared.accepts(*different))
        self.assertTrue(separate.accepts(*different))

    def test_p2p_preflight_and_capture_agree(self):
        provider = fixtures.collectives_module().provider
        self.enterContext(patch.dict(sys.modules, {"sgl_npu_mega.operators.collectives.provider": provider}))
        head = NS(tp_size=8, weight=NS(shape=(19360, 4096)))
        worker = NS(draft_runner=NS(model=NS(lm_head=head)))
        channel = object.__new__(provider.NativeCollectives)
        channel.device, channel.world = 0, 8
        channel._eligible = lambda *args: True
        channel._ensure_p2p, channel._ensure_p2p_twoshot = lambda group: "one", lambda group: "two"
        channel._p2p_metas = channel._p2p_domain = channel._p2p_twoshot_metas = channel._p2p_twoshot_domain = None
        channel._p2p_kernel = lambda kind, *args, **kw: (kind, kw["fixed_vector_lanes"])
        group = object()
        core_count = self.enterContext(patch.object(provider, "_vector_core_count"))
        # Rows, TP size, vector cores, OneShot limit in KiB, selected channel.
        draft = ((16, 8, 64, 64, "two"), (16, 8, 56, 192, "one"), (16, 4, 64, 192, "one"),
                 *((n, 8, 64, 192, "one") for n in (1, 4, 8)))
        # MTP5 Verify uses 24/48/96 BF16 rows for BS4/8/16 (192/384/768 KiB).
        verify = ((6, 8, 64, 192, "one"), (24, 8, 64, 192, "one"), (24, 8, 56, 192, "one"),
                  (24, 4, 64, 192, "one"), (48, 8, 64, 192, "two"), (96, 8, 64, 192, "two"))
        for suffix, cases in ((True, draft), (False, verify)):
            for rows, tp, cores, limit, expected in cases:
                head.tp_size, core_count.return_value = tp, cores
                hidden = NS(shape=(rows, 4096), device=NS(type="npu", index=0), dtype=torch.bfloat16)
                sample = torch.empty(hidden.shape, dtype=hidden.dtype)
                if suffix:
                    device = drt._suffix_p2p_device(worker, hidden)
                    with patch.object(sess, "prepare_collectives") as prepare:
                        drt._prepare_glm53_flash_draft_collectives(worker, hidden, suffix_device=device)
                    prepare_scope, capture = prepare.call_args.kwargs["p2p_policy"](), drt._draft_capture_scope(device)
                else:
                    device = bridge.verify_p2p_device(head, NS(device=hidden.device, numel=lambda: rows))
                    prepare_scope = bridge.flash_p2p_policy(verify_device=device)
                    capture = bridge.use_flash_prepared_collectives(verify_device=device)
                with self.subTest(suffix=suffix, rows=rows, tp=tp, cores=cores):
                    for scope, fixed in ((prepare_scope, False), (capture, True)):
                        with scope:
                            self.assertEqual(provider.current_p2p_policy(), (limit * 1024, 2097152, fixed))
                            result = channel.prepare_all_reduce(sample, group)
                            self.assertEqual(result[0], expected)
                            if fixed:
                                self.assertTrue(result[1])
        hidden.shape, hidden.dtype = (16, 4096), torch.float32
        self.assertIsNone(drt._suffix_p2p_device(worker, hidden))

    def test_bound_suffix_routes_full_and_padded_host_batches(self):
        draft, backend_type = _draft_host(self)
        cases = [(n, n, "ok") for n in (16, 8, 4, 1)] + [(n - 1, n, "tail") for n in (16, 8, 4)]
        cases += [(8, 8, "logical"), (8, 8, "peer"), (8, 8, "unstaged"), (8, 8, "invalid_carry")]
        for raw, rows, case in cases:
            with self.subTest(raw=raw, rows=rows, case=case), patch.object(draft, "is_plain_greedy", return_value=True):
                q = torch.arange(1, rows + 1, dtype=torch.int32)
                bufs = _draft_buffers(rows, out_cache_loc=torch.arange(rows * 5, dtype=torch.int32),
                                              seq_lens=q, req_pool_indices=q - 1, positions=q)
                batch = _draft_batch(
                    bufs, clone=True, num_padding=rows - raw, out_cache_loc_is_physical=case != "logical",
                    forward_mode=NS(is_idle=lambda: False, is_decode=lambda: True),
                    out_cache_loc=bufs.out_cache_loc.long() if raw == rows else bufs.out_cache_loc,
                )
                seed = batch.spec_info
                if case == "invalid_carry":
                    seed.dsa_topk_indices = seed.dsa_topk_indices[:, :-1]
                pool = NS(req_to_token=torch.zeros(rows, 16, dtype=torch.int32))
                backends = [NS(page_size=4, req_to_token_pool=pool, speculative_step_id=i) for i in range(4)]
                worker = _draft_worker(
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
                unit._stage_fast = MagicMock()
                unit.replay_staged = MagicMock(return_value=torch.arange(rows * 5).view(rows, 5))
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
                with patch.object(draft, "all_admit", side_effect=AssertionError("premature vote")):
                    runtime.begin_draft_round(
                        runner=runner, batch=NS(seq_lens_cpu=[100] * raw, reqs=[None] * raw), draft_input=seed,
                    )
                # Keep the slow path's metadata valid so only the changed seed addresses disqualify it.
                live = (seed.topk_index.flatten(), seed.hidden_states, *([q] * 4))
                vote_mock = MagicMock(side_effect=lambda local: case != "peer" and local)
                with patch.object(drt, "_glm53_flash_draft_inputs", return_value=live), patch.dict(drt.admit_replay.__globals__, _minimum_tp_vote=vote_mock):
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
                    self.assertEqual(unit._stage_fast.call_args.args[0][10].data_ptr(), bufs.out_cache_loc.data_ptr())
                else:
                    unit.replay_staged.assert_not_called()
                    self.assertEqual(result, "native")
                    if case == "peer":
                        binding.hit.assert_called_once_with("host_draft_decode", shape=key)


class TestFlashDraftSteps(unittest.TestCase):
    def setUp(self):
        enter = self.enterContext
        package = import_module("sgl_npu_mega.models.glm53_flash")
        self.draft, backend_type = _draft_host(self)
        self.active = None
        self.capturing = MagicMock(return_value=False)
        mods = {
            "sglang.srt.model_executor.runner_utils.capture_mode": NS(get_is_capture_mode=self.capturing),
            "sglang.srt.hardware_backend.npu.attention.ascend_dsa_backend": NS(AscendDSAAttnBackend=NS),
            "sglang.srt.model_executor.forward_context": NS(
                ForwardContext=NS, forward_context=nullcontext, get_forward_context=MagicMock(), get_attn_backend=lambda: self.active,
            ),
            "sglang.srt.model_executor.model_runner": NS(ModelRunnerOutput=NS),
            "sglang.srt.layers.logits_processor": NS(LogitsProcessorOutput=NS),
            "sglang.srt.speculative.eagle_draft_cuda_graph_runner": NS(EAGLEDraftCudaGraphRunner=NS),
            f"{package.__name__}.glm53_flash_ops": NS(glm53_flash_default_native_ops=lambda: {}),
        }
        if find_spec("bladert") is None:
            mods["bladert.graph.capture"] = NS(UnsupportedNativeCapture=type("UnsupportedNativeCapture", (RuntimeError,), {}))
        enter(_patch_modules(mods))
        self.backend = bk = object.__new__(backend_type)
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
        self.worker = _draft_worker(
            steps=3, draft_runner=dr, draft_forward=self.host_loop, hot_token_id=None,
            index_share_for_mtp_iteration=True, draft_attn_backend=NS(attn_backends=self.backends),
        )
        self.native_forward = dr.forward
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
        self.assemble = enter(patch.object(drt, "_assemble_glm53_flash_draft_components",
                                           return_value=(attn, NS(borrowed=()), mla, decoder, self.head, embed, {})))
        self.vote = enter(patch.object(drt, "all_admit", side_effect=bool))
        enter(patch.object(self.draft, "all_admit", self.vote))
        self.prepare_collectives = drt._prepare_glm53_flash_draft_collectives
        self.prepare = enter(patch.object(drt, "_prepare_glm53_flash_draft_collectives", return_value=True))
        enter(patch.object(drt, "use_flash_prepared_collectives", side_effect=nullcontext))
        self.tune = enter(patch.object(sess, "run_static_tuning"))
        self.runtime = MagicMock()
        enter(patch.object(sess, "_capture_recorded_graph", side_effect=self.record))
        bk._strategy = drt.Glm53FlashDraftStepStrategy(projection, self.binding)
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

    def test_step_capture_replay_and_cleanup(self):
        bk, batch = self.backend, self.batch
        hook = MagicMock()
        bk.capture_one(2, self.host_loop, batch, hook)
        bk.capture_native.assert_called_once_with(2, self.host_loop, batch, hook)
        self.assertTrue(bk.can_run(batch, 2))
        self.assertTrue(self.prepare.call_args.kwargs["stepwise"] and self.assemble.call_args.kwargs["stepwise"])
        self.tune.assert_called_once_with(2, self.runtime, enabled=bridge.static_tuning_enabled, post_warmup_hook=hook, tag="Draft step")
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

    def test_draft_validation_votes_once_and_retries_cleanup(self):
        backend, runner = self.backend, self.backend._decode_runner
        backend.capture_one(2, self.host_loop, self.batch)
        unit, guard = backend._step_sessions[2]
        suffix = NS(cache_guard=guard)
        fused = drt.Glm53FlashDraftDecodeStrategy(object(), self.binding)
        self.worker._topk1_parents_prealloc = self.worker._topk1_score_indices_prealloc = [0, 1]
        for mode in ("always", "auto"):
            self.binding.vote_mode = mode
            for error, status in ((AddressChangedError("moved"), -1), (ValueError("invalid"), 0)):
                for fn, admit in (
                    (lambda: fused.prepare_fused(runner, 2, self.batch, suffix), drt.admit_replay),
                    (lambda: self.worker.draft_runtime._prepare_stepwise(runner, backend, self.batch), self.draft.admit_replay),
                ):
                    vote = MagicMock(side_effect=int)
                    with (self.subTest(mode=mode, error=error, fn=fn), patch.object(guard, "verify", side_effect=error),
                          patch.dict(admit.__globals__, _minimum_tp_vote=vote)):
                        if status < 0:
                            with self.assertRaises(AddressChangedError):
                                fn()
                        else:
                            self.assertFalse(fn())
                        vote.assert_called_once_with(status)
        self.runtime.close.side_effect = RuntimeError("busy")
        with self.assertLogs(sess.logger, "ERROR"), self.assertRaisesRegex(RuntimeError, "cleanup"):
            backend.cleanup()
        self.assertIs(backend._step_sessions[2][0], unit)
        self.runtime.close.side_effect = None
        backend.cleanup()
        self.assertFalse(backend._step_sessions)

    def test_rebind_same_runner_after_cleanup(self):
        backend, runner = self.backend, self.backend._decode_runner
        original = runner.draft_attn_backend.init_forward_metadata.__wrapped__
        backend.capture_one(2, self.host_loop, self.batch)
        backend.cleanup()
        self.assertIs(runner.draft_attn_backend.init_forward_metadata, original)
        self.worker.draft_runtime.bind_draft_graphs(runner)
        backend.capture_one(2, self.host_loop, self.batch)
        runner.draft_attn_backend.init_forward_metadata(NS(_npu_mk_draft_step=object()))
        original.assert_not_called()
        self.assertEqual(self.run_round(self.batch), "host-sampled")
        self.native_forward.assert_not_called()
        self.assertEqual(len(self.staged), 2)

    def test_bridge_modes_and_seed_only_fallback(self):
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
                    self.assertIsInstance(handle.graph_strategy(runner, self.binding), drt.Glm53FlashDraftDecodeStrategy)
                    self.binding.steps = 1
                    self.assertIsNone(handle.graph_strategy(runner, self.binding))
                    self.assertIsNone(bridge.accept(model, None, draft=True, steps=1)[1])
                else:
                    self.assertIsInstance(handle.graph_strategy(runner, self.binding), drt.Glm53FlashDraftStepStrategy)


class TestDraftRuntimeStagingAndContracts(unittest.TestCase):
    def test_draft_round_vote_exact_bucket_and_admit(self):
        draft, backend_type = _draft_host(self)
        worker = _draft_worker(hot_token_id=None, draft_attn_backend=NS())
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

        self.assertIsNone(drt._host_staged_tensor(torch.zeros(1, 16), torch.zeros(8, 16), 4))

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


if __name__ == "__main__":
    unittest.main()
