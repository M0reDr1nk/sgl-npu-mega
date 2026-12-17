"""Unit tests for GLM-5.3-Flash Target Verify, StaticSession, VocabShard, KDA/KPool, and CacheGuard fast path."""

from __future__ import annotations

import importlib
import json
import os
import pkgutil
import sys
import tempfile
import unittest
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch

import torch

from sgl_npu_mega.models.glm53_flash.session import write_json_binding

if find_spec("bladert") is not None:
    from bladert.graph.capture import UnsupportedNativeCapture
else:
    class UnsupportedNativeCapture(RuntimeError):
        """Stand-in for CPU tests that check capture rejection."""

    def setUpModule():
        stub = NS(UnsupportedNativeCapture=UnsupportedNativeCapture)
        sys.modules["bladert.graph.capture"] = stub
        unittest.addModuleCleanup(sys.modules.pop, "bladert.graph.capture", None)


from sgl_npu_mega.integration.tensor_bind import AddressChangedError
from sgl_npu_mega.models.glm53_flash import (
    bridge, cache as cache_mod, kpool, session as session_mod, target_graph as verify_mod, target_metadata as meta_mod,
)

fixtures = importlib.import_module(".graph_backend_fixtures", __package__) if __package__ else importlib.import_module("graph_backend_fixtures")


class FlashAdmissionAndCompatTests(unittest.TestCase):
    def setUp(self):
        self.kv = {i: torch.zeros(1, 512, 1, 512, dtype=torch.bfloat16) for i in (3, 7)}
        self.index = torch.zeros(2, 128, dtype=torch.bfloat16)
        self.tails = [torch.zeros(2, 10, 128, dtype=torch.bfloat16) for _ in range(2)]
        view = NS(
            indexer_layer_id_to_slot={3: 0, 7: 1}, kpool_use_compress=True,
            get_index_k_buffer=lambda _: self.index, get_compress_tail_buffers=lambda _: self.tails,
        )
        self.pool = NS(
            full_attention_layer_id_mapping={3: 0, 7: 1},
            get_kv_buffer=lambda i: (self.kv[i].view_as(self.kv[i]), None),
            layer_router=NS(read=lambda i: NS(view=view, view_layer_id=i)),
        )
        self.state = NS(conv=[torch.zeros(2)], temporal=torch.zeros(3), intermediate_ssm=torch.zeros(4))
        self.backend = fixtures.hybrid_backend(self.pool, req_to_token_pool=NS(mamba_map={0: 0}), state_layer_cache=lambda _: self.state)

    def test_admission_layout_and_declines(self):
        for decode in (False, True):
            steps = 0 if decode else 5
            target = bridge.Glm53FlashTargetBridge(None, decode, steps + 1)
            mode = "target_decode" if decode else "target_verify"
            batch = NS(batch_size=2, spec_info=None, input_ids=torch.zeros(2 * (steps + 1)),
                       ragged_verify_layout=None, forward_mode=NS(is_decode=lambda: decode, is_target_verify=lambda: not decode))
            self.assertTrue(target.supports_batch_layout(batch, mode, steps=steps, capture=True))
            self.assertFalse(target.supports_batch_layout(batch, mode, steps=steps + 1, capture=False))
            batch.ragged_verify_layout = object()
            self.assertFalse(target.supports_batch_layout(batch, mode, steps=steps, capture=True))

        cfg = NS(hidden_size=4096, full_attention_layer_ids=[3, 7])
        host = NS(model=NS(config=cfg, embed_tokens=fixtures.replicated_embedding()), lm_head=NS(weight=torch.empty(4096, 2, dtype=torch.bfloat16).t()))
        with patch.object(bridge, "native_serving_config", return_value=cfg):
            self.assertIn("lm_head", bridge.accept(host, self.pool, draft=False)[0][0])
            self.kv[7] = self.kv[7].float()
            self.assertIn("layer 7", bridge.accept(host, self.pool, draft=False)[0][0])
        with patch.object(bridge, "draft_mode", return_value="unknown"):
            self.assertIn("Unsupported", bridge.accept(host, self.pool, draft=True)[0][0])
        self.assertIn("no recurrent suffix", bridge.accept(NS(), None, draft=True, steps=1)[0][0])
        inner = NS(_project_with_target_hidden=Mock(), decoder=NS(self_attn=NS(layer_id=7)))
        with patch.object(bridge, "draft_mode", return_value="fused"):
            self.assertIn("layer 7", bridge.accept(NS(model=inner), self.pool, draft=True, steps=5)[0][0])

    def test_nextn_accepts_compressed_128_physical_kv_pages(self):
        pool, _ = fixtures.physical_pool(wrapped=False)
        inner = NS(decoder=NS(self_attn=NS(layer_id=3)), _project_with_target_hidden=Mock(),
                   embed_tokens=fixtures.replicated_embedding())
        with (
            patch.object(bridge, "draft_mode", return_value="fused"),
            patch.object(bridge, "DraftProjection", return_value=Mock()),
        ):
            reasons, handle = bridge.accept(NS(model=inner), pool, draft=True, steps=5)
        self.assertEqual(reasons, [])
        self.assertIsNotNone(handle)

    def test_both_roles_require_kv_and_replicated_embedding(self):
        inner = NS(config=NS(full_attention_layer_ids=[3, 7]), decoder=NS(self_attn=NS(layer_id=3)),
                   _project_with_target_hidden=Mock(), embed_tokens=fixtures.replicated_embedding())
        host = NS(model=inner)
        with patch.object(bridge, "native_serving_config", side_effect=lambda cfg: cfg), patch.object(bridge, "draft_mode", return_value="stepwise"):
            for draft in (True, False):
                self.assertIn("KV", bridge.accept(host, None, draft=draft, steps=5)[0][0])
                with patch.object(inner.embed_tokens, "tp_size", 8):
                    reason, handle = bridge.accept(host, self.pool, draft=draft, steps=5)
                    self.assertIsNone(handle)
                    self.assertIn("SGLANG_ENABLE_EMBED_REPLICATION=1", reason[0])
                with patch.object(inner.embed_tokens, "weight", inner.embed_tokens.weight[:19360]):
                    self.assertIn("SGLANG_ENABLE_EMBED_REPLICATION", bridge.accept(host, self.pool, draft=draft, steps=5)[0][0])

    def test_target_logits_semantics_independent_of_verify_sharding(self):
        config = NS(full_attention_layer_ids=[3, 7], hidden_size=4096, vocab_size=154880)
        inner = NS(config=config, layers=[], embed_tokens=fixtures.replicated_embedding())
        head = NS(weight=inner.embed_tokens.weight[:19360], tp_size=8, num_embeddings_per_partition=19360, quant_method=None,
                  embedding_dim=4096, shard_indices=NS(org_vocab_start_index=0, org_vocab_end_index=19360,
                  added_vocab_start_index=154880, added_vocab_end_index=154880, num_added_elements_padded=0))
        processor = NS(use_fp32_lm_head=False, use_fp32_lm_head_output=False, logit_scale=None, final_logit_softcapping=None,
                       do_tensor_parallel_all_gather=True, do_tensor_parallel_all_gather_dp_attn=False,
                       use_attn_tp_group=False, vocab_size=config.vocab_size)
        host = NS(model=inner, lm_head=head, logits_processor=processor)
        modules = {
            "sglang.srt.runtime_context": NS(get_parallel=lambda: NS(tp_size=8, tp_rank=0)),
            "sglang.srt.layers.logits_processor": NS(should_apply_lm_head_quant_method=lambda h, method: method is not None),
            "sglang.srt.layers.quantization.modelslim.schemes.modelslim_mxfp8": NS(ModelSlimMXFP8Scheme=object),
            "sglang.srt.speculative.sharded_verify": None,
        }
        with (
            patch.dict(sys.modules, modules), patch.object(bridge, "native_serving_config", return_value=config),
            patch.object(bridge, "validate_target_weights"), patch.object(bridge, "has_compatible_mx_projection", return_value=True),
            patch.object(bridge, "standard_cann_status"),
        ):
            self.assertIsNone(verify_mod.build_verify_vocab_shard(host))
            for steps in (0, 5):
                self.assertEqual(bridge.accept(host, self.pool, draft=False, steps=steps)[0], [])
                for owner, name, value in (
                    (processor, "use_fp32_lm_head", True), (processor, "use_fp32_lm_head_output", True),
                    (processor, "logit_scale", 2.0), (processor, "final_logit_softcapping", 4.0),
                    (head, "quant_method", object()), (processor, "do_tensor_parallel_all_gather", False),
                ):
                    with self.subTest(steps=steps, name=name), patch.object(owner, name, value):
                        reason, handle = bridge.accept(host, self.pool, draft=False, steps=steps)
                        self.assertIn("MK logits", reason[0])
                        self.assertIsNone(handle)

    def test_runtime_marks_host_storage_and_rejects_embedding_copy(self):
        table = fixtures.replicated_embedding()
        table.weight = torch.zeros((4, 8), dtype=torch.bfloat16)
        buf = torch.ones(2)
        model = NS(model=NS(embed_tokens=table), parameters=lambda: [table.weight], buffers=lambda: [buf])
        modules = {"bladert.graph.native": NS(load_native=Mock()), "sgl_npu_mega.paths": NS(ensure_operator_home=Mock())}
        with (
            patch.dict(sys.modules, modules), patch.object(bridge.TargetBinding, "build"),
            patch.object(bridge, "ModelArgsGLM5_3Flash", NS(vocab_size=4, hidden_size=8)),
        ):
            for draft in (True, False):
                runtime = bridge.build_runtime(model, draft=draft, decode_mode=False)
                self.assertEqual(runtime._host_owned_storages, {table.weight.data_ptr(), buf.data_ptr()})
                self.assertEqual(runtime.embedding.weight.data_ptr(), table.weight.data_ptr())
                with patch.object(bridge, "ReplicatedEmbedding", return_value=NS(weight=table.weight.clone())):
                    with self.assertRaisesRegex(RuntimeError, "borrow"):
                        bridge.build_runtime(model, draft=draft, decode_mode=False)

    def test_target_bucket_respects_native_can_run(self):
        strategy = verify_mod.Glm53FlashVerifyGraphStrategy(NS(bridge=NS(decode_mode=True)))
        backend = NS(_sessions={1: object()}, can_run_native=Mock(return_value=False))
        batch = NS(forward_mode=NS(is_decode=lambda: True))
        self.assertFalse(strategy.can_run(backend, batch, 1))
        backend.can_run_native.assert_called_once_with(batch, 1)
        backend.can_run_native.return_value = True
        self.assertTrue(strategy.can_run(backend, batch, 1))

    def test_cache_guards_drift_noncanonical_and_pre_refresh_check(self):
        full, linear = self.backend.full_attn_backend, self.backend.linear_attn_backend
        guard = cache_mod.TargetCacheGuard(full, linear, decode=False)
        self.kv[3].fill_(1)
        guard.verify(self.backend)
        for tensor in (self.kv[7], self.index, *self.tails, self.state.conv[0], self.state.temporal, self.state.intermediate_ssm):
            orig = tensor.detach()
            tensor.set_(tensor.clone())
            with self.assertRaises(AddressChangedError):
                guard.verify(self.backend)
            tensor.set_(orig)
        view = self.pool.layer_router.read(3).view
        for owner, field, val in ((view, "kpool_use_compress", False), (view, "indexer_layer_id_to_slot", {}), (self.state, "conv", self.state.conv * 2)):
            with patch.object(owner, field, val):
                with self.assertRaises(ValueError):
                    cache_mod.TargetCacheGuard(full, linear, decode=False)
                with self.assertRaises(AddressChangedError):
                    guard.verify(self.backend)

        # Replay verifies cache before refresh or unit replay.
        bindings = object.__new__(verify_mod.VerifyGraphBindings)
        bindings.runner, bindings.cache_guard = NS(attn_backend=self.backend), cache_mod.TargetCacheGuard(full, linear, decode=True)
        unit = Mock()

        st = verify_mod.Glm53FlashVerifyGraphStrategy(NS(bridge=bridge.Glm53FlashTargetBridge(None, True, 1), steps=0, target_route=Mock(return_value=True)))
        linear.req_to_token_pool = NS(mamba_map={0: 0})
        bindings.try_fast_refresh = Mock(return_value=True)
        with fixtures.tp_group(), self.assertRaises(AddressChangedError):
            st.replay(NS(_sessions={1: (unit, bindings)}, copy_output=Mock()), 1, NS(forward_mode=NS(is_decode=lambda: True)))
        bindings.try_fast_refresh.assert_not_called(); unit.replay.assert_not_called()

        dg = cache_mod.DraftCacheGuard(self.pool, 3, self.kv[3])
        dg.verify(self.pool)
        self.kv[3] = self.kv[3].clone()
        with self.assertRaises(AddressChangedError):
            dg.verify(self.pool)

    def test_binding_audit_preserves_legacy_name_and_distinct_shapes(self):
        with TemporaryDirectory() as root, patch("sgl_npu_mega.models.glm53_flash.session.directory", return_value=Path(root)):
            binding = NS(audit=root, role="target")
            write_json_binding(binding, {"legacy": True}, suffix="-verify")
            legacy = Path(root) / "bind-target-verify.json"
            self.assertEqual(json.loads(legacy.read_text(encoding="utf-8")), {"legacy": True})
            shapes = ("../bs:1", "../bs/1", "bs16")
            for key in shapes:
                write_json_binding(binding, {"shape": key}, suffix="-verify", shape_key=key)
            paths = list(Path(root).glob("bind-target-verify-*.json"))
            self.assertEqual({json.loads(p.read_text(encoding="utf-8"))["shape"] for p in paths}, set(shapes))
            for path in paths:
                self.assertRegex(path.name, r"^bind-target-verify-[a-zA-Z0-9_-]+[.]json$")

    def test_static_tuning_audit_and_model_args(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(bridge.static_tuning_enabled())
            self.assertTrue(all(v is None for v in bridge.standard_cann_status(toolkit_path="").values()))
        with patch.dict(os.environ, {"SGLANG_GLM53_FLASH_MK_STATIC_TUNING": "bad"}, clear=True), self.assertRaises(ValueError):
            bridge.static_tuning_enabled()

        write_json_binding(NS(audit=None, role="target"), {"admitted": True})

        base = bridge.ModelArgsGLM5_3Flash()
        cfg = NS(**{n: getattr(base, n) for n in bridge._NATIVE_FIELDS}, linear_layer_ids=list(base.linear_layer_ids), full_attention_layer_ids=list(base.full_attention_layer_ids), layer_types=list(base.layer_types), linear_attn_config={"num_heads": base.linear_num_heads, "head_dim": base.linear_head_dim, "short_conv_kernel_size": base.linear_conv_kernel_size})
        parsed = bridge.native_serving_config(cfg)
        self.assertEqual((parsed.num_hidden_layers, parsed.n_routed_experts), (45, 288))
        cfg.num_hidden_layers = 46
        with self.assertRaises(ValueError):
            bridge.native_serving_config(cfg)


class FlashHostGraphAndSharedLayerTests(unittest.TestCase):
    def setUp(self):
        fixtures.require_host_deps(self)

    def test_host_package_imports_and_open_role(self):
        import sgl_npu_mega.models.glm53_flash as pkg
        from sgl_npu_mega.integration import binding
        from sgl_npu_mega.models.glm53_flash import spec

        imported = [importlib.import_module(m.name).__name__ for m in pkgutil.walk_packages(pkg.__path__, prefix=pkg.__name__ + ".")]
        self.assertIn("sgl_npu_mega.models.glm53_flash.spec", imported)
        runner, cfg = NS(physical_slots=True, model=object(), token_to_kv_pool=object()), NS(speculative_num_steps=5, disaggregation_mode="null")
        with (
            patch.object(binding, "serving_config_failures", return_value=[]),
            patch.object(binding, "mk_draft_enabled", return_value=True),
            patch.object(binding, "envs", NS(SGLANG_ENABLE_OVERLAP_PLAN_STREAM=NS(get=lambda: False))),
            patch.object(spec, "accept", return_value=([], object())) as accepted,
        ):
            for role, prepare in (("target", spec.prepare_target), ("nextn", spec.prepare_nextn)):
                self.assertEqual(prepare(runner, cfg).role, role)
                accepted.assert_called_with(runner.model, runner.token_to_kv_pool, draft=role == "nextn", steps=5)

    def test_target_host_votes(self):
        from sgl_npu_mega.integration import binding, routing

        b = object.__new__(binding.Binding)
        # Target route votes even when local session is absent; fatal capture errors re-raise.
        b.vote_mode, b.steps, b.runtime, b.bridge, b.constraints, b.hit = "always", 5, None, bridge.Glm53FlashTargetBridge(None, False, 6), NS(max_window=4096), Mock()
        st = verify_mod.Glm53FlashVerifyGraphStrategy(b)
        batch = NS(forward_mode=NS(is_target_verify=lambda: True, is_decode=lambda: False), batch_size=1, input_ids=torch.ones(6), out_cache_loc=torch.ones(6), seq_lens_cpu=[1024], sampling_info=NS(is_all_greedy=True), return_logprob=False)
        with patch.object(binding, "agree_target_route", return_value=binding.TargetRoute.HOST) as vote:
            self.assertEqual(st.replay(NS(_sessions={}, replay_native=Mock(return_value="native")), 1, batch), "native")
            vote.assert_called_once_with(0)
        st._publish_verify_unit = Mock()
        with patch.object(routing, "all_admit", side_effect=[True, False, False]):
            self.assertFalse(st._agree_capture(None, 1, None, None, None))
            with self.assertRaisesRegex(RuntimeError, "TP rank"):
                st._agree_capture(None, 1, None, None, RuntimeError("boom"))

    def test_strategy_delegation(self):
        from sgl_npu_mega.integration.draft import NpuEagleDraftRuntime, _pd_draft_kv_ready
        from sgl_npu_mega.integration.graph_backend import MegaGraphBackend

        strategy = Mock(can_run=Mock(return_value=True), replay=Mock(return_value="ok"))
        bk = object.__new__(MegaGraphBackend)
        bk.npu_binding = NS(role="target")
        bk._strategy, bk._graphs, bk._outputs, bk._output_copies, bk._device_module, bk._tp_group = strategy, {}, {}, {}, Mock(), Mock()
        bk.capture_one("k", Mock(), NS(), None)
        self.assertTrue(bk.can_run(NS(), "k") and bk.replay("k", NS()) == "ok")
        with patch("sgl_npu_mega.integration.graph_backend.NPUCudaGraphBackend.cleanup"):
            bk.cleanup()
        strategy.cleanup.assert_called_once_with(bk)
        strategy.post_cleanup.assert_not_called()

        for generation in (None, 0, 1):
            req = NS(npu_draft_kv_generation=generation, retraction_count=1)
            self.assertEqual(_pd_draft_kv_ready([req], 1), generation == 1)
        runtime = NpuEagleDraftRuntime(Mock(), NS(draft_mode="fused"))
        self.assertIsNone(runtime._prepared_batch)

    def test_draft_suffix_and_quantized_weights(self):
        from sgl_npu_mega.layers.mtp_decoder import (
            MtpDecoderLayer,
            MtpInputProjection,
            add_rms_norm,
            rms_norm,
            run_draft_suffix,
        )
        from sgl_npu_mega.layers.quant_linear import native_mx_linear_weights, native_mxfp8_expert_weights
        from sgl_npu_mega.models.glm53_flash.mtp_runtime import Glm53FlashDraftSuffixSession

        suffix = Glm53FlashDraftSuffixSession(NS(outputs=(torch.zeros(2, dtype=torch.long),) * 3), 3, None, None)
        outs = [suffix._stack_tokens([torch.full((2,), i)] * 3) for i in range(3)]
        self.assertEqual(outs[0].data_ptr(), outs[2].data_ptr())
        self.assertNotEqual(outs[0].data_ptr(), outs[1].data_ptr())

        h = 8
        norm = lambda s: NS(weight=torch.full((h,), s, dtype=torch.bfloat16), variance_epsilon=1e-5)
        prefix = MtpInputProjection(NS(enorm=norm(1.0), hnorm=norm(0.5), eh_proj=torch.nn.Linear(2 * h, h, bias=False, dtype=torch.bfloat16)))
        emb, prev = torch.randn(2, h, dtype=torch.bfloat16), torch.randn(2, h, dtype=torch.bfloat16)
        layer = MtpDecoderLayer((norm(1.0),) * 3, Mock(side_effect=lambda x, *_a, **_k: x * 0.25), Mock(side_effect=lambda x: x * 0.5, borrowed=()), lambda x: x, lambda x: x, hidden_size=h)
        self.assertEqual((layer(prefix(emb, prev), "slot").shape, rms_norm(emb, norm(1.0).weight, 1e-5).shape, add_rms_norm(emb, prev, norm(1.0).weight, 1e-5)[0].shape), ((2, h), (2, h), (2, h)))
        rows = run_draft_suffix(lambda t: torch.ones(2, 4, dtype=torch.bfloat16), lambda e, p: e + p, lambda p, _s: p, lambda _: torch.tensor([[0.1, 0.9, 0.2], [0.2, 0.1, 0.8]]), torch.tensor([1, 2], dtype=torch.int32), torch.zeros(2, 4, dtype=torch.bfloat16), (torch.tensor([10, 11]), torch.tensor([12, 13])))
        self.assertEqual((len(rows), rows[1].tolist()), (3, [1, 2]))

        lin_w, lin_s = torch.empty((8, 64), dtype=torch.float8_e4m3fn).t(), torch.empty((8, 1, 2), dtype=torch.uint8).transpose(0, 1)
        self.assertEqual(native_mx_linear_weights(NS(weight=lin_w, weight_scale_inv=lin_s))[0].data_ptr(), lin_w.data_ptr())
        w13, s13 = torch.empty((4, 128, 64), dtype=torch.float8_e4m3fn).transpose(1, 2), torch.empty((4, 128, 1, 2), dtype=torch.uint8).transpose(1, 2)
        w2, s2 = torch.empty((4, 64, 64), dtype=torch.float8_e4m3fn).transpose(1, 2), torch.empty((4, 64, 1, 2), dtype=torch.uint8).transpose(1, 2)
        self.assertEqual(len(native_mxfp8_expert_weights(NS(w13_weight=w13, w13_weight_scale=s13, w2_weight=w2, w2_weight_scale=s2), 2, hidden_size=64, moe_intermediate_size=128, num_experts=4)), 4)


class AutoCoarseInputsTests(unittest.TestCase):
    def test_mask_broadcasts_over_all_tokens_and_heads(self):
        for rows, width in ((1, 1), (16, 6), (16, 8)):
            output = torch.randn(rows, width, 8, 128, dtype=torch.bfloat16)
            invalid = torch.arange(rows) % 3 == 0
            output[invalid] = torch.nan
            actual = cache_mod.mask_glm53_flash_kda(output, invalid, torch.zeros(1, dtype=output.dtype))
            expected = output.clone()
            expected[invalid] = 0
            self.assertTrue(torch.equal(actual, expected))
            self.assertEqual(actual.dtype, output.dtype)

    def test_int64_rank_selection_at_128_rows(self):
        rows, ranks = 128, 8
        winners = torch.arange(rows) % ranks
        values = torch.nn.functional.one_hot(winners, ranks).t().contiguous().bfloat16()
        ids = torch.arange(rows * ranks).view(ranks, rows)
        packed = torch.cat((values, ids.view(torch.bfloat16)), dim=1)
        actual = verify_mod.tp_local_top1(values[0, :, None], ids[0, :, None], lambda _: packed, ranks)
        self.assertEqual(actual.dtype, torch.int64)
        self.assertTrue(torch.equal(actual, winners * rows + torch.arange(rows)))


@dataclass
class _DummyLogitsOutput:
    next_token_logits: torch.Tensor | None
    next_token_logits_vocab_shard: object = None
    hidden_states: torch.Tensor | None = None


class TestVerifyPublication(unittest.TestCase):
    def test_verify_failure_releases_candidate_before_publish(self):
        for stage in ("warmup", "tuning"):
            strategy = verify_mod.Glm53FlashVerifyGraphStrategy(NS(bridge=NS(decode_mode=False)))
            backend = NS(_sessions={}, _device_module=MagicMock(), _close_unit=lambda u: u.runtime.close())
            unit, bindings = NS(runtime=MagicMock()), MagicMock()

            def fail(*args, **kwargs):
                self.assertFalse(backend._sessions or strategy._owned_keys)
                raise RuntimeError(stage)

            with (
                self.subTest(stage=stage), fixtures.tp_group(), patch("sgl_npu_mega.integration.routing.all_admit", side_effect=bool),
                patch.object(meta_mod, "warmup_verify_refresh_triton", side_effect=fail if stage == "warmup" else None),
                patch.object(verify_mod, "run_static_tuning", side_effect=fail),
                self.assertRaisesRegex(RuntimeError, stage),
            ):
                strategy._publish_verify_unit(backend, 16, True, unit, bindings)
            self.assertFalse(backend._sessions or strategy._owned_keys)
            backend._device_module.synchronize.assert_called_once_with()
            unit.runtime.close.assert_called_once_with()
            bindings.close.assert_called_once_with()


@unittest.skipUnless(find_spec("bladert") and find_spec("triton") and find_spec("torch_npu"), "requires native operator dependencies")
class TestSharedNativeContracts(unittest.TestCase):
    def test_profile_graph_records_shape_and_dumps_only_rank_zero(self):
        from sgl_npu_mega.integration import audit, graph_registry

        shape = {"num_tokens": 96, "batch_size": 16}
        runtime = NS(graph_id=5, op_names=["post_fusion"])
        with (
            patch.object(audit, "_current_rank", side_effect=[0, 1]),
            patch.object(graph_registry, "record_graph") as record,
            patch.object(graph_registry, "dump_dag_nodes_to_file") as dump,
        ):
            for rank in (0, 1):
                session_mod._record_profile_graph(runtime, [], model_label="TARGET", device_id=3, shape=shape)
                record.assert_called_with(runtime.op_names, model_label="TARGET", graph_id=5,
                                          tp_rank=rank, device_id=3, shape=shape)
            dump.assert_called_once_with(runtime.op_names, model_label="TARGET", graph_id=5,
                                         tp_rank=0, filename="dag_nodes_target.txt")

    def test_dense_tile_resolves_unspecified_device(self):
        from sgl_npu_mega.models.glm53_flash.model import _dense_rms_mx_quant_tile_supported

        with (
            patch.object(torch, "npu", NS(current_device=lambda: 3), create=True),
            patch("sgl_npu_mega.operators.native.toolkit._vector_core_count", return_value=64) as cores,
        ):
            self.assertTrue(_dense_rms_mx_quant_tile_supported(64, NS(index=None)))
            cores.assert_called_once_with(3)

    def test_verify_and_draft_use_shared_dispatch(self):
        from bladert.graph.ops.tiled_partitions import _descriptions

        from sgl_npu_mega.models.glm53_flash import moe, mtp
        from sgl_npu_mega.models.glm53_flash import ops as nc
        from sgl_npu_mega.operators.native import TORCH_CAPTURE
        from sgl_npu_mega.operators.native.moe_finalize_routing_v2 import MoeFinalizeRoutingV2
        from sgl_npu_mega.operators.native.transpose_batch_matmul import _MATMUL_HEADS, TransposeBatchMatMul

        with (patch("sgl_npu_mega.operators.native.swiglu_group_quant.swiglu_group_quant") as quant,
              patch("sgl_npu_mega.operators.native.clipped_swiglu.clipped_swiglu"),
              patch("sgl_npu_mega.operators.native.sparse_flash_attention.sparse_flash_attention_rope0")):
            for ops in (moe.glm53_flash_verify_moe_ops(2), mtp.glm53_flash_draft_capture_ops(2)):
                self.assertNotIn("aten::_to_copy", ops)
                self.assertIn(nc.Glm53FlashRouterMatMul[0], ops["aten::mm.dtype"])
                self.assertIs(ops["npu::npu_moe_finalize_routing"], nc.Glm53FlashFinalize)
                self.assertIs(ops["npu::swiglu_group_quant"], quant.return_value)
                self.assertIs(ops["npu::npu_grouped_matmul"][-1], TORCH_CAPTURE["npu::npu_grouped_matmul"][-1])
        self.assertIn("npu::swiglu_group_quant", session_mod._OPAQUE_NATIVE_LAUNCHES)
        for op, base in zip(nc.Glm53FlashFinalize[:-1], MoeFinalizeRoutingV2, strict=True):
            self.assertEqual(op.contract, dict(base.contract, dimension_maximums={"rows": 128}))
            self.assertEqual(base.contract["dimension_maximums"], {"rows": 96})
        shared, absorb = nc.Glm53FlashHeadMatMul
        self.assertIs(shared, TransposeBatchMatMul)
        self.assertIs(shared.variants[0][1], _MATMUL_HEADS)
        self.assertEqual(absorb.contract["attribute_values"]["perm_x2"], ([0, 2, 1],))
        self.assertEqual(shared.contract["attribute_values"]["perm_x2"], ([0, 1, 2],))
        self.assertEqual(TORCH_CAPTURE["aten::mm.dtype"][1].contract["outputs"][0][2], ["row", 256])
        for rows in range(1, 129):
            ins, outs = _descriptions(nc.Glm53FlashRouterMatMul[0].contract, ((rows, 4096), (288, 4096)))
            self.assertEqual([i["dtype"] for i in ins], ["bfloat16"] * 2)
            self.assertEqual((outs[0]["shape"], outs[0]["dtype"]), ([rows, 288], "float32"))
            for width in (128, 512):
                _, out = _descriptions(nc.Glm53FlashKVScatter.contract, ((256, 1, width), (rows, 1), (rows, 1, width)))
                self.assertEqual(out[0]["shape"], [256, 1, width])
        self.assertEqual(nc.Glm53FlashKVScatter.contract["inputs"][1][1], "int64")
        self.assertEqual(nc.Glm53FlashKVScatter.contract["torch_output_aliases"], {0: 0})

    def test_fine_grained_rows_and_tiling_rejection(self):
        from bladert.graph.ops.tiled_partitions import _emit_tile_plan, _shape_extents

        from sgl_npu_mega.models.glm53_flash import ops as nc
        from sgl_npu_mega.operators.native.layer_norm_v4 import LayerNormV4
        from sgl_npu_mega.operators.native.moe_gating_topk import MoeGatingTopK

        gate = nc.Glm53FlashMoeGatingTopK
        attrs = gate.contract["attribute_values"]
        self.assertEqual([attrs[k] for k in ("k_group", "group_count", "group_select_mode", "renorm")],
                         [(1,), (1,), (0, 1), (0,)])
        self.assertEqual(MoeGatingTopK.contract["tiling_checks"]["expertCount"], 256)
        self.assertEqual(gate.contract["tiling_checks"], dict(expertCount=288, addBias=1, k=8, outFlag=0))
        for rows in range(1, 129):
            stride = 1 if rows <= 64 else 2
            blocks, tail = (rows + stride - 1) // stride, (rows - 1) % stride + 1
            for op, key, shapes, fields in (
                (gate, 10005, ((rows, 288), (288,)), dict(rowCount=rows, perCoreRowCount=stride,
                                                            needCoreNum=blocks, lastCoreRowCount=tail)),
                (LayerNormV4, 520, ((rows, 128), (1,), (128,), (128,)), dict(a=rows, r=128, aBlockFactor=stride)),
                (nc.Glm53FlashFinalize[-1], 30022 if rows <= 3 else 40022,
                 ((rows * 8, 4096), (rows, 8), (rows * 8,), (rows, 8)),
                 dict(row=rows, h=4096, rowOfFormerBlock=stride, rowOfTailBlock=tail)),
            ):
                extents = _shape_extents(op.contract, shapes)
                fields.update(op.contract.get("tiling_checks", {}))
                result = dict(tiling=fields, tiling_key=key, kernel=dict(blocks=blocks))
                plan = _emit_tile_plan(op.contract, extents, op._steps, result)
                self.assertEqual(plan["outputs"][0]["sizes"][0], stride)
                if op is gate:
                    fields["expertCount"] = 256
                    self.assertIsNone(_emit_tile_plan(op.contract, extents, op._steps, result))

    def test_indexer_cast_layout_and_cache_alias(self):
        from sgl_npu_mega.models.glm53_flash import model as layer
        from sgl_npu_mega.models.glm53_flash import ops as pool
        from sgl_npu_mega.models.glm53_flash.cache import cast_tensor
        from sgl_npu_mega.operators.native.gather_v2 import GatherV2

        class NpuTensor(torch.Tensor):
            device = NS(type="npu")

        key = torch.randn(6, 128, dtype=torch.bfloat16)
        mla = NS(k_norm_weight=torch.ones(128), k_norm_bias=torch.zeros(128), index_head_dim=128, k_norm_eps=1e-6)
        normalize = layer.Glm53FlashMLA._normalize_key
        self.assertTrue(torch.equal(normalize(mla, key), torch.layer_norm(key.float(), (128,), eps=1e-6).bfloat16()))
        with patch.object(torch, "native_layer_norm", return_value=(key, None, None)) as norm:
            self.assertIs(normalize(mla, key.as_subclass(NpuTensor)), key)
            self.assertEqual(norm.call_args.args[0].dtype, torch.bfloat16)
            self.assertEqual(norm.call_args.args[1:], ((128,), mla.k_norm_weight, mla.k_norm_bias, 1e-6))
        with patch("torch_npu.npu_dtype_cast", create=True, side_effect=lambda x, dtype: x.to(dtype)) as cast:
            for x in (key[0], key, key.view(2, 3, 128)):
                y = cast_tensor(x.as_subclass(NpuTensor), torch.float32)
                self.assertEqual((y.shape, cast.call_args.args[0].ndim), (x.shape, 2))
            bindings = NS(_index_cast_cache={})
            source = torch.arange(7, dtype=torch.int32).as_subclass(NpuTensor)
            for _ in range(11):
                slots = layer._index_cast(bindings, source[:6], torch.int64)
            self.assertEqual((cast.call_count, slots.dtype, cast.call_args.args[0].ndim), (4, torch.int64, 1))
            shifted = layer._index_cast(bindings, source[1:], torch.int64)
            self.assertEqual((cast.call_count, shifted[0].item()), (5, 1))
        self.assertEqual(pool._CACHE_GATHER.contract["linear_partitions"], GatherV2["int64"].contract["linear_partitions"])
        table = torch.zeros(16, 128, dtype=torch.bfloat16)
        with patch.object(pool.Glm53FlashKVScatter, "capture_inputs", side_effect=lambda _, args: (args[0],)) as scat:
            out = pool.scatter_glm53_flash_kpool_rows(object(), table, torch.arange(6), key)
            self.assertEqual([t.shape for t in scat.call_args.args[1]], [(16, 1, 128), (6, 1), (6, 1, 128)])
            self.assertEqual((out.shape, out.data_ptr()), (table.shape, table.data_ptr()))


@unittest.skipUnless(find_spec("bladert") and find_spec("triton") and find_spec("torch_npu"), "requires native operator dependencies")
class TestVerify96Capture(unittest.TestCase):
    def test_mla_fused_verify_and_separate_draft_layout(self):
        from sgl_npu_mega.models.glm53_flash import mtp
        from sgl_npu_mega.models.glm53_flash import ops

        cls = mtp.Glm53FlashDraftMLAProjections
        norm = lambda width: NS(weight=torch.ones(width, dtype=torch.bfloat16), variance_epsilon=1e-6)
        dummy = torch.empty(1, 1, 1)
        attn = NS(num_local_heads=8, q_a_layernorm=norm(1536), kv_a_layernorm=norm(512), w_kc=dummy, w_vc=dummy)
        hidden = torch.ones(96, 4096, dtype=torch.bfloat16)
        for mx in (False, True):
            packed = torch.arange(2048, dtype=torch.bfloat16)[:, None].repeat(1, 4096)
            scale = None
            if mx:
                packed = packed.remainder(32).to(torch.float8_e4m3fn).t()
                scale = torch.zeros(2048, 64, 2, dtype=torch.uint8)
                scale[1536:] = 7
                scale = scale.transpose(0, 1)
            with patch.object(cls, "validate_weights", return_value=(packed, scale, (dummy, None), (dummy, None))):
                proj = cls(attn, max_rows=128, fused_qkv_split=True)
                draft = cls(attn)
            self.assertIs(proj.qkv_a, packed)
            self.assertIs(proj.qkv_a_scale, scale)
            self.assertTrue(any(t is packed for t in proj.borrowed))
            self.assertEqual(session_mod._storage(proj.kv_a), session_mod._storage(packed))
            self.assertEqual(draft.kv_a.storage_offset(), 0)
            self.assertNotEqual(session_mod._storage(draft.kv_a), session_mod._storage(packed))
            self.assertTrue(any(t is draft.kv_a for t in draft.borrowed))
            if mx:
                self.assertTrue(any(t is scale for t in proj.borrowed))
                self.assertTrue(scale.transpose(0, 1).is_contiguous())
                self.assertTrue(torch.equal(draft.kv_a.t().view(torch.uint8), packed[:, 1536:].t().view(torch.uint8)))
                self.assertEqual(draft.kv_a_scale.storage_offset(), 0)
                self.assertTrue(torch.equal(draft.kv_a_scale, scale[:, 1536:]))
                self.assertTrue(draft.kv_a_scale.transpose(0, 1).is_contiguous())
                self.assertTrue(any(t is draft.kv_a_scale for t in draft.borrowed))
            else:
                self.assertTrue(torch.equal(draft.kv_a, packed[1536:]))

            def linear(x, w, s):
                width = 2048 if w is dummy or w is packed else w.shape[int(s is not None)]
                return hidden[:len(x), :width]

            with (
                patch.object(mtp, "_linear", side_effect=linear) as plain,
                patch.object(mtp, "_normalized", side_effect=lambda x, *args: x),
                patch.object(mtp, "_head_projection", side_effect=lambda x, *args, **kw: x),
                patch.object(ops, "record_glm53_flash_verify_split", side_effect=lambda c, x, sizes: x.split(sizes, -1)) as split,
            ):
                for rows in (6, 24, 48, 96):
                    q, _, kv = proj.prepare(hidden[:rows], capture=object())
                    self.assertEqual((q.shape, kv.shape), ((rows, 1536), (rows, 1, 512)))
                    self.assertIs(plain.call_args_list[-2].args[1], packed)
                    self.assertIs(plain.call_args_list[-2].args[2], scale)
                    split.assert_called_once()
                    self.assertEqual(split.call_args.args[2], (1536, 512))
                    split.reset_mock()
                draft.prepare(hidden[:16], capture=object())
                split.assert_not_called()
                self.assertIs(plain.call_args_list[-3].args[1], draft.q_a)
                self.assertIs(plain.call_args_list[-2].args[1], draft.kv_a)

    def test_fused_kda_and_mla_key_gate(self):
        from sgl_npu_mega.models.glm53_flash import ops
        from sgl_npu_mega.models.glm53_flash.model import Glm53FlashKDA, Glm53FlashMLA

        # Use small integer operands so every dot product is exact on CPU.
        def weight(n, k=16):
            return torch.randint(-1, 2, (n, k), dtype=torch.bfloat16)

        hidden, sizes = weight(96), (3072, 8, 128, 128)
        kda_layer = Glm53FlashKDA.__new__(Glm53FlashKDA)
        kda_layer._host_attn = None
        kda_layer.fused_split_sizes = sizes
        weights = [weight(n) for n in sizes]
        kda_layer.fused_qkvbfg_weight = torch.cat(weights)
        for attr, w in zip(kda_layer.PROJECTIONS, [*weights, weight(16, 128), weight(16, 128)], strict=True):
            setattr(kda_layer, attr + "_weight", w)
            setattr(kda_layer, attr + "_scale", None)
        for rows in (96, 48):
            widths = [width for limits, _ in ops.Glm53FlashVerifyMatMul.variants if limits["inner"] == 4096
                      for width in ((limits["column"],) if isinstance(limits["column"], int) else limits["column"])]
            self.assertEqual(widths.count(3336), 2)
            self.assertFalse({8, 3072}.intersection(widths))
            with patch.object(kda_layer, "fused_qkvbfg_weight", None):
                expected = kda_layer._project_qkvbfg(None, hidden[:rows])
            with patch.object(ops, "record_glm53_flash_verify_split", wraps=ops.record_glm53_flash_verify_split) as split:
                actual = kda_layer._project_qkvbfg(object(), hidden[:rows])
                split.assert_called_once()
                self.assertEqual(split.call_args.args[2], sizes)
                for result, ref in zip(actual, expected, strict=True):
                    self.assertTrue(result.is_contiguous() and torch.equal(result, ref))

        mla = NS(mla_projections=NS(heads=8), wk_weight=weight(128), compress_gate_weight=weight(128))
        mla.fused_wk_gate = torch.cat((mla.wk_weight, mla.compress_gate_weight))
        project = Glm53FlashMLA._project_key_gate
        with patch.object(mla, "fused_wk_gate", None):
            expected = project(mla, object(), hidden)
        with patch.object(ops, "record_glm53_flash_verify_split", wraps=ops.record_glm53_flash_verify_split) as split:
            actual = project(mla, object(), hidden)
            split.assert_called_once()
            self.assertEqual(split.call_args.args[2], (128, 128))
            for result, ref in zip(actual, expected, strict=True):
                self.assertTrue(result.is_contiguous() and torch.equal(result, ref))
            project(mla, object(), hidden[:48])
            w = mla.compress_gate_weight
            with patch.object(mla, "compress_gate_weight", torch.cat((w, w))[len(w):]):
                project(mla, object(), hidden)
            mla.mla_projections.heads = 16
            project(mla, object(), hidden)
            self.assertEqual(split.call_count, 4)

    def test_mxfp8_route_and_dense_tiles(self):
        from bladert.graph.ops.tiled_partitions import _descriptions

        from sgl_npu_mega.models.glm53_flash.moe import glm53_flash_verify_moe_ops
        from sgl_npu_mega.operators.native.rms_norm_dynamic_mx_quant import RmsNormDynamicMxQuant

        with patch("sgl_npu_mega.operators.native.swiglu_group_quant.swiglu_group_quant", return_value=object()):
            ops, small = (glm53_flash_verify_moe_ops(rows) for rows in (96, 48))
        key = "npu::npu_moe_init_routing_v2"
        selector, routes = ops[key]
        self.assertEqual(selector, 0)
        for old in (small[key], routes["bfloat16"]):
            self.assertTrue(old.reuse_workspace and old.contract["resident_vector_sync"])
            self.assertEqual(old.retained_outputs, {"expanded_row_idx"})
            self.assertEqual(old.contract["dimension_maximums"], {"tokens": 128})
            for rows in (1, 2, 48, 96, 128):
                _, outputs = _descriptions(old.contract, ((rows, 4096), (rows, 8)))
                self.assertEqual(outputs[0]["shape"], [rows * 8, 4096])
            with self.assertRaises(ValueError):
                _descriptions(old.contract, ((129, 4096), (129, 8)))
            self.assertEqual(old.contract["attribute_values"]["quant_mode"], (3,))
            self.assertEqual(old.contract["omitted_optional_inputs"], ("scale", "offset"))
        route = routes["float8_e4m3fn"]
        self.assertTrue(route.reuse_workspace and route.contract["resident_vector_sync"])
        self.assertEqual(route.retained_outputs, {"expanded_row_idx"})
        self.assertEqual(route.contract["coarse_keys"], {"vector": "*"})
        self.assertEqual(route.contract["input_storage_dtypes"], {"scale": "uint8"})
        self.assertEqual(route.contract["torch_defaults"], {"x_dtype": 24})
        self.assertEqual(route.contract["omitted_optional_inputs"], ("offset",))
        self.assertEqual(route.contract["attribute_values"]["quant_mode"], (-1,))
        self.assertEqual(route.contract["dimension_maximums"], {"tokens": 128})
        ins, outs = _descriptions(route.contract, ((96, 4096), (96, 8), (96, 64, 2)))
        self.assertEqual(ins[2]["dtype"], "float8_e8m0")
        self.assertEqual([o["shape"] for o in outs], [[768, 4096], [768], [288], [768, 64, 2]])
        gmm = ops["npu::npu_grouped_matmul"][0].contract
        gmm_inputs, _ = _descriptions(gmm, ((768, 4096), (288, 128, 32, 16, 32), (288, 512, 64, 2), (288,), (768, 64, 2)))
        self.assertEqual(gmm_inputs[-1], outs[-1])
        self.assertEqual(gmm_inputs[1]["ori_shape"], [288, 512, 4096])
        with self.assertRaises(ValueError):
            _descriptions(gmm, ((768, 4096), (288, 127, 32, 16, 32), (288, 512, 64, 2), (288,), (768, 64, 2)))
        for shape in ((96, 128), (96, 2, 64), (95, 64, 2)):
            with self.assertRaises(ValueError):
                _descriptions(route.contract, ((96, 4096), (96, 8), shape))

        rms = "npu::npu_rms_norm_dynamic_mx_quant"
        self.assertNotIn(rms, small)
        self.assertIsNone(RmsNormDynamicMxQuant.core_num)
        self.assertEqual(ops[rms].core_num, 48)
        self.assertEqual(ops[rms].contract["tiling_checks"]["mTailCores"], 0)

    def test_dense_fusion_declines_to_rms_and_skips_sparse_layers(self):
        from sgl_npu_mega.models.glm53_flash import model as layer

        mhc = layer.Glm53FlashMhc.__new__(layer.Glm53FlashMhc)
        mhc._dense_rms_mx_enabled, mhc.ffn_weights = True, ()
        mhc.norm_eps = mhc.hc_eps = mhc.post_norm_eps = 1e-5
        mhc.post_norm_weight, mhc.post_norm_bias = torch.ones(4096, dtype=torch.bfloat16), None
        h = torch.empty(96, 4096, dtype=torch.bfloat16)
        q, s = torch.empty_like(h, dtype=torch.float8_e4m3fn), torch.empty(96, 64, 2, dtype=torch.uint8)
        with (
            patch.object(mhc, "apply_post", return_value=h),
            patch.object(layer, "record_glm53_flash_mhc_pre_sinkhorn", return_value=(h, h, h)),
            patch.object(layer, "_rms_norm", return_value=h) as rms,
            patch("torch_npu.npu_rms_norm_dynamic_mx_quant", create=True, return_value=(q, s, None)) as fused,
        ):
            args = (object(), h, h, h, h)
            self.assertEqual(mhc.attn_post_to_ffn_pre(*args, allow_dense_mxfp8=True)[-1], (q, s))
            rms.assert_not_called()
            self.assertIsNone(mhc.attn_post_to_ffn_pre(*args)[-1])
            fused.assert_called_once()
            fused.side_effect = UnsupportedNativeCapture("unsupported tile")
            self.assertIsNone(mhc.attn_post_to_ffn_pre(*args, allow_dense_mxfp8=True)[-1])
            self.assertEqual(rms.call_count, 2)


class NativeRoutingTests(unittest.TestCase):
    def test_router_direct_output_and_declines(self):
        from sgl_npu_mega.models.glm53_flash.moe import _router_logits

        hidden = NS(device=NS(type="npu"), dtype=torch.bfloat16, ndim=2, shape=(96, 4096))
        weight = MagicMock(spec=torch.Tensor, device=hidden.device, dtype=hidden.dtype, ndim=2, shape=(288, 4096))
        weight.is_contiguous.return_value = True
        gate = MagicMock(spec=[], weight=weight, bias=None, return_value=torch.ones(1, dtype=torch.bfloat16))
        with patch.object(torch.ops.aten.mm, "dtype", create=True) as mm:
            self.assertIs(_router_logits(gate, hidden, 288), mm.return_value)
            mm.assert_called_once_with(hidden, weight.t.return_value, out_dtype=torch.float32)
            gate.assert_not_called()
            for obj, field, val in ((gate, "bias", object()), (gate, "weight_scale_inv", object()),
                                    (gate, "quant_method", object()), (weight, "dtype", torch.float32),
                                    (weight, "shape", (256, 4096)), (gate, "weight", None)):
                with patch.object(obj, field, val, create=True):
                    self.assertEqual(_router_logits(gate, hidden, 288).dtype, torch.float32)
            self.assertEqual(_router_logits(gate, torch.ones(1, 4096, dtype=torch.bfloat16), 288).dtype, torch.float32)
            self.assertEqual(mm.call_count, 1)
            self.assertEqual(gate.call_count, 7)

    def test_route_shares_quantized_storage_only_for_mxfp8_capture(self):
        from sgl_npu_mega.models.glm53_flash.moe import Glm53FlashLocalMoE

        hidden = torch.empty(96, 4096, dtype=torch.bfloat16)
        ids = torch.zeros(96, 8, dtype=torch.int32)
        x = torch.empty_like(hidden, dtype=torch.float8_e4m3fn)
        scale = torch.arange(96 * 128, dtype=torch.uint8).view(96, 128)
        cfg = NS(scoring_func="sigmoid", top_k=8, correction_bias=torch.zeros(288), use_grouped_topk=False)
        order = MagicMock()
        order.gate.return_value = hidden
        order.shared_experts.return_value = torch.empty_like(hidden)
        runner = NS(runner_core=order.runner_core, runner_backend=NS(is_ascend=lambda: True))
        experts = NS(dispatcher=NS(), quant_method=NS(runner=runner), moe_runner_config=NS(num_experts=288),
                     w13_weight=None, w2_weight=None, w13_weight_scale=None, w2_weight_scale=None)
        local = Glm53FlashLocalMoE.__new__(Glm53FlashLocalMoE)
        local.moe = NS(experts=experts, topk=NS(topk_config=cfg), gate=order.gate, routed_scaling_factor=1.0)
        local._correction_bias_fp32, local._forward_shared = None, order.shared_experts
        route, dispatch = order.npu_moe_init_routing_v2, MagicMock()

        modules = {
            "torch_npu": NS(npu_dynamic_mx_quant=order.npu_dynamic_mx_quant),
            "sglang.srt.hardware_backend.npu.moe": NS(standard_dispatch=dispatch),
            "sglang.srt.hardware_backend.npu.moe.routing": NS(npu_moe_init_routing=route),
            "sglang.srt.layers.moe.moe_runner.ascend": NS(AscendQuantInfo=NS, AscendRunnerInput=NS),
            "sglang.srt.layers.moe.token_dispatcher.standard": NS(StandardDispatcher=NS),
            "sglang.srt.layers.moe.topk": NS(routing_simulation_enabled=lambda: False),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(torch.ops.npu, "npu_moe_gating_top_k", create=True, return_value=(ids.float(), ids, None)) as topk,
            patch.object(torch.ops.npu, "npu_moe_finalize_routing", order.npu_moe_finalize_routing, create=True),
        ):
            quant = order.npu_dynamic_mx_quant
            quant.return_value = (x, scale)
            order.attach_mock(topk, "npu_moe_gating_top_k")
            local._shared_mx_weights = object()
            dispatch.get_routing.return_value = (3, False, 1)
            local._forward_fused_finalize(hidden, capture=object())
            self.assertEqual([c[0] for c in order.method_calls], [
                "gate", "npu_moe_gating_top_k", "npu_dynamic_mx_quant", "npu_moe_init_routing_v2",
                "shared_experts", "runner_core.run", "npu_moe_finalize_routing",
            ])
            self.assertIs(order.npu_moe_finalize_routing.call_args.kwargs["skip1"], order.shared_experts.return_value)
            quant.assert_called_once_with(hidden, dst_type=torch.float8_e4m3fn, scale_alg=1)
            q, s = local._forward_shared.call_args.kwargs["pre_quant"]
            self.assertIs(q, x)
            self.assertEqual(s.data_ptr(), scale.data_ptr())
            self.assertTrue(torch.equal(s, scale.view(96, 64, 2)))
            route.assert_called_once_with(q, ids, 288, quant_mode=3, scale=s, active_num=768)
            fields = ("k_group", "group_count", "group_select_mode", "renorm")
            self.assertEqual([topk.call_args.kwargs[k] for k in fields], [1, 1, 0, 0])
            cfg.use_grouped_topk, cfg.topk_group, cfg.num_expert_group = True, 1, 1
            quant.return_value = (x, s)
            local._forward_fused_finalize(hidden, capture=object())
            self.assertEqual(route.call_args.kwargs["scale"].data_ptr(), s.data_ptr())
            self.assertEqual([topk.call_args.kwargs[k] for k in fields], [1, 1, 1, 0])
            with patch.object(local, "_forward_shared", return_value=hidden[:1]), self.assertRaisesRegex(ValueError, "shared_experts"):
                local._forward_fused_finalize(hidden, capture=object())
            quant.return_value = (x, scale.view(96, 2, 64))
            with self.assertRaises(UnsupportedNativeCapture):
                local._forward_fused_finalize(hidden, capture=object())
            quant.reset_mock()
            for mode, group, capture, weights in ((1, 1, object(), x), (3, 0, object(), x), (3, 1, None, x), (3, 1, object(), None)):
                local._shared_mx_weights = weights
                dispatch.get_routing.return_value = (mode, False, group)
                local._forward_fused_finalize(hidden, capture=capture)
                self.assertIsNone(local._forward_shared.call_args.kwargs["pre_quant"])
                route.assert_called_with(hidden, ids, 288, quant_mode=mode, active_num=768)
            local._shared_mx_weights = object()
            dispatch.get_routing.return_value = (3, False, 1)
            for rows in (1, 2, 4, 8, 16, 48, 64, 128):
                small = torch.empty(rows, 4096, dtype=hidden.dtype)
                small_ids = torch.zeros(rows, 8, dtype=ids.dtype)
                topk.return_value = (small_ids.float(), small_ids, None)
                order.gate.return_value = order.shared_experts.return_value = small
                local._forward_fused_finalize(small, capture=object())
                route.assert_called_with(small, small_ids, 288, quant_mode=3, active_num=rows * 8)
                self.assertIsNone(local._forward_shared.call_args.kwargs["pre_quant"])
            quant.assert_not_called()


class TestPhysicalKVGuards(unittest.TestCase):
    make_pool = staticmethod(fixtures.physical_pool)

    def setUp(self):
        self.pool, self.kv = self.make_pool()
        self.backend = fixtures.hybrid_backend(self.pool, req_to_token_pool=NS(mamba_map={}))
        self.guard = cache_mod.TargetCacheGuard(self.backend.full_attn_backend, self.backend.linear_attn_backend, decode=False)
        self.assertIsNotNone(self.guard._fast_full)
        self.getters = (self.pool.get_kv_buffer, self.kv.get_kv_buffer, self.kv.get_index_k_buffer,
                        self.kv.get_compress_tail_buffers, self.pool.layer_router.read)
        for getter in self.getters:
            getter.reset_mock()

    def test_wrapped_target_checks_raw_storage_without_getters(self):
        self.guard.verify(self.backend)
        for buffers, index in ((self.kv.k_buffer, 1), (self.kv.index_k_buffer, 0),
                               (self.kv._compress_tail_k, 1), (self.kv._compress_tail_score, 1)):
            original = buffers[index]
            for replacement in (original.clone(), original.transpose(0, 1), original.view(torch.float16)):
                buffers[index] = replacement
                with self.assertRaises(AddressChangedError):
                    self.guard.verify(self.backend)
            buffers[index] = original
        raw = self.kv.k_buffer[1]
        self.kv.k_buffer[1] = raw.as_strided(raw.shape, (1, *raw.stride()[1:]))
        with self.assertRaises(AddressChangedError):
            self.guard.verify(self.backend)
        self.kv.k_buffer[1] = raw
        self.guard.verify(self.backend)
        for getter in self.getters:
            getter.assert_not_called()

    def test_wrapped_target_structure_changes_recheck_getters(self):
        pool, kv, router = self.pool, self.kv, self.pool.layer_router
        for owner, field, value in (
            (pool, "layer_transfer_counter", object()), (kv, "layer_transfer_counter", object()),
            (kv, "k_buffer", list(kv.k_buffer)), (router, "_layers", dict(router._layers)),
            (kv, "store_dtype", torch.float16),
        ):
            with self.subTest(field=field), patch.object(owner, field, value):
                pool.get_kv_buffer.reset_mock()
                self.guard.verify(self.backend)
                self.assertEqual(pool.get_kv_buffer.call_count, 2)
        for change in (
            patch.object(kv, "physical_page_size", 512), patch.object(pool, "full_kv_pool", self.make_pool()[1]),
            patch.object(kv, "_kv_local_offset", lambda i: 4 - i),
            patch.dict(pool.full_attention_layer_id_mapping, {7: 3}),
            patch.dict(router._layers, {7: router._layers[11]}),
            patch.object(router._layers[7], "view_layer_id", 3),
            patch.dict(kv.indexer_layer_id_to_slot, {4: 1}),
        ):
            with change, self.assertRaises(AddressChangedError):
                self.guard.verify(self.backend)

    def test_noncanonical_kv_layout_and_load_back_decline_fast_binding(self):
        full, linear = self.backend.full_attn_backend, self.backend.linear_attn_backend
        for change in (
            patch.object(self.kv, "layer_transfer_counter", object()),
            patch.object(self.pool, "layer_transfer_counter", object()),
            patch.object(self.kv, "store_dtype", torch.float16),
            patch.object(self.kv, "get_kv_buffer", side_effect=lambda i: (self.kv.k_buffer[i - 3], None)),
        ):
            with change:
                guard = cache_mod.TargetCacheGuard(full, linear, decode=False)
                self.assertIsNone(guard._fast_full)
                guard.verify(self.backend)

    def test_draft_direct_and_wrapped_physical_views(self):
        for wrapped in (False, True):
            for compressed in (False, True):
                with self.subTest(wrapped=wrapped, compressed=compressed):
                    pool, kv = self.make_pool(wrapped=wrapped, compressed=compressed)
                    layer = 7 if wrapped else 4
                    guard = cache_mod.DraftCacheGuard(pool, layer, pool.get_kv_buffer(layer)[0])
                    pool.get_kv_buffer.reset_mock()
                    kv.get_kv_buffer.reset_mock()
                    guard.verify(pool)
                    pool.get_kv_buffer.assert_not_called()
                    kv.get_kv_buffer.assert_not_called()
                    with patch.object(pool, "layer_transfer_counter", object()):
                        guard.verify(pool)
                        pool.get_kv_buffer.assert_called_once_with(layer)
                    with patch.object(kv, "k_buffer", list(kv.k_buffer)):
                        guard.verify(pool)
                        self.assertEqual(pool.get_kv_buffer.call_count, 2)
                    if compressed:
                        with patch.object(kv, "physical_page_size", 512), self.assertRaises(AddressChangedError):
                            guard.verify(pool)
                    if wrapped:
                        with patch.dict(pool.full_attention_layer_id_mapping, {7: 3}), self.assertRaises(AddressChangedError):
                            guard.verify(pool)
                        with patch.object(pool, "full_kv_pool", self.make_pool(compressed=compressed)[1]), self.assertRaises(AddressChangedError):
                            guard.verify(pool)
                    with patch.object(kv, "_kv_local_offset", lambda _: 0), self.assertRaises(AddressChangedError):
                        guard.verify(pool)
                    kv.k_buffer[1] = kv.k_buffer[1].clone()
                    with self.assertRaises(AddressChangedError):
                        guard.verify(pool)


class TestGlm53FlashVerifyAndSession(unittest.TestCase):
    def test_static_session_guards_and_dependencies(self):
        ran, rt = [], None
        rt = NS(run=lambda: ran.append("run"), close=lambda: ran.append("close"))
        t0, t1, t2 = (torch.zeros(4) for _ in range(3))
        sess = session_mod.StaticSession((t0, t1, t2), (torch.ones(2),), rt, bound_inputs=frozenset((1,)))
        src0 = torch.arange(4, dtype=torch.float32)
        self.assertTrue(sess.accepts(src0, t1, t2))
        sess.replay(src0, t1, t2)
        self.assertTrue(torch.equal(t0, src0) and ran == ["run"])
        with self.assertRaises(AddressChangedError):
            sess.replay(src0, t1.clone(), t2)
        sess.close()
        self.assertEqual(ran[-1], "close")

        root, out, cache, unrec = (torch.zeros(4) for _ in range(4))
        with session_mod._RejectUnrecordedEffects((root,)):
            with self.assertRaises(UnsupportedNativeCapture):
                _ = root[0].item()
            with self.assertRaises(UnsupportedNativeCapture):
                root.fill_(1.0)
        node = NS(op_name="Add", inputs=(root,), outputs=(out, cache), native_tensor_lists=(), collective_owner=None, native_compile=None)
        session_mod._check_recorded_dependencies([node], (root,), (out,), (cache,))
        with self.assertRaises(UnsupportedNativeCapture):
            session_mod._check_recorded_dependencies([node], (root,), (unrec,), (cache,))

    @unittest.skipUnless(find_spec("bladert") and find_spec("triton") and find_spec("torch_npu"), "requires native operator dependencies")
    def test_verify_strategy_double_buffer_vocab_shard_and_top1(self):
        from sgl_npu_mega.models.glm53_flash import model as model_mod
        from sgl_npu_mega.models.glm53_flash import ops as nc

        closed, replayed, copies = [], [], {}
        unit = NS(replay=lambda: replayed.append(1), update=lambda x: True, outputs=_DummyLogitsOutput(torch.zeros(6, 16)), runtime=NS(close=lambda: closed.append("rt")))
        bindings = NS(inputs=lambda: (torch.zeros(6),), close=lambda: closed.append("bind"))
        def copy_out(key, t, *, dtype=None):
            bufs, idx = copies.setdefault(key, ([torch.empty_like(t), torch.empty_like(t)], 0))
            bufs[idx].copy_(t); copies[key] = (bufs, 1 - idx)
            return bufs[idx]
        st = verify_mod.Glm53FlashVerifyGraphStrategy(NS(steps=5, bridge=bridge.Glm53FlashTargetBridge(None, False, 6), hit=MagicMock(), target_route=lambda b, **kw: kw["generic_ready"]))
        bk = NS(_sessions={}, _close_unit=lambda u: u.runtime.close(), _device_module=NS(synchronize=lambda: None), can_run_native=lambda fb, sk: False, replay_native=MagicMock(return_value="native"), copy_output=copy_out)
        with fixtures.tp_group(), patch("sgl_npu_mega.integration.routing.all_admit", side_effect=bool), patch.object(verify_mod, "run_static_tuning", return_value=False):
            st._publish_verify_unit(bk, "bs1", True, unit, bindings)
        fb = NS(forward_mode=NS(is_decode=lambda: False, is_target_verify=lambda: True), input_ids=torch.zeros(6), positions=torch.zeros(6), spec_info=None)
        unit.outputs.next_token_logits.fill_(3.0); out1 = st.replay(bk, "bs1", fb)
        unit.outputs.next_token_logits.fill_(7.0); out2 = st.replay(bk, "bs1", fb)
        self.assertEqual((float(out1.next_token_logits[0, 0]), float(out2.next_token_logits[0, 0]), len(replayed), st.replay(bk, "bs99", fb)), (3.0, 7.0, 2, "native"))
        st.cleanup(bk)
        self.assertEqual(closed, ["rt", "bind"])

        # Pure-Cube KDA/Indexer contracts + tp_local_top1 + VocabShard output isolation.
        cube, _, mix, *other = nc.Glm53FlashVerifyMatMul.variants[:5]
        self.assertEqual((cube[0]["column"], cube[1].core_num), (3336, 27))
        self.assertTrue(cube[1].contract["independent_cube"] and mix[1].contract["allow_sync_all"])
        self.assertTrue(all(op.core_num == 36 for _, op in other))
        for op in nc.Glm53FlashDraftIndexerSmallMatMul:
            v = op.variants[0][1]
            self.assertTrue(v.contract.get("independent_cube") and v.contract.get("workspace_count") == 0)

        w0, w1 = torch.randn((4, 2), dtype=torch.bfloat16), torch.randn((4, 2), dtype=torch.bfloat16)
        hidden = torch.randn((2, 2), dtype=torch.bfloat16)
        l0, l1 = torch.nn.functional.linear(hidden, w0), torch.nn.functional.linear(hidden, w1)
        def fake_gather(t):
            v1, i1 = l1.max(dim=1)
            return torch.cat([t, torch.cat((v1, (i1 + 4).view(torch.bfloat16))).view(1, -1)], dim=0)
        self.assertTrue(torch.equal(verify_mod.tp_local_top1(l0, torch.zeros((16, 1), dtype=torch.int64), fake_gather, 2), torch.cat([l0, l1], dim=1).argmax(dim=1)))

        shard = NS(start=8, valid=8, vocab_size=16)
        mega = model_mod.Glm53FlashMegaModel(layers=(), final_norm_weight=torch.ones(4, dtype=torch.bfloat16), final_norm_eps=1e-5, final_norm_bias=None, lm_head_weight=torch.randn((8, 4), dtype=torch.bfloat16), tp_sum=lambda x: x, tp_size=2, tp_group_name="tp", decode_mode=False, vocab_shard=shard)
        lp_mod = NS(LogitsProcessorOutput=_DummyLogitsOutput)
        with patch.dict(sys.modules, {"sglang.srt.layers.logits_processor": lp_mod}):
            out = mega._lm_head(NS(), NS(), torch.randn((6, 4), dtype=torch.bfloat16), use_vocab_shard=True)
        pub = verify_mod.publish_verify_output(out, NS(), copy_output=None, shape_key="bs1")
        pub.next_token_logits_vocab_shard = None
        self.assertIs(out.next_token_logits_vocab_shard, shard)

        # Read-only TargetBinding leaves host forward untouched.
        orig_fwd = lambda x: x
        host_model = NS(forward=orig_fwd)
        tb = bridge.TargetBinding(decode_mode=False)
        with patch.object(model_mod.Glm53FlashMegaModel, "from_sglang_model", return_value="mega"):
            tb.build(host_model)
        self.assertEqual((tb.mega_model, host_model.forward), ("mega", orig_fwd))

    def test_kda_kpool_bindings_and_triton_contract_checks(self):
        tpl = torch.zeros(1)
        p1 = cache_mod.KdaVerifyMetadataPlan(tpl, batch_size=1, width=6, working_slots=8, scratch_slots=4)
        out = p1(torch.tensor([2]), torch.tensor([1]), torch.tensor([0, 6]))
        self.assertEqual((bool(out.valid.item()), out.bounds.tolist(), out.indices.tolist()), (True, [0, 6], [6, 7, 8, 9, 10, 11]))
        p1.refresh_single(out, torch.tensor([-1]), torch.tensor([0]), torch.tensor([0, 6]))
        self.assertEqual((bool(out.valid.item()), out.bounds.tolist()), (False, [0, 0]))
        big_conv, big_ssm, big_sc = torch.zeros((2, 8, 8, 3072), dtype=torch.bfloat16), torch.zeros((2, 8, 8, 128, 128)), torch.zeros((2, 4, 6, 8, 128, 128))
        vl = cache_mod.AscendVerifyKDALayer.from_native_cache(NS(conv=(big_conv[1],), temporal=big_ssm[1], intermediate_ssm=big_sc[1], replayssm_rawv=None))
        self.assertTrue(vl.conv._base is None and vl.conv.data_ptr() == big_conv[1].data_ptr())

        plan = NS(num_draft_tokens=6, req=torch.arange(2), write_start=torch.tensor([0, 4]), tail_logical_start=torch.zeros(2, dtype=torch.int64), write_loc=torch.tensor([[0, 1], [2, 3]]), effective_n_per_batch=torch.full((2,), 6, dtype=torch.int64))
        out_slots = torch.arange(100, 112)
        vb = kpool.KPoolVerifyBinding(plan, out_slots, batch=2, width=6, pool_size=4, request_slots=8, cache_slots=256)
        with patch.object(meta_mod, "try_refresh_kpool_write_triton", return_value=True) as mw:
            with self.assertRaises(UnsupportedNativeCapture):
                vb.refresh(NS(**{**vars(plan), "num_draft_tokens": 5}), out_slots)
            mw.assert_not_called()
            vb.refresh(plan, out_slots); mw.assert_called_once()

        md = NS(pool_query_ends=torch.tensor([6, 12]), pool_key_lens=torch.tensor([32, 64]), pool_tail_lens=torch.tensor([4, 8]), pool_page_table=torch.zeros((2, 16), dtype=torch.int32))
        rb = kpool.KPoolReadBinding(md, torch.arange(12), batch=2, topk=2048, pool_size=4)
        with patch.object(meta_mod, "try_refresh_kpool_read_triton", return_value=True) as mr:
            with self.assertRaises(UnsupportedNativeCapture):
                rb.refresh(NS(**{**vars(md), "cp_read_metadata": object()}), torch.arange(12))
            mr.assert_not_called()
            rb.refresh(md, torch.arange(12)); mr.assert_called_once()

    @unittest.skipUnless(find_spec("bladert") and find_spec("triton") and find_spec("torch_npu"), "requires native operator dependencies")
    def test_kpool_softmax_contract(self):
        from sgl_npu_mega.models.glm53_flash import ops

        self.assertEqual(ops._SOFTMAX_3D.contract["fixed_attributes"], {"axes": [0], "half_to_float": False})

    def test_fast_refresh_cache_guard(self):
        # Fast refresh rejects pointer, stream, scalar, and CP metadata changes.
        slots = {n: NS(buffer=torch.zeros(4, dtype=torch.int64)) for n in verify_mod._VERIFY_SLOTS}
        plan = NS(req=torch.zeros(2, dtype=torch.int64), write_start=torch.zeros(2, dtype=torch.int64), tail_logical_start=torch.zeros(2, dtype=torch.int64), write_loc=torch.zeros((2, 2), dtype=torch.int64), effective_n_per_batch=torch.full((2,), 6, dtype=torch.int64), num_draft_tokens=6)
        full_md = NS(block_tables=torch.zeros((2, 4), dtype=torch.int32), seq_lens=torch.zeros(2, dtype=torch.int32), actual_seq_lengths_q=torch.zeros(2, dtype=torch.int32), pool_query_ends=torch.zeros(2, dtype=torch.int64), pool_key_lens=torch.zeros(2, dtype=torch.int64), pool_tail_lens=torch.zeros(2, dtype=torch.int64), pool_page_table=torch.zeros((2, 4), dtype=torch.int32), kpool_write_plan=plan, cp_read_metadata=None, cp_query_num_tokens=None)
        b = object.__new__(verify_mod.VerifyGraphBindings)
        b.runner = NS(buffer_registry=NS(has_slot=lambda n: n in slots, get_slot=lambda n: slots[n]))
        b.full = NS(forward_metadata=full_md)
        b.linear = NS(forward_metadata=NS(mamba_cache_indices=torch.zeros(2, dtype=torch.int64), query_start_loc=torch.zeros(3, dtype=torch.int64)), verify_intermediate_state_indices=torch.zeros(2, dtype=torch.int64))
        b.decode_mode, b.kpool, b._has_query_start_loc, b.kda, b._refresh_graph = False, object(), True, NS(source=torch.zeros(2, dtype=torch.int64)), MagicMock()
        b._fast_replay_cache = b._build_fast_replay_cache(123)
        with patch.object(verify_mod.torch, "npu", NS(current_stream=lambda _d: NS(npu_stream=123)), create=True):
            self.assertTrue(b.try_fast_refresh())
            plan.num_draft_tokens = 5; self.assertFalse(b.try_fast_refresh()); plan.num_draft_tokens = 6
            full_md.cp_read_metadata = object(); self.assertFalse(b.try_fast_refresh()); full_md.cp_read_metadata = None
            slots["positions"].buffer = slots["positions"].buffer.clone(); self.assertFalse(b.try_fast_refresh())

        # TargetCacheGuard fast path catches _kv_local_offset drift and same-ptr dtype rebinding.
        pool, _ = fixtures.physical_pool(wrapped=False)
        kv0 = pool.k_buffer[0]
        pool.full_attention_layer_id_mapping = {3: 0}
        pool.layer_router = NS(read=lambda _: NS(view=pool, view_layer_id=3))
        off = [0]
        pool._kv_local_offset = lambda _: off[0]
        conv, temp, inter = torch.zeros((1, 4, 8), dtype=torch.bfloat16), torch.zeros((1, 4, 8)), torch.zeros((1, 4, 6, 8))
        lin_view = NS(mamba_cache=NS(conv=[conv], temporal=temp, intermediate_ssm=inter))
        lin_pool = NS(layer_router=NS(_part_layers={0: 0}, _parts_load_layer_wise=False), layer_transfer_counter=None)
        linear = NS(req_to_token_pool=NS(mamba_map={0: 0}), token_to_kv_pool=lin_pool, state_layer=lambda _l: NS(view=lin_view, view_layer_id=0), state_layer_cache=lambda _l: NS(conv=[conv[0]], temporal=temp[0], intermediate_ssm=inter[0]))
        backend = NS(full_attn_backend=NS(token_to_kv_pool=pool), linear_attn_backend=linear)
        guard = cache_mod.TargetCacheGuard(backend.full_attn_backend, linear, decode=False)
        self.assertTrue(guard._fast_full is not None and guard._fast_lin is not None)
        guard.verify(backend)
        off[0] = 1
        with self.assertRaises(AddressChangedError):
            guard.verify(backend)
        self.assertFalse(cache_mod._spec_matches(kv0.view(torch.float16), cache_mod._spec(kv0)))

    def test_artifact_signature_and_manifest_integrity(self):
        from hashlib import sha256

        expected_sha = sha256(b"abc").hexdigest()
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            for d in (d1, d2):
                p = Path(d)
                (p / "k.bin").write_bytes(b"abc")
                (p / "artifacts.json").write_text(f'{{"k.bin": "{expected_sha}"}}', encoding="utf-8")
            self.assertEqual(session_mod._artifact_signature(Path(d1) / "k.bin"), ("k.bin", expected_sha))
            self.assertEqual(session_mod._artifact_signature(Path(d1) / "k.bin"), session_mod._artifact_signature(Path(d2) / "k.bin"))
            missing = Path(d2) / "k.bin"
            missing.unlink()
            with self.assertRaisesRegex(RuntimeError, "Collective artifact file is missing"):
                session_mod._artifact_signature(missing)
            manifest, binary = Path(d1) / "artifacts.json", Path(d1) / "k.bin"
            binary.write_bytes(b"tampered")
            for content in ('{"k.bin": "deadbeef"}', json.dumps({"k.bin": expected_sha}), "{bad json"):
                manifest.write_text(content, encoding="utf-8")
                with self.assertRaises(RuntimeError):
                    session_mod._artifact_signature(binary)
            # Without artifacts.json, signature still hashes actual file bytes.
            (Path(d1) / "artifacts.json").unlink()
            self.assertEqual(session_mod._artifact_signature(Path(d1) / "k.bin"), ("k.bin", sha256(b"tampered").hexdigest()))

    def test_binary_replacement_invalidates_digest_at_same_size_and_time(self):
        with tempfile.TemporaryDirectory() as root:
            original, replacement = Path(root) / "k.bin", Path(root) / "replacement.bin"
            original.write_bytes(b"abc")
            replacement.write_bytes(b"xyz")
            previous = original.stat()
            os.utime(replacement, ns=(previous.st_atime_ns, previous.st_mtime_ns))
            first = session_mod._artifact_signature(original)
            replacement.replace(original)
            self.assertEqual(original.stat().st_mtime_ns, previous.st_mtime_ns)
            self.assertNotEqual(session_mod._artifact_signature(original), first)

    def test_verify_scratch_capacity_rejected_before_refresh(self):
        with self.assertRaisesRegex(UnsupportedNativeCapture, "scratch slot"):
            cache_mod.KdaVerifyMetadataPlan(torch.zeros(1), batch_size=3, width=2, working_slots=8, scratch_slots=2)
        binding = object.__new__(verify_mod.VerifyGraphBindings)
        binding.decode_mode, binding.batch_size, binding.tokens = False, 3, 6
        binding.weights = binding.extras = ()
        config = NS(linear_layer_ids=[0], full_attention_layer_ids=[])
        binding.runner = NS(model_runner=NS(model=NS(model=NS(config=config))))
        binding.full = NS(token_to_kv_pool=NS())
        cache = NS(
            conv=[torch.zeros(8, 4, 6, dtype=torch.bfloat16)], temporal=torch.zeros(8, 1, 2, 2),
            intermediate_ssm=torch.zeros(2, 2, 1, 2, 2),
        )
        binding.linear = NS(req_to_token_pool=NS(mamba_map={0: 0}), state_layer_cache=lambda _: cache)
        with patch.object(cache_mod, "validate_target_pool"), self.assertRaisesRegex(UnsupportedNativeCapture, "scratch slot"):
            binding._cache_contract()

    def test_decode_rechecks_live_prefix_without_entry_graph(self):
        binding = object.__new__(verify_mod.VerifyGraphBindings)
        binding.decode_mode, binding.batch_size, binding._has_query_start_loc = True, 2, False
        binding.embedding = binding.kpool = None
        binding._refresh_graph_disabled = False
        binding.close()
        working = torch.tensor([0, -1])
        binding.kda_plan = cache_mod.KdaDecodeMetadataPlan(working, batch_size=2, working_slots=1)
        binding.kda = binding.kda_plan(working, None, None)
        fake_npu = NS(current_stream=lambda _: NS(npu_stream=123), NPUGraph=MagicMock())
        with patch.object(verify_mod, "_refresh_npu_ready", return_value=True), patch.object(torch, "npu", fake_npu, create=True):
            binding.refresh((working,))
            self.assertIsNone(binding._refresh_warmup_sig)
            self.assertFalse(binding.try_fast_refresh())
            working.copy_(torch.tensor([-1, 0]))
            with self.assertRaisesRegex(UnsupportedNativeCapture, "contiguous prefix"):
                binding.refresh((working,))
            fake_npu.NPUGraph.assert_not_called()
            self.assertIsNone(binding._refresh_graph)
            binding.batch_size = 1
            self.assertIsNotNone(binding._refresh_signature((working[:1],)))
            binding.decode_mode, binding.batch_size = False, 2
            self.assertIsNotNone(binding._refresh_signature((working, torch.arange(3), torch.arange(2))))

    def test_verify_refresh_needs_no_embedding_map(self):
        binding = object.__new__(verify_mod.VerifyGraphBindings)
        binding.batch_size, binding.tokens, binding.decode_mode = 16, 96, False
        binding.kpool = binding.kda_preseed = binding.kda_preseed_pairs = None
        working = torch.arange(16)
        inputs = working, torch.arange(17) * 6, working.flip(0)
        binding.inputs = lambda: inputs
        binding.kda_plan = cache_mod.KdaVerifyMetadataPlan(working, 16, 6, 16, 16)
        binding.kda = binding.kda_plan(working, inputs[2], inputs[1])
        with patch.object(meta_mod, "try_refresh_kda_verify_triton", return_value=True) as launch, patch.object(meta_mod, "triton", object()):
            meta_mod.warmup_verify_refresh_triton(binding)
            binding._refresh_eager(inputs)
            self.assertEqual([c.kwargs for c in launch.call_args_list], [{"warmup": True}, {}])

    @unittest.skipUnless(meta_mod.triton is not None and os.environ.get("TRITON_INTERPRET") == "1", "requires Triton CPU interpreter")
    def test_verify_triton_bucket_metadata_matches_eager(self):
        for b, w in ((3, 3), (5, 4), (15, 7), (16, 6), (16, 8)):
            work, query = torch.arange(b), torch.arange(b + 1, dtype=torch.int32) * w
            scratch = work.flip(0)
            plan = cache_mod.KdaVerifyMetadataPlan(work, b, w, b, b)
            out = plan(work, scratch, query)
            work[1] = -1
            pad = meta_mod._next_pow2
            meta_mod._refresh_kda_verify_kernel[(1,)](
                work, scratch, query, out.conv_slots, out.valid, out.invalid, out.lengths, out.bounds,
                out.source, out.dest, out.indices, b, b, b, w, pad(b), True,
            )
            torch.testing.assert_close(out, plan(work, scratch, query))

            c, slots = (w + 3) // 4, torch.arange(1, b * w + 1)
            slots[w] = 0
            p = NS(num_draft_tokens=w, req=scratch, write_start=work * 5, tail_logical_start=work * 4 - 3,
                   write_loc=torch.arange(b * c).view(b, c), effective_n_per_batch=work)
            ref = kpool.KPoolVerifyBinding(p, slots, batch=b, width=w, pool_size=4, request_slots=32, cache_slots=64)
            expected = (*ref.addresses, *ref.vectorized_buffers)
            result = tuple(torch.empty_like(t) for t in expected)
            meta_mod._refresh_kpool_write_kernel[(1,)](
                p.req, p.write_start, p.tail_logical_start, p.write_loc, slots, work,
                *result, 32, 64, b, w, 4, c, pad(b), pad(b + 1), pad(b * c), pad(b * c + 1), True,
            )
            torch.testing.assert_close(result, expected)

    def test_verify_refresh_uses_disjoint_padding_without_host_scalar_reads(self):
        for batch in range(1, 17):
            binding = object.__new__(verify_mod.VerifyGraphBindings)
            binding.decode_mode, binding.batch_size = False, batch
            working, scratch, query = torch.arange(batch), torch.arange(batch), torch.arange(batch + 1) * 6
            binding.kda_plan = cache_mod.KdaVerifyMetadataPlan(working, batch, 6, batch, batch)
            binding.kda = binding.kda_plan(working, scratch, query)
            temporal = torch.arange(batch, dtype=torch.float32).view(batch, 1, 1, 1)
            states = torch.full((batch * 6, 1, 1, 1), -1.0)
            binding.kda_preseed, binding.kda_preseed_pairs = None, ((temporal, states),)
            working[batch // 2] = -1
            with (
                self.subTest(batch=batch),
                patch.object(torch.Tensor, "item", side_effect=AssertionError("unexpected host sync")),
                patch.object(torch.Tensor, "argmax", side_effect=AssertionError("unexpected external metadata handling")),
            ):
                binding.refresh_kda((working, query, scratch))
            self.assertTrue(torch.equal(states[::6].flatten(), working.float()))

    def test_preseed_external_padding_collision_preserves_valid_rows(self):
        temporal = torch.arange(32, dtype=torch.float32).view(4, 2, 2, 2)
        for dest, valid, source in (([0, 2, 2], [True, True, False], [3, 1, 0]),
                                    ([2, 0, 2], [False, True, True], [0, 3, 1])):
            scratch = torch.full_like(temporal, -1)
            md = NS(valid=torch.tensor(valid), source=torch.tensor(source), dest=torch.tensor(dest))
            binding = NS(batch_size=3, kda=md, kda_preseed_pairs=((temporal, scratch),))
            with patch.object(torch.Tensor, "item", side_effect=AssertionError("unexpected host sync")):
                meta_mod.preseed_kda_states(binding)
            self.assertTrue(torch.equal(scratch[0], temporal[3]))
            self.assertTrue(torch.equal(scratch[2], temporal[1]))
            self.assertTrue(torch.equal(scratch[1::2], torch.full_like(scratch[1::2], -1)))

    def test_kda_non_contiguous_valid_rows_and_preseed_fallback(self):
        tpl = torch.zeros(1)
        width = 3
        cases = (
            ("leading_invalid", torch.tensor([-1, 5]), torch.tensor([-1, 0]), [False, True], [0, 3, 6]),
            ("interior_invalid", torch.tensor([5, -1, 2]), torch.tensor([3, -1, 1]), [True, False, True], [0, 3, 6, 9]),
            ("all_valid", torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2]), [True, True, True], [0, 3, 6, 9]),
            ("all_invalid", torch.tensor([-1, -1]), torch.tensor([-1, -1]), [False, False], [0, 0, 0]),
            ("tail_padding", torch.tensor([4, 6, -1]), torch.tensor([2, 0, -1]), [True, True, False], [0, 3, 6, 6]),
        )
        for name, working, scratch, exp_valid, exp_bounds in cases:
            with self.subTest(case=name):
                bs = int(working.numel())
                plan = cache_mod.KdaVerifyMetadataPlan(tpl, batch_size=bs, width=width, working_slots=8, scratch_slots=4)
                query = torch.arange(bs + 1, dtype=torch.int64) * width
                md = plan(working, scratch, query)
                self.assertEqual(md.valid.tolist(), exp_valid)
                self.assertEqual(md.invalid.tolist(), [not v for v in exp_valid])
                self.assertEqual(md.bounds.tolist(), exp_bounds)
                self.assertEqual(md.inverse_order.tolist(), list(range(bs)))
                self.assertEqual(md.token_order.tolist(), list(range(bs * width)))

                valid_slots = {int(scratch[r]) for r, v in enumerate(exp_valid) if v}
                for r, v in enumerate(exp_valid):
                    dest_slot = int(md.dest[r]) // width
                    if v:
                        self.assertEqual(dest_slot, int(scratch[r]))
                        self.assertEqual(int(md.source[r]), int(working[r]))
                        self.assertEqual(int(md.conv_slots[r]), int(working[r]))
                    else:
                        self.assertEqual(int(md.conv_slots[r]), -1)
                        self.assertNotIn(dest_slot, valid_slots)

                # Check all recurrent writes and the invalid-row mask against the original token order.
                tokens = torch.arange(1, bs * width + 1, dtype=torch.float32).view(bs, width)
                expected = tokens.cumsum(1) + working[:, None] + 10
                states = torch.zeros(4 * width)
                output = torch.zeros_like(tokens)
                for row, (lo, hi) in enumerate(zip(md.bounds[:-1], md.bounds[1:])):
                    values = tokens.flatten()[lo:hi].cumsum(0) + md.source[row] + 10
                    states[md.indices[lo:hi].long()] = output.flatten()[lo:hi] = values
                masked = cache_mod.mask_glm53_flash_kda(output, md.invalid, torch.zeros(1))
                torch.testing.assert_close(masked, expected.masked_fill(md.invalid[:, None], 0))
                torch.testing.assert_close(states.view(-1, width)[scratch[md.valid]], expected[md.valid])

        # Decode KDA (in-place persistent pool) rejects interior invalid rows but accepts tail padding.
        dec = cache_mod.KdaDecodeMetadataPlan(tpl, batch_size=2, working_slots=4)
        self.assertEqual(dec(torch.tensor([2, -1]), None, None).valid.tolist(), [True, False])
        with self.assertRaises(UnsupportedNativeCapture):
            dec(torch.tensor([-1, 2]), None, None)

        # Verify preseed_kda_states falls back to PyTorch copy when Triton launch fails.
        t0 = torch.arange(4 * 2 * 2 * 2, dtype=torch.float32).view(4, 2, 2, 2) + 1.0
        s0 = torch.full((6, 2, 2, 2), -9.0, dtype=torch.float32)
        t1 = t0 * 2.0
        s1 = torch.full((6, 2, 2, 2), -7.0, dtype=torch.float32)
        md = NS(valid=torch.tensor([True, False, True]), source=torch.tensor([3, 0, 1]), dest=torch.tensor([4, 2, 0]))
        bindings = NS(decode_mode=False, batch_size=3, kda=md, kda_preseed=(t0, s0, 2, 8, 32, 48), kda_preseed_pairs=((t0, s0), (t1, s1)))
        failure = MagicMock()
        failure.__getitem__.return_value.side_effect = RuntimeError("triton compile failed")
        with (
            patch.object(meta_mod, "_DISABLED_VERIFY_TRITON", set()), patch.object(meta_mod, "triton", object()),
            patch.object(meta_mod, "_preseed_kda_states_batched_kernel", failure, create=True),
        ):
            for _ in range(2):
                meta_mod.preseed_kda_states(bindings)
            failure.__getitem__.return_value.assert_called_once()
            self.assertIn("preseed", meta_mod._DISABLED_VERIFY_TRITON)
            for source, dest, initial in ((t0, s0, -9), (t1, s1, -7)):
                torch.testing.assert_close(dest[[4, 0]], source[[3, 1]])
                self.assertTrue((dest[2] == initial).all())
            with self.assertRaises(UnsupportedNativeCapture):
                meta_mod.preseed_kda_states(NS(decode_mode=False, batch_size=2, kda=md, kda_preseed=None, kda_preseed_pairs=()))


if __name__ == "__main__":
    unittest.main()
