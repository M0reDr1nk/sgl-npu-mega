"""Unit tests for GLM-5.3-Flash admission, cache guards, compat/model_args, and shared strategy contracts."""

from __future__ import annotations

from contextlib import contextmanager
import importlib
from importlib.util import find_spec
import inspect
import json
from pathlib import Path
import os
import pkgutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

from sgl_npu_mega.integration.audit import DispatchTracker, write_json_binding
from sgl_npu_mega.integration.tensor_bind import AddressChangedError
from sgl_npu_mega.models.glm53_flash import (
    glm53_flash_compat as compat,
    glm53_flash_model_args as model_args,
)
from sgl_npu_mega.models.glm53_flash.glm53_flash_cache import DraftCacheGuard, TargetCacheGuard
from sgl_npu_mega.models.glm53_flash.glm53_flash_target_graph import Glm53FlashVerifyGraphStrategy, VerifyGraphBindings


if __package__:
    from . import glm53_flash_fixtures as fixtures
else:
    import glm53_flash_fixtures as fixtures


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
        from sgl_npu_mega.models.glm53_flash import glm53_flash_sglang_bridge as bridge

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
        from sgl_npu_mega.models.glm53_flash import glm53_flash_sglang_bridge as bridge

        kv_128 = torch.zeros((4, 128, 1, 512), dtype=torch.bfloat16)
        pool = NS(
            dsa_kv_cache_store_fp8=False,
            get_kv_buffer=lambda i: (kv_128, None),
        )
        inner = NS(
            decoder=NS(self_attn=NS(layer_id=3)),
            _project_with_target_hidden=Mock(),
            embed_tokens=fixtures.replicated_embedding(),
            enorm=object(),
            hnorm=object(),
            eh_proj=object(),
        )
        with (
            patch.object(bridge, "draft_mode", return_value="fused"),
            patch.object(bridge, "DraftProjection", return_value=Mock()),
        ):
            reasons, handle = bridge.accept(NS(model=inner), pool, draft=True, steps=5)
        self.assertEqual(reasons, [])
        self.assertIsNotNone(handle)

    def test_both_roles_require_kv_and_replicated_embedding(self):
        from sgl_npu_mega.models.glm53_flash import glm53_flash_sglang_bridge as bridge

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
        from sgl_npu_mega.models.glm53_flash import glm53_flash_adapter as adapter, glm53_flash_sglang_bridge as bridge
        from sgl_npu_mega.models.glm53_flash.glm53_flash_target_logits import build_verify_vocab_shard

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
            patch.object(adapter, "validate_target_weights"), patch.object(adapter, "has_compatible_mx_projection", return_value=True),
            patch.object(bridge, "standard_cann_status"),
        ):
            self.assertIsNone(build_verify_vocab_shard(host))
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
        from sgl_npu_mega.models.glm53_flash import glm53_flash_adapter as adapter, glm53_flash_embedding as embedding

        table = fixtures.replicated_embedding()
        table.weight = torch.zeros((4, 8), dtype=torch.bfloat16)
        buf = torch.ones(2)
        model = NS(model=NS(embed_tokens=table), parameters=lambda: [table.weight], buffers=lambda: [buf])
        modules = {"bladert.graph.native": NS(load_native=Mock()), "sgl_npu_mega.paths": NS(ensure_operator_home=Mock())}
        with (
            patch.dict(sys.modules, modules), patch.object(adapter.TargetBinding, "build"),
            patch.object(embedding, "ModelArgsGLM5_3Flash", NS(vocab_size=4, hidden_size=8)),
        ):
            for draft in (True, False):
                runtime = adapter.build_runtime(model, draft=draft, decode_mode=False)
                self.assertEqual(runtime._host_owned_storages, {table.weight.data_ptr(), buf.data_ptr()})
                self.assertEqual(runtime.embedding.weight.data_ptr(), table.weight.data_ptr())
                with patch.object(embedding, "ReplicatedEmbedding", return_value=NS(weight=table.weight.clone())):
                    with self.assertRaisesRegex(RuntimeError, "borrow"):
                        adapter.build_runtime(model, draft=draft, decode_mode=False)

    def test_target_bucket_respects_native_can_run(self):
        strategy = Glm53FlashVerifyGraphStrategy(NS(bridge=NS(decode_mode=True)))
        backend = NS(_sessions={1: object()}, can_run_native=Mock(return_value=False))
        batch = NS(forward_mode=NS(is_decode=lambda: True))
        self.assertFalse(strategy.can_run(backend, batch, 1))
        backend.can_run_native.assert_called_once_with(batch, 1)
        backend.can_run_native.return_value = True
        self.assertTrue(strategy.can_run(backend, batch, 1))

    def test_cache_guards_drift_noncanonical_and_pre_refresh_check(self):
        full, linear = self.backend.full_attn_backend, self.backend.linear_attn_backend
        guard = TargetCacheGuard(full, linear, decode=False)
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
                    TargetCacheGuard(full, linear, decode=False)
                with self.assertRaises(AddressChangedError):
                    guard.verify(self.backend)

        # Replay verifies cache before refresh or unit replay.
        bindings = object.__new__(VerifyGraphBindings)
        bindings.runner, bindings.cache_guard = NS(attn_backend=self.backend), TargetCacheGuard(full, linear, decode=True)
        unit = Mock()
        from sgl_npu_mega.models.glm53_flash.glm53_flash_sglang_bridge import Glm53FlashTargetBridge

        st = Glm53FlashVerifyGraphStrategy(NS(bridge=Glm53FlashTargetBridge(None, True, 1), steps=0, target_route=Mock(return_value=True)))
        linear.req_to_token_pool = NS(mamba_map={0: 0})
        bindings.try_fast_refresh = Mock(return_value=True)
        with fixtures.tp_group(), self.assertRaises(AddressChangedError):
            st.replay(NS(_sessions={1: (unit, bindings)}, copy_output=Mock()), 1, NS(forward_mode=NS(is_decode=lambda: True)))
        bindings.try_fast_refresh.assert_not_called(); unit.replay.assert_not_called()

        dg = DraftCacheGuard(self.pool, 3, self.kv[3])
        dg.verify(self.pool)
        self.kv[3] = self.kv[3].clone()
        with self.assertRaises(AddressChangedError):
            dg.verify(self.pool)

    def test_binding_audit_preserves_legacy_name_and_distinct_shapes(self):
        with TemporaryDirectory() as root, patch("sgl_npu_mega.integration.audit.directory", return_value=Path(root)):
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

    def test_compat_pki_audit_and_model_args(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(compat.static_tuning_enabled())
            self.assertEqual(compat.p2p_max_bytes(), 192 * 1024)
            self.assertTrue(all(v is None for v in compat.standard_cann_status(toolkit_path="").values()))
        with patch.dict(os.environ, {"SGLANG_GLM53_FLASH_MK_STATIC_TUNING": "bad"}, clear=True), self.assertRaises(ValueError):
            compat.static_tuning_enabled()

        if all(find_spec(d) for d in ("bladert", "triton", "torch_npu")):
            from bladert.graph.compile.cache_paths import CACHE_ROOT
            from sgl_npu_mega.operators.native import pool_key_indexer as pki

            self.assertEqual(pki._overlay_cache_base(), CACHE_ROOT / "vendor_overlays")

            with TemporaryDirectory() as root, patch.object(pki, "pki_flag_drain_required", return_value=True), patch.object(pki, "_builtin_pki_flag_drain_vendor_opp") as stage:
                st = compat.standard_cann_status(root)
                self.assertTrue(st["pki_flag_drain_required"] and not st["standard_cann_only"])
                stage.assert_not_called()
            pki._builtin_pki_flag_drain_vendor_opp.cache_clear()
            try:
                with patch.dict(os.environ, {"MK_PKI_FLAG_DRAIN": "0"}, clear=True):
                    self.assertIsNone(pki._builtin_pki_flag_drain_vendor_opp())
                with TemporaryDirectory() as fake_cann, TemporaryDirectory() as cache_dir:
                    root_p = Path(fake_cann)
                    frontend = root_p / "pool_key_indexer.py"
                    frontend.write_text("# frontend\n", encoding="utf-8")
                    src_dir = root_p / "src"
                    (src_dir / "op_kernel/arch35").mkdir(parents=True)
                    (src_dir / "op_kernel/arch35/pool_key_indexer_kernel_arch35.h").write_text("// orig\n", encoding="utf-8")
                    helper = src_dir / "op_kernel/helper.h"
                    helper.write_text("// helper v1\n", encoding="utf-8")
                    common_dir = root_p / "common"
                    common_dir.mkdir()
                    entry = {"opFile": {"value": "pool_key_indexer"}}

                    def stage_once():
                        pki._builtin_pki_flag_drain_vendor_opp.cache_clear()
                        with (
                            patch.dict(os.environ, {"MK_PKI_FLAG_DRAIN": "1"}, clear=True),
                            patch.object(pki, "active_toolkit_root", return_value=str(root_p)),
                            patch.object(pki, "_overlay_cache_base", return_value=Path(cache_dir)),
                            patch.object(pki, "_pki_overlay_plan", return_value=(frontend, src_dir, common_dir, entry, "// fixed\n")),
                        ):
                            return pki._builtin_pki_flag_drain_vendor_opp()[0]

                    t1 = stage_once()
                    helper.write_text("// helper v2\n", encoding="utf-8")
                    t2 = stage_once()
                    entry = {"opFile": {"value": "pool_key_indexer_v2"}}
                    t3 = stage_once()
                    self.assertEqual(len({t1.name, t2.name, t3.name}), 3)
            finally:
                pki._builtin_pki_flag_drain_vendor_opp.cache_clear()

        with patch("sgl_npu_mega.integration.audit._current_rank", return_value=0) as rank:
            tracker = DispatchTracker(log_every=3)
            for route in ("verify", "verify", "draft", "verify", "draft", "draft"):
                tracker.hit(route)
            self.assertEqual((tracker.counts, rank.call_count), ({"verify": 3, "draft": 3}, 3))
        write_json_binding(NS(audit=None, role="target"), {"admitted": True})

        base = model_args.ModelArgsGLM5_3Flash()
        cfg = NS(**{n: getattr(base, n) for n in model_args._NATIVE_FIELDS}, linear_layer_ids=list(base.linear_layer_ids), full_attention_layer_ids=list(base.full_attention_layer_ids), layer_types=list(base.layer_types), linear_attn_config={"num_heads": base.linear_num_heads, "head_dim": base.linear_head_dim, "short_conv_kernel_size": base.linear_conv_kernel_size})
        parsed = model_args.native_serving_config(cfg)
        self.assertEqual((parsed.num_hidden_layers, parsed.n_routed_experts), (45, 288))
        cfg.num_hidden_layers = 46
        with self.assertRaises(ValueError):
            model_args.native_serving_config(cfg)


class FlashHostGraphAndSharedLayerTests(unittest.TestCase):
    def setUp(self):
        fixtures.require_host_deps(self)

    def test_host_package_imports_and_open_role(self):
        import sgl_npu_mega.models.glm53_flash as pkg
        from sgl_npu_mega.integration import binding
        from sgl_npu_mega.models.glm53_flash import glm53_flash_spec as spec

        imported = [importlib.import_module(m.name).__name__ for m in pkgutil.walk_packages(pkg.__path__, prefix=pkg.__name__ + ".")]
        self.assertIn("sgl_npu_mega.models.glm53_flash.glm53_flash_spec", imported)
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

    def test_host_weight_rollback_votes_and_strategy_delegation(self):
        from sgl_npu_mega.models.glm53_flash import glm53_flash_sglang_bridge as bridge
        from sgl_npu_mega.integration import binding, routing
        from sgl_npu_mega.integration.draft import NpuEagleDraftRuntime, _pd_draft_kv_ready
        from sgl_npu_mega.integration.graph_backend import MegaGraphBackend
        from sgl_npu_mega.layers.mtp_decoder import MtpDecoderLayer, MtpInputProjection, add_rms_norm, rms_norm, run_draft_suffix
        from sgl_npu_mega.layers.quant_linear import native_mx_linear_weights, native_mxfp8_expert_weights
        from sgl_npu_mega.models.glm53_flash.glm53_flash_mtp_runtime import Glm53FlashDraftDecodeStrategy, Glm53FlashDraftSuffixSession

        # Non-persistent buffer mutation and deleted weight rollback.
        model = torch.nn.Linear(2, 3)
        model.register_buffer("indices", torch.zeros(2), persistent=False)
        before = binding._weight_storages(model)
        model.indices = model.indices.clone()
        with self.assertRaisesRegex(RuntimeError, "indices"):
            binding._assert_host_weights_intact(model, before)
        b = object.__new__(binding.Binding)
        b.role = "target"
        b._build_runtime = lambda m, **kw: (setattr(m, "weight", None), NS())[1]
        with self.assertRaisesRegex(RuntimeError, "weight"):
            b.build(torch.nn.Linear(2, 3))
        self.assertIsNone(b.runtime)

        # Target route votes even when local session is absent; fatal capture errors re-raise.
        b.vote_mode, b.steps, b.runtime, b.bridge, b.constraints, b.hit = "always", 5, None, bridge.Glm53FlashTargetBridge(None, False, 6), NS(max_window=4096), Mock()
        st = Glm53FlashVerifyGraphStrategy(b)
        batch = NS(forward_mode=NS(is_target_verify=lambda: True, is_decode=lambda: False), batch_size=1, input_ids=torch.ones(6), out_cache_loc=torch.ones(6), seq_lens_cpu=[1024], sampling_info=NS(is_all_greedy=True), return_logprob=False)
        with patch.object(binding, "agree_target_route", return_value=binding.TargetRoute.HOST) as vote:
            self.assertEqual(st.replay(NS(_sessions={}, replay_native=Mock(return_value="native")), 1, batch), "native")
            vote.assert_called_once_with(0)
        st._publish_verify_unit = Mock()
        with patch.object(routing, "all_admit", side_effect=[True, False, False]):
            self.assertFalse(st._agree_capture(None, 1, None, None, None))
            with self.assertRaisesRegex(RuntimeError, "TP rank"):
                st._agree_capture(None, 1, None, None, RuntimeError("boom"))

        # MegaGraphBackend strategy + NpuEagleDraftRuntime delegation + shared MTP/quant layers.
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

        # Draft suffix double buffer & shared layers/quant_linear.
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

        # Verify & Draft capture maps and opaque launch allowlist must retain npu::swiglu_group_quant.
        from sgl_npu_mega.models.glm53_flash import glm53_flash_moe as moe_mod, glm53_flash_mtp as mtp_mod, glm53_flash_session as sess_mod
        from sgl_npu_mega.operators.native import swiglu_group_quant as sgq_mod

        self.assertIn("npu::swiglu_group_quant", sess_mod._OPAQUE_NATIVE_LAUNCHES)
        sentinel = object()
        with patch.object(sgq_mod, "swiglu_group_quant", return_value=sentinel):
            self.assertIs(moe_mod.glm53_flash_verify_moe_ops(6)["npu::swiglu_group_quant"], sentinel)
            with patch("sgl_npu_mega.operators.native.clipped_swiglu.clipped_swiglu", return_value=object()):
                self.assertIs(mtp_mod.glm53_flash_draft_capture_ops(1)["npu::swiglu_group_quant"], sentinel)

        # Draft capture enters use_flash_prepared_collectives().
        events = []
        @contextmanager
        def scope(tag):
            events.append(f"enter_{tag}")
            try:
                yield
            finally:
                events.append(f"exit_{tag}")
        projection = object()
        handle = bridge.Glm53FlashNextNBridge(None, projection)
        ds = Glm53FlashDraftDecodeStrategy(projection, NS(bridge=handle, runtime=object(), steps=5))
        with (
            patch("sgl_npu_mega.models.glm53_flash.glm53_flash_mtp_runtime._prepare_glm53_flash_draft_collectives", return_value=True),
            patch("sgl_npu_mega.models.glm53_flash.glm53_flash_mtp_runtime.use_flash_prepared_collectives", side_effect=lambda *_a, **_k: scope("d")),
            patch.object(Glm53FlashDraftSuffixSession, "capture_native_carried", side_effect=lambda *_a, **_k: (events.append("cap_d"), NS(steps=5, session=NS(runtime=NS()), close=lambda: None))[1]),
            patch("sgl_npu_mega.models.glm53_flash.glm53_flash_mtp_runtime.all_admit", return_value=True),
            patch("sgl_npu_mega.models.glm53_flash.glm53_flash_session.run_static_tuning", return_value=False),
        ):
            worker = NS(speculative_num_steps=5)
            ds._capture_suffix(NS(_sessions={}), NS(eagle_worker=worker), worker, "k2", NS(spec_info=NS(hidden_states=torch.zeros(2, 4))))
        self.assertEqual(events, ["enter_d", "cap_d", "exit_d"])


if __name__ == "__main__":
    unittest.main()
