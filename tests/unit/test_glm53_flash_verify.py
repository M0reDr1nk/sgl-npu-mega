"""Unit tests for GLM-5.3-Flash Target Verify, StaticSession, VocabShard, KDA/KPool, and CacheGuard fast path."""

from __future__ import annotations

import importlib
import json
import os
import pkgutil
import sys
import tempfile
import unittest
from contextlib import nullcontext
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch

import torch

from sgl_npu_mega.models.glm53_flash.glm53_flash_session import write_json_binding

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
    glm53_flash_bridge as bridge,
    glm53_flash_cache as cache_mod,
    glm53_flash_kpool as kpool,
    glm53_flash_model as model_mod,
    glm53_flash_session as session_mod,
    glm53_flash_target_graph as verify_mod,
    glm53_flash_target_metadata as meta_mod,
)

fixtures = importlib.import_module(".graph_backend_fixtures", __package__) if __package__ else importlib.import_module("graph_backend_fixtures")


@unittest.skipUnless(find_spec("bladert"), "requires Blade tiling contracts")
def test_dense_rms_mx_quant_dynamic_vector_core_tiling():
    from sgl_npu_mega.models.glm53_flash.glm53_flash_moe import glm53_flash_verify_moe_ops

    for rows, cores in ((4, 4), (6, 6), (8, 8), (12, 12), (16, 16), (24, 24), (32, 32), (48, 48), (96, 48)):
        ops = glm53_flash_verify_moe_ops(rows, vector_cores=48)
        op = ops["npu::npu_rms_norm_dynamic_mx_quant"]
        assert op.core_num == cores and rows % cores == 0
        assert op.contract["tiling_checks"]["mTailCores"] == 0
        assert isinstance(ops["npu::npu_moe_init_routing_v2"], tuple) == (rows == 96)
    for bad_rows in (64, 72):
        assert "npu::npu_rms_norm_dynamic_mx_quant" not in glm53_flash_verify_moe_ops(bad_rows, vector_cores=48)
    ops_32 = glm53_flash_verify_moe_ops(64, vector_cores=32)
    assert ops_32["npu::npu_rms_norm_dynamic_mx_quant"].core_num == 32
    for cores in (54, 64, 72):
        ops_96 = glm53_flash_verify_moe_ops(96, vector_cores=cores)
        assert ops_96["npu::npu_rms_norm_dynamic_mx_quant"].core_num == 48
    assert "npu::npu_rms_norm_dynamic_mx_quant" not in glm53_flash_verify_moe_ops(48, vector_cores=0)


def test_target_verify_limits_direct_moe_to_small_batches(monkeypatch):
    capture = object()
    hidden = torch.ones((1, 4096), dtype=torch.bfloat16)
    streams = model_mod.Glm53FlashMhc.expand_streams(hidden)
    mega = object.__new__(model_mod.Glm53FlashMegaModel)
    mega._embed, mega._lm_head, mega.tp_sum = Mock(return_value=hidden), Mock(), Mock()
    mega.final_norm_weight, mega.final_norm_eps, mega.final_norm_bias = torch.ones(4096), 1e-6, None
    mhc = NS(attn_pre=Mock(return_value=(hidden, None, None)), apply_post=Mock(return_value=streams),
             attn_post_to_ffn_pre=Mock(return_value=(hidden, streams, None, None, None)))
    mlp = Mock()
    mega.layers = (NS(layer_id=3, is_sparse_mlp=True, mhc=mhc, attention=Mock(), mlp=mlp),)
    monkeypatch.setitem(sys.modules, "bladert.graph.capture", NS(
        current_capture=lambda: capture, layer_scope=lambda _: nullcontext(), UnsupportedNativeCapture=UnsupportedNativeCapture,
    ))
    monkeypatch.setattr(model_mod, "_rms_norm", lambda *args, **kwargs: hidden)
    for batch, decode, allowed in ((8, False, True), (16, False, False), (16, True, True)):
        mega.decode_mode = decode
        mega.forward(NS(batch_size=batch, _runner_slot=Mock()))
        mlp.forward.assert_called_with(capture, hidden, mega.tp_sum, allow_direct=allowed)


def _require_host_deps(case) -> None:
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == "":
        case.skipTest("SGLang NPU imports require visible devices")
    for dep in ("bladert", "sglang", "torch_npu"):
        if find_spec(dep) is None:
            case.skipTest(f"requires {dep}")


def _hybrid_backend(pool, **linear):
    return NS(full_attn_backend=NS(token_to_kv_pool=pool), linear_attn_backend=NS(**linear))


def _physical_pool(*, wrapped=True, compressed=True):
    def buffers(*shape):
        return [torch.empty(shape, dtype=torch.bfloat16) for _ in range(2)]

    kv = NS(
        k_buffer=buffers(1, 512, 1, 512), start_layer=3, layer_transfer_counter=None,
        dtype=torch.bfloat16, store_dtype=torch.bfloat16, kpool_use_compress=compressed,
        indexer_layer_id_to_slot={3: 1, 4: 0}, index_k_buffer=buffers(4, 128),
        _compress_tail_k=buffers(2, 10, 128), _compress_tail_score=buffers(2, 10, 128),
    )
    if compressed:
        kv.physical_page_size = 128
    kv._kv_local_offset = lambda layer: layer - kv.start_layer

    def get_kv(layer):
        raw = kv.k_buffer[kv._kv_local_offset(layer)]
        return (raw.view(-1, kv.physical_page_size, 1, 512) if kv.kpool_use_compress else raw), None

    kv.get_kv_buffer = MagicMock(side_effect=get_kv)
    kv.get_index_k_buffer = MagicMock(side_effect=lambda i: kv.index_k_buffer[kv.indexer_layer_id_to_slot[i]])
    kv.get_compress_tail_buffers = MagicMock(side_effect=lambda i: (
        kv._compress_tail_k[i - kv.start_layer], kv._compress_tail_score[i - kv.start_layer],
    ))
    if not wrapped:
        return kv, kv
    pool = NS(full_kv_pool=kv, full_attention_layer_id_mapping={7: 4, 11: 3}, layer_transfer_counter=None)
    pool.get_kv_buffer = MagicMock(side_effect=lambda i: pool.full_kv_pool.get_kv_buffer(pool.full_attention_layer_id_mapping[i]))
    router = pool.layer_router = NS(_pool=pool, _layers={i: NS(view=kv, view_layer_id=j) for i, j in pool.full_attention_layer_id_mapping.items()})
    router.read = MagicMock(side_effect=lambda i: router._layers[i])
    return pool, kv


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
        self.backend = _hybrid_backend(self.pool, req_to_token_pool=NS(mamba_map={0: 0}), state_layer_cache=lambda _: self.state)

    def test_audit_borrows_layouts_and_reuses_cann_status(self):
        weight = torch.arange(12).reshape(3, 4)[:, 1:]
        model = NS(named_parameters=lambda: [("embed_tokens.weight", weight)],
                   model=NS(config=NS(full_attention_layer_ids=[3, 7]), decoder=NS(self_attn=NS(layer_id=3))))
        handles = (bridge.Glm53FlashTargetBridge(model, False, 6, self.pool, {}),
                   bridge.Glm53FlashNextNBridge(model, NS(borrowed=(weight,)), self.pool, {}))
        for role, handle in zip(("target", "nextn"), handles):
            runtime = NS(role=role, embedding=NS(weight=weight), mega_model=NS(borrowed_tensors=(weight,)))
            with patch.object(bridge, "standard_cann_status") as probe:
                report = json.loads(json.dumps(handle.binding_layout(runtime)))
                probe.assert_not_called()
            self.assertEqual(report["host"]["embed_tokens.weight"], report["blockrt"]["borrowed.0"])
            self.assertEqual(report["blockrt"]["borrowed.0"]["storage_offset"], 1)
            self.assertEqual(report["shared_kv"]["3"]["kv"]["data_ptr"], self.kv[3].data_ptr())

    def test_toolkit_skips_non_object_metadata(self):
        path = Path(bridge.__file__).parents[2] / "operators/native/toolkit.py"
        spec = importlib.util.spec_from_file_location("test_toolkit", path)
        toolkit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(toolkit)
        with TemporaryDirectory() as tmp:
            config = Path(tmp) / "opp/built-in/op_impl/ai_core/tbe/config/ascend950"
            config.mkdir(parents=True)
            (config / "1-ops-info.json").write_text("[]", encoding="utf-8")
            (config / "2-ops-info.json").write_text('{"Op": {}}', encoding="utf-8")
            self.assertTrue(toolkit.toolkit_op_supports(tmp, "Op"))
            self.assertFalse(toolkit.toolkit_op_supports(tmp, "Missing"))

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
        pool, _ = _physical_pool(wrapped=False)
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
        for name in ("full_attn_backend", "linear_attn_backend"):
            with patch.object(self.backend, name, NS(**vars(getattr(self.backend, name)))):
                with self.assertRaises(AddressChangedError):
                    guard.verify(self.backend)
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
        with TemporaryDirectory() as root, patch("sgl_npu_mega.models.glm53_flash.glm53_flash_session._audit_directory", return_value=Path(root)):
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
        _require_host_deps(self)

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

    def test_target_host_votes(self):
        from sgl_npu_mega.integration import binding, routing

        b = object.__new__(binding.Binding)
        # Target route votes even when local session is absent; fatal capture errors re-raise.
        b.vote_mode, b.steps, b.runtime, b.bridge, b.constraints, b.hit = "always", 5, None, bridge.Glm53FlashTargetBridge(None, False, 6), NS(max_window=4096), Mock()
        st = verify_mod.Glm53FlashVerifyGraphStrategy(b)
        batch = NS(forward_mode=NS(is_target_verify=lambda: True, is_decode=lambda: False), batch_size=1, input_ids=torch.ones(6), out_cache_loc=torch.ones(6), seq_lens_cpu=[1024], sampling_info=NS(is_all_greedy=True), return_logprob=False)
        with patch.object(routing, "_minimum_tp_vote", return_value=0) as vote:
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
        from sgl_npu_mega.models.glm53_flash.glm53_flash_mtp_decoder import (
            MtpDecoderLayer,
            MtpInputProjection,
            add_rms_norm,
            rms_norm,
            run_draft_suffix,
        )
        from sgl_npu_mega.layers.quant_linear import native_mx_linear_weights
        from sgl_npu_mega.models.glm53_flash.glm53_flash_moe import native_mxfp8_expert_weights
        from sgl_npu_mega.models.glm53_flash.glm53_flash_mtp_runtime import Glm53FlashDraftSuffixSession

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
    def test_target_votes_after_local_validation(self):
        with fixtures.tp_group():
            routing = importlib.import_module("sgl_npu_mega.integration.routing")

            for mode in ("auto", "always", "replicated"):
                for failure, peer in ((None, -1), (AddressChangedError("moved"), 1), (ValueError("invalid"), 1)):
                    binding = NS(bridge=bridge.Glm53FlashTargetBridge(None, True, 1), steps=0,
                                 target_route=Mock(return_value=True), vote_mode=mode, hit=Mock())
                    strategy = verify_mod.Glm53FlashVerifyGraphStrategy(binding)
                    unit, inputs = Mock(), Mock()
                    inputs.inputs.side_effect = failure
                    backend = NS(_sessions={1: (unit, inputs)}, replay_native=Mock(return_value="native"), copy_output=Mock())
                    with self.subTest(mode=mode, failure=failure), patch.object(
                        routing, "_minimum_tp_vote", side_effect=lambda local: min(local, peer)
                    ) as vote:
                        if mode == "replicated" and failure is None:
                            unit.outputs = _DummyLogitsOutput(None)
                            strategy.replay(backend, 1, NS())
                            unit.replay.assert_called_once()
                        elif isinstance(failure, ValueError) and mode != "replicated":
                            self.assertEqual(strategy.replay(backend, 1, NS()), "native")
                            unit.replay.assert_not_called()
                        else:
                            with self.assertRaises(type(failure) if mode == "replicated" else AddressChangedError):
                                strategy.replay(backend, 1, NS())
                            unit.replay.assert_not_called()
                        self.assertEqual(vote.call_count, int(mode != "replicated"))

    def test_cleanup_retries_failed_units_and_recapture_retires_only_matching_copies(self):
        strategy = verify_mod.Glm53FlashVerifyGraphStrategy(NS(bridge=NS(decode_mode=True)))
        graph = fixtures.warmup_modules()[0]
        backend = object.__new__(graph.MegaGraphBackend)
        backend._device_module, backend._output_copies = Mock(), {}
        first, second = Mock(), Mock()
        backend._sessions = {1: (first, Mock()), 2: (second, Mock())}
        strategy._owned_keys.update(backend._sessions)
        backend._device_module.synchronize.side_effect = RuntimeError("busy")
        with self.assertRaisesRegex(RuntimeError, "busy"):
            strategy.cleanup(backend)
        self.assertEqual(strategy._owned_keys, {1, 2})
        first.runtime.close.assert_not_called()
        backend._device_module.synchronize.side_effect = None
        first.runtime.close.side_effect = RuntimeError("close")
        with self.assertLogs(session_mod.logger, "ERROR"), self.assertRaisesRegex(RuntimeError, "cleanup"):
            strategy.cleanup(backend)
        self.assertEqual(set(backend._sessions), {1})
        self.assertEqual(strategy._owned_keys, {1})
        second.runtime.close.assert_called_once()
        first.runtime.close.side_effect = None
        key = ("glm53_verify", 1, "next_token_logits")
        old = backend.copy_output(key, torch.ones(1, 8))
        other = ("glm53_verify", 2, "next_token_logits")
        backend.copy_output(other, torch.ones(2, 8))
        with (fixtures.tp_group(), patch.dict(sys.modules, {"sgl_npu_mega.integration.graph_backend": graph}),
              patch("sgl_npu_mega.integration.routing.all_admit", side_effect=bool),
              patch.object(verify_mod, "run_static_tuning", return_value=False)):
            strategy._publish_verify_unit(backend, 1, True, Mock(), Mock())
        self.assertIn(other, backend._output_copies)
        self.assertEqual(backend.copy_output(key, torch.zeros(1, 64)).shape, (1, 64))
        self.assertTrue(torch.equal(old, torch.ones(1, 8)))
        strategy.cleanup(backend)
        self.assertFalse(strategy._owned_keys or backend._sessions)

    def test_verify_failure_releases_candidate_before_publish(self):
        for stage in ("warmup", "tuning"):
            strategy = verify_mod.Glm53FlashVerifyGraphStrategy(NS(bridge=NS(decode_mode=False)))
            backend = NS(_sessions={}, _device_module=MagicMock(), _close_unit=lambda u: u.runtime.close())
            unit, bindings = NS(runtime=MagicMock()), MagicMock()

            def fail(*args, **kwargs):
                self.assertFalse(backend._sessions or strategy._owned_keys)
                raise RuntimeError(stage)

            with (
                self.subTest(stage=stage),
                patch.dict(sys.modules, {"sgl_npu_mega.integration.graph_backend": fixtures.warmup_modules()[0]}),
                fixtures.tp_group(), patch("sgl_npu_mega.integration.routing.all_admit", side_effect=bool),
                patch.object(meta_mod, "warmup_verify_refresh_triton", side_effect=fail if stage == "warmup" else None),
                patch.object(verify_mod, "run_static_tuning", side_effect=fail),
                self.assertRaisesRegex(RuntimeError, stage),
            ):
                strategy._publish_verify_unit(backend, 16, True, unit, bindings)
            self.assertFalse(backend._sessions or strategy._owned_keys)
            backend._device_module.synchronize.assert_called_once_with()
            unit.runtime.close.assert_called_once_with()
            bindings.close.assert_called_once_with()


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
        from sgl_npu_mega.models.glm53_flash import glm53_flash_model as model_mod
        from sgl_npu_mega.models.glm53_flash import glm53_flash_ops as nc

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

    def test_dependency_regions_reject_unproduced_siblings_and_stride_holes(self):
        base = torch.arange(32)
        def node(inputs, outputs):
            return NS(op_name="View", inputs=inputs, outputs=outputs, native_tensor_lists=(),
                      collective_owner=None, native_compile=None)

        check = session_mod._check_recorded_dependencies
        producer = node((), (base[2:8], base[8:12]))
        check([producer, node((base[4:10].view(2, 3),), ())], (), (base[2:12].view(torch.uint8),), ())
        for view in (base[:3], base[11:13], base[20:]):
            with self.assertRaises(UnsupportedNativeCapture):
                check([producer, node((view,), ())], (), (), ())
        with self.assertRaises(UnsupportedNativeCapture):
            check([node((), (base[::2],))], (), (base[1:2],), ())
        check([], (base[::2],), (base[2:8:2],), ())
        with self.assertRaises(UnsupportedNativeCapture):
            check([], (base[4:8],), (base[3:5],), ())

    def test_decode_compacts_valid_rows_without_scalar_reads_or_verify_copies(self):
        plan = cache_mod.KdaDecodeMetadataPlan(torch.zeros(1), 4, 8)
        for slots in ([2, -1, 3, 6], [-1, -1, -1, -1], [1, 4, 5, -1]):
            working = torch.tensor(slots)
            with session_mod._RejectUnrecordedEffects(()):
                metadata = plan(working, None, None)
            self.assertIsNone(metadata.source)
            self.assertIsNone(metadata.dest)
            active = [slot for slot in slots if slot >= 0]
            self.assertEqual(metadata.indices[:len(active)].tolist(), active)
            self.assertEqual(metadata.bounds.tolist(), [min(i, len(active)) for i in range(5)])
            self.assertTrue(torch.equal(metadata.conv_slots[metadata.inverse_order], working))
            self.assertTrue(torch.equal(working[metadata.token_order][metadata.inverse_order], working))

    def test_bs1_dummy_slots_allow_tuning_and_replay_without_scalar_reads(self):
        slots = torch.zeros(6, dtype=torch.int64)
        target = object.__new__(verify_mod.VerifyGraphBindings)
        target.batch_size, target.decode_mode, target.kpool = 1, False, object()
        target.runner, target.cache_guard, target._output_slots = NS(attn_backend=object()), Mock(), lambda: slots
        target.try_fast_refresh = Mock(return_value=True)
        strategy = verify_mod.Glm53FlashVerifyGraphStrategy(NS(bridge=NS(decode_mode=False)))
        backend = NS(_sessions={}, _device_module=Mock(), _close_unit=Mock())
        unit = Mock()
        with (
            patch.dict(sys.modules, {"sgl_npu_mega.integration.graph_backend": fixtures.warmup_modules()[0]}),
            fixtures.tp_group(), patch("sgl_npu_mega.integration.routing.all_admit", side_effect=bool),
            patch.object(meta_mod, "warmup_verify_refresh_triton"),
            patch.object(verify_mod, "run_static_tuning", return_value=True) as tune,
            session_mod._RejectUnrecordedEffects(()),
        ):
            strategy._publish_verify_unit(backend, 1, True, unit, target)
            tune.assert_called_once()
            self.assertTrue(verify_mod.prepare_target(backend._sessions[1], 1))
            target.try_fast_refresh.assert_called_once()
        strategy.cleanup(backend)

    def test_bs1_vectorized_tail_matches_masked_reference_without_scalar_reads(self):
        slots = torch.zeros(6, dtype=torch.int64)
        plan = NS(num_draft_tokens=6, req=torch.tensor([2]), write_start=torch.tensor([7]),
                  tail_logical_start=torch.tensor([4]), write_loc=torch.tensor([[1, 2]]), effective_n_per_batch=None)
        binding = kpool.KPoolVerifyBinding(plan, slots, batch=1, width=6, pool_size=4, request_slots=4, cache_slots=16)
        key, score = (torch.randn(6, 128, dtype=torch.bfloat16) for _ in range(2))
        initial = [torch.randn(n, 128, dtype=torch.bfloat16) for n in (16, 40, 40)]

        def run(buffers):
            index, keys, scores = (t.clone() for t in initial)
            kpool.apply_glm53_flash_kpool_write(
                index, key, score, keys, scores, torch.zeros(4, 128), binding.addresses,
                vectorized_buffers=buffers,
            )
            return index, keys, scores

        for active in (False, True, False):
            slots[0] = int(active)
            with session_mod._RejectUnrecordedEffects(()):
                binding.refresh(plan, slots)
                result = run(binding.vectorized_buffers)
            if not active:
                # The inactive request maps to slot zero, which may hold another request's tail.
                self.assertTrue((binding.vectorized_buffers.tail_rows < 10).all())
            for actual, expected, original in zip(result, run(None), initial, strict=True):
                self.assertTrue(torch.equal(actual, expected))
                if not active:
                    self.assertTrue(torch.equal(actual, original))
                else:
                    self.assertFalse(torch.equal(actual, original))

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

    def test_fast_refresh_cache_guard(self):
        # Fast refresh rejects pointer, stream, scalar, and CP metadata changes.
        slots = {n: NS(buffer=torch.zeros(4, dtype=torch.int64)) for n in verify_mod._VERIFY_SLOTS}
        for slot in slots.values():
            slot.offset = 0
            slot.slice_for = lambda bs, tokens, s=slot: s.buffer[s.offset:s.offset + bs]
        plan = NS(req=torch.zeros(2, dtype=torch.int64), write_start=torch.zeros(2, dtype=torch.int64), tail_logical_start=torch.zeros(2, dtype=torch.int64), write_loc=torch.zeros((2, 2), dtype=torch.int64), effective_n_per_batch=torch.full((2,), 6, dtype=torch.int64), num_draft_tokens=6)
        full_md = NS(block_tables=torch.zeros((2, 4), dtype=torch.int32), seq_lens=torch.zeros(2, dtype=torch.int32), actual_seq_lengths_q=torch.zeros(2, dtype=torch.int32), pool_query_ends=torch.zeros(2, dtype=torch.int64), pool_key_lens=torch.zeros(2, dtype=torch.int64), pool_tail_lens=torch.zeros(2, dtype=torch.int64), pool_page_table=torch.zeros((2, 4), dtype=torch.int32), kpool_write_plan=plan, cp_read_metadata=None, cp_query_num_tokens=None)
        b = object.__new__(verify_mod.VerifyGraphBindings)
        b.runner = NS(buffer_registry=NS(has_slot=lambda n: n in slots, get_slot=lambda n: slots[n]))
        b.full = NS(forward_metadata=full_md)
        b.linear = NS(forward_metadata=NS(mamba_cache_indices=torch.zeros(2, dtype=torch.int64), query_start_loc=torch.zeros(3, dtype=torch.int64)), verify_intermediate_state_indices=torch.zeros(2, dtype=torch.int64))
        b.decode_mode, b.kpool, b._has_query_start_loc, b.kda, b._refresh_graph = False, object(), True, NS(indices=torch.zeros(2, dtype=torch.int64)), MagicMock()
        b.batch_size, b.tokens = 2, 12
        b._fast_replay_cache = b._build_fast_replay_cache(123)
        with patch.object(verify_mod.torch, "npu", NS(current_stream=lambda _d: NS(npu_stream=123)), create=True):
            self.assertTrue(b.try_fast_refresh())
            plan.num_draft_tokens = 5; self.assertFalse(b.try_fast_refresh()); plan.num_draft_tokens = 6
            full_md.cp_read_metadata = object(); self.assertFalse(b.try_fast_refresh()); full_md.cp_read_metadata = None
            slots["positions"].offset = 1
            self.assertFalse(b.try_fast_refresh())
            b._refresh_graph.replay.assert_called_once()
            slots["positions"].offset = 0
            slots["positions"].buffer = slots["positions"].buffer.clone(); self.assertFalse(b.try_fast_refresh())

        # TargetCacheGuard fast path catches _kv_local_offset drift and same-ptr dtype rebinding.
        pool, _ = _physical_pool(wrapped=False)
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
                    fixtures.tp_group(), patch.object(session_mod, "_tp_hashes_match", return_value=True),
                    patch.dict(sys.modules, {"sgl_npu_mega.integration.graph_backend": fixtures.warmup_modules()[0]}),
                    self.assertRaises(RuntimeError),
                    session_mod.publish_session(backend, 1, runtime, owned, close, vote),
                ):
                    session_mod.run_static_tuning(1, runtime, post_warmup_hook=hook, admit=vote)
                self.assertFalse(backend._sessions or owned)
                close.assert_called_once_with()
                backend._device_module.synchronize.assert_called_once_with()
                self.assertEqual(hook.call_count, int(phase == "hook"))
                self.assertEqual(vote.call_count, 5)

    def test_collective_preflight_agreement(self):
        provider = fixtures.collectives_module().provider
        self.enterContext(patch.dict(sys.modules, {
            "sgl_npu_mega.operators.collectives.provider": provider,
            "sgl_npu_mega.operators.native.toolkit": NS(_vector_core_count=MagicMock()),
        }))
        artifact = Path(self.enterContext(TemporaryDirectory())) / "k.bin"
        artifact.write_bytes(b"kernel")
        kernel = NS(entry="mk_p2p_allreduce_push_twoshot_bfloat16", artifact=artifact, blocks=64, sync_all=False,
                    fixed_vector_lanes=True, outputs=[("sum", (96, 4096), torch.bfloat16)])
        head = NS(tp_size=2, num_embeddings_per_partition=64)
        for case in ("ok", "plan", "kernel", "hccl", "gather", "ccu", "missing", "invalid", "unexpected"):
            instance = MagicMock(spec=provider.NativeCollectives)
            instance.prepare_all_reduce.return_value = instance.prepare_all_gather.return_value = kernel
            instance.prepare_all_reduce.side_effect = {"missing": OSError(), "invalid": ValueError(), "unexpected": KeyError()}.get(case)
            if case == "ccu":
                instance.prepare_all_gather.side_effect = NotImplementedError("CCU limit")
            phases = iter(("plan", "kernel"))

            def exchange(peers, local, group=None):
                for peer in peers:
                    peer.copy_(local)
                if case == next(phases):
                    peers[1][0] ^= 0xFF

            with (
                self.subTest(case=case), fixtures.tp_group("hccl" if case == "hccl" else "gloo"),
                patch.object(provider.NativeCollectives, "supports_group", return_value=True) as supports,
                patch.object(provider.NativeCollectives, "create", return_value=instance) as create,
                patch("sgl_npu_mega.integration.routing.all_admit", side_effect=bool) as admit,
                patch("torch.distributed.all_gather", side_effect=exchange),
                self.assertRaisesRegex(RuntimeError, "collective preparation failed") if case == "unexpected" else nullcontext(),
            ):
                ok = session_mod.prepare_collectives(head, torch.zeros(1), (96, 4096), torch.bfloat16, torch.bfloat16,
                                                     role="Verify", include_gather=case in ("gather", "ccu"))
                self.assertEqual(ok, case in ("ok", "gather"))
                if case == "hccl":
                    admit.assert_not_called()
                else:
                    supports.assert_called_once()
                self.assertEqual(create.call_count, int(case not in ("hccl", "plan")))
                self.assertEqual(instance.prepare_all_reduce.call_count, create.call_count)
                if create.called:
                    self.assertIs(create.call_args.args[0], supports.call_args.args[0])
                if case in ("gather", "ccu"):
                    instance.prepare_all_gather.assert_called_once()
                    self.assertEqual(instance.prepare_all_gather.call_args.args[0].shape, (96, 64))

    def test_fused_kda_default_on_and_opt_out(self):
        for value in (None, "0", "true", "1"):
            env = {k: v for k, v in os.environ.items() if k != "SGLANG_GLM53_FLASH_MK_FUSE_KDA"}
            if value is not None:
                env["SGLANG_GLM53_FLASH_MK_FUSE_KDA"] = value
            with self.subTest(value=value), patch.dict(os.environ, env, clear=True):
                for batch in (0, 1, 2, 3, 4, 6, 8, 16):
                    for width in (1, 4, 5, 6, 8):
                        self.assertFalse(verify_mod._fuse_kda(batch, width, True))
                        self.assertEqual(
                            verify_mod._fuse_kda(batch, width, False),
                            value in (None, "1") and batch >= 1 and width in (4, 6, 8),
                        )

    def test_fused_kda_forward_dispatch(self):
        cases = (
            (1, True, True, True), (1, False, False, True), (1, False, True, False),
            (1, False, True, True), (2, False, True, True), (4, True, True, True),
            (4, False, False, True), (4, False, True, False), (4, False, True, True),
            (8, False, True, True),
        )
        for batch, decode, enabled, available in cases:
            with self.subTest(batch=batch, decode=decode, enabled=enabled, available=available):
                width = 1 if decode else 6
                eligible = enabled and not decode
                tokens = batch * width
                x = torch.zeros(tokens, 3072, dtype=torch.bfloat16)
                y = torch.ones(tokens, 8, 128, dtype=torch.bfloat16)
                core = NS(heads=8, dim=128, layer_id=0, conv_weight_t=None, o_norm_weight_bf16=None,
                          o_weight=None, o_scale=None, _project_qkvbfg=lambda *_: (x, y[:, :, 0], y, y))
                layer = NS(conv=[torch.empty(batch, width + 2, 3072, dtype=torch.bfloat16)],
                           temporal=torch.empty(batch, 8, 128, 128), intermediate_ssm=torch.empty(batch, width, 8, 128, 128))
                metadata = NS(query_start=None, conv_slots=None, accepted=None, bounds=None, indices=None, invalid=None,
                              token_order=torch.arange(batch), inverse_order=torch.arange(batch))
                bindings = NS(batch_size=batch, tokens=tokens, kda=metadata, kda_fused_params={0: (None, None, -5.0)},
                              linear=NS(state_layer_cache=lambda _: layer), decode_mode=decode, fuse_kda=enabled, kda_preseed=True)
                ops = NS(try_record_glm53_flash_kda_chain=Mock(return_value=y if available else None),
                         record_glm53_flash_kda_onorm=Mock(), record_glm53_flash_verify_split=Mock(),
                         record_glm53_flash_recurrent_kda_fused=Mock())
                stubs = {"bladert.graph.capture": NS(UnsupportedNativeCapture=ValueError), model_mod.__package__ + ".glm53_flash_ops": ops}
                with (patch.dict(sys.modules, stubs), patch.object(model_mod, "_apply_linear", side_effect=lambda t, *_: t),
                      patch.object(model_mod, "_causal_update", side_effect=RuntimeError("native convolution")) as native):
                    if eligible and available:
                        actual = model_mod.Glm53FlashKDA.forward(core, object(), x, bindings, lambda t: t)
                        self.assertTrue(torch.equal(actual, y.flatten(1)))
                        native.assert_not_called()
                    else:
                        with self.assertRaisesRegex(RuntimeError, "native convolution"):
                            model_mod.Glm53FlashKDA.forward(core, object(), x, bindings, lambda t: t)
                    self.assertEqual(ops.try_record_glm53_flash_kda_chain.call_count, int(eligible))


if __name__ == "__main__":
    unittest.main()
