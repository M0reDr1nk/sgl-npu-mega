"""Unit tests for layers (RMSNorm, MoeGating) and AscendC capture wrappers."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sgl_npu_mega.layers.layernorm import RMSNorm


class RMSNormTests(unittest.TestCase):
    def test_with_bias_uses_weight_dtype_and_applies_without_residual(self):
        norm = RMSNorm(hidden_size=4, dtype=torch.bfloat16, with_bias=True)
        self.assertEqual(norm.bias.dtype, torch.bfloat16)
        with torch.no_grad():
            norm.bias.fill_(2.0)
        x = torch.ones(2, 4, dtype=torch.bfloat16)
        y, passthrough = norm(x, residual=None)
        self.assertTrue(torch.allclose(y, torch.full_like(x, 3.0), atol=1e-2))
        self.assertIs(passthrough, x)

    def test_with_bias_applies_with_residual(self):
        norm = RMSNorm(hidden_size=4, dtype=torch.float32, with_bias=True)
        with torch.no_grad():
            norm.bias.fill_(1.5)
        x = torch.ones(2, 4)
        res = torch.zeros(2, 4)
        fake_npu = SimpleNamespace(
            npu_add_rms_norm=lambda a, b, w, epsilon: (a + 1.0, torch.ones(2, 1), a + b)
        )
        with patch.dict(sys.modules, {"torch_npu": fake_npu}):
            y, out_res = norm(x, residual=res)
        self.assertTrue(torch.allclose(y, torch.full_like(x, 3.5)))
        self.assertTrue(torch.allclose(out_res, x))


class MoeGatingTests(unittest.TestCase):
    def test_router_logits_override_validation(self):
        try:
            from sgl_npu_mega.layers.moe import MoeGating
        except Exception as exc:  # pragma: no cover - depends on torch_npu
            raise unittest.SkipTest(f"requires torch_npu: {exc}") from exc

        gate = MoeGating(hidden_size=4, num_experts=8, topk=2, dtype=torch.float32)
        x = torch.ones(2, 4, dtype=torch.float32)
        computed = torch.zeros(2, 8, dtype=torch.float32)

        with patch.object(
            torch.ops.aten.mm, "dtype", return_value=computed, create=True
        ):
            with self.assertRaisesRegex(ValueError, "metadata mismatch"):
                gate(x, router_logits_override=torch.zeros(2, 4, dtype=torch.float32))
            with self.assertRaisesRegex(ValueError, "must be float32"):
                gate(x, router_logits_override=torch.zeros(2, 8, dtype=torch.bfloat16))


class AscendCWrapperTests(unittest.TestCase):
    def test_try_direct_route_propagates_failure_after_quant(self):
        try:
            from sgl_npu_mega.operators.ascendc import moe_init_routing
        except Exception as exc:  # pragma: no cover - depends on bladert/torch_npu
            raise unittest.SkipTest(f"requires bladert: {exc}") from exc

        hidden = SimpleNamespace(
            shape=(4, 1024),
            device=SimpleNamespace(type="npu", index=0),
            dtype=torch.bfloat16,
        )
        expert_ids = torch.zeros(4, 8, dtype=torch.int32)
        capture = SimpleNamespace(
            _release_intermediate_storage=True,
            retain_output=Mock(),
        )
        fake_npu = SimpleNamespace(
            npu_dynamic_mx_quant=Mock(
                return_value=(
                    torch.zeros(4, 1024, dtype=torch.uint8),
                    torch.zeros(4, 16, 2, dtype=torch.uint8),
                )
            )
        )
        fake_op = Mock(side_effect=RuntimeError("capture failed"))
        with (
            patch.object(moe_init_routing, "_within_direct_window", return_value=True),
            patch.object(moe_init_routing, "ASCENDC_OPS", "/fake/ascendc_ops.so"),
            patch.object(moe_init_routing, "_vector_blocks", return_value=8),
            patch.dict(sys.modules, {"torch_npu": fake_npu}),
            patch.object(torch.ops.mk_ascendc, "moe_init_routing", fake_op, create=True),
        ):
            with self.assertRaisesRegex(RuntimeError, "capture failed"):
                moe_init_routing.try_direct_route(hidden, expert_ids, 256, capture)

    def test_pack_scatter_dsa_c8_kv_guards_and_dispatch(self):
        try:
            from sgl_npu_mega.operators.ascendc import pack_scatter_dsa_c8_kv
        except Exception as exc:  # pragma: no cover - depends on bladert/torch_npu
            raise unittest.SkipTest(f"requires bladert/torch_npu: {exc}") from exc

        kv_dim = 512 + 64 * 2 + (512 // 128) * 4
        k_buf = torch.zeros(16, 1, kv_dim, dtype=torch.uint8)
        kv_pool = SimpleNamespace(
            dsa_kv_cache_store_c8=True,
            quant_block_size=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            kv_cache_dim=kv_dim,
            dtype=torch.uint8,
            k_buffer=[k_buf],
            _kv_local_offset=lambda layer_id: layer_id,
        )
        capture = SimpleNamespace(retain_output=Mock())
        slot_mapping = torch.arange(2, dtype=torch.int32)
        k_nope = torch.zeros(2, 512, dtype=torch.bfloat16)
        k_pe = torch.zeros(2, 64, dtype=torch.bfloat16)

        with patch.object(pack_scatter_dsa_c8_kv, "ASCENDC_OPS", "/fake/ascendc_ops.so"):
            # Capture=None and bad slot dtype decline cleanly.
            self.assertFalse(
                pack_scatter_dsa_c8_kv.try_pack_scatter_dsa_c8_kv(
                    kv_pool, 0, slot_mapping, k_nope, k_pe, None
                )
            )
            self.assertFalse(
                pack_scatter_dsa_c8_kv.try_pack_scatter_dsa_c8_kv(
                    kv_pool, 0, slot_mapping.to(torch.float32), k_nope, k_pe, capture
                )
            )

            written = torch.zeros(16, kv_dim, dtype=torch.uint8)
            fake_op = Mock(return_value=written)
            with (
                patch.object(
                    pack_scatter_dsa_c8_kv.torch_npu,
                    "npu_dynamic_quant",
                    return_value=(
                        torch.zeros(8, 128, dtype=torch.uint8),
                        torch.ones(8, dtype=torch.float32),
                    ),
                ),
                patch.object(
                    torch.ops.mk_ascendc,
                    "pack_scatter_dsa_c8_kv",
                    fake_op,
                    create=True,
                ),
            ):
                ok = pack_scatter_dsa_c8_kv.try_pack_scatter_dsa_c8_kv(
                    kv_pool, 0, slot_mapping, k_nope, k_pe, capture
                )
            self.assertTrue(ok)
            fake_op.assert_called_once()
            # Captured kv_cache_u8 must be detached from stacked 5D k_buffer slices.
            self.assertIsNone(fake_op.call_args.args[4]._base)
            capture.retain_output.assert_called_once_with(written)

            # Mismatched slot_mapping length declines BEFORE calling npu_dynamic_quant.
            quant_mock = Mock()
            with patch.object(pack_scatter_dsa_c8_kv.torch_npu, "npu_dynamic_quant", quant_mock):
                self.assertFalse(
                    pack_scatter_dsa_c8_kv.try_pack_scatter_dsa_c8_kv(
                        kv_pool, 0, torch.arange(1, dtype=torch.int32), k_nope, k_pe, capture
                    )
                )
            quant_mock.assert_not_called()

            # CaptureResult includes kv_cache in inputs and a fresh detached alias in
            # outputs so Session::buildOpGraph() gets distinct input/output IDs on the
            # same underlying storage (preventing descIdxToGraphId_ == -1 collisions).
            cap_res = pack_scatter_dsa_c8_kv.PackScatterDsaC8KvOp().capture(
                torch.zeros(2, 512, dtype=torch.uint8),
                torch.zeros(2, 128, dtype=torch.uint8),
                torch.zeros(2, 16, dtype=torch.uint8),
                slot_mapping,
                written,
                2,
            )
            self.assertEqual(len(cap_res.inputs), 5)
            self.assertIs(cap_res.inputs[4], written)
            self.assertIsNot(cap_res.outputs[0], written)
            self.assertIsNone(cap_res.outputs[0]._base)
            self.assertEqual(cap_res.outputs[0].data_ptr(), written.data_ptr())
            self.assertEqual(
                cap_res.outputs[0].untyped_storage()._cdata,
                written.untyped_storage()._cdata,
            )


class ReviewRegressionTests(unittest.TestCase):
    def test_mtp_final_hidden_retained_before_logits_under_release_capture(self):
        try:
            from bladert.graph.capture.dag import MegaCapture
            from bladert.graph.ops.base import OpNode
            from sgl_npu_mega.models.glm52 import glm5_2_mtp as mtp
        except Exception as exc:  # pragma: no cover - depends on bladert/torch_npu
            raise unittest.SkipTest(f"requires bladert/torch_npu: {exc}") from exc

        class _NoAuxCapture(MegaCapture):
            _installs_aux = False

        cap = _NoAuxCapture()
        cap._release_intermediate_storage = True

        class _FakeMtpModel(torch.nn.Module):
            num_mtp_layers = 1
            index_share_for_mtp_iteration = False

            def forward(self, info, positions, token_hidden, prev_hidden, **kwargs):
                out = torch.ones_like(prev_hidden)
                cap.record(
                    OpNode.from_capture(
                        op_name="fake_norm",
                        inputs=[prev_hidden],
                        outputs=[out],
                        kernel_bundle=None,
                    )
                )
                return out, out, None

            def compute_logits(self, hidden, step, *, normalized=False):
                logits = torch.zeros(hidden.shape[0], 8, dtype=torch.float32)
                logits[:, 3] = 1.0
                cap.record(
                    OpNode.from_capture(
                        op_name="fake_head",
                        inputs=[hidden],
                        outputs=[logits],
                        kernel_bundle=None,
                    )
                )
                return logits

        proposer = mtp.Glm52MTPProposer(_FakeMtpModel(), lambda ids: ids.float().unsqueeze(-1))
        proposer.identity_recurrent_sampling = True
        proposer.skip_position_zero_mask = True

        batch_info = SimpleNamespace(kv_seq_len=torch.tensor([4]), index_rope_positions=torch.tensor([1]))
        draft_buf = torch.zeros((2, 1), dtype=torch.int32)
        with (
            patch.object(mtp, "_write_draft_token", side_effect=lambda buf, step, tok: buf),
            cap,
        ):
            out = proposer(
                batch_info,
                torch.tensor([1], dtype=torch.int32),
                torch.tensor([1], dtype=torch.int64),
                torch.ones((1, 4), dtype=torch.float32),
                torch.tensor([0], dtype=torch.int64),
                num_spec_steps=2,
                next_batch_infos=[batch_info],
                draft_token_ids_tensor=draft_buf,
                later_sample_indices=torch.tensor([0], dtype=torch.int64),
            )
            # Mirrors glm5_2_mtp_graph.py: must NOT fail with "already released".
            cap.retain_output(out.final_hidden_states)
        self.assertGreater(out.final_hidden_states.untyped_storage().nbytes(), 0)

    def test_stage_target_rejects_non_contiguous_output_hidden(self):
        try:
            from sgl_npu_mega.models.glm52.target_metadata import stage_target
        except Exception as exc:  # pragma: no cover - depends on triton
            raise unittest.SkipTest(f"requires triton: {exc}") from exc

        non_contig = torch.zeros((4, 2), dtype=torch.bfloat16).t()
        self.assertFalse(non_contig.is_contiguous())
        buffers = SimpleNamespace(
            previous_hidden_states=non_contig,
            block_tables=torch.zeros((2, 16), dtype=torch.int32),
        )
        with self.assertRaisesRegex(ValueError, "contiguous output buffer"):
            stage_target(
                buffers,
                ids=torch.tensor([1, 2], dtype=torch.int32),
                positions=torch.tensor([0, 0], dtype=torch.int32),
                slots=torch.zeros((2, 2), dtype=torch.int32),
                request_indices=torch.tensor([0, 1], dtype=torch.int32),
                table=torch.zeros((2, 16), dtype=torch.int32),
                rope=torch.zeros((8, 64), dtype=torch.bfloat16),
                page_size=16,
                steps=2,
                hidden=torch.zeros((2, 4), dtype=torch.bfloat16),
            )

    def test_weight_loader_tp_sharding_gate_up_and_single_scale(self):
        try:
            from sgl_npu_mega.models.glm52.weight_loader import WeightLoader
        except Exception as exc:  # pragma: no cover - depends on torch_npu
            raise unittest.SkipTest(f"requires torch_npu: {exc}") from exc

        class _SliceReader:
            def __init__(self, tensor):
                self._t = tensor

            def __getitem__(self, item):
                return self._t[item]

        gate = torch.arange(16).reshape(8, 2)
        up = torch.arange(100, 116).reshape(8, 2)
        loader = WeightLoader.__new__(WeightLoader)
        for rank in (0, 1):
            g_shard = loader._load_moe_tp_slice(
                _SliceReader(gate),
                "model.layers.3.mlp.experts.0.gate_proj.weight",
                list(gate.shape),
                {},
                tp_size=2,
                tp_rank=rank,
            )
            u_shard = loader._load_moe_tp_slice(
                _SliceReader(up),
                "model.layers.3.mlp.experts.0.up_proj.weight",
                list(up.shape),
                {},
                tp_size=2,
                tp_rank=rank,
            )
            self.assertTrue(torch.equal(g_shard, gate[rank * 4:(rank + 1) * 4]))
            self.assertTrue(torch.equal(u_shard, up[rank * 4:(rank + 1) * 4]))

        # Verify single-scale (has_sep_scales=False) vs separate-scale TP split.
        for has_sep in (True, False):
            with self.subTest(has_sep_scales=has_sep):
                args = SimpleNamespace(
                    num_hidden_layers=1,
                    first_k_dense_replace=0,
                    n_routed_experts=1,
                    hidden_size=64,
                    moe_intermediate_size=128,
                )
                wl = WeightLoader.__new__(WeightLoader)
                wl.model_dir = "."
                wl.model_args = args
                wl._experts_pre_sharded = False

                w13_gate = torch.arange(128 * 32, dtype=torch.uint8).reshape(128, 32)
                w13_up = (torch.arange(128 * 32, dtype=torch.uint8) + 100).reshape(128, 32)
                w2 = torch.zeros(64, 64, dtype=torch.uint8)
                s_gate = torch.arange(128 * 2, dtype=torch.uint8).reshape(128, 2)
                s_up = (torch.arange(128 * 2, dtype=torch.uint8) + 128).reshape(128, 2)
                s_w2 = torch.zeros(64, 4, dtype=torch.uint8)
                sh_gate = torch.zeros(128, 64, dtype=torch.uint8)
                sh_up = torch.zeros(128, 64, dtype=torch.uint8)
                sh_down = torch.zeros(64, 128, dtype=torch.uint8)
                sh_sg = torch.arange(128, dtype=torch.uint8)
                sh_su = (torch.arange(128, dtype=torch.uint8) + 128)
                sh_sd = torch.zeros(64, 4, dtype=torch.uint8)

                prefix = "model.layers.0.mlp.experts.0."
                sp = "model.layers.0.mlp.shared_experts."
                fake_weights = {
                    prefix + "gate_proj.weight": w13_gate,
                    prefix + "up_proj.weight": w13_up,
                    prefix + "down_proj.weight": w2,
                    prefix + "up_proj.weight_scale": s_up,
                    prefix + "down_proj.weight_scale": s_w2,
                    sp + "gate_proj.weight": sh_gate,
                    sp + "up_proj.weight": sh_up,
                    sp + "down_proj.weight": sh_down,
                    sp + "gate_proj.weight_scale": sh_sg,
                    sp + "up_proj.weight_scale": sh_su,
                    sp + "down_proj.weight_scale": sh_sd,
                }
                if has_sep:
                    fake_weights[prefix + "gate_proj.weight_scale"] = s_gate

                def fake_pack(t):
                    e, n, k_half = t.shape
                    return t.reshape(e, k_half // 32, n // 16, 16, 32)

                with (
                    patch.object(wl, "_check_dir"),
                    patch.object(wl, "_load_via_index", return_value={}),
                    patch.object(wl, "_load_via_glob", return_value=dict(fake_weights)),
                    patch(
                        "sgl_npu_mega.models.glm52.weight_loader._pack_routed_fp4_weight",
                        side_effect=fake_pack,
                    ),
                    patch.object(torch.Tensor, "npu", lambda self: self),
                ):
                    out = wl.load(device="cpu", tp_size=2, tp_rank=1)

                got_scale = out["model.layers.0.mlp.experts.w13_weight_scale"]
                if has_sep:
                    expected = torch.cat((s_gate[64:128], s_up[64:128]), dim=0).reshape(1, 128, 1, 2)
                else:
                    expected = s_up[64:128].reshape(1, 64, 1, 2)
                self.assertTrue(torch.equal(got_scale, expected))
                got_sh = out[sp + "gate_up_proj.weight_scale"]
                self.assertTrue(torch.equal(got_sh, torch.cat((sh_sg[64:128], sh_su[64:128]), dim=0)))

    def test_window_fits_accepts_2d_seq_lens(self):
        from sgl_npu_mega.integration.policy import window_fits

        batch = SimpleNamespace(seq_lens_cpu=torch.tensor([[10], [20]]))
        self.assertTrue(window_fits(batch, 5, positive=True, max_window=32))
        self.assertFalse(window_fits(batch, 15, positive=True, max_window=32))

    def test_binding_mode_alias_and_stepwise_non_mk_backend_guard(self):
        try:
            from sgl_npu_mega.integration.binding import Binding
            from sgl_npu_mega.integration.draft import NpuEagleDraftRuntime
            from sgl_npu_mega.integration.supported_models import GLM52
        except Exception as exc:  # pragma: no cover - depends on torch_npu/sglang
            raise unittest.SkipTest(f"requires runtime deps: {exc}") from exc

        b = Binding("nextn", "stepwise", 7, object(), constraints=GLM52)
        self.assertEqual(b.mode, "stepwise")
        worker = SimpleNamespace(
            draft_runner=SimpleNamespace(forward=lambda *a, **k: None),
            draft_forward=lambda *a, **k: None,
        )
        runtime = NpuEagleDraftRuntime(worker, b)
        fb = SimpleNamespace(batch_size=1)
        self.assertFalse(runtime._prepare_stepwise(SimpleNamespace(capture_bs=[1]), object(), fb))

    def test_server_geometry_reads_model_config_when_context_length_is_none(self):
        import json
        import tempfile
        from pathlib import Path
        from sgl_npu_mega.integration import policy

        policy._reset_page_geometry_cache()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / "config.json").write_text(
                    json.dumps({"max_position_embeddings": 202752}), encoding="utf-8"
                )
                fake_args = SimpleNamespace(
                    page_size=128, context_length=None, model_path=tmp
                )
                with patch.object(policy, "_read_server_args", return_value=fake_args):
                    self.assertEqual(policy.page_slots(), 2048)
        finally:
            policy._reset_page_geometry_cache()

    def test_mtp_shared_head_accepts_tp1_without_dist_init(self):
        try:
            from sgl_npu_mega.models.glm52.glm5_2_mtp import Glm52MTPSharedHead
            from sgl_npu_mega.models.glm52.model_args import ModelArgsGLM5
        except Exception as exc:  # pragma: no cover - depends on torch_npu
            raise unittest.SkipTest(f"requires torch_npu: {exc}") from exc

        args = ModelArgsGLM5(hidden_size=16, vocab_size=32)
        with patch("torch.distributed.get_world_size", side_effect=AssertionError("called")):
            head = Glm52MTPSharedHead(args, tp_size=1, tp_rank=0)
        self.assertEqual(tuple(head.head.weight.shape), (32, 16))

    def test_mtp_runtime_configures_w8a8_routed_expert_quantization(self):
        try:
            from sgl_npu_mega.models.glm52.glm5_2_mtp_runtime import Glm52MTPMegaKernel
            from sgl_npu_mega.models.glm52.model_args import ModelArgsGLM5
        except Exception as exc:  # pragma: no cover - depends on torch_npu
            raise unittest.SkipTest(f"requires torch_npu: {exc}") from exc

        args = ModelArgsGLM5(
            hidden_size=64,
            moe_intermediate_size=32,
            n_routed_experts=2,
            num_nextn_predict_layers=1,
            routed_expert_quantization="auto",
        )
        fp8_w13 = torch.empty((2, 64, 64), dtype=torch.float8_e4m3fn)
        Glm52MTPMegaKernel._configure_routed_expert_quantization(
            args, {"model.layers.0.mlp.experts.w13_weight": fp8_w13}, tp_size=1
        )
        self.assertEqual(args.routed_expert_quantization, "w8a8_mxfp8")

    def test_mtp_proposer_reuses_draft_extend_seed_topk_from_step_zero(self):
        try:
            from sgl_npu_mega.models.glm52.glm5_2_mtp import Glm52MTPProposer
            from sgl_npu_mega.models.glm52.model_args import (
                ForwardBatchInfo,
                classify_tensor_field,
            )
        except Exception as exc:  # pragma: no cover - depends on torch_npu
            raise unittest.SkipTest(f"requires torch_npu: {exc}") from exc

        self.assertEqual(classify_tensor_field("seed_topk_indices", 2, 2, 2), "request")
        seed = torch.arange(8, dtype=torch.int32).view(2, 1, 1, 4)
        calls = []

        class _FakeMtpModel(torch.nn.Module):
            index_share_for_mtp_iteration = True

            def forward(
                self,
                info,
                positions,
                token_hidden,
                previous_hidden_states,
                spec_step_idx=0,
                prev_topk_indices=None,
                force_reuse_topk=None,
                mask_position_zero=True,
            ):
                calls.append((spec_step_idx, force_reuse_topk, prev_topk_indices, info.kv_seq_len))
                return previous_hidden_states, previous_hidden_states, prev_topk_indices

            def compute_logits(self, hidden_states, spec_step_idx=0, *, normalized=False):
                return torch.arange(16, dtype=torch.float32).view(2, 8)

        proposer = Glm52MTPProposer(_FakeMtpModel(), lambda ids: torch.zeros(ids.shape[0], 4))
        proposer.identity_recurrent_sampling = True
        kv0 = torch.tensor([10, 20], dtype=torch.int32)
        kv1 = torch.tensor([11, 21], dtype=torch.int32)
        make_fbi = lambda kv, seed_t: ForwardBatchInfo(
            sin_cos_cache=None, k_cache=[], v_cache=[], num_blocks=1,
            block_tables=torch.zeros((2, 4), dtype=torch.int32),
            slot_mapping=torch.zeros((2, 1), dtype=torch.int64),
            kv_seq_len=kv, q_seq_len=torch.ones(2, dtype=torch.int32),
            num_tokens=2, mask=None, index_rope_positions=torch.tensor([10, 20]),
            seed_topk_indices=seed_t,
        )
        out = proposer(
            make_fbi(kv0, seed),
            torch.tensor([1, 2], dtype=torch.int32),
            torch.tensor([10, 20], dtype=torch.int64),
            torch.zeros(2, 4),
            torch.tensor([0, 1], dtype=torch.int64),
            num_spec_steps=2,
            next_batch_infos=(make_fbi(kv1, None),),
            draft_token_ids_tensor=torch.zeros((2, 2), dtype=torch.int32),
            later_sample_indices=torch.tensor([0, 1], dtype=torch.int64),
        )
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[0][1])
        self.assertTrue(calls[1][1])
        self.assertIs(calls[0][2], seed)
        self.assertIs(calls[1][2], seed)
        self.assertIs(calls[1][3], kv0)
        self.assertIs(out.first_topk_indices, seed)


if __name__ == "__main__":
    unittest.main()
