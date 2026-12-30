"""Shared linear/config tests and zero-copy NPU weight preprocessing checks."""

import unittest
import weakref
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sgl_npu_mega.models.glm52.build import _rank_local_weights


class SharedWeightTests(unittest.TestCase):
    def test_model_config_does_not_share_mutable_fields(self):
        from sgl_npu_mega.models.glm52.model_args import ModelArgsGLM5

        config = NS(hidden_size=256, rope_parameters={"rope_theta": 42})
        first, second = ModelArgsGLM5.from_config(config), ModelArgsGLM5.from_config(config)
        first.architectures.clear()
        first.rope_parameters.clear()
        self.assertEqual((second.hidden_size, second.architectures, second.rope_parameters),
                         (256, ["GlmMoeDsaForCausalLM"], {"rope_theta": 42}))

    def test_parallel_linear_major_and_tp_order(self):
        from sgl_npu_mega.layers.linear import ParallelLinear

        self.assertEqual(ParallelLinear(4, 8, tp_size=1, tp_rank=0).weight.shape, (4, 8))
        self.assertEqual(ParallelLinear(4, 8, major="col", tp_size=1, tp_rank=0).weight.shape, (8, 4))
        with self.assertRaisesRegex(ValueError, "major"):
            ParallelLinear(4, 8, major="col_typo", tp_size=1, tp_rank=0)

        torch.manual_seed(514)
        x = torch.randn(2, 3, 64, dtype=torch.bfloat16)
        weight = torch.randn(128, 64, dtype=x.dtype)
        expected = torch.nn.functional.linear(x, weight)
        for major in ("row", "col"):
            for tp_size in (1, 2):
                with self.subTest(major=major, tp_size=tp_size), patch(
                    "sgl_npu_mega.layers.linear.dist",
                    NS(get_world_size=lambda: tp_size, group=NS(WORLD=NS(group_name="test"))),
                ):
                    model = ParallelLinear(64, 128, major, tp_size=tp_size, tp_rank=0)
                    local = weight.chunk(tp_size)[0]
                    with torch.no_grad():
                        model.weight.copy_(local.t() if major == "row" else local)
                    if tp_size == 1:
                        result = model(x)
                    else:
                        gather = lambda first, size, group: torch.cat(
                            (first, torch.nn.functional.linear(x, weight.chunk(size)[1]).reshape_as(first)), dim=0
                        )
                        with (
                            patch("torch.ops._c10d_functional.all_gather_into_tensor", side_effect=gather),
                            patch("torch.ops._c10d_functional.wait_tensor", side_effect=lambda v: v),
                        ):
                            result = model(x)
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)


try:
    import bladert  # noqa: F401
    import torch_npu  # noqa: F401
except ModuleNotFoundError as exc:
    if exc.name not in {"bladert", "torch_npu"}:
        raise
    device_dependencies = False
else:
    device_dependencies = True


@unittest.skipUnless(device_dependencies, "requires bladert and torch_npu")
class TestWeights(unittest.TestCase):
    def test_k_borrows_only_matching_transposed_storage(self):
        from sgl_npu_mega.models.glm52.glm5_2_attention import _select_w_kc

        host = torch.randn(2, 512, 192, dtype=torch.bfloat16).transpose(1, 2)
        value = host.contiguous()
        with patch("torch_npu.get_npu_format", return_value=2):
            self.assertIs(_select_w_kc(value, host), host)
            for candidate in (host + 1, value, None, host[:, :1]):
                chosen = _select_w_kc(value, candidate)
                self.assertTrue(chosen.is_contiguous())
                self.assertTrue(torch.equal(chosen, value))

    def test_writeback_dependencies_preserve_existing_order(self):
        from sgl_npu_mega.models.glm52.glm5_2_kernel import _order_index_writes

        nodes = [
            NS(layer_id=f"layer{i}", op_name=name, control_predecessors=())
            for i in (0, 1, 4, 7)
            for name in ("ScatterNdUpdate", "ScatterNdUpdate", "AddRmsNorm")
        ]
        nodes[8].control_predecessors = (5,)
        _order_index_writes(nodes)
        self.assertEqual(nodes[5].control_predecessors, ())
        self.assertEqual(nodes[8].control_predecessors, (5, 0, 1))
        self.assertEqual(nodes[11].control_predecessors, (3, 4))

    def test_writeback_dependencies_fused_index_scatter(self):
        from sgl_npu_mega.models.glm52.glm5_2_kernel import _order_index_writes

        for op_name in ("pack_scatter_dsa_index_k", "pack_scatter_dsa_index_k_fold"):
            nodes = [
                NS(layer_id=f"layer{i}", op_name=name, control_predecessors=())
                for i in (0, 1, 4, 7)
                for name in (op_name, "AddRmsNorm")
            ]
            nodes[5].control_predecessors = (3,)
            _order_index_writes(nodes)
            self.assertEqual(nodes[1].control_predecessors, ())
            self.assertEqual(nodes[5].control_predecessors, (3, 0))
            self.assertEqual(nodes[7].control_predecessors, (2,))

    def test_v_projection_and_attention_norm_preserve_host_weights(self):
        from sgl_npu_mega.models.glm52.glm5_2_attention import Glm52Attention, _select_w_vc

        value = torch.arange(24, dtype=torch.bfloat16).view(2, 3, 4).transpose(1, 2)
        host = value.contiguous()
        with patch("torch_npu.get_npu_format", return_value=2):
            self.assertIs(_select_w_vc(value, host), host)
            backing = torch.cat((host, host), dim=0)
            for cand in (host + 1, value, backing[:2], backing[2:], None):
                chosen = _select_w_vc(value, cand)
                self.assertIsNot(chosen, cand)
                self.assertTrue(chosen.is_contiguous() and torch.equal(chosen, value))
        with patch("torch_npu.get_npu_format", side_effect=(29, 2)):
            self.assertIsNot(_select_w_vc(value, host), host)

        q_w = torch.nn.Parameter(torch.linspace(.1, .9, 8), requires_grad=False)
        k_w = torch.nn.Parameter(torch.linspace(.2, .8, 4), requires_grad=False)
        kv_w = torch.nn.Parameter(torch.arange(48).reshape(12, 4).bfloat16(), requires_grad=False)
        states = [(t.data_ptr(), t.untyped_storage().nbytes()) for t in (q_w, k_w, kv_w)]
        proj = lambda: NS(preprocess_weights=lambda: None)
        attn = NS(
            q_a_layernorm=NS(weight=q_w), kv_a_layernorm=NS(weight=k_w), q_a_proj=proj(),
            q_b_proj=proj(), kv_a_proj_with_mqa=proj(), kv_b_proj=NS(weight=kv_w),
            qk_nope_head_dim=2, v_head_dim=4, indexer=None, _host_owned_storages=frozenset(),
        )
        Glm52Attention.preprocess_weights(attn, {t.data_ptr() for t in (q_w, k_w, kv_w)})
        addrs = (attn.q_a_layernorm.weight.data_ptr(), attn.kv_a_layernorm.weight.data_ptr())
        Glm52Attention.preprocess_weights(attn)
        self.assertEqual(addrs, (attn.q_a_layernorm.weight.data_ptr(), attn.kv_a_layernorm.weight.data_ptr()))
        self.assertEqual(states, [(t.data_ptr(), t.untyped_storage().nbytes()) for t in (q_w, k_w, kv_w)])

    def test_target_layout_releases_old_params_and_rebuilds_released_kv_b(self):
        from sgl_npu_mega.models.glm52.glm5_2_kernel import Glm52MegaKernel

        model = torch.nn.Module()
        model.model = torch.nn.Module()
        model.model.layers = torch.nn.ModuleList(torch.nn.Module() for _ in range(2))
        for layer in model.model.layers:
            layer.self_attn = torch.nn.Linear(2, 2, bias=False)
        first, second = (layer.self_attn for layer in model.model.layers)
        old_w = weakref.ref(first.weight)
        first.preprocess_weights = lambda _: setattr(first, "weight", torch.nn.Parameter(torch.zeros_like(first.weight)))
        second.preprocess_weights = lambda _: self.assertIsNone(old_w())
        rt = NS(model=model, param_dict=dict(model.named_parameters()), _runtime_weights_prepared=False, _host_owned_storages=frozenset())
        with patch.object(torch, "npu", NS(empty_cache=lambda: None), create=True):
            Glm52MegaKernel._prepare_runtime_weights(rt)
        self.assertIs(rt.param_dict["model.layers.0.self_attn.weight"], first.weight)

        m2 = torch.nn.Module()
        m2.config = NS(kv_lora_rank=3, qk_nope_head_dim=2, v_head_dim=1)
        m2.layer = torch.nn.Module()
        attn = m2.layer.self_attn = torch.nn.Module()
        attn.kv_b_proj = torch.nn.Linear(3, 6, bias=False, dtype=torch.bfloat16)
        w, name = attn.kv_b_proj.weight, "layer.self_attn.kv_b_proj.weight"
        live, host_owned = _rank_local_weights(m2)
        self.assertIn(w.untyped_storage().data_ptr(), host_owned)
        expected = w.detach().clone()
        k, v = expected.view(2, 3, 3).split((2, 1), 1)
        attn.w_kc, attn.w_vc = k, v.transpose(1, 2)
        w.untyped_storage().resize_(0)
        rebuilt, host_owned = _rank_local_weights(m2)
        torch.testing.assert_close(rebuilt[name], expected)
        self.assertNotIn(rebuilt[name].untyped_storage().data_ptr(), host_owned)
        attn.w_kc = k.clone()
        attn.w_kc.untyped_storage().resize_(0)
        with self.assertRaisesRegex(ValueError, "Unsupported postprocessed KV-B"):
            _rank_local_weights(m2)

    def test_dense_ffn_native_experts_and_facade_reexports(self):
        from sgl_npu_mega.models.glm52 import glm5_2, glm5_2_layer as layers
        from sgl_npu_mega.models.glm52.adapter import NextN, Target
        from sgl_npu_mega.models.glm52.glm5_2_kernel import Glm52MegaKernel
        from sgl_npu_mega.models.glm52.glm5_2_mtp_runtime import Glm52MTPMegaKernel
        from sgl_npu_mega.models.glm52.model_args import ModelArgsGLM5

        torch.manual_seed(64128)
        x = torch.randn(3, 64, dtype=torch.bfloat16) * .1
        ffn = layers.Glm52DenseMLP(64, 128, quantized=False)
        with torch.no_grad():
            ffn.gate_up_proj.weight.normal_(std=.03)
            ffn.down_proj.weight.normal_(std=.03)
            gw, uw = ffn.gate_up_proj.weight.chunk(2)
            expected = torch.nn.functional.linear(torch.nn.functional.silu(torch.nn.functional.linear(x, gw)) * torch.nn.functional.linear(x, uw), ffn.down_proj.weight)
            with patch("torch_npu.npu_swiglu", side_effect=lambda v, dim=-1: torch.nn.functional.silu(v.chunk(2, dim=dim)[0]) * v.chunk(2, dim=dim)[1]):
                torch.testing.assert_close(ffn(x), expected, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "TP divisible"):
            layers.Glm52DenseMLP(64, 127, tp_size=2)

        for name in ("MoeInitRouting", "SwigluGroupQuant", "MoeFinalizeRouting", "W4A8GroupedLinear"):
            self.assertFalse(hasattr(layers, name))
        args = ModelArgsGLM5(hidden_size=64, moe_intermediate_size=128, n_routed_experts=4, num_experts_per_tok=2)
        self.assertEqual(layers.Glm52MoEExpert(args, tp_size=1, ep_size=1).num_experts, 4)

        self.assertIs(glm5_2.Glm52MegaKernel, Glm52MegaKernel)
        self.assertIs(glm5_2.Glm52MTPMegaKernel, Glm52MTPMegaKernel)
        self.assertIs(Target, Glm52MegaKernel)
        self.assertTrue(issubclass(NextN, Glm52MTPMegaKernel) and not issubclass(Glm52MTPMegaKernel, Glm52MegaKernel))
        self.assertTrue(hasattr(NextN, "mark_host_owned_storages") and hasattr(NextN, "_prepare_runtime_weights"))

    def test_native_dag_report_without_operator_payload(self):
        import os
        import tempfile
        from pathlib import Path
        from bladert.graph import constants
        from sgl_npu_mega.integration.graph_registry import dump_dag_nodes_to_file
        from sgl_npu_mega.models.glm52.glm5_2 import Glm52MegaKernel

        self.assertIs(Glm52MegaKernel._dump_dag_nodes_to_file, dump_dag_nodes_to_file)
        prev = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            constants, "operator_home", side_effect=AssertionError("Handwritten payload requested")
        ):
            try:
                os.chdir(tmp)
                for profile, expected in (("", Path("tools/profile")), ("explicit", Path("explicit"))):
                    with self.subTest(profile=profile), patch.dict(os.environ, {"MK_PROFILE_DIR": profile}):
                        for role, dump in (("target", Glm52MegaKernel._dump_dag_nodes_to_file), ("draft", dump_dag_nodes_to_file)):
                            dump(["AddRmsNorm", "MatMulV3"], model_label=role, filename=role + ".txt", graph_id=7, tp_rank=2)
                            text = (expected / (role + ".txt")).read_text()
                            self.assertIn("# GRAPH_ID=7\n", text)
                            self.assertIn("# TP_RANK=2\n", text)
                            self.assertIn("opId=1\top=MatMulV3\t", text)
            finally:
                os.chdir(prev)


if __name__ == "__main__":
    unittest.main()
