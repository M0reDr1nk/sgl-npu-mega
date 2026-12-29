import os
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sgl_npu_mega.models.glm52.build import _rank_local_weights


class SharedWeightTests(unittest.TestCase):
    def test_model_config_does_not_share_mutable_fields(self):
        from sgl_npu_mega.models.glm52.model_args import ModelArgsGLM5

        config = SimpleNamespace(hidden_size=256, rope_parameters={"rope_theta": 42})
        first = ModelArgsGLM5.from_config(config)
        second = ModelArgsGLM5.from_config(config)
        first.architectures.clear()
        first.rope_parameters.clear()
        self.assertEqual(second.hidden_size, 256)
        self.assertEqual(second.architectures, ["GlmMoeDsaForCausalLM"])
        self.assertEqual(second.rope_parameters, {"rope_theta": 42})
        self.assertEqual(config.rope_parameters, second.rope_parameters)

    def test_parallel_linear_checks_major(self):
        from sgl_npu_mega.layers.linear import ParallelLinear

        tp = dict(tp_size=1, tp_rank=0)
        self.assertEqual(ParallelLinear(4, 8, **tp).weight.shape, (4, 8))
        self.assertEqual(ParallelLinear(4, 8, major="col", **tp).weight.shape, (8, 4))
        with self.assertRaisesRegex(ValueError, "major"):
            ParallelLinear(4, 8, major="col_typo", **tp)

    def test_parallel_linear_preserves_layout_and_tp_order(self):
        from sgl_npu_mega.layers.linear import ParallelLinear

        torch.manual_seed(514)
        x = torch.randn(2, 3, 64, dtype=torch.bfloat16)
        weight = torch.randn(128, 64, dtype=x.dtype)
        expected = torch.nn.functional.linear(x, weight)
        for major in ("row", "col"):
            for tp_size in (1, 2):
                with self.subTest(major=major, tp_size=tp_size), patch(
                    "sgl_npu_mega.layers.linear.dist",
                    SimpleNamespace(get_world_size=lambda: tp_size,
                                    group=SimpleNamespace(WORLD=SimpleNamespace(group_name="test")))
                ):
                    model = ParallelLinear(64, 128, major, tp_size=tp_size, tp_rank=0)
                    local = weight.chunk(tp_size)[0]
                    with torch.no_grad():
                        model.weight.copy_(local.t() if major == "row" else local)
                    # Simulate the other rank's projection to check token/rank order.
                    def gather(first, size, group):
                        self.assertEqual(size, tp_size)
                        second = torch.nn.functional.linear(x, weight.chunk(size)[1])
                        return torch.cat((first, second.reshape_as(first)), dim=0)

                    if tp_size == 1:
                        result = model(x)
                    else:
                        with (
                            patch("torch.ops._c10d_functional.all_gather_into_tensor", side_effect=gather),
                            patch("torch.ops._c10d_functional.wait_tensor", side_effect=lambda value: value),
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
            SimpleNamespace(layer_id=f"layer{i}", op_name=name, control_predecessors=())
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
                SimpleNamespace(layer_id=f"layer{i}", op_name=name, control_predecessors=())
                for i in (0, 1, 4, 7)
                for name in (op_name, "AddRmsNorm")
            ]
            nodes[5].control_predecessors = (3,)
            _order_index_writes(nodes)
            self.assertEqual(nodes[1].control_predecessors, ())
            self.assertEqual(nodes[5].control_predecessors, (3, 0))
            self.assertEqual(nodes[7].control_predecessors, (2,))

    def test_v_projection_borrows_only_matching_complete_storage(self):
        from sgl_npu_mega.models.glm52.glm5_2_attention import _select_w_vc

        value = torch.arange(24, dtype=torch.bfloat16).view(2, 3, 4).transpose(1, 2)
        host = value.contiguous()
        with patch("torch_npu.get_npu_format", return_value=2):
            self.assertIs(_select_w_vc(value, host), host)
            backing = torch.cat((host, host), dim=0)
            for candidate in (host + 1, value, backing[:2], backing[2:], None):
                chosen = _select_w_vc(value, candidate)
                self.assertIsNot(chosen, candidate)
                self.assertTrue(chosen.is_contiguous())
                self.assertTrue(torch.equal(chosen, value))
        with patch("torch_npu.get_npu_format", side_effect=(29, 2)):
            self.assertIsNot(_select_w_vc(value, host), host)

    def test_target_layout_releases_old_parameters_before_next_layer(self):
        from sgl_npu_mega.models.glm52.glm5_2_kernel import Glm52MegaKernel

        model = torch.nn.Module()
        model.model = torch.nn.Module()
        model.model.layers = torch.nn.ModuleList(
            torch.nn.Module() for _ in range(2)
        )
        for layer in model.model.layers:
            layer.self_attn = torch.nn.Linear(2, 2, bias=False)
        first, second = (layer.self_attn for layer in model.model.layers)
        old_weight = weakref.ref(first.weight)

        def prepare_first(_):
            first.weight = torch.nn.Parameter(torch.zeros_like(first.weight))

        def prepare_second(_):
            self.assertIsNone(old_weight())

        first.preprocess_weights = prepare_first
        second.preprocess_weights = prepare_second
        runtime = SimpleNamespace(
            model=model,
            param_dict=dict(model.named_parameters()),
            _runtime_weights_prepared=False,
            _host_owned_storages=frozenset(),
        )
        with patch.object(torch, "npu", SimpleNamespace(empty_cache=lambda: None), create=True):
            Glm52MegaKernel._prepare_runtime_weights(runtime)
        self.assertIs(runtime.param_dict["model.layers.0.self_attn.weight"], first.weight)
        self.assertTrue(runtime._runtime_weights_prepared)

    def test_attention_norm_conversion_is_once_and_preserves_host_weights(self):
        from sgl_npu_mega.models.glm52.glm5_2_attention import Glm52Attention

        q_weight = torch.nn.Parameter(torch.linspace(.1, .9, 8), requires_grad=False)
        k_weight = torch.nn.Parameter(torch.linspace(.2, .8, 4), requires_grad=False)
        kv_weight = torch.nn.Parameter(torch.arange(48).reshape(12, 4).bfloat16(), requires_grad=False)
        originals = (q_weight, k_weight, kv_weight)
        states = [(t.data_ptr(), t.untyped_storage().nbytes()) for t in originals]
        projection = lambda: SimpleNamespace(preprocess_weights=lambda: None)
        attention = SimpleNamespace(q_a_layernorm=SimpleNamespace(weight=q_weight),
            kv_a_layernorm=SimpleNamespace(weight=k_weight), q_a_proj=projection(),
            q_b_proj=projection(), kv_a_proj_with_mqa=projection(),
            kv_b_proj=SimpleNamespace(weight=kv_weight), qk_nope_head_dim=2,
            v_head_dim=4, indexer=None, _host_owned_storages=frozenset())
        Glm52Attention.preprocess_weights(attention, {t.data_ptr() for t in originals})
        self.assertEqual(states, [(t.data_ptr(), t.untyped_storage().nbytes()) for t in originals])
        torch.testing.assert_close(attention.q_a_layernorm.weight, q_weight.bfloat16(), rtol=0, atol=0)
        torch.testing.assert_close(attention.kv_a_layernorm.weight, k_weight.bfloat16(), rtol=0, atol=0)
        addresses = (attention.q_a_layernorm.weight.data_ptr(), attention.kv_a_layernorm.weight.data_ptr())
        Glm52Attention.preprocess_weights(attention)
        self.assertEqual(addresses, (attention.q_a_layernorm.weight.data_ptr(),
                                    attention.kv_a_layernorm.weight.data_ptr()))
        self.assertEqual(states, [(t.data_ptr(), t.untyped_storage().nbytes()) for t in originals])

    def test_live_and_released_kv_b(self):
        model = torch.nn.Module()
        model.config = SimpleNamespace(kv_lora_rank=3, qk_nope_head_dim=2, v_head_dim=1)
        model.layer = torch.nn.Module()
        attn = model.layer.self_attn = torch.nn.Module()
        attn.kv_b_proj = torch.nn.Linear(3, 6, bias=False, dtype=torch.bfloat16)
        weight = attn.kv_b_proj.weight
        name = "layer.self_attn.kv_b_proj.weight"
        live, host_owned = _rank_local_weights(model)
        self.assertEqual(live[name].data_ptr(), weight.data_ptr())
        # A live host weight must be reported as host-owned so the runtime
        # never releases the storage SGLang still serves prefill from.
        self.assertIn(weight.untyped_storage().data_ptr(), host_owned)
        expected = weight.detach().clone()
        k, v = expected.view(2, 3, 3).split((2, 1), 1)
        attn.w_kc, attn.w_vc = k, v.transpose(1, 2)
        weight.untyped_storage().resize_(0)
        rebuilt, host_owned = _rank_local_weights(model)
        torch.testing.assert_close(rebuilt[name], expected)
        # Rebuilt here, so this storage belongs to the runtime.
        self.assertNotIn(rebuilt[name].untyped_storage().data_ptr(), host_owned)
        attn.w_kc = k.clone()
        attn.w_kc.untyped_storage().resize_(0)
        with self.assertRaisesRegex(ValueError, "Unsupported postprocessed KV-B"):
            _rank_local_weights(model)

    def test_dense_ffn_keeps_both_gate_and_up_channels(self):
        from sgl_npu_mega.models.glm52.glm5_2_layer import Glm52DenseMLP

        torch.manual_seed(64128)
        x = torch.randn(3, 64, dtype=torch.bfloat16) * .1
        model = Glm52DenseMLP(64, 128, quantized=False)
        with torch.no_grad():
            model.gate_up_proj.weight.normal_(std=.03)
            model.down_proj.weight.normal_(std=.03)
            gate_weight, up_weight = model.gate_up_proj.weight.chunk(2)
            gate = torch.nn.functional.linear(x, gate_weight)
            up = torch.nn.functional.linear(x, up_weight)
            expected = torch.nn.functional.linear(
                torch.nn.functional.silu(gate) * up, model.down_proj.weight
            )
            # CPU golden isolates the constructor and gate/up partition from NPU availability.
            def swiglu(value, dim=-1):
                gate, up = value.chunk(2, dim=dim)
                return torch.nn.functional.silu(gate) * up

            with patch("torch_npu.npu_swiglu", side_effect=swiglu):
                torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
        quantized = Glm52DenseMLP(64, 128, quantized=True)
        self.assertEqual(model.gate_up_proj.weight.shape, quantized.gate_up_proj.weight.shape)
        self.assertEqual(model.down_proj.weight.shape, quantized.down_proj.weight.shape)
        self.assertFalse(any(value.requires_grad for value in model.parameters()))
        with self.assertRaisesRegex(ValueError, "TP divisible"):
            Glm52DenseMLP(64, 127, tp_size=2)

    def test_native_experts_do_not_construct_handwritten_layers(self):
        from sgl_npu_mega.models.glm52 import glm5_2_layer as layers
        from sgl_npu_mega.models.glm52.model_args import ModelArgsGLM5

        args = ModelArgsGLM5()
        args.hidden_size, args.moe_intermediate_size = 64, 128
        args.n_routed_experts, args.num_experts_per_tok = 4, 2
        for name in ("MoeInitRouting", "SwigluGroupQuant", "MoeFinalizeRouting", "W4A8GroupedLinear"):
            self.assertFalse(hasattr(layers, name), f"Handwritten layer {name} should be removed")
        model = layers.Glm52MoEExpert(args, tp_size=1, ep_size=1)
        self.assertEqual(model.num_experts, args.n_routed_experts)

    def test_native_dag_report_without_operator_payload(self):
        import tempfile
        from pathlib import Path
        from bladert.graph import constants
        from sgl_npu_mega.integration.graph_registry import dump_dag_nodes_to_file
        from sgl_npu_mega.models.glm52.glm5_2 import Glm52MegaKernel

        self.assertIs(Glm52MegaKernel._dump_dag_nodes_to_file, dump_dag_nodes_to_file)
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            constants, "operator_home", side_effect=AssertionError("Handwritten payload requested")
        ):
            try:
                os.chdir(tmp)
                # Check the default and explicit destinations without NPU launches.
                for profile, expected in (
                    ("", Path("tools/profile")),
                    ("explicit", Path("explicit")),
                ):
                    with self.subTest(profile=profile), patch.dict(
                        os.environ, {"MK_PROFILE_DIR": profile}
                    ):
                        for role, dump in (("target", Glm52MegaKernel._dump_dag_nodes_to_file),
                                           ("draft", dump_dag_nodes_to_file)):
                            filename = role + ".txt"
                            dump(["AddRmsNorm", "MatMulV3"], model_label=role,
                                 filename=filename, graph_id=7, tp_rank=2)
                            text = (expected / filename).read_text()
                            self.assertIn("# GRAPH_ID=7\n", text)
                            self.assertIn("# TP_RANK=2\n", text)
                            self.assertIn("opId=1\top=MatMulV3\t", text)
            finally:
                os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
