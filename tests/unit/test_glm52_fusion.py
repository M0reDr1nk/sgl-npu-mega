"""CPU checks for GLM-5.2 input RMSNorm/quantization fusion selection."""

from contextlib import nullcontext
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

try:  # NPU-only dependencies: the CPU unit gate must skip, not fail
    import bladert  # noqa: F401
    import torch_npu  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires bladert, torch_npu: {exc}") from exc

from sgl_npu_mega.models.glm52 import glm5_2_layer as layer_mod


class _FakeNorm:
    def __init__(self, width):
        self.weight = torch.ones(width, dtype=torch.bfloat16)
        self.variance_epsilon = 1e-5
        self.with_bias = False
        self.calls = []

    def __call__(self, x, residual=None):
        return self.forward(x, residual)

    def forward(self, x, residual=None):
        self.calls.append((x, residual))
        if residual is None:
            return x.clone(), x.clone()
        return x.clone(), residual.clone()


class _FakeAttention:
    def __init__(self, rows, width, *, indexer=None):
        self.rows, self.width = rows, width
        self.indexer = indexer
        self.calls = []

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, info, hidden_state, prev_topk_indices=None,
                force_reuse_topk=None, hidden_quant=None, hidden_scale=None):
        self.calls.append(SimpleNamespace(
            info=info, hidden_state=hidden_state, force_reuse_topk=force_reuse_topk,
            hidden_quant=hidden_quant, hidden_scale=hidden_scale,
        ))
        return torch.zeros(self.rows, self.width, dtype=torch.bfloat16), None


class _FakeMLP:
    def __init__(self, rows, width):
        self.rows, self.width = rows, width
        self.calls = []

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, x=None, *, x_quant=None, x_scale=None):
        self.calls.append(SimpleNamespace(x=x, x_quant=x_quant, x_scale=x_scale))
        return torch.zeros(self.rows, self.width, dtype=torch.bfloat16)


def _capture(*, release):
    return SimpleNamespace(_release_intermediate_storage=release)


class Glm52InputFusionTests(unittest.TestCase):
    def _run(self, *, rows=2, width=8, residual=None, packed, kv_pool=None,
             indexer=None, force_reuse_topk=True, release=True):
        layer = SimpleNamespace(
            layer_idx=0,
            input_layernorm=_FakeNorm(width),
            post_attention_layernorm=_FakeNorm(width),
            self_attn=_FakeAttention(rows, width, indexer=indexer),
            mlp=_FakeMLP(rows, width),
        )
        fb = SimpleNamespace(
            packed_rope_split_half=packed,
            kv_pool=kv_pool,
            short_context_indices=None,
        )
        calls = {"add": [], "standalone": []}

        def add_rms_quant(x, res, weight, *, epsilon, dst_type):
            calls["add"].append((x, res, weight, epsilon, dst_type))
            return (torch.zeros_like(x), res + x,
                    torch.ones(rows, width // 64, 2, dtype=torch.uint8), None)

        def rms_quant(x, weight, *, epsilon, dst_type):
            calls["standalone"].append((x, weight, epsilon, dst_type))
            return (torch.zeros_like(x),
                    torch.ones(rows, width // 64, 2, dtype=torch.uint8), None)

        fake_npu = SimpleNamespace(
            npu_add_rms_norm_dynamic_mx_quant=add_rms_quant,
            npu_rms_norm_dynamic_mx_quant=rms_quant,
        )
        hidden = torch.randn(rows, width, dtype=torch.bfloat16)
        with (
            patch.object(layer_mod, "current_capture", return_value=_capture(release=release)),
            patch.object(layer_mod, "layer_scope", lambda *_: nullcontext()),
            patch.object(layer_mod, "torch_npu", fake_npu),
        ):
            out, out_residual, _ = layer_mod.Glm52DecoderLayer.forward(
                layer, fb, None, hidden, residual,
                force_reuse_topk=force_reuse_topk,
            )
        return layer, fb, hidden, out, out_residual, calls

    def test_packed_and_interleaved_with_residual_fuse_add_rms_quant(self):
        for packed, kv_pool in ((True, None), (False, object())):
            with self.subTest(packed=packed):
                residual = torch.zeros(2, 8, dtype=torch.bfloat16)
                layer, fb, hidden, _, out_residual, calls = self._run(
                    residual=residual, packed=packed, kv_pool=kv_pool,
                )
                self.assertEqual(len(calls["add"]), 1)
                self.assertEqual(len(calls["standalone"]), 0)
                attn = layer.self_attn.calls[0]
                self.assertIsNone(attn.hidden_state)
                self.assertIsNotNone(attn.hidden_quant)
                self.assertIsNotNone(attn.hidden_scale)
                self.assertIsNotNone(out_residual)

    def test_standalone_input_norm_fuses_small_batches_without_residual(self):
        for packed, kv_pool in ((True, None), (False, object())):
            with self.subTest(packed=packed):
                layer, fb, hidden, _, out_residual, calls = self._run(
                    residual=None, packed=packed, kv_pool=kv_pool,
                )
                self.assertEqual(len(calls["standalone"]), 1)
                self.assertEqual(len(calls["add"]), 0)
                # RMSNorm returns its input as the residual when no residual is given.
                self.assertIs(layer.post_attention_layernorm.calls[0][1], hidden)
                attn = layer.self_attn.calls[0]
                self.assertIsNone(attn.hidden_state)
                self.assertIsNotNone(attn.hidden_quant)

    def test_standalone_fusion_falls_back_above_row_cap(self):
        layer, _, hidden, _, _, calls = self._run(
            rows=55, residual=None, packed=True,
            force_reuse_topk=True,
        )
        self.assertEqual(len(calls["standalone"]), 0)
        self.assertEqual(len(layer.input_layernorm.calls), 1)
        attn = layer.self_attn.calls[0]
        self.assertIsNotNone(attn.hidden_state)
        self.assertIsNone(attn.hidden_quant)

    def test_no_fusion_when_indexer_is_needed_or_storage_not_released(self):
        residual = torch.zeros(2, 8, dtype=torch.bfloat16)
        for options in ({"indexer": object(), "force_reuse_topk": False}, {"release": False}):
            with self.subTest(**options):
                layer, _, hidden, _, _, calls = self._run(residual=residual, packed=True, **options)
                self.assertEqual(len(calls["add"]), 0)
                self.assertEqual(len(calls["standalone"]), 0)
                self.assertEqual(len(layer.input_layernorm.calls), 1)
                attn = layer.self_attn.calls[0]
                self.assertIsNotNone(attn.hidden_state)
                self.assertIsNone(attn.hidden_quant)


class FusedNormRowSupportTests(unittest.TestCase):
    def test_uses_device_vector_cores_and_portable_cpu_bound(self):
        from sgl_npu_mega.layers.layernorm import (
            rms_norm_dynamic_mx_quant_rows_supported,
        )

        self.assertTrue(rms_norm_dynamic_mx_quant_rows_supported(54))
        self.assertFalse(rms_norm_dynamic_mx_quant_rows_supported(55))
        self.assertFalse(rms_norm_dynamic_mx_quant_rows_supported(0))
        npu_device = SimpleNamespace(type="npu", index=0)
        with patch(
            "sgl_npu_mega.operators._device._vector_core_count", return_value=64
        ):
            for rows in (55, 64, 128):
                self.assertTrue(rms_norm_dynamic_mx_quant_rows_supported(rows, npu_device))
            for rows in (65, 72, 96, 127):
                self.assertFalse(rms_norm_dynamic_mx_quant_rows_supported(rows, npu_device))
        with patch(
            "sgl_npu_mega.operators._device._vector_core_count", return_value=54
        ):
            self.assertTrue(rms_norm_dynamic_mx_quant_rows_supported(108, npu_device))
            self.assertFalse(rms_norm_dynamic_mx_quant_rows_supported(64, npu_device))


class PackedMlaPrecomputedQuantTests(unittest.TestCase):
    def _attention(self):
        scale = torch.zeros(16, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        projection = lambda: SimpleNamespace(
            trans_b=False,
            weight=torch.zeros(8, 8),
            weight_scale=scale,
        )
        attn = SimpleNamespace(
            q_a_proj=projection(),
            q_b_proj=projection(),
            kv_a_proj_with_mqa=projection(),
            q_a_layernorm=SimpleNamespace(weight=torch.ones(8)),
            kv_a_layernorm=SimpleNamespace(weight=torch.ones(4)),
            w_kc=torch.zeros(2, 4, 4),
            w_vc=torch.zeros(2, 4, 4),
            variance_epsilon=1e-5,
            layer_id=0,
            num_heads=2,
            kv_lora_rank=4,
            qk_rope_head_dim=2,
        )
        info = SimpleNamespace(
            k_cache=[torch.zeros(1)],
            mla_sin_cache=torch.zeros(2, 2),
            mla_cos_cache=torch.zeros(2, 2),
            slot_mapping=torch.zeros(2, 1, dtype=torch.int64),
            q_seq_len=torch.tensor([2], dtype=torch.int32),
        )
        calls = {}

        def fake_mla_prolog_v3(quant, *args, **kwargs):
            calls["quant"] = quant
            calls["scale"] = kwargs["dequant_scale_x"]
            q = torch.zeros(4, 4)
            q_rope = torch.zeros(4, 2)
            empty = torch.zeros(0)
            return q, q_rope, empty, empty, empty

        fake_npu = SimpleNamespace(
            npu_mla_prolog_v3=fake_mla_prolog_v3,
            npu_dynamic_mx_quant=lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected quant")),
        )
        return attn, info, calls, fake_npu

    def test_precomputed_quant_skips_dynamic_quant_and_resolves_rows(self):
        from sgl_npu_mega.models.glm52 import glm5_2_attention as attn_mod
        from sgl_npu_mega.models.glm52.glm5_2_attention import Glm52Attention

        attn, info, calls, fake_npu = self._attention()
        quant = torch.zeros(2, 8, dtype=torch.float8_e4m3fn)
        scale = torch.zeros(2, 1, 2, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        with patch.object(attn_mod, "torch_npu", fake_npu):
            q_out, _, _, _ = Glm52Attention._prepare_packed_mla(
                attn, None, info, query_norm=False,
                hidden_quant=quant, hidden_scale=scale,
            )
        self.assertIs(calls["quant"], quant)
        self.assertEqual(tuple(calls["scale"].shape), (2, 2))
        self.assertEqual(tuple(q_out.shape), (1, 2, 2, 6))

    def test_missing_hidden_and_quant_raises(self):
        attn, info, _, fake_npu = self._attention()
        from sgl_npu_mega.models.glm52 import glm5_2_attention as attn_mod
        from sgl_npu_mega.models.glm52.glm5_2_attention import Glm52Attention

        with patch.object(attn_mod, "torch_npu", fake_npu):
            with self.assertRaisesRegex(RuntimeError, "hidden states or precomputed quantization"):
                Glm52Attention._prepare_packed_mla(attn, None, info, query_norm=False)


class Glm52SwiGluQuantFusionTests(unittest.TestCase):
    def _run_dense(self, **kwargs):
        return self._run(shared=False, **kwargs)

    def _run_shared(self, **kwargs):
        return self._run(shared=True, **kwargs)

    def _run(self, *, shared, rows, width, release=True):
        from sgl_npu_mega.models.glm52 import glm5_2_layer as layer_mod

        mlp = object.__new__(layer_mod.Glm52MoESharedExpert if shared else layer_mod.Glm52DenseMLP)
        mlp.tp_size = 1
        calls = []
        mlp.gate_up_proj = lambda _q, _s: torch.zeros(rows, width, dtype=torch.bfloat16)
        mlp.down_proj = lambda _q, _s: torch.zeros(rows, 4, dtype=torch.bfloat16)

        def fused(x, **kwargs):
            calls.append(("fused", tuple(x.shape), kwargs))
            return (
                torch.zeros(rows, width // 2, dtype=torch.uint8),
                torch.zeros(rows, width // 128, 2, dtype=torch.uint8),
            )

        def swiglu(x, **kwargs):
            calls.append(("swiglu", tuple(x.shape), kwargs))
            return torch.zeros(x.shape[0], x.shape[1] // 2, dtype=torch.bfloat16)

        def quant(x, **kwargs):
            calls.append(("quant", tuple(x.shape), kwargs))
            return (
                torch.zeros(x.shape[0], x.shape[1], dtype=torch.uint8),
                torch.zeros(x.shape[0], max(1, x.shape[1] // 128), 2, dtype=torch.uint8),
            )

        fake_npu = SimpleNamespace(
            float8_e4m3fn=292,
            npu_swiglu_mx_quant=fused,
            npu_swiglu=swiglu,
            npu_dynamic_mx_quant=quant,
        )
        capture = None if release is None else SimpleNamespace(
            _release_intermediate_storage=release
        )
        with (
            patch.object(layer_mod, "current_capture", return_value=capture),
            patch.object(layer_mod, "torch_npu", fake_npu),
        ):
            if shared:
                mlp.forward(torch.zeros(rows, 4, dtype=torch.bfloat16))
            else:
                mlp._forward_quant(
                    None,
                    x_quant=torch.zeros(rows, 4, dtype=torch.uint8),
                    x_scale=torch.zeros(rows, 1, 2, dtype=torch.uint8),
                )
        return calls

    def _paths(self):
        return (
            ("dense", self._run_dense),
            ("shared", self._run_shared),
        )

    def test_fuses_bs8_through_bs16_verify_rows(self):
        for rows in (48, 64, 96, 128):
            for name, runner in self._paths():
                with self.subTest(rows=rows, path=name):
                    calls = runner(rows=rows, width=3072)
                    self.assertEqual(
                        [call[0] for call in calls].count("fused"), 1, calls,
                    )
                    self.assertNotIn("swiglu", [call[0] for call in calls])

    def test_rows_above_limit_or_non_512_width_fall_back(self):
        for rows, width in ((0, 3072), (129, 3072), (96, 768)):
            for name, runner in self._paths():
                with self.subTest(rows=rows, width=width, path=name):
                    calls = runner(rows=rows, width=width)
                    self.assertNotIn("fused", [call[0] for call in calls])
                    self.assertEqual(
                        [call[0] for call in calls].count("swiglu"), 1, calls,
                    )

    def test_released_capture_gate_preserved(self):
        for release in (False, None):
            for name, runner in self._paths():
                with self.subTest(release=release, path=name):
                    calls = runner(rows=96, width=3072, release=release)
                    self.assertNotIn("fused", [call[0] for call in calls])


class Glm52SharedExpertQuantTests(unittest.TestCase):
    def test_shared_expert_keeps_default_scale_with_direct_routing(self):
        rows, width = 48, 512
        hidden = torch.zeros(rows, width, dtype=torch.bfloat16)
        shared_quant = torch.zeros(rows, width, dtype=torch.uint8)
        shared_scale = torch.zeros(rows, width // 64, 2, dtype=torch.uint8)
        quant_calls, gate_up_inputs, expert_calls = [], [], []

        def quant(x, **kwargs):
            quant_calls.append((x, kwargs))
            return shared_quant, shared_scale

        def gate_up(q, s):
            gate_up_inputs.append((q, s))
            return torch.zeros(rows, width, dtype=torch.bfloat16)

        shared = object.__new__(layer_mod.Glm52MoESharedExpert)
        shared.gate_up_proj = gate_up
        shared.down_proj = lambda _q, _s: torch.zeros(rows, width, dtype=torch.bfloat16)

        def experts(*_args, **kwargs):
            expert_calls.append(kwargs)
            return hidden

        experts.num_experts = 256
        routing = object()
        route_calls = []

        def direct_route(*_args, **kwargs):
            route_calls.append(kwargs)
            return routing

        moe = object.__new__(layer_mod.Glm52MoE)
        moe.gate = lambda _x: (object(), object())
        moe.shared_experts = shared.forward
        moe.experts = experts
        moe.all_reduce = lambda x: x
        fake_npu = SimpleNamespace(
            float8_e4m3fn=292,
            npu_dynamic_mx_quant=quant,
            npu_swiglu_mx_quant=lambda x, **_kwargs: (shared_quant, shared_scale),
        )
        with (
            patch.object(layer_mod, "current_capture",
                         return_value=SimpleNamespace(_release_intermediate_storage=True)),
            patch.object(layer_mod, "try_direct_route", side_effect=direct_route),
            patch.object(layer_mod, "torch_npu", fake_npu),
        ):
            moe.forward(hidden)

        self.assertEqual(route_calls, [{
            "share_rows": True, "max_routes": layer_mod.SHARE_ROWS_MAX_ROUTES,
        }])
        self.assertEqual(len(quant_calls), 1)
        self.assertIs(quant_calls[0][0], hidden)
        self.assertEqual(quant_calls[0][1], {"dst_type": 292})
        self.assertIs(gate_up_inputs[0][0], shared_quant)
        self.assertIs(gate_up_inputs[0][1], shared_scale)
        self.assertIs(expert_calls[0]["routing"], routing)


if __name__ == "__main__":
    unittest.main()
