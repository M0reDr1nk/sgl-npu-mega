"""Unit tests for the shared GLM-5.2 state-dict installation helpers."""

import unittest

import torch
from torch import nn

try:  # NPU-only dependencies: the CPU unit gate must skip, not fail
    import bladert  # noqa: F401
    import torch_npu  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires bladert, torch_npu: {exc}") from exc

from sgl_npu_mega.models.glm52 import glm5_2_state_dict as state_dict


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2, 3), requires_grad=False)


class StateDictHelperTests(unittest.TestCase):
    def test_normalize_scale_inv_names(self):
        tensor = torch.ones(2)
        weights = {"x.weight_scale_inv": tensor}
        self.assertIs(state_dict.normalize_scale_inv_names(weights), weights)
        self.assertIs(weights["x.weight_scale"], tensor)
        self.assertNotIn("x.weight_scale_inv", weights)

        inv, target = torch.zeros(2), torch.ones(2)
        both = {"x.weight_scale_inv": inv, "x.weight_scale": target}
        state_dict.normalize_scale_inv_names(both)
        self.assertIs(both["x.weight_scale"], target)
        self.assertIn("x.weight_scale_inv", both)

    def test_fix_q_b_square_orientation(self):
        key = "model.layers.0.self_attn.q_b_proj.weight"
        meta = torch.empty(4, 4)
        square = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        transposed = square.t()

        # Unchanged cases: non-q_b key, non-square, shape mismatch, plain non-postprocessed.
        for k, w, m, post in (
            ("model.layers.0.self_attn.q_a_proj.weight", transposed, meta, set()),
            (key, torch.zeros(2, 8), torch.empty(2, 8), {key}),
            (key, transposed, torch.empty(2, 8), set()),
            (key, square, meta, set()),
        ):
            self.assertIs(state_dict.fix_q_b_square_orientation(k, w, m, post), w)

        # Transposed view, postprocessed key, and FP8 transposed view all transpose.
        res = state_dict.fix_q_b_square_orientation(key, transposed, meta, set())
        self.assertIsNot(res, transposed)
        self.assertEqual(res.data_ptr(), transposed.data_ptr())
        self.assertTrue(torch.equal(res, transposed.t()))
        self.assertTrue(torch.equal(state_dict.fix_q_b_square_orientation(key, square, meta, {key}), square.t()))
        fp8 = square.to(torch.float8_e4m3fn).t()
        res_fp8 = state_dict.fix_q_b_square_orientation(key, fp8, torch.empty(4, 4, dtype=torch.float8_e4m3fn), set())
        self.assertTrue(torch.equal(res_fp8.float(), fp8.t().float()))

    def test_install_state_dict(self):
        def install(model, weights, **kw):
            return state_dict.install_state_dict(model, weights, model.state_dict(), style="target", **kw)

        model = _TinyModel()
        install(model, {"weight": torch.ones(2, 3)})
        self.assertTrue(torch.equal(model.weight, torch.ones(2, 3)))

        scale_model = nn.Module()
        scale_model.weight_scale = nn.Parameter(torch.zeros(2), requires_grad=False)
        install(scale_model, {"weight_scale_inv": torch.ones(2)})
        self.assertTrue(torch.equal(scale_model.weight_scale, torch.ones(2)))

        hooked = _TinyModel()
        install(hooked, {"weight": torch.ones(2, 3)}, q_b_hook=lambda _k, w, _m: w * 2)
        self.assertTrue(torch.equal(hooked.weight, torch.full((2, 3), 2.0)))

        for bad_weights, pattern in (
            ({}, "missing=1"),
            ({"weight": torch.ones(2, 4)}, "shape_mismatch=1"),
            ({"weight": torch.ones(2, 3, dtype=torch.int8)}, "dtype_mismatch=1"),
        ):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(RuntimeError, pattern):
                install(_TinyModel(), bad_weights)


if __name__ == "__main__":
    unittest.main()
