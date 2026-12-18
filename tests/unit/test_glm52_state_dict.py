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


class NormalizeScaleInvNames(unittest.TestCase):
    def test_renames_scale_inv(self):
        tensor = torch.ones(2)
        weights = {"x.weight_scale_inv": tensor}
        result = state_dict.normalize_scale_inv_names(weights)
        self.assertIs(result, weights)
        self.assertEqual(list(weights), ["x.weight_scale"])
        self.assertIs(weights["x.weight_scale"], tensor)

    def test_does_not_overwrite_existing_target(self):
        inv = torch.zeros(2)
        target = torch.ones(2)
        weights = {"x.weight_scale_inv": inv, "x.weight_scale": target}
        state_dict.normalize_scale_inv_names(weights)
        self.assertIs(weights["x.weight_scale"], target)
        self.assertIn("x.weight_scale_inv", weights)


class FixQbSquareOrientation(unittest.TestCase):
    def setUp(self):
        self.key = "model.layers.0.self_attn.q_b_proj.weight"
        self.meta = torch.empty(4, 4)

    def transposed_weight(self):
        return torch.arange(16, dtype=torch.float32).reshape(4, 4).t()

    def test_non_q_b_key_is_unchanged(self):
        weight = self.transposed_weight()
        result = state_dict.fix_q_b_square_orientation(
            "model.layers.0.self_attn.q_a_proj.weight", weight, self.meta, set()
        )
        self.assertIs(result, weight)

    def test_non_square_is_unchanged(self):
        weight = torch.zeros(2, 8)
        meta = torch.empty(2, 8)
        result = state_dict.fix_q_b_square_orientation(
            self.key, weight, meta, {self.key}
        )
        self.assertIs(result, weight)

    def test_shape_mismatch_is_unchanged(self):
        weight = self.transposed_weight()
        meta = torch.empty(2, 8)
        result = state_dict.fix_q_b_square_orientation(
            self.key, weight, meta, set()
        )
        self.assertIs(result, weight)

    def test_not_postprocessed_and_not_transposed_is_unchanged(self):
        weight = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        result = state_dict.fix_q_b_square_orientation(
            self.key, weight, self.meta, set()
        )
        self.assertIs(result, weight)

    def test_transposed_view_is_transposed(self):
        weight = self.transposed_weight()
        result = state_dict.fix_q_b_square_orientation(
            self.key, weight, self.meta, set()
        )
        self.assertIsNot(result, weight)
        self.assertTrue(torch.equal(result, weight.t()))
        self.assertEqual(result.data_ptr(), weight.data_ptr())

    def test_postprocessed_key_is_transposed(self):
        weight = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        result = state_dict.fix_q_b_square_orientation(
            self.key, weight, self.meta, {self.key}
        )
        self.assertTrue(torch.equal(result, weight.t()))

    def test_fp8_transposed_view_is_transposed(self):
        weight = (
            torch.arange(16, dtype=torch.float32)
            .to(torch.float8_e4m3fn)
            .reshape(4, 4)
            .t()
        )
        meta = torch.empty(4, 4, dtype=torch.float8_e4m3fn)
        result = state_dict.fix_q_b_square_orientation(
            self.key, weight, meta, set()
        )
        self.assertTrue(torch.equal(result.float(), weight.t().float()))


class InstallStateDict(unittest.TestCase):
    def install(self, model, weights, **kwargs):
        defaults = dict(style="target")
        defaults.update(kwargs)
        return state_dict.install_state_dict(
            model, weights, model.state_dict(), **defaults
        )

    def test_happy_path(self):
        model = _TinyModel()
        self.install(model, {"weight": torch.ones(2, 3)})
        self.assertTrue(torch.equal(model.weight, torch.ones(2, 3)))

    def test_scale_inv_normalization(self):
        model = nn.Module()
        model.weight_scale = nn.Parameter(torch.zeros(2), requires_grad=False)
        self.install(model, {"weight_scale_inv": torch.ones(2)})
        self.assertTrue(torch.equal(model.weight_scale, torch.ones(2)))

    def test_missing_key_raises(self):
        with self.assertRaisesRegex(RuntimeError, "missing=1"):
            self.install(_TinyModel(), {})

    def test_shape_mismatch_raises(self):
        with self.assertRaisesRegex(RuntimeError, "shape_mismatch=1"):
            self.install(_TinyModel(), {"weight": torch.ones(2, 4)})

    def test_dtype_mismatch_raises(self):
        with self.assertRaisesRegex(RuntimeError, "dtype_mismatch=1"):
            self.install(
                _TinyModel(), {"weight": torch.ones(2, 3, dtype=torch.int8)}
            )

    def test_q_b_hook_is_applied(self):
        model = _TinyModel()
        self.install(
            model,
            {"weight": torch.ones(2, 3)},
            q_b_hook=lambda key, weight, meta: weight * 2,
        )
        self.assertTrue(torch.equal(model.weight, torch.full((2, 3), 2.0)))


if __name__ == "__main__":
    unittest.main()
