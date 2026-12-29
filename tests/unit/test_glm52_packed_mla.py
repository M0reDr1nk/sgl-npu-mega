"""CPU contracts for the GLM-5.2 packed MLAPO pool layout."""

from __future__ import annotations

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

try:
    import torch
    import torch_npu  # noqa: F401
    import bladert  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires torch, torch_npu and bladert: {exc}") from exc

from sgl_npu_mega.models.glm52.sglang_bridge import Glm52PackedDecodeBridge


def _pool(*, quant_block_size=128):
    key = torch.empty(6, 128, 1, 656, dtype=torch.float8_e4m3fn)
    return NS(
        page_size=128,
        index_page_size=128,
        size=768,
        index_size=768,
        index_kpool=1,
        use_fia_nz=False,
        dsa_kv_cache_store_fp8=True,
        dtype=key.dtype,
        store_dtype=key.dtype,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        kr_cache_dim=0,
        kv_cache_dim=656,
        quant_block_size=quant_block_size,
        index_head_dim=128,
        index_k_scale_buffer=[torch.ones(6, 128, 1)],
        start_layer=0,
        layer_num=2,
    )


class TestPackedMlaPool(unittest.TestCase):
    def test_validate_pool_accepts_128_quant_block_size(self):
        Glm52PackedDecodeBridge._validate_pool(_pool(), 2)

    def test_validate_pool_rejects_non_128_quant_block_size(self):
        with self.assertRaisesRegex(RuntimeError, "quant_block_size"):
            Glm52PackedDecodeBridge._validate_pool(_pool(quant_block_size=64), 2)


class _Projection:
    def __init__(self, out_width):
        self.out_width = out_width

    def __call__(self, *args, **kwargs):
        del args, kwargs
        return torch.zeros(2, self.out_width, dtype=torch.bfloat16)


class TestUnifiedQueryLayout(unittest.TestCase):
    def test_interleaved_single_request_returns_bsnd(self):
        from sgl_npu_mega.models.glm52 import glm5_2_attention as attention_mod
        from sgl_npu_mega.operators.ascendc import pack_scatter_dsa_c8_kv

        attn = NS(
            q_a_proj=_Projection(8),
            q_b_proj=_Projection(12),
            kv_a_proj_with_mqa=_Projection(6),
            q_a_layernorm=lambda x, eps: (
                torch.zeros(x.shape[0], 8, dtype=torch.float8_e4m3fn),
                torch.zeros(x.shape[0], 1, dtype=torch.uint8).view(torch.float8_e8m0fnu),
            ),
            kv_a_layernorm=NS(weight=torch.ones(4)),
            w_kc=torch.zeros(2, 4, 4),
            variance_epsilon=1e-5,
            layer_id=0,
            num_heads=2,
            _split_projection=attention_mod.Glm52Attention._split_projection,
            kv_lora_rank=4,
            qk_nope_head_dim=4,
            qk_rope_head_dim=2,
        )

        def transpose_batchmatmul(x, weight, **kwargs):
            del weight, kwargs
            return x

        def rotary(q, k, *args, **kwargs):
            del args, kwargs
            return q, k

        fake_npu = NS(
            npu_rms_norm=lambda x, weight, epsilon: (x, None),
            npu_transpose_batchmatmul=transpose_batchmatmul,
            npu_apply_rotary_pos_emb=rotary,
        )
        cache = torch.zeros(1, 1, 1, 6, dtype=torch.float8_e4m3fn)
        pool = NS(
            set_kv_buffer=lambda *args, **kwargs: None,
            get_kv_buffer=lambda layer_id: (cache, None),
        )
        info = NS(
            kv_pool=pool,
            slot_mapping=torch.zeros(2, 1, dtype=torch.int64),
            q_seq_len=torch.tensor([2], dtype=torch.int32),
            mla_cos_cache=torch.zeros(2, 2, dtype=torch.bfloat16),
            mla_sin_cache=torch.zeros(2, 2, dtype=torch.bfloat16),
        )
        hidden_quant = torch.zeros(2, 8, dtype=torch.float8_e4m3fn)
        hidden_scale = torch.zeros(2, 1, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        with (
            patch.object(attention_mod, "current_capture", return_value=None),
            patch.object(attention_mod, "torch_npu", fake_npu),
            patch.object(pack_scatter_dsa_c8_kv, "try_pack_scatter_dsa_c8_kv", return_value=False),
        ):
            q_out, *_ = attention_mod.Glm52Attention._prepare_interleaved_mla(
                attn,
                None,
                info,
                hidden_quant=hidden_quant,
                hidden_scale=hidden_scale,
            )
        self.assertEqual(tuple(q_out.shape), (1, 2, 2, 6))



class TestPackedMlaWeightContract(unittest.TestCase):
    def test_prepare_packed_mla_rejects_non_contiguous_w_kc(self):
        from sgl_npu_mega.models.glm52.glm5_2_attention import Glm52Attention

        transposed_w_kc = torch.zeros(2, 4, 4).transpose(1, 2)
        self.assertFalse(transposed_w_kc.is_contiguous())
        attn = NS(
            q_a_proj=NS(trans_b=False),
            w_kc=transposed_w_kc,
            w_vc=torch.zeros(2, 4, 4),
        )
        with self.assertRaisesRegex(RuntimeError, "contiguous w_kc"):
            Glm52Attention._prepare_packed_mla(attn, None, NS(), query_norm=False)

    def test_build_runtime_skips_host_w_kc_when_mlapo_enabled(self):
        from sgl_npu_mega.models.glm52 import build as build_mod

        offered_fields = []
        embed = torch.zeros(4, 4)

        class _DummyAttn(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q_a_proj = NS(trans_b=False, parameters=lambda: [])
                self.w_vc = None

            def preprocess_weights(self, host_owned):
                del host_owned

        class _DummyRuntime:
            def __init__(self, *args, **kwargs):
                del args, kwargs
                self.model = NS(
                    embed_tokens=NS(weight=embed),
                    model=NS(embed_tokens=NS(weight=embed)),
                    mtp_model=NS(layers=[NS(mtp_block=NS(self_attn=_DummyAttn()))]),
                    named_modules=lambda: [],
                    named_parameters=lambda: [],
                )

            def mark_host_owned_storages(self, host_owned):
                del host_owned

            def _prepare_runtime_weights(self):
                pass

        host_model = NS(
            config=NS(num_nextn_predict_layers=1),
            model=NS(embed_tokens=NS(weight=embed), rot_weight=None),
        )

        def record_offer(model, runtime_model, host_owned, field):
            del model, runtime_model, host_owned
            offered_fields.append(field)
            return []

        for mlapo_on, expected in ((True, ["w_vc"]), (False, ["w_kc", "w_vc"])):
            offered_fields.clear()
            with (
                patch("sgl_npu_mega.paths.ensure_operator_home", return_value=None),
                patch("bladert.graph.native.load_native", return_value=None),
                patch(
                    "sglang.srt.hardware_backend.npu.attention.mla_preprocess.is_mla_preprocess_enabled",
                    return_value=mlapo_on,
                ),
                patch(
                    "sglang.srt.runtime_context.get_parallel",
                    return_value=NS(tp_size=1, tp_rank=0),
                ),
                patch("sgl_npu_mega.models.glm52.model_args.ModelArgsGLM5.from_config", return_value=NS()),
                patch.object(build_mod, "_rank_local_weights", return_value=({}, set())),
                patch.object(build_mod, "_offer_host_projection", side_effect=record_offer),
                patch("sgl_npu_mega.models.glm52.adapter.Target", _DummyRuntime),
            ):
                build_mod.build_runtime(host_model, draft=False)
            self.assertEqual(offered_fields, expected)


if __name__ == "__main__":
    unittest.main()
