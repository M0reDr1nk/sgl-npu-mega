"""CPU contracts for the GLM packed SGLang bridge and greedy admission."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

try:  # NPU-only dependencies: the CPU unit gate must skip, not fail
    import bladert  # noqa: F401
    import torch_npu  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires bladert, torch_npu: {exc}") from exc

import torch
from sgl_npu_mega.integration import policy as plugin
from sgl_npu_mega.models.glm52 import sglang_bridge as packed


class TestGlm52Bridge(unittest.TestCase):
    def fixture(self, *, pages=6, req_rows=1):
        table = torch.arange(pages * 128).reshape(req_rows, -1)
        key = torch.empty(pages, 128, 1, 656, dtype=torch.float8_e4m3fn)
        index = torch.empty(pages, 128, 1, 128, dtype=key.dtype)
        scale = torch.empty(pages, 128, 1)
        pool = NS(
            page_size=128, index_page_size=128, size=pages * 128, index_size=pages * 128,
            index_kpool=1, use_fia_nz=False, dsa_kv_cache_store_fp8=True,
            dtype=key.dtype, store_dtype=key.dtype, kv_lora_rank=512, qk_rope_head_dim=64,
            kr_cache_dim=0, index_k_scale_buffer=[scale], start_layer=0, layer_num=2,
            index_head_dim=128, kv_cache_dim=656, quant_block_size=128, indexer_layer_ids=(0,),
            indexer_layer_id_to_slot={0: 0},
            get_key_buffer=lambda i: key, get_index_k_buffer=lambda i: index,
            get_index_k_scale_buffer=lambda i: scale,
        )
        rope = NS(cos_sin_cache=torch.ones(512, 64, dtype=torch.bfloat16))
        attn = NS(rotary_emb=rope, indexer=NS(rotary_emb=rope))
        model = NS(
            model=NS(decoder=NS(self_attn=attn)),
            config=NS(num_hidden_layers=78, hidden_size=4, index_topk=2048, num_attention_heads=64),
        )
        return NS(req_to_token=table), pool, model

    def test_default_handoff_and_stacked_layer_bindings(self):
        from bladert.graph.capture.node import _resolve_tensor
        from sglang.srt.hardware_backend.npu.attention import mla_preprocess

        req_pool, pool, model = self.fixture()
        model.config.vocab_size, model.config.num_hidden_layers = 2, pool.layer_num
        model.model.embed_tokens = NS(weight=torch.empty(2, model.config.hidden_size))
        table = model.model.decoder.self_attn.rotary_emb.cos_sin_cache
        table[1] = torch.arange(64, dtype=table.dtype)
        pos = torch.tensor([1])
        batch = NS(batch_size=1, req_pool_indices=torch.tensor([0]), spec_info=None, out_cache_loc=req_pool.req_to_token[0, pos])
        with (
            patch.object(packed, "_packed_layout_reasons", return_value=[]),
            patch.object(mla_preprocess, "is_mla_preprocess_enabled", return_value=False),
            patch.object(packed, "get_token_to_kv_pool", return_value=pool),
            patch.object(packed, "get_req_to_token_pool", return_value=req_pool),
        ):
            reasons, bridge = packed.accept(model, pool, draft=False)
            self.assertEqual(reasons, [])
            info = bridge.build(batch, pos, pos).info
        self.assertFalse(info.packed_rope_split_half)
        self.assertIs(info.kv_pool, pool)
        cos, sin = table[1:2].chunk(2, dim=-1)
        torch.testing.assert_close(info.mla_cos_cache, cos.repeat_interleave(2, dim=-1))
        torch.testing.assert_close(info.mla_sin_cache, sin.repeat_interleave(2, dim=-1))

        # Stacked 5D layer views must keep distinct capture tensor identities.
        key = torch.empty(2, 1, 128, 1, 656, dtype=torch.float8_e4m3fn)
        index = torch.empty(2, 1, 128, 1, 128, dtype=key.dtype)
        scale = torch.empty(2, 1, 128, 1, 1)
        pool.get_key_buffer, pool.get_index_k_buffer, pool.get_index_k_scale_buffer = key.__getitem__, index.__getitem__, scale.__getitem__
        pool.indexer_layer_ids, pool.indexer_layer_id_to_slot = (0, 1), {0: 0, 1: 1}
        shared = packed.Glm52PackedDecodeBridge(model)._get_shared_cache(pool)
        for source, (first, second) in ((key, shared.k_cache), (index, shared.index_k_buffer), (scale, shared.index_k_scale_buffer)):
            self.assertIsNot(_resolve_tensor(first), _resolve_tensor(second))
            for layer, view in enumerate((first, second)):
                self.assertEqual((view.data_ptr(), view.storage_offset()), (source[layer].data_ptr(), source[layer].storage_offset()))

    def test_short_indices_target_suffix_and_index_share(self):
        req_pool, pool, model = self.fixture()
        model.config.index_topk = 16
        target_bridge = packed.Glm52PackedDecodeBridge(model)
        with patch.object(packed, "get_token_to_kv_pool", return_value=pool), patch.object(packed, "get_req_to_token_pool", return_value=req_pool):
            for pos in (torch.tensor([2, 4, 7, 8]), torch.tensor([1, 2])):
                batch = NS(batch_size=1, req_pool_indices=torch.tensor([0]), spec_info=None, out_cache_loc=req_pool.req_to_token[0, pos])
                info = target_bridge.build_target_verify(batch, pos, pos, short=True).info
                exp = torch.arange(16).expand(len(pos), 16)
                self.assertTrue(torch.equal(info.short_context_indices.reshape(-1, 16), torch.where(exp < pos[:, None] + 1, exp, -1)))

            model.config.index_topk = 2048
            batch = NS(batch_size=1, req_pool_indices=torch.tensor([0]), spec_info=None)
            nextn = packed.NextNBridge(model)
            for short in (True, False, True):
                first, later = nextn.suffix(batch, torch.tensor([1]), torch.tensor([5]), torch.zeros(1, 4, dtype=torch.bfloat16), req_pool.req_to_token[0, 5:8, None], short=short)
                for step, info in enumerate((first.info, *later)):
                    self.assertEqual(info.kv_seq_len.item(), 6 + step)
                    if short:
                        idx = info.short_context_indices.flatten()
                        self.assertEqual(idx[:6 + step].tolist(), list(range(6 + step)))
                        self.assertTrue(torch.all(idx[6 + step:] == -1))
                    else:
                        self.assertIsNone(info.short_context_indices)

            model.config.index_share_for_mtp_iteration = True
            shared_nextn = packed.NextNBridge(model)
            for start_pos, expected_prefix in ((5, 5), (0, 1)):
                first, later = shared_nextn.suffix(
                    batch, torch.tensor([1]), torch.tensor([start_pos]),
                    torch.zeros(1, 4, dtype=torch.bfloat16), req_pool.req_to_token[0, start_pos:start_pos + 3, None], short=True,
                )
                for step, info in enumerate((first.info, *later)):
                    self.assertEqual((info.index_rope_positions.item(), info.kv_seq_len.item()), (start_pos + step, expected_prefix))
                    idx = info.short_context_indices.flatten()
                    self.assertEqual(idx[:expected_prefix].tolist(), list(range(expected_prefix)))
                    self.assertTrue(torch.all(idx[expected_prefix:] == -1))

        # Pool buffer pointer drift must raise even when the pool object is reused.
        target_bridge._get_shared_cache(pool)
        alt_key = torch.empty_like(pool.get_key_buffer(0))
        pool.get_key_buffer = lambda i: alt_key
        with self.assertRaisesRegex(RuntimeError, "KV pool changed"):
            target_bridge._get_shared_cache(pool)

        # Empty or None seq_lens must decline short context cleanly without raising.
        dummy = NS(batch_size=1, input_ids=torch.zeros(4))
        for bad_lens in (None, [], torch.empty(0, dtype=torch.int32)):
            self.assertFalse(
                target_bridge.can_use_short_context(dummy, "target_verify", steps=3, seq_lens=bad_lens)
            )
            self.assertFalse(
                nextn.can_use_short_context(dummy, "draft_decode", steps=3, seq_lens=bad_lens)
            )

    def test_nextn_cache_ids_and_sampling_admission(self):
        from sgl_npu_mega.models.glm52.glm5_2_mtp import Glm52MTPDecoderLayer
        from sgl_npu_mega.models.glm52.model_args import ModelArgsGLM5

        args = ModelArgsGLM5(
            hidden_size=64, q_lora_rank=64, kv_lora_rank=64, num_attention_heads=1,
            index_n_heads=1, vocab_size=16, qk_nope_head_dim=64, qk_rope_head_dim=64,
            qk_head_dim=128, v_head_dim=64, n_routed_experts=2, num_experts_per_tok=1,
            intermediate_size=128, moe_intermediate_size=64,
        )
        with patch("torch.distributed.get_world_size", return_value=1), patch("torch.distributed.get_rank", return_value=0):
            layer = Glm52MTPDecoderLayer(args, layer_id=78)
        self.assertEqual(layer.mtp_block.prefix, "model.layers.78")
        self.assertEqual((layer.mtp_block.self_attn.layer_id, layer.mtp_block.self_attn.indexer.layer_id), (0, 0))

        # Legacy flags + new immutable sampling facts.
        sampling = NS(is_all_greedy=False)
        batch = NS(sampling_info=sampling, return_logprob=False)
        self.assertTrue(plugin.sampling_supported(batch))
        for field, val in (("grammars", [object()]), ("logit_bias", torch.zeros(1)), ("return_sampling_masks", [True])):
            with patch.object(sampling, field, val, create=True):
                self.assertFalse(plugin.sampling_supported(batch))
        batch.return_logprob = True
        self.assertFalse(plugin.sampling_supported(batch))

        facts = NS(all_greedy=False, edits_logits=False)
        sampling = NS(facts=facts, sampling_mask_batch_indices=None)
        batch = NS(sampling_info=sampling, return_logprob=False)
        self.assertTrue(plugin.sampling_supported(batch))
        with patch.object(facts, "edits_logits", True):
            self.assertFalse(plugin.sampling_supported(batch))
        sampling.sampling_mask_batch_indices = torch.tensor([0])
        self.assertFalse(plugin.sampling_supported(batch))

    def test_multi_request_cross_page_and_buffer_address_reuse(self):
        from bladert.graph.capture.node import _resolve_tensor

        req_pool, pool, model = self.fixture(pages=12, req_rows=4)
        rope = model.model.decoder.self_attn.rotary_emb
        rope.cos_sin_cache.copy_(torch.arange(512).view(-1, 1) + torch.arange(64).view(1, -1))
        bridge = packed.NextNBridge(model)
        saved = {}
        with patch.object(packed, "get_token_to_kv_pool", return_value=pool), patch.object(packed, "get_req_to_token_pool", return_value=req_pool):
            for size in (1, 2, 4):
                requests = torch.tensor([3, 1, 0, 2][:size])
                for shift in (0, 2):
                    starts = torch.arange(size) * 17 + 125 + shift
                    for width in (1, 8):
                        pos = starts[:, None] + torch.arange(width)
                        slots = req_pool.req_to_token[requests[:, None], pos]
                        batch = NS(batch_size=size, req_pool_indices=requests, spec_info=None, out_cache_loc=slots.flatten())
                        res = (bridge.build if width == 1 else bridge.build_target_verify)(batch, pos.flatten() + 7, pos.flatten())
                        info = res.info
                        self.assertTrue(info.packed_rope_split_half)
                        self.assertEqual((info.q_seq_len.tolist(), info.kv_seq_len.tolist()), ([width] * size, (starts + width).tolist()))
                        self.assertEqual(info.slot_mapping.flatten().tolist(), slots.flatten().tolist())
                        for row, req in enumerate(requests.tolist()):
                            cnt = (int(starts[row]) + width + 127) // 128
                            self.assertEqual(info.block_tables[row].tolist(), [req * 3 + i for i in range(cnt)] + [-1] * (128 - cnt))
                        addr = (res.ids.data_ptr(), info.block_tables.data_ptr())
                        self.assertEqual(addr, saved.setdefault((size, width), addr))

                    all_slots = req_pool.req_to_token[requests[None, :], starts + torch.arange(7)[:, None]]
                    batch.out_cache_loc, batch.positions = all_slots.T.contiguous().flatten(), starts
                    inputs = bridge.draft_round_inputs(batch, starts.int(), torch.zeros(size, 4, dtype=torch.bfloat16), steps=7, short=False, bind_output=True)
                    self.assertEqual(inputs["draft_output_buffer"].shape, (7, size))
                    self.assertEqual(inputs["input_ids"].data_ptr(), inputs["draft_output_buffer"].data_ptr())
                    addrs = []
                    for step, info in enumerate((inputs["first_batch_info"], *inputs["next_batch_infos"])):
                        self.assertEqual(info.kv_seq_len.tolist(), (starts + step + 1).tolist())
                        self.assertEqual(info.slot_mapping.flatten().tolist(), all_slots[step].tolist())
                        addrs.append(_resolve_tensor(info.block_tables).data_ptr())
                        cos, sin = rope.cos_sin_cache[starts + step].chunk(2, dim=-1)
                        self.assertTrue(torch.equal(info.mla_cos_cache, cos.repeat(1, 2)))
                        self.assertTrue(torch.equal(info.mla_sin_cache, sin.repeat(1, 2)))
                    self.assertEqual(len(set(addrs)), 6)
                    self.assertEqual(addrs, saved.setdefault((size, "suffix"), addrs))

    def test_suffix_seed_topk_isolation_and_graph_guard(self):
        from sgl_npu_mega.integration.graph_backend import MegaGraphBackend

        req_pool, pool, model = self.fixture(pages=6, req_rows=2)
        model.config.index_share_for_mtp_iteration, model.config.index_topk = True, 4
        bridge = packed.NextNBridge(model)
        reqs, starts = torch.tensor([0, 1]), torch.tensor([10, 20])
        slots = req_pool.req_to_token[reqs[None, :], starts + torch.arange(3)[:, None]].T.contiguous().flatten()
        make_b = lambda seed: NS(batch_size=2, req_pool_indices=reqs, positions=starts, out_cache_loc=slots, spec_info=NS(dsa_topk_indices=seed))
        seeded_b, unseeded_b, invalid_b = (
            make_b(torch.tensor([[3, 4, 5, 6]], dtype=torch.int32)),
            make_b(None),
            make_b(torch.zeros((2, 2), dtype=torch.int32)),
        )
        hidden = torch.zeros(2, 4, dtype=torch.bfloat16)
        with patch.object(packed, "get_token_to_kv_pool", return_value=pool), patch.object(packed, "get_req_to_token_pool", return_value=req_pool):
            seeded = bridge.draft_round_inputs(seeded_b, starts.int(), hidden, steps=3, short=False)
            seed_buf = seeded["first_batch_info"].seed_topk_indices
            self.assertEqual((seed_buf[0, 0, 0].tolist(), seed_buf[1, 0, 0].tolist()), ([3, 4, 5, 6], [-1, -1, -1, -1]))
            self.assertEqual(seeded["first_batch_info"].kv_seq_len.tolist(), [10, 20])
            for missing in (unseeded_b, invalid_b):
                plain = bridge.draft_round_inputs(missing, starts.int(), hidden, steps=3, short=False)
                self.assertIsNone(plain["first_batch_info"].seed_topk_indices)
                self.assertEqual(plain["first_batch_info"].kv_seq_len.tolist(), [11, 21])
                self.assertEqual(seed_buf[0, 0, 0].tolist(), [3, 4, 5, 6])

        backend = object.__new__(MegaGraphBackend)
        backend.npu_binding = NS(bridge=bridge)
        generic_u, short_u = object(), object()
        backend._sessions, backend._short_sessions, backend._session_seed_topk = {"k": generic_u}, {"k": short_u}, {"k": True}
        self.assertTrue(backend.draft_graph_matches_seed_topk("k", generic_u, seeded_b))
        self.assertFalse(backend.draft_graph_matches_seed_topk("k", generic_u, unseeded_b))
        self.assertFalse(backend.draft_graph_matches_seed_topk("k", generic_u, invalid_b))
        self.assertTrue(backend.draft_graph_matches_seed_topk("k", short_u, unseeded_b))
        backend._session_seed_topk["k"] = False
        self.assertFalse(backend.draft_graph_matches_seed_topk("k", generic_u, seeded_b))
        self.assertTrue(backend.draft_graph_matches_seed_topk("k", generic_u, unseeded_b))

    def test_pool_swap_and_tensor_seq_lens_short_context(self):
        _, pool, model = self.fixture(pages=6, req_rows=2)
        _, other_pool, _ = self.fixture(pages=6, req_rows=2)
        bridge = packed.Glm52PackedDecodeBridge(model)
        bridge._get_shared_cache(pool)
        self.assertIs(bridge._shared_pool, pool)
        with self.assertRaisesRegex(RuntimeError, "KV pool changed"):
            bridge._get_shared_cache(other_pool)
        # In-place key buffer replacement on the same pool object must also fail.
        new_key = torch.empty(6, 128, 1, 656, dtype=torch.float8_e4m3fn)
        pool.get_key_buffer = lambda _i: new_key
        with self.assertRaisesRegex(RuntimeError, "KV pool changed"):
            bridge._get_shared_cache(pool)

        batch = NS(batch_size=2, input_ids=torch.zeros(8, dtype=torch.int64))
        self.assertTrue(
            bridge.can_use_short_context(
                batch, "target_verify", steps=3, seq_lens=torch.tensor([10, 2000])
            )
        )
        self.assertFalse(
            bridge.can_use_short_context(
                batch, "target_verify", steps=3, seq_lens=torch.tensor([10, 2046])
            )
        )
        self.assertFalse(
            bridge.can_use_short_context(
                batch, "target_verify", steps=3, seq_lens=torch.empty(0, dtype=torch.int32)
            )
        )

        from sgl_npu_mega.models.glm52.model_args import ModelArgsGLM5
        self.assertFalse(ModelArgsGLM5.from_config(NS()).index_share_for_mtp_iteration)
        self.assertTrue(
            ModelArgsGLM5.from_config(NS(index_share_for_mtp_iteration=True)).index_share_for_mtp_iteration
        )

    def test_validate_pool_requires_128_quant_block_size(self):
        _, pool, _ = self.fixture()
        packed.Glm52PackedDecodeBridge._validate_pool(pool, 2)
        pool.quant_block_size = 64
        with self.assertRaisesRegex(RuntimeError, "quant_block_size"):
            packed.Glm52PackedDecodeBridge._validate_pool(pool, 2)

    def test_padded_target_and_suffix_stage_safe_dummy_rows(self):
        from bladert.graph.capture.node import _resolve_tensor

        req_pool, pool, model = self.fixture(pages=12, req_rows=4)
        model.config.index_share_for_mtp_iteration = True
        bridge = packed.NextNBridge(model)
        raw_bs, padded_bs = 2, 4
        requests = torch.tensor([3, 1])
        starts = torch.tensor([125, 142])
        with (
            patch.object(packed, "get_token_to_kv_pool", return_value=pool),
            patch.object(packed, "get_req_to_token_pool", return_value=req_pool),
        ):
            # Target decode (width=1), verify (width=4), and verify short.
            for width, short in ((1, False), (4, False), (4, True)):
                pos = starts[:, None] + torch.arange(width)
                slots = req_pool.req_to_token[requests[:, None], pos]
                batch = NS(
                    batch_size=raw_bs,
                    req_pool_indices=requests,
                    spec_info=None,
                    out_cache_loc=slots.flatten(),
                )
                if width == 1:
                    result = bridge.build(
                        batch, pos.flatten() + 7, pos.flatten(), padded_batch_size=padded_bs
                    )
                else:
                    result = bridge.build_target_verify(
                        batch,
                        pos.flatten() + 7,
                        pos.flatten(),
                        short=short,
                        padded_batch_size=padded_bs,
                    )
                info = result.info
                self.assertEqual(info.num_tokens, padded_bs * width)
                self.assertEqual(info.q_seq_len.tolist(), [width] * padded_bs)
                self.assertEqual(info.kv_seq_len[:raw_bs].tolist(), (starts + width).tolist())
                self.assertEqual(info.kv_seq_len[raw_bs:].tolist(), [1] * (padded_bs - raw_bs))
                self.assertEqual(
                    info.slot_mapping[: raw_bs * width].flatten().tolist(),
                    slots.flatten().tolist(),
                )
                self.assertTrue(torch.all(info.slot_mapping[raw_bs * width :] == 0))
                self.assertEqual(
                    result.ids[: raw_bs * width].tolist(), (pos.flatten() + 7).tolist()
                )
                self.assertTrue(torch.all(result.ids[raw_bs * width :] == 0))
                self.assertTrue(torch.all(result.positions[raw_bs * width :] == 0))
                for row in range(raw_bs, padded_bs):
                    self.assertEqual(info.block_tables[row, 0].item(), 0)
                    self.assertTrue(torch.all(info.block_tables[row, 1:] == -1))
                if short:
                    self.assertIsNotNone(info.short_context_indices)
                    padded_sci = info.short_context_indices[raw_bs * width :]
                    self.assertTrue(torch.all(padded_sci[..., 0] == 0))
                    self.assertTrue(torch.all(padded_sci[..., 1:] == -1))

            # Draft suffix with SGLang-padded batch (batch_size=4, raw_batch_size=2).
            steps = 7
            slots = req_pool.req_to_token[
                requests[None, :], starts + torch.arange(steps - 1)[:, None]
            ]
            all_slots = req_pool.req_to_token[
                requests[None, :], starts + torch.arange(steps)[:, None]
            ]
            padded_out_cache_loc = torch.zeros(padded_bs * steps, dtype=all_slots.dtype)
            padded_out_cache_loc[: raw_bs * steps].copy_(
                all_slots.T.contiguous().flatten()
            )
            padded_req_indices = torch.zeros(padded_bs, dtype=requests.dtype)
            padded_req_indices[:raw_bs].copy_(requests)
            padded_positions = torch.zeros(padded_bs, dtype=starts.dtype)
            padded_positions[:raw_bs].copy_(starts)
            seed_topk = torch.full((raw_bs, 2048), 5, dtype=torch.int32)
            padded_batch = NS(
                batch_size=padded_bs,
                req_pool_indices=padded_req_indices,
                positions=padded_positions,
                out_cache_loc=padded_out_cache_loc,
                spec_info=NS(dsa_topk_indices=seed_topk),
            )
            hidden = torch.ones(raw_bs, 4, dtype=torch.bfloat16)
            for short in (False, True):
                inputs = bridge.draft_round_inputs(
                    padded_batch,
                    starts.int(),
                    hidden,
                    steps=steps,
                    short=short,
                    bind_output=True,
                    padded_batch_size=padded_bs,
                )
                self.assertEqual(inputs["draft_output_buffer"].shape, (steps, padded_bs))
                self.assertEqual(inputs["target_hidden_states"].shape, (padded_bs, 4))
                self.assertTrue(torch.all(inputs["target_hidden_states"][:raw_bs] == 1))
                self.assertTrue(torch.all(inputs["target_hidden_states"][raw_bs:] == 0))
                if not short:
                    seed_out = inputs["first_batch_info"].seed_topk_indices
                    self.assertEqual(seed_out.shape, (padded_bs, 1, 1, 2048))
                    self.assertTrue(torch.all(seed_out[:raw_bs] == 5))
                    self.assertTrue(torch.all(seed_out[raw_bs:] == -1))
                for step, info in enumerate(
                    (inputs["first_batch_info"], *inputs["next_batch_infos"])
                ):
                    self.assertEqual(info.num_tokens, padded_bs)
                    self.assertEqual(
                        info.index_rope_positions[:raw_bs].tolist(),
                        (starts + step).tolist(),
                    )
                    self.assertEqual(
                        info.index_rope_positions[raw_bs:].tolist(),
                        [0] * (padded_bs - raw_bs),
                    )
                    self.assertEqual(
                        info.kv_seq_len[:raw_bs].tolist(),
                        starts.tolist(),
                    )
                    self.assertEqual(
                        info.kv_seq_len[raw_bs:].tolist(),
                        [1] * (padded_bs - raw_bs),
                    )
                    self.assertEqual(
                        info.slot_mapping[:raw_bs].flatten().tolist(),
                        slots[step].tolist(),
                    )
                    self.assertTrue(torch.all(info.slot_mapping[raw_bs:] == 0))
                    bt = _resolve_tensor(info.block_tables)
                    for row in range(raw_bs, padded_bs):
                        self.assertEqual(bt[row, 0].item(), 0)
                        self.assertTrue(torch.all(bt[row, 1:] == -1))

            # A seed wider than the live rows is not a valid top-k. Padding
            # zeros must not be copied in as keys.
            wide_seed = torch.zeros((padded_bs, 2048), dtype=torch.int32)
            wide_seed[:raw_bs] = 5
            wide_batch = NS(
                batch_size=padded_bs,
                req_pool_indices=padded_req_indices,
                positions=padded_positions,
                out_cache_loc=padded_out_cache_loc,
                spec_info=NS(dsa_topk_indices=wide_seed),
            )
            wide = bridge.draft_round_inputs(
                wide_batch,
                starts.int(),
                hidden,
                steps=steps,
                short=False,
                padded_batch_size=padded_bs,
            )
            self.assertIsNone(wide["first_batch_info"].seed_topk_indices)


if __name__ == "__main__":
    unittest.main()
