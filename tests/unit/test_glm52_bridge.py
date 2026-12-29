"""CPU contracts for the GLM packed SGLang bridge and greedy candidate ownership."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tests.unit.fixtures.npu import require

require("bladert", "torch_npu")

from sgl_npu_mega.integration.supported_models import GLM52

import torch
from sgl_npu_mega.integration import policy as plugin
from sgl_npu_mega.models.glm52 import sglang_bridge as packed


class TestGlm52Bridge(unittest.TestCase):
    def fixture(self):
        table = torch.arange(256).view(1, -1)
        table[:, :128] += 384
        table[:, 128:] += 512
        req_pool = SimpleNamespace(req_to_token=table)
        key = torch.empty(6, 128, 1, 656, dtype=torch.float8_e4m3fn)
        index = torch.empty(6, 128, 1, 128, dtype=key.dtype)
        scale = torch.empty(6, 128, 1)
        pool = SimpleNamespace(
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
            index_k_scale_buffer=[scale],
            start_layer=0,
            layer_num=2,
            index_head_dim=128,
            kv_cache_dim=656,
            quant_block_size=128,
            indexer_layer_ids=(0,),
            indexer_layer_id_to_slot={0: 0},
            get_key_buffer=lambda i: key,
            get_index_k_buffer=lambda i: index,
            get_index_k_scale_buffer=lambda i: scale,
        )
        rope = SimpleNamespace(cos_sin_cache=torch.ones(512, 64, dtype=torch.bfloat16))
        attn = SimpleNamespace(
            rotary_emb=rope, indexer=SimpleNamespace(rotary_emb=rope)
        )
        model = SimpleNamespace(
            model=SimpleNamespace(decoder=SimpleNamespace(self_attn=attn)),
            config=SimpleNamespace(num_hidden_layers=78, hidden_size=4),
        )
        return req_pool, pool, model

    def test_default_handoff_reuses_interleaved_pool(self):
        from sglang.srt.hardware_backend.npu.attention import mla_preprocess

        req_pool, pool, model = self.fixture()
        model.config.vocab_size = 2
        model.config.num_hidden_layers = pool.layer_num
        model.model.embed_tokens = SimpleNamespace(weight=torch.empty(2, model.config.hidden_size))
        table = model.model.decoder.self_attn.rotary_emb.cos_sin_cache
        table[1] = torch.arange(64, dtype=table.dtype)
        positions = torch.tensor([1])
        batch = SimpleNamespace(
            batch_size=1,
            req_pool_indices=torch.tensor([0]),
            spec_info=None,
            out_cache_loc=req_pool.req_to_token[0, positions],
        )
        with (
            patch.object(packed, "_packed_layout_reasons", return_value=[]),
            patch.object(mla_preprocess, "is_mla_preprocess_enabled", return_value=False),
            patch.object(packed, "get_token_to_kv_pool", return_value=pool),
            patch.object(packed, "get_req_to_token_pool", return_value=req_pool),
        ):
            reasons, bridge = packed.accept(model, pool, draft=False)
            self.assertEqual(reasons, [])
            info = bridge.build(batch, positions, positions).info
        self.assertFalse(info.packed_rope_split_half)
        self.assertIs(info.kv_pool, pool)
        self.assertFalse(hasattr(pool, "dsa_rope_split_half"))
        cos, sin = table[1:2].chunk(2, dim=-1)
        torch.testing.assert_close(info.mla_cos_cache, cos.repeat_interleave(2, dim=-1))
        torch.testing.assert_close(info.mla_sin_cache, sin.repeat_interleave(2, dim=-1))

    def test_cross_page_and_reuse(self):
        req_pool, pool, model = self.fixture()
        table = req_pool.req_to_token
        key, index, scale = (
            pool.get_key_buffer(0),
            pool.get_index_k_buffer(0),
            pool.get_index_k_scale_buffer(0),
        )
        bridge = packed.Glm52PackedDecodeBridge(model)
        with (
            patch.object(packed, "get_token_to_kv_pool", return_value=pool),
            patch.object(packed, "get_req_to_token_pool", return_value=req_pool),
        ):
            addresses = {}
            wide_table = torch.cat(
                (table, torch.arange(256, 128 * 128).view(1, -1) + 512), dim=1
            )
            for start, request_table in ((257, wide_table), (1, table), (126, wide_table), (128, table)):
                req_pool.req_to_token = request_table
                for rows in (1, 8):
                    positions = torch.arange(start, start + rows)
                    batch = SimpleNamespace(
                        batch_size=1,
                        req_pool_indices=torch.tensor([0]),
                        spec_info=None,
                        out_cache_loc=request_table[0, positions],
                    )
                    build = bridge.build if rows == 1 else bridge.build_target_verify
                    step = build(batch, positions, positions)
                    info, ids, pos = step.info, step.ids, step.positions
                    self.assertTrue(info.packed_rope_split_half)
                    self.assertEqual(info.kv_seq_len.tolist(), [start + rows])
                    self.assertEqual(info.q_seq_len.tolist(), [rows])
                    self.assertEqual(
                        info.slot_mapping.flatten().tolist(),
                        request_table[0, positions].tolist(),
                    )
                    pages = [3, 5, 6][: (start + rows + 127) // 128]
                    self.assertEqual(
                        info.block_tables.tolist(), [pages + [-1] * (128 - len(pages))]
                    )
                    self.assertEqual(
                        info.index_k_buffer[1].data_ptr(), index.data_ptr()
                    )
                    self.assertEqual(
                        info.index_k_scale_buffer[1].data_ptr(), scale.data_ptr()
                    )
                    self.assertEqual(info.k_cache[0].data_ptr(), key.data_ptr())
                    address = (
                        ids.data_ptr(),
                        pos.data_ptr(),
                        info.block_tables.data_ptr(),
                    )
                    self.assertEqual(address, addresses.setdefault(rows, address))

    def test_stacked_layers_keep_distinct_graph_bindings(self):
        from bladert.graph.capture.node import _resolve_tensor

        _, pool, model = self.fixture()
        key = torch.empty(2, 1, 128, 1, 656, dtype=torch.float8_e4m3fn)
        index = torch.empty(2, 1, 128, 1, 128, dtype=key.dtype)
        scale = torch.empty(2, 1, 128, 1, 1)
        pool.get_key_buffer = key.__getitem__
        pool.get_index_k_buffer = index.__getitem__
        pool.get_index_k_scale_buffer = scale.__getitem__
        pool.indexer_layer_ids = (0, 1)
        pool.indexer_layer_id_to_slot = {0: 0, 1: 1}

        shared = packed.Glm52PackedDecodeBridge(model)._get_shared_cache(pool)
        for source, (first, second) in (
            (key, shared.k_cache),
            (index, shared.index_k_buffer),
            (scale, shared.index_k_scale_buffer),
        ):
            self.assertIsNot(_resolve_tensor(first), _resolve_tensor(second))
            for layer, view in enumerate((first, second)):
                self.assertEqual(view.data_ptr(), source[layer].data_ptr())
                self.assertEqual(view.storage_offset(), source[layer].storage_offset())

    def test_expert_pool_votes_track_live_requests_on_replay(self):
        req_pool, pool, model = self.fixture()
        req_pool.req_to_token = req_pool.req_to_token.repeat(2, 1)
        model.config.index_topk = 16
        model.config.num_attention_heads = 64
        model.config.num_experts_per_tok = 8
        with (
            patch.object(packed, "get_token_to_kv_pool", return_value=pool),
            patch.object(packed, "get_req_to_token_pool", return_value=req_pool),
        ):
            for config, expected in (
                (None, None), ((6, 2), None), ((2, 8), None),
                ((1, 0), [8, 0, 0, 0, 0, 0]), ((2, 2), [8, 8, 2, 2, 2, 2]),
                ((3, 1), [8, 8, 8, 1, 1, 1]),
            ):
                bridge = packed.Glm52PackedDecodeBridge(model)
                bridge.expert_pool = config
                for short in (False, True):
                    addresses = set()
                    for size in (2, 2, 1, 2):
                        positions = torch.arange(6).repeat(size)
                        batch = SimpleNamespace(
                            batch_size=size, req_pool_indices=torch.arange(size), spec_info=None,
                            out_cache_loc=req_pool.req_to_token[0, positions],
                        )
                        step = bridge.build_target_verify(
                            batch, positions, positions, short=short, padded_batch_size=2
                        )
                        votes = step.info.expert_pool_votes
                        if expected is None:
                            self.assertIsNone(votes)
                        else:
                            self.assertEqual(votes.tolist(), expected * size + [-1] * (12 - 6 * size))
                            addresses.add(votes.data_ptr())
                    self.assertEqual(len(addresses), int(expected is not None))
                ids = torch.ones(2, dtype=torch.long)
                batch = SimpleNamespace(
                    batch_size=2, req_pool_indices=torch.arange(2), spec_info=None,
                    out_cache_loc=req_pool.req_to_token[:, 1],
                )
                self.assertIsNone(bridge.build(batch, ids, ids).info.expert_pool_votes)

    def test_suffix_physical_metadata(self):
        from sgl_npu_mega.models.glm52 import sglang_bridge as nextn

        req_pool, pool, model = self.fixture()
        table = req_pool.req_to_token
        bridge = nextn.NextNBridge(model)
        rope = model.model.decoder.self_attn.rotary_emb
        rope.cos_sin_cache.copy_(
            torch.arange(512).view(-1, 1) + torch.arange(64).view(1, -1)
        )
        addresses = []
        with (
            patch.object(packed, "get_token_to_kv_pool", return_value=pool),
            patch.object(packed, "get_req_to_token_pool", return_value=req_pool),
        ):
            for start in (123, 127, 128):
                pos = torch.arange(start, start + 8)
                hidden = torch.arange(32).reshape(8, 4).bfloat16()
                batch = SimpleNamespace(
                    batch_size=1,
                    req_pool_indices=torch.tensor([0]),
                    positions=pos,
                    input_ids=pos + 7,
                    out_cache_loc=table[0, pos],
                    spec_info=SimpleNamespace(hidden_states=hidden),
                )

                def check(info, positions):
                    self.assertEqual(
                        info.index_rope_positions.tolist(), positions.tolist()
                    )
                    self.assertEqual(info.q_seq_len.tolist(), [len(positions)])
                    self.assertEqual(info.kv_seq_len.tolist(), [int(positions[-1]) + 1])
                    self.assertEqual(
                        info.slot_mapping.flatten().tolist(),
                        table[0, positions].tolist(),
                    )
                    pages = [3] if int(positions[-1]) < 128 else [3, 5]
                    self.assertEqual(info.block_tables.tolist(), [pages + [-1] * (128 - len(pages))])
                    cos, sin = rope.cos_sin_cache[positions].chunk(2, dim=-1)
                    self.assertTrue(torch.equal(info.mla_cos_cache, cos.repeat(1, 2)))
                    self.assertTrue(torch.equal(info.mla_sin_cache, sin.repeat(1, 2)))
                    self.assertEqual(
                        info.index_k_buffer[-1].data_ptr(),
                        pool.get_index_k_buffer(0).data_ptr(),
                    )

                first, later = bridge.suffix(
                    batch,
                    batch.input_ids[:1],
                    pos[:1],
                    hidden[:1],
                    batch.out_cache_loc[:6, None],
                )
                self.assertEqual(first.draft_tokens.shape, (7, 1))
                self.assertEqual(first.draft_tokens.data_ptr(), first.ids.data_ptr())
                all_steps = (first.info, *later)
                for step, info in enumerate(all_steps):
                    self.assertEqual(len(info.k_cache), pool.layer_num)
                    self.assertEqual(len(info.index_k_buffer), pool.layer_num)
                    self.assertIs(info.kv_pool, pool)
                    check(info, pos[step : step + 1])
                from bladert.graph.capture.node import _resolve_tensor

                current = [
                    _resolve_tensor(info.block_tables).data_ptr() for info in all_steps
                ]
                self.assertEqual(len(set(current)), len(all_steps))
                if addresses:
                    self.assertEqual(current, addresses)
                addresses = current

    def test_short_indices_follow_each_position_and_width(self):
        req_pool, pool, model = self.fixture()
        model.config.index_topk = 16
        model.config.num_attention_heads = 64
        bridge = packed.Glm52PackedDecodeBridge(model)
        with patch.object(packed, "get_token_to_kv_pool", return_value=pool), patch.object(
            packed, "get_req_to_token_pool", return_value=req_pool
        ):
            for positions in (torch.tensor([2, 4, 7, 8]), torch.tensor([1, 2])):
                batch = SimpleNamespace(batch_size=1, req_pool_indices=torch.tensor([0]),
                    spec_info=None, out_cache_loc=req_pool.req_to_token[0, positions])
                info = bridge.build_target_verify(batch, positions, positions, short=True).info
                expected = torch.arange(16).expand(len(positions), 16)
                expected = torch.where(expected < positions[:, None] + 1, expected, -1)
                self.assertTrue(torch.equal(info.short_context_indices.reshape(-1, 16), expected))

    def test_suffix_short_indices_grow_and_do_not_leak_to_generic(self):
        req_pool, pool, model = self.fixture()
        model.config.index_topk = 2048
        model.config.num_attention_heads = 64
        bridge = packed.NextNBridge(model)
        batch = SimpleNamespace(batch_size=1, req_pool_indices=torch.tensor([0]), spec_info=None)
        with patch.object(packed, "get_token_to_kv_pool", return_value=pool), patch.object(
            packed, "get_req_to_token_pool", return_value=req_pool
        ):
            for short in (True, False, True):
                first, later = bridge.suffix(batch, torch.tensor([1]), torch.tensor([5]),
                    torch.zeros(1, 4, dtype=torch.bfloat16), req_pool.req_to_token[0, 5:8, None], short=short)
                for step, info in enumerate((first.info, *later)):
                    self.assertEqual(info.kv_seq_len.item(), 6 + step)
                    if short:
                        indices = info.short_context_indices.flatten()
                        self.assertEqual(indices[:6 + step].tolist(), list(range(6 + step)))
                        self.assertTrue(torch.all(indices[6 + step:] == -1))
                    else:
                        self.assertIsNone(info.short_context_indices)

    def test_suffix_short_indices_reuse_verified_prefix_when_index_share_enabled(self):
        req_pool, pool, model = self.fixture()
        model.config.index_topk = 2048
        model.config.num_attention_heads = 64
        model.config.index_share_for_mtp_iteration = True
        bridge = packed.NextNBridge(model)
        batch = SimpleNamespace(batch_size=1, req_pool_indices=torch.tensor([0]), spec_info=None)
        with patch.object(packed, "get_token_to_kv_pool", return_value=pool), patch.object(
            packed, "get_req_to_token_pool", return_value=req_pool
        ):
            for start_pos, expected_prefix in ((5, 5), (0, 1)):
                first, later = bridge.suffix(
                    batch,
                    torch.tensor([1]),
                    torch.tensor([start_pos]),
                    torch.zeros(1, 4, dtype=torch.bfloat16),
                    req_pool.req_to_token[0, start_pos:start_pos + 3, None],
                    short=True,
                )
                for step, info in enumerate((first.info, *later)):
                    self.assertEqual(info.index_rope_positions.item(), start_pos + step)
                    self.assertEqual(info.kv_seq_len.item(), expected_prefix)
                    indices = info.short_context_indices.flatten()
                    self.assertEqual(indices[:expected_prefix].tolist(), list(range(expected_prefix)))
                    self.assertTrue(torch.all(indices[expected_prefix:] == -1))

    def test_nextn_cache_ids_are_local_and_weight_prefix_stays_global(self):
        from sgl_npu_mega.models.glm52.glm5_2_mtp import Glm52MTPDecoderLayer
        from sgl_npu_mega.models.glm52.model_args import ModelArgsGLM5

        args = ModelArgsGLM5()
        for name, value in dict(hidden_size=64, q_lora_rank=64, kv_lora_rank=64,
                                num_attention_heads=1, index_n_heads=1, vocab_size=16,
                                qk_nope_head_dim=64, qk_rope_head_dim=64, qk_head_dim=128,
                                v_head_dim=64, n_routed_experts=2, num_experts_per_tok=1,
                                intermediate_size=128, moe_intermediate_size=64).items():
            setattr(args, name, value)
        with patch("torch.distributed.get_world_size", return_value=1), patch(
            "torch.distributed.get_rank", return_value=0,
        ):
            layer = Glm52MTPDecoderLayer(args, layer_id=78)
        self.assertEqual(layer.mtp_block.prefix, "model.layers.78")
        self.assertEqual(layer.mtp_block.self_attn.layer_id, 0)
        self.assertEqual(layer.mtp_block.self_attn.indexer.layer_id, 0)

    def test_sampling_admission(self):
        # MK hands full logits back and SGLang samples them, so greedy and
        # non-greedy batches are admitted alike.
        for greedy in (True, False):
            sampling = SimpleNamespace(is_all_greedy=greedy)
            batch = SimpleNamespace(sampling_info=sampling, return_logprob=False)
            self.assertTrue(plugin.sampling_supported(batch))
            for field, value in (
                ("grammars", [object()]),
                ("logit_bias", torch.zeros(1)),
                ("return_sampling_masks", [True]),
            ):
                with patch.object(sampling, field, value, create=True):
                    self.assertFalse(plugin.sampling_supported(batch))
            batch.return_logprob = True
            self.assertFalse(plugin.sampling_supported(batch))

        # New SGLang exposes immutable sampling facts instead of legacy flags;
        # the facts mark the logits-editing conditions MK cannot serve.
        for greedy in (True, False):
            facts = SimpleNamespace(all_greedy=greedy, edits_logits=False)
            sampling = SimpleNamespace(facts=facts, sampling_mask_batch_indices=None)
            batch = SimpleNamespace(sampling_info=sampling, return_logprob=False)
            self.assertTrue(plugin.sampling_supported(batch))
            with patch.object(facts, "edits_logits", True):
                self.assertFalse(plugin.sampling_supported(batch))
            sampling.sampling_mask_batch_indices = torch.tensor([0])
            self.assertFalse(plugin.sampling_supported(batch))

    def test_multiple_requests_keep_independent_pages_and_suffix_views(self):
        from bladert.graph.capture.node import _resolve_tensor

        req_pool, pool, model = self.fixture()
        pages = 12
        req_pool.req_to_token = torch.arange(pages * 128).reshape(4, -1)
        key = torch.empty(pages, 128, 1, 656, dtype=torch.float8_e4m3fn)
        index = torch.empty(pages, 128, 1, 128, dtype=key.dtype)
        scale = torch.empty(pages, 128, 1)
        pool.size = pool.index_size = pages * 128
        pool.get_key_buffer = lambda _: key
        pool.get_index_k_buffer = lambda _: index
        pool.get_index_k_scale_buffer = lambda _: scale
        bridge = packed.NextNBridge(model)
        saved = {}
        with patch.object(packed, "get_token_to_kv_pool", return_value=pool), patch.object(
            packed, "get_req_to_token_pool", return_value=req_pool
        ):
            for size in (1, 2, 3, 4):
                requests = torch.tensor([3, 1, 0, 2][:size])
                for shift in (0, 2):
                    starts = torch.arange(size) * 17 + 125 + shift
                    for width in (1, 4, 8):
                        pos = starts[:, None] + torch.arange(width)
                        slots = req_pool.req_to_token[requests[:, None], pos]
                        batch = SimpleNamespace(batch_size=size, req_pool_indices=requests,
                                                spec_info=None, out_cache_loc=slots.flatten())
                        build = bridge.build if width == 1 else bridge.build_target_verify
                        result = build(batch, pos.flatten() + 7, pos.flatten())
                        info = result.info
                        self.assertEqual(info.q_seq_len.tolist(), [width] * size)
                        self.assertEqual(info.kv_seq_len.tolist(), (starts + width).tolist())
                        self.assertEqual(info.slot_mapping.flatten().tolist(), slots.flatten().tolist())
                        self.assertEqual(result.ids.tolist(), (pos.flatten() + 7).tolist())
                        for row, request in enumerate(requests.tolist()):
                            count = (int(starts[row]) + width + 127) // 128
                            expected = [request * 3 + i for i in range(count)] + [-1] * (128 - count)
                            self.assertEqual(info.block_tables[row].tolist(), expected)
                        addresses = (result.ids.data_ptr(), info.block_tables.data_ptr())
                        self.assertEqual(addresses, saved.setdefault((size, width), addresses))

                    # The framework supplies step-major physical slots for the
                    # suffix; requests must not be misaligned across steps.
                    slots = req_pool.req_to_token[requests[None, :], starts + torch.arange(6)[:, None]]
                    all_slots = req_pool.req_to_token[requests[None, :], starts + torch.arange(7)[:, None]]
                    batch.out_cache_loc = all_slots.T.contiguous().flatten()
                    batch.positions = starts
                    inputs = bridge.draft_round_inputs(
                        batch, starts.int(), torch.zeros(size, 4, dtype=torch.bfloat16),
                        steps=7, short=False, bind_output=True,
                    )
                    self.assertEqual(inputs["draft_output_buffer"].shape, (7, size))
                    self.assertEqual(inputs["input_ids"].data_ptr(), inputs["draft_output_buffer"].data_ptr())
                    self.assertEqual(inputs["token_indices_to_sample"].tolist(), list(range(size)))
                    addresses = []
                    for step, info in enumerate((inputs["first_batch_info"], *inputs["next_batch_infos"])):
                        self.assertEqual(info.num_tokens, size)
                        self.assertEqual(info.index_rope_positions.tolist(), (starts + step).tolist())
                        self.assertEqual(info.q_seq_len.tolist(), [1] * size)
                        self.assertEqual(info.kv_seq_len.tolist(), (starts + step + 1).tolist())
                        self.assertEqual(info.slot_mapping.flatten().tolist(), slots[step].tolist())
                        addresses.append(_resolve_tensor(info.block_tables).data_ptr())
                        for row, request in enumerate(requests.tolist()):
                            count = (int(starts[row]) + step + 128) // 128
                            expected = [request * 3 + i for i in range(count)] + [-1] * (128 - count)
                            self.assertEqual(info.block_tables[row].tolist(), expected)
                    self.assertEqual(len(set(addresses)), 6)
                    self.assertEqual(addresses, saved.setdefault((size, "suffix"), addresses))

    def test_multi_request_admission_checks_every_context(self):
        from sgl_npu_mega.integration.binding import Binding, TargetRoute

        mode = SimpleNamespace(is_decode=lambda: False, is_target_verify=lambda: True)
        for size in (1, 2, 3, 4):
            for steps in range(3, 8):
                batch = SimpleNamespace(forward_mode=mode, batch_size=size,
                                        input_ids=torch.empty(size * (steps + 1)),
                                        out_cache_loc=torch.arange(size * (steps + 1)),
                                        seq_lens_cpu=[127] * size,
                                        sampling_info=SimpleNamespace(is_all_greedy=True),
                                        return_logprob=False)
                bridge = packed.Glm52PackedDecodeBridge(
                    SimpleNamespace(config=SimpleNamespace(num_attention_heads=64))
                )
                binding = Binding(
                    "target", "fused", steps, bridge,
                    constraints=GLM52,
                )
                with patch.object(binding, "hit"):
                    expected = TargetRoute.SHORT
                    self.assertEqual(binding.target_route(batch, generic_ready=True, short_ready=True), expected)
                    batch.seq_lens_cpu[-1] = 2100
                    self.assertEqual(binding.target_route(batch, generic_ready=True, short_ready=True), TargetRoute.GENERIC)
                    batch.seq_lens_cpu[-1] = 16384
                    self.assertEqual(binding.target_route(batch, generic_ready=True, short_ready=True), TargetRoute.HOST)

    def test_suffix_without_seed_topk_does_not_reuse_zeroed_buffer_and_guards_graph(self):
        from sgl_npu_mega.integration.graph_backend import MegaGraphBackend

        req_pool, pool, model = self.fixture()
        model.config.index_share_for_mtp_iteration = True
        model.config.index_topk = 4
        pages = 6
        req_pool.req_to_token = torch.arange(pages * 128).reshape(2, -1)
        key = torch.empty(pages, 128, 1, 656, dtype=torch.float8_e4m3fn)
        index = torch.empty(pages, 128, 1, 128, dtype=key.dtype)
        scale = torch.empty(pages, 128, 1)
        pool.size = pool.index_size = pages * 128
        pool.get_key_buffer = lambda _: key
        pool.get_index_k_buffer = lambda _: index
        pool.get_index_k_scale_buffer = lambda _: scale
        bridge = packed.NextNBridge(model)

        size = 2
        requests = torch.tensor([0, 1])
        starts = torch.tensor([10, 20])
        all_slots = req_pool.req_to_token[requests[None, :], starts + torch.arange(3)[:, None]]
        seeded_batch = SimpleNamespace(
            batch_size=size,
            req_pool_indices=requests,
            positions=starts,
            out_cache_loc=all_slots.T.contiguous().flatten(),
            spec_info=SimpleNamespace(
                dsa_topk_indices=torch.tensor([[3, 4, 5, 6]], dtype=torch.int32),
            ),
        )
        unseeded_batch = SimpleNamespace(
            batch_size=size,
            req_pool_indices=requests,
            positions=starts,
            out_cache_loc=all_slots.T.contiguous().flatten(),
            spec_info=SimpleNamespace(dsa_topk_indices=None),
        )
        invalid_seed_batch = SimpleNamespace(
            batch_size=size,
            req_pool_indices=requests,
            positions=starts,
            out_cache_loc=all_slots.T.contiguous().flatten(),
            spec_info=SimpleNamespace(
                dsa_topk_indices=torch.zeros((2, 2), dtype=torch.int32),
            ),
        )
        hidden = torch.zeros(size, 4, dtype=torch.bfloat16)

        with patch.object(packed, "get_token_to_kv_pool", return_value=pool), patch.object(
            packed, "get_req_to_token_pool", return_value=req_pool
        ):
            seeded = bridge.draft_round_inputs(
                seeded_batch, starts.int(), hidden, steps=3, short=False
            )
            seed_buf = seeded["first_batch_info"].seed_topk_indices
            self.assertIsNotNone(seed_buf)
            self.assertEqual(seed_buf[0, 0, 0].tolist(), [3, 4, 5, 6])
            self.assertEqual(seed_buf[1, 0, 0].tolist(), [-1, -1, -1, -1])
            self.assertEqual(seeded["first_batch_info"].kv_seq_len.tolist(), [10, 20])

            for missing in (unseeded_batch, invalid_seed_batch):
                plain = bridge.draft_round_inputs(
                    missing, starts.int(), hidden, steps=3, short=False
                )
                self.assertIsNone(plain["first_batch_info"].seed_topk_indices)
                self.assertEqual(plain["first_batch_info"].kv_seq_len.tolist(), [11, 21])
                self.assertEqual(seed_buf[0, 0, 0].tolist(), [3, 4, 5, 6])

        backend = object.__new__(MegaGraphBackend)
        backend.npu_binding = SimpleNamespace(bridge=bridge)
        generic_unit = object()
        short_unit = object()
        backend._sessions = {"k": generic_unit}
        backend._short_sessions = {"k": short_unit}
        backend._session_seed_topk = {"k": True}
        self.assertTrue(backend.draft_graph_matches_seed_topk("k", generic_unit, seeded_batch))
        self.assertFalse(backend.draft_graph_matches_seed_topk("k", generic_unit, unseeded_batch))
        self.assertFalse(backend.draft_graph_matches_seed_topk("k", generic_unit, invalid_seed_batch))
        self.assertTrue(backend.draft_graph_matches_seed_topk("k", short_unit, unseeded_batch))

        backend._session_seed_topk["k"] = False
        self.assertFalse(backend.draft_graph_matches_seed_topk("k", generic_unit, seeded_batch))
        self.assertTrue(backend.draft_graph_matches_seed_topk("k", generic_unit, unseeded_batch))

    def test_padded_target_and_suffix_stage_safe_dummy_rows(self):
        from bladert.graph.capture.node import _resolve_tensor

        req_pool, pool, model = self.fixture()
        model.config.num_attention_heads = 64
        model.config.index_share_for_mtp_iteration = True
        pages = 12
        req_pool.req_to_token = torch.arange(pages * 128).reshape(4, -1)
        key = torch.empty(pages, 128, 1, 656, dtype=torch.float8_e4m3fn)
        index = torch.empty(pages, 128, 1, 128, dtype=key.dtype)
        scale = torch.empty(pages, 128, 1)
        pool.size = pool.index_size = pages * 128
        pool.get_key_buffer = lambda _: key
        pool.get_index_k_buffer = lambda _: index
        pool.get_index_k_scale_buffer = lambda _: scale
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
                batch = SimpleNamespace(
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
            padded_batch = SimpleNamespace(
                batch_size=padded_bs,
                req_pool_indices=padded_req_indices,
                positions=padded_positions,
                out_cache_loc=padded_out_cache_loc,
                spec_info=SimpleNamespace(dsa_topk_indices=seed_topk),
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
            wide_batch = SimpleNamespace(
                batch_size=padded_bs,
                req_pool_indices=padded_req_indices,
                positions=padded_positions,
                out_cache_loc=padded_out_cache_loc,
                spec_info=SimpleNamespace(dsa_topk_indices=wide_seed),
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

    def test_model_args_index_share_defaults_false(self):
        from sgl_npu_mega.models.glm52.model_args import ModelArgsGLM5

        self.assertFalse(
            ModelArgsGLM5.from_config(SimpleNamespace()).index_share_for_mtp_iteration
        )
        self.assertTrue(
            ModelArgsGLM5.from_config(
                SimpleNamespace(index_share_for_mtp_iteration=True)
            ).index_share_for_mtp_iteration
        )


if __name__ == "__main__":
    unittest.main()
