"""CPU contracts for the GLM packed handoff and greedy candidate ownership."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sgl_npu_mega.integration import draft
from sgl_npu_mega.integration import glm52_packed_handoff as packed
from sgl_npu_mega.integration import policy as plugin


class TestGlm52Handoff(unittest.TestCase):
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
            start_layer=0,
            layer_num=2,
            index_head_dim=128,
            kv_cache_dim=656,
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

    def test_cross_page_and_reuse(self):
        req_pool, pool, model = self.fixture()
        table = req_pool.req_to_token
        key, index, scale = (
            pool.get_key_buffer(0),
            pool.get_index_k_buffer(0),
            pool.get_index_k_scale_buffer(0),
        )
        bridge = packed.Glm52PackedDecodeHandoff(model)
        with (
            patch.object(packed, "get_token_to_kv_pool", return_value=pool),
            patch.object(packed, "get_req_to_token_pool", return_value=req_pool),
        ):
            addresses = {}
            for start in (126, 1, 128):
                for rows in (1, 8):
                    positions = torch.arange(start, start + rows)
                    batch = SimpleNamespace(
                        batch_size=1,
                        req_pool_indices=torch.tensor([0]),
                        spec_info=None,
                        out_cache_loc=table[0, positions],
                    )
                    build = bridge.build if rows == 1 else bridge.build_target_verify
                    info, ids, pos = build(batch, positions, positions)
                    self.assertEqual(info.kv_seq_len.tolist(), [start + rows])
                    self.assertEqual(info.q_seq_len.tolist(), [rows])
                    self.assertEqual(
                        info.slot_mapping.flatten().tolist(),
                        table[0, positions].tolist(),
                    )
                    pages = [3] if start + rows <= 128 else [3, 5]
                    self.assertEqual(
                        info.block_tables.tolist(), [pages + [-1] * (128 - len(pages))]
                    )
                    self.assertEqual(
                        info.index_k_buffer[1].data_ptr(), index.data_ptr()
                    )
                    self.assertEqual(
                        info.index_k_scale_buffer[1].data_ptr(), scale.data_ptr()
                    )
                    self.assertIs(info.k_cache[0], key)
                    address = (
                        ids.data_ptr(),
                        pos.data_ptr(),
                        info.block_tables.data_ptr(),
                    )
                    self.assertEqual(address, addresses.setdefault(rows, address))

    def test_extend_and_suffix_physical_metadata(self):
        from sgl_npu_mega.integration import packed as nextn

        req_pool, pool, model = self.fixture()
        table = req_pool.req_to_token
        bridge = nextn.NextNHandoff(model)
        with (
            patch.object(packed, "get_token_to_kv_pool", return_value=pool),
            patch.object(packed, "get_req_to_token_pool", return_value=req_pool),
            patch.object(nextn, "get_req_to_token_pool", return_value=req_pool),
        ):
            addresses = None
            for start in (123, 127, 128):
                pos = torch.arange(start, start + 8)
                hidden = torch.arange(32).reshape(8, 4).bfloat16()
                batch = SimpleNamespace(
                    batch_size=1,
                    req_pool_indices=torch.tensor([0]),
                    positions=pos,
                    input_ids=pos + 7,
                    forward_mode=nextn.ForwardMode.DRAFT_EXTEND_V2,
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
                    self.assertEqual(info.block_tables.shape, (1, 128))
                    self.assertEqual(
                        info.index_k_buffer[-1].data_ptr(),
                        pool.get_index_k_buffer(0).data_ptr(),
                    )

                for accepted in range(1, 9):
                    first, select, later = bridge.fused(
                        batch, torch.tensor([accepted - 1]), 7
                    )
                    self.assertEqual(select.item(), accepted - 1)
                    check(first[1], pos)
                    for step, info in enumerate(later):
                        check(info, torch.tensor([start + accepted + step]))
                    current = [
                        info.kv_seq_len.data_ptr() for info in (first[1], *later)
                    ]
                    self.assertEqual(len(set(current)), 7)
                    self.assertEqual(current, addresses or current)
                    addresses = current
                first, later = bridge.suffix(
                    batch,
                    batch.input_ids[:1],
                    pos[:1],
                    hidden[:1],
                    batch.out_cache_loc[:6, None],
                )
                for step, info in enumerate((first[1], *later)):
                    check(info, pos[step : step + 1])

    def test_replay_output_has_one_consumer(self):
        for accepted in (1, 3, 8):
            req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=3))
            batch = SimpleNamespace(reqs=[req])
            positions = torch.arange(124, 132)
            tokens = torch.arange(7).reshape(1, 7)
            hidden = torch.ones(1, 4)
            binding = SimpleNamespace(
                mode="fused_extend",
                steps=7,
                hit=lambda route: None,
                bridge=SimpleNamespace(
                    model=SimpleNamespace(config=SimpleNamespace(hidden_size=4))
                ),
                fused=lambda *_: SimpleNamespace(
                    token_ids=tokens, first_hidden_states=hidden
                ),
            )
            seed = SimpleNamespace()
            draft.publish(
                binding,
                batch,
                SimpleNamespace(positions=positions),
                torch.tensor([accepted - 1]),
                seed,
            )
            tokens.zero_()
            hidden.zero_()
            self.assertEqual(seed.hidden_states.tolist(), [[1] * 4])
            next_batch = SimpleNamespace(positions=torch.tensor([124 + accepted]))
            with patch.object(
                draft,
                "candidate_present",
                side_effect=lambda present, valid: present and valid,
            ):
                chain = draft.draft_chain(
                    binding,
                    SimpleNamespace(
                        batch=batch, forward_batch=next_batch, hot_token_id=None
                    ),
                )
                self.assertEqual(chain.tolist(), [list(range(7))])
                self.assertIsNone(
                    draft.draft_chain(
                        binding,
                        SimpleNamespace(
                            batch=batch, forward_batch=next_batch, hot_token_id=None
                        ),
                    )
                )

    def test_sampling_admission(self):
        sampling = SimpleNamespace(is_all_greedy=True)
        batch = SimpleNamespace(sampling_info=sampling, return_logprob=False)
        self.assertTrue(plugin.greedy(batch))
        for field, value in (
            ("grammars", [object()]),
            ("logit_bias", torch.zeros(1)),
            ("return_sampling_masks", [True]),
        ):
            with patch.object(sampling, field, value, create=True):
                self.assertFalse(plugin.greedy(batch))
        batch.return_logprob = True
        self.assertFalse(plugin.greedy(batch))


if __name__ == "__main__":
    unittest.main()
