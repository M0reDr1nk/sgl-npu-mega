import copy

import torch
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.forward_context import get_req_to_token_pool

from sgl_npu_mega.integration.glm52_packed_handoff import Glm52PackedMTPHandoff


class NextNHandoff(Glm52PackedMTPHandoff):
    @staticmethod
    def phase_name(batch):
        if batch.forward_mode == ForwardMode.DRAFT_EXTEND_V2:
            return "mtp_draft_extend"
        return Glm52PackedMTPHandoff.phase_name(batch)

    def _one(self, batch, ids, positions, hidden, slots, key, first):
        row = copy.copy(batch)
        row.forward_mode = ForwardMode.DECODE
        row.seq_lens = row.positions = positions
        row.input_ids, row.out_cache_loc = ids, slots
        return self.build(
            row,
            ids,
            positions,
            hidden,
            None,
            buffer_phase=key,
            buffer_model_inputs=first,
        )

    def suffix(self, batch, ids, positions, hidden, slots):
        if (
            ids.shape != (1,)
            or positions.shape != (1,)
            or hidden.shape != (1, self.model.config.hidden_size)
        ):
            raise ValueError(
                "Invalid suffix seed; expected D-local [1] token/position and [1,H] hidden"
            )
        if slots.ndim != 2 or slots.shape[1] != 1 or len(slots) < 1:
            raise ValueError("Expected one D-local physical slot per forward")
        rows = [
            self._one(
                batch,
                ids,
                positions + step,
                hidden,
                slot,
                f"suffix_{len(slots)}_{step}",
                step == 0,
            )
            for step, slot in enumerate(slots)
        ]
        return rows[0], tuple(row[1] for row in rows[1:])

    def fused(self, batch, select, steps):
        width = steps + 1
        hidden = batch.spec_info.hidden_states
        if (
            batch.forward_mode != ForwardMode.DRAFT_EXTEND_V2
            or batch.batch_size != 1
            or batch.input_ids.shape != (width,)
            or hidden.shape != (width, self.model.config.hidden_size)
            or select.shape != (1,)
        ):
            raise ValueError("Invalid padded NextN extend")
        first = self.build(
            batch,
            batch.input_ids,
            batch.positions,
            hidden,
            None,
            buffer_phase=f"extend_{steps}_0",
        )
        if not hasattr(self, "select"):
            self.select = torch.empty_like(select, dtype=torch.int64)
        self.select.copy_(select)
        start = batch.positions.index_select(0, self.select) + 1
        offsets = torch.arange(steps - 1, device=start.device) + start
        slots = get_req_to_token_pool().req_to_token[
            batch.req_pool_indices.long(), offsets.long()
        ]
        later = tuple(
            self._one(
                batch,
                batch.input_ids[:1],
                offsets[step : step + 1],
                hidden[:1],
                slots[step : step + 1],
                f"extend_{steps}_{step + 1}",
                False,
            )[1]
            for step in range(steps - 1)
        )
        return first, self.select, later
