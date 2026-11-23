import copy

import torch
from sglang.srt.model_executor.forward_batch_info import ForwardMode

from sgl_npu_mega.integration.glm52_packed_handoff import Glm52PackedMTPHandoff


class NextNHandoff(Glm52PackedMTPHandoff):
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
