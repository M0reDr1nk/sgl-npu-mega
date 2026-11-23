"""Native fallback graphs and BlockRT sessions share one NPU runner lifetime."""

from copy import copy

import torch
from sglang.kernels.plugin_kernels.npu.spec import DraftLoopIO
from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
    NPUCudaGraphBackend,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_context import (
    ForwardContext,
    forward_context,
    get_forward_context,
)


class MegaGraphBackend(NPUCudaGraphBackend):
    uses_capture_batch = True

    def __init__(self, runner, binding):
        super().__init__(runner)
        self.binding = binding
        self.units = {}

    def capture_one(
        self, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None
    ):
        # Parent warmup and its NPU-graph recording must not build a Session.
        # The MK session, if this shape is covered, is captured once afterwards.
        super().capture_one(
            shape_key,
            self._execute_without_session(forward_fn),
            capture_inputs,
            post_warmup_hook,
        )
        batch = capture_inputs
        if not self._mk_capture_batch(batch):
            return
        role = self._capture_role(batch)
        if role in self.units:
            return
        batch = copy(batch)
        batch.req_pool_indices = torch.zeros_like(batch.req_pool_indices)
        batch.positions = torch.arange(
            batch.positions.numel(), device=batch.positions.device
        )
        batch.out_cache_loc = torch.zeros_like(batch.out_cache_loc)
        if self.binding.role == "target":
            verify = batch.forward_mode.is_target_verify()
            build = (
                self.binding.bridge.build_target_verify
                if verify
                else self.binding.bridge.build
            )
            info, ids, positions = build(
                batch, torch.zeros_like(batch.input_ids), batch.positions
            )
            info.block_tables.zero_()
            (unit,) = self.binding.runtime.capture_target_graph(
                info, ids, positions, None
            )
        else:
            seed = batch.spec_info
            steps = self.binding.steps - 1
            io = DraftLoopIO(
                batch,
                torch.zeros_like(seed.topk_index.reshape(-1)),
                batch.positions,
                torch.zeros_like(seed.hidden_states),
                batch.out_cache_loc[:steps].reshape(steps, 1),
            )
            attention = self._decode_runner.draft_attn_backend.attn_backends[0]
            with forward_context(
                ForwardContext(attn_backend=attention), forward_batch=batch
            ):
                inputs = self._draft_inputs(io)
            for info in (inputs["first_batch_info"], *inputs["next_batch_infos"]):
                info.block_tables.zero_()
            unit = self.binding.runtime.capture_suffix_graph(
                num_spec_steps=steps, **inputs
            )
        self._device_module.synchronize()
        self.units[role] = unit
        self._graphs[shape_key] = unit
        self._outputs[shape_key] = unit.outputs
        self.binding.hit("capture_" + role)

    def _capture_role(self, batch):
        if self.binding.role == "target":
            if batch.forward_mode.is_target_verify():
                return "target_verify"
            return "target_decode"
        return "draft_decode"

    def _mk_capture_batch(self, batch):
        if batch is None or batch.batch_size != 1:
            return False
        if self.binding.role == "target":
            verify = batch.forward_mode.is_target_verify()
            if not (verify or batch.forward_mode.is_decode()):
                return False
            width = self.binding.steps + 1 if verify else 1
            return batch.positions.numel() == width
        if batch.positions.numel() != 1:
            return False
        seed = getattr(batch, "spec_info", None)
        return (
            seed is not None
            and seed.hidden_states is not None
            and seed.hidden_states.shape[0] == 1
        )

    def _execute_without_session(self, forward_fn):
        from sgl_npu_mega.models.glm52.execute_only import execute_only

        def run():
            with execute_only():
                return forward_fn()

        return run

    def replay(self, shape_key, static_forward_batch, **kwargs):
        unit = self._graphs.get(shape_key)
        if unit is None or unit is self.units.get("draft_decode") or not hasattr(
            unit, "update"
        ):
            return super().replay(shape_key, static_forward_batch, **kwargs)
        if "target_decode" not in self.units and "target_verify" not in self.units:
            return super().replay(shape_key, static_forward_batch, **kwargs)
        if unit not in self.units.values():
            return super().replay(shape_key, static_forward_batch, **kwargs)
        return self._replay_target(static_forward_batch, unit)

    def try_target_graph(self, batch, proxy):
        if not (
            batch.forward_mode.is_target_verify() or batch.forward_mode.is_decode()
        ):
            return None
        verify = batch.forward_mode.is_target_verify()
        role = "target_verify" if verify else "target_decode"
        if not self.binding.target_supported(
            batch, batch.input_embeds, proxy, covered=role in self.units
        ):
            return None
        return self._replay_target(batch, self.units[role])

    def _replay_target(self, batch, unit):
        verify = batch.forward_mode.is_target_verify()
        bridge = self.binding.bridge
        with forward_context(get_forward_context(), forward_batch=batch):
            prepare = bridge.build_target_verify if verify else bridge.build
            info, ids, positions = prepare(batch, batch.input_ids, batch.positions)
            unit.update(info, ids, positions)
            unit.replay()
            logits, hidden = unit.outputs
            role = "target_verify" if verify else "target_decode"
            self.binding.hit("replay_" + role)
            return LogitsProcessorOutput(
                next_token_logits=logits.clone(),
                hidden_states=hidden.clone() if verify else None,
            )

    def _draft_inputs(self, io):
        first, later = self.binding.bridge.suffix(
            io.forward_batch,
            io.input_ids,
            io.positions,
            io.previous_hidden_states,
            io.per_step_out_cache_loc,
        )
        _, info, ids, positions, hidden = first
        if not hasattr(self, "_selected_row"):
            self._selected_row = torch.zeros(1, dtype=torch.int64, device=ids.device)
        return dict(
            first_batch_info=info,
            input_ids=ids,
            positions=positions,
            target_hidden_states=hidden,
            token_indices_to_sample=self._selected_row,
            next_batch_infos=later,
        )

    def has_draft_graph(self):
        return "draft_decode" in self.units

    def execute_draft_graph(self, io):
        inputs = self._draft_inputs(io)
        unit = self.units["draft_decode"]
        unit.update(**inputs)
        unit.replay()
        self.binding.hit("replay_draft_decode")
        return unit.outputs.token_ids

    def cleanup(self):
        if self.units:
            self._device_module.synchronize()
            self.units.clear()
        super().cleanup()
