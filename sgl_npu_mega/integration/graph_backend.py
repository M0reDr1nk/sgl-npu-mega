"""Native fallback graphs and BlockRT sessions share one NPU runner lifetime."""

import logging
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

logger = logging.getLogger(__name__)


class MegaGraphBackend(NPUCudaGraphBackend):
    uses_capture_batch = True

    def __init__(self, runner, binding):
        super().__init__(runner)
        self.binding = binding
        self.units = {}
        self._sessions = {}

    def capture_one(
        self, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None
    ):
        batch = capture_inputs
        # The NPU graph stays for this shape_key. Replay of the same key can
        # fail the session check (greedy, embeds, proxy, scheduler batch) even
        # when capture passed it. One forward still runs only one of the two.
        if not self._admits_session(batch, capture=True):
            super().capture_one(
                shape_key, forward_fn, capture_inputs, post_warmup_hook
            )
            return
        super().capture_one(
            shape_key,
            self._execute_without_session(forward_fn),
            capture_inputs,
            post_warmup_hook,
        )
        self._capture_session(shape_key, batch, forward_fn)

    def _admits_session(self, batch, *, record=False, proxy=None, capture=False):
        if batch is None:
            return False
        if self.binding.role == "target":
            return bool(
                self.binding.target_supported(
                    batch,
                    getattr(batch, "input_embeds", None),
                    proxy,
                    record=record,
                    capture=capture,
                )
            )
        from sgl_npu_mega.integration.draft import forward_ready

        return forward_ready(batch)

    def _capture_session(self, shape_key, batch, forward_fn):
        """Record one session for this shape.

        The copied batch gets new request-slot tensors. ``block_tables``
        zeroed below belongs to the handoff's own staging buffer.
        """
        role = self._capture_role(batch)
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
            def build_target():
                saved = getattr(self.binding.runtime, "_capture_inputs", None)
                if saved is None:
                    step = build(
                        batch, torch.zeros_like(batch.input_ids), batch.positions
                    )
                    info, ids, positions = step.info, step.ids, step.positions
                    info.block_tables.zero_()
                else:
                    info, ids, positions = saved
                return self.binding.runtime.capture_target_graph(
                    info, ids, positions, None
                )[0]

            unit = self._capture_target_session(forward_fn, build_target)
            if unit is None:
                return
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
            def build_draft():
                runner = self.binding.runtime
                pending = getattr(
                    getattr(runner, "_mtp_graph_runner", None),
                    "_pending_draft",
                    None,
                )
                if pending is not None and hasattr(runner, "build_open_draft_capture"):
                    return runner.build_open_draft_capture()
                return runner.capture_suffix_graph(num_spec_steps=steps, **inputs)

            unit = self._capture_draft_session(forward_fn, build_draft)
            if unit is None:
                return
        self._device_module.synchronize()
        previous = self._sessions.get(shape_key)
        if previous is not None and previous is not unit:
            self._close_unit(previous)
        self.units[role] = unit
        self._sessions[shape_key] = unit
        self.binding.hit("capture_" + role)

    @staticmethod
    def _close_unit(unit):
        runtime = getattr(unit, "runtime", None)
        close = getattr(runtime, "close", None)
        if close is not None:
            close()

    def _capture_draft_session(self, forward_fn, build_draft):
        """Walk the draft run_once, then build that capture.

        The control flow matches ``_capture_target_session``. The two
        functions stay separate so the warning names this role and the
        build callback stays next to its caller.
        """
        try:
            from blockrt.runtime.registry import MegaCapture
            from megakernel.ops.tensor_copy import LowerCopies
        except ImportError:
            return build_draft()
        with MegaCapture("DAGGraph") as capture, LowerCopies():
            forward_fn()
            if capture.rejected or len(capture.segments()) > 1:
                logger.warning(
                    "Ascend MK draft capture kept the native graph: rejected=%s segments=%s",
                    capture.rejected,
                    len(capture.segments()),
                )
                return None
            return build_draft()

    def _capture_target_session(self, forward_fn, build_target):
        """Walk run_once, then build that capture. A split walk keeps no Session.

        Same control flow as ``_capture_draft_session``, with this role's
        warning and build callback.
        """
        try:
            from blockrt.runtime.registry import MegaCapture
            from megakernel.ops.tensor_copy import LowerCopies
        except ImportError:
            return build_target()
        with MegaCapture("DAGGraph") as capture, LowerCopies():
            forward_fn()
            if capture.rejected or len(capture.segments()) > 1:
                logger.warning(
                    "Ascend MK target capture kept the native graph: rejected=%s segments=%s",
                    capture.rejected,
                    len(capture.segments()),
                )
                return None
            return build_target()

    def _capture_role(self, batch):
        if self.binding.role == "target":
            if batch.forward_mode.is_target_verify():
                return "target_verify"
            return "target_decode"
        return "draft_decode"

    def _execute_without_session(self, forward_fn):
        from sgl_npu_mega.models.glm52.execute_only import execute_only

        def run():
            with execute_only():
                return forward_fn()

        return run

    def replay(self, shape_key, static_forward_batch, **kwargs):
        # Draft sessions are selected in execute_draft_graph. replay is the
        # per-step NPU graph, or the target Session for this shape_key.
        if self.binding.role == "target":
            unit = self._sessions.get(shape_key)
            if unit is not None and self._admits_session(
                static_forward_batch,
                record=True,
                proxy=kwargs.get("pp_proxy_tensors"),
            ):
                return self._replay_target(static_forward_batch, unit)
        return super().replay(shape_key, static_forward_batch, **kwargs)

    def _replay_target(self, batch, unit):
        verify = batch.forward_mode.is_target_verify()
        bridge = self.binding.bridge
        with forward_context(get_forward_context(), forward_batch=batch):
            prepare = bridge.build_target_verify if verify else bridge.build
            step = prepare(batch, batch.input_ids, batch.positions)
            info, ids, positions = step.info, step.ids, step.positions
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
        info, ids, positions, hidden = (
            first.info,
            first.ids,
            first.positions,
            first.hidden,
        )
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

    def execute_draft_graph(self, io, shape_key=None):
        unit = None if shape_key is None else self._sessions.get(shape_key)
        if unit is None:
            if shape_key is not None:
                seen = getattr(self, "_missing_draft_shapes", None)
                if seen is None:
                    seen = set()
                    self._missing_draft_shapes = seen
                if shape_key not in seen:
                    seen.add(shape_key)
                    logger.warning(
                        "Ascend MK draft session missing for shape %s; replaying the native graph",
                        shape_key,
                    )
            return None
        inputs = self._draft_inputs(io)
        unit.update(**inputs)
        unit.replay()
        self.binding.hit("replay_draft_decode")
        return unit.outputs.token_ids

    def cleanup(self):
        for unit in self._sessions.values():
            self._close_unit(unit)
        if self.units or self._sessions:
            self._device_module.synchronize()
            self.units.clear()
            self._sessions.clear()
        super().cleanup()
