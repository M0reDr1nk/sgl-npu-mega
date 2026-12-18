"""Target-side GLM-5.2 MegaKernel runtime.

Capture/replay, host-weight hand-over and weight loading for the target
model. MTP-specific runtime classes live in ``glm5_2_mtp_runtime``.
"""

import torch
import torch.distributed as dist

# Imported for its side effect: registers torch.npu used by this module.
import torch_npu  # pylint: disable=unused-import

from bladert.graph.capture import layer_scope
from bladert.graph.compile.scheduling import moe_callback_options

from sgl_npu_mega.integration.graph_registry import (
    dump_dag_nodes_to_file as _dump_dag_nodes_to_file,
    record_graph,
)
from sgl_npu_mega.models.glm52 import glm5_2_dump
from sgl_npu_mega.models.glm52 import glm5_2_state_dict
from sgl_npu_mega.models.glm52 import glm5_2_weights
from sgl_npu_mega.models.glm52.glm5_2_model import Glm52MegaModel
from sgl_npu_mega.models.glm52.model_args import ModelArgsGLM5, ForwardBatchInfo
from sgl_npu_mega.parallel import ParallelTopology

class Glm52MegaKernel:
    """Target-side GLM-5.2 MegaKernel runtime.

    Owns capture/replay, host-weight hand-over and preprocessing for the
    target model, including per-op and semantic tensor dumps.
    """

    W4A8_MXFP = "w4a8_mxfp"
    W8A8_MXFP8 = "w8a8_mxfp8"

    # Storages the host (SGLang) model still owns. Weights are handed over
    # zero-copy, so runtime preprocessing must never free or resize them:
    # the host keeps serving eager prefill and its own NPU graphs from the
    # same addresses. ``build_runtime`` fills this in; an empty set means
    # this runtime allocated every weight itself (smoke-test path).
    _host_owned_storages: frozenset = frozenset()

    def mark_host_owned_storages(self, pointers) -> None:
        """Record the handed-over storage pointers so preprocessing keeps them."""
        self._host_owned_storages = frozenset(pointers)

    @classmethod
    def _configure_routed_expert_quantization(cls, model_args, weights, tp_size: int) -> None:
        configured = model_args.routed_expert_quantization
        if configured not in {"auto", cls.W4A8_MXFP, cls.W8A8_MXFP8}:
            raise ValueError(f"Invalid routed expert quantization: {configured}")

        hidden = model_args.hidden_size
        intermediate = model_args.moe_intermediate_size // tp_size
        per_expert_elements = {
            "w13_weight": 2 * hidden * intermediate,
            "w2_weight": hidden * intermediate,
        }
        actual = set()
        for name, tensor in (weights or {}).items():
            suffix = name.rsplit(".mlp.experts.", 1)[-1]
            if suffix not in per_expert_elements:
                continue
            # ModelSlim can expose packed FP4 storage with an FP8 tensor dtype.
            fp8_bytes = tensor.shape[0] * per_expert_elements[suffix]
            is_fp8 = (
                tensor.dtype == torch.float8_e4m3fn
                and tensor.untyped_storage().nbytes() == fp8_bytes
            )
            actual.add(cls.W8A8_MXFP8 if is_fp8 else cls.W4A8_MXFP)
        if len(actual) > 1 or (configured != "auto" and actual and actual != {configured}):
            raise ValueError(
                f"Routed expert quantization {configured} does not match "
                f"loaded weights {sorted(actual)}"
            )
        if configured == "auto":
            model_args.routed_expert_quantization = next(iter(actual), cls.W4A8_MXFP)

    def __init__(self, model_args: ModelArgsGLM5, weight_dict=None,
                 tp_size: int = 1, tp_rank: int = 0,
                 ep_size: int = 1, ep_rank: int = 0,
                 compute_lm_head: bool = True,
                 enable_static_fusion: bool | None = None, *,
                 share_host_q_a: bool = False):
        """Build a GLM5.2 megakernel model.

        Passing ``weight_dict=None`` enables the fast smoke-test path: the
        model is created on the meta device and its parameters are materialized
        directly on the current NPU without reading or initializing checkpoint
        data.  The tensors intentionally contain unspecified values, so this
        mode validates graph construction and execution, not numerical output.

        Static replay starts with the initial queue. Benchmarks can calibrate
        a Session explicitly after staging valid inputs.
        """
        self.topology = ParallelTopology.from_coords(
            ep_size=ep_size, ep_rank=ep_rank, tp_size=tp_size, tp_rank=tp_rank
        )
        if dist.is_initialized() and (
            dist.get_rank() != self.topology.world_rank
            or dist.get_world_size() != self.topology.world_size
        ):
            raise ValueError(
                "GLM parallel coordinates do not match the distributed world: "
                f"expected rank/size={self.topology.world_rank}/"
                f"{self.topology.world_size}, actual={dist.get_rank()}/"
                f"{dist.get_world_size()}"
            )
        self.compute_lm_head = compute_lm_head
        self.enable_static_fusion = enable_static_fusion
        self._share_host_q_a = share_host_q_a
        model_args.ep_size = ep_size
        self._configure_routed_expert_quantization(model_args, weight_dict, tp_size)
        self.outs = None
        self.last_hidden_states = None
        self.device_id = torch.npu.current_device()
        self.q_lora_rank = int(model_args.q_lora_rank)
        self._last_graph = None
        self._runtime_weights_prepared = False
        self._last_forward_batch_info = None
        with torch.device("meta"):
            self.model = Glm52MegaModel(
                model_args,
                tp_size=tp_size, tp_rank=tp_rank,
                ep_size=ep_size, ep_rank=ep_rank,
            )
        device = torch.npu.current_stream().device
        if weight_dict is None:
            # to_empty() allocates the final parameter storage in-place.  It
            # avoids checkpoint I/O, CPU staging tensors, NPU copies, and the
            # full-tensor writes incurred by torch.ones/torch.zeros.
            self.model.to_empty(device=device)
        else:
            with torch.device(device):
                self.load_weights(weight_dict)
        # ``load_state_dict(assign=True)`` replaces the meta Parameter objects;
        # keep live handles so dump filtering can recognize graph weight inputs.
        self.param_dict = dict(self.model.named_parameters())


    def _prepare_runtime_weights(self) -> None:
        """Finalize weight layouts and shared scratch storage before capture."""
        if self._runtime_weights_prepared:
            return

        # The dump index is rebuilt after layout. Let later layers reuse
        # allocations released when an earlier layer replaces its parameters.
        self.param_dict = {}
        for layer in self.model.model.layers:
            # Host-owned storages stay allocated: the SGLang model serves
            # eager prefill from the same KV-B weight. Only a KV-B tensor
            # this runtime built itself may be released here.
            layer.self_attn.preprocess_weights(self._host_owned_storages)

        torch.npu.empty_cache()
        self.param_dict = dict(self.model.named_parameters())
        self._runtime_weights_prepared = True

    _dump_dag_nodes_to_file = staticmethod(_dump_dag_nodes_to_file)

    def _record_target(self, cap, forward_batch_info, input_ids, positions,
                       intermediate_tensors, inputs_embeds):
        hidden_states = self.model.model(
            forward_batch_info,
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
        )
        cap.retain_output(hidden_states)
        with layer_scope("lm_head"):
            self.outs = (
                self.model.lm_head(hidden_states)
                if self.compute_lm_head else hidden_states
            )
        cap.retain_output(self.outs)
        self.last_hidden_states = hidden_states

    def capture_target_graph(
        self,
        forward_batch_info: ForwardBatchInfo,
        input_ids: torch.Tensor,
        positions,
        intermediate_tensors,
        inputs_embeds=None,
    ):
        """Capture the target graph and return its graph units and cache key."""
        from bladert.graph.compile.graph_unit import capture_units
        from sgl_npu_mega.integration.policy import open_native_capture

        self._prepare_runtime_weights()

        def record(cap):
            # The run_once walk may already have filled this capture.
            # Earlier Blade 0.3.1 wheels lack has_nodes(). An empty capture is [[]].
            has_nodes = getattr(cap, "has_nodes", None)
            already_recorded = (
                has_nodes() if has_nodes is not None else any(cap.node_groups())
            )
            if already_recorded:
                return
            self._record_target(
                cap, forward_batch_info, input_ids, positions,
                intermediate_tensors, inputs_embeds,
            )

        def build(cap):
            has_routed_tiles = any(
                node.op_name.startswith("tiled_grouped_matmul") for node in cap.nodes
            )
            num_experts = (
                getattr(self.model.model_args, "n_routed_experts", 0)
                if has_routed_tiles and self.topology.ep_size == 1 else 0
            )
            callback_options = moe_callback_options(num_experts)
            graph = cap.build(device_id=self.device_id,
                              enable_static_fusion=self.enable_static_fusion,
                              **callback_options)
            fused_names = graph.op_names
            dump_nodes = fused_names if fused_names else cap.nodes
            record_graph(
                dump_nodes,
                model_label="TARGET",
                graph_id=graph.graph_id,
                tp_rank=self.model.tp_rank,
                device_id=self.device_id,
                shape={
                    "input_ids": list(input_ids.shape),
                    "num_tokens": int(getattr(
                        forward_batch_info, "num_tokens", input_ids.numel()
                    ) or input_ids.numel()),
                },
            )
            if self.topology.world_rank == 0:
                print("\n===== TARGET DAG NODES (post-fusion) =====", flush=True)
                for op_id, item in enumerate(dump_nodes):
                    op_name = item if isinstance(item, str) else item.op_name
                    print(f"opId={op_id:<4} op={op_name:<40}", flush=True)
                print("===== END TARGET DAG NODES =====\n", flush=True)
                self._dump_dag_nodes_to_file(
                    dump_nodes, model_label="TARGET",
                    filename="dag_nodes_target.txt",
                    tp_rank=self.model.tp_rank,
                    graph_id=graph.graph_id,
                )
            self._last_graph = graph
            if getattr(cap, "_release_intermediate_storage", False):
                for layer in self.model.model.layers:
                    layer.clear_alignment_state()
                self.model.model.norm._last_add_rms_norm_rstd = None
            return graph

        from sgl_npu_mega.models.glm52.model_args import bind_captured_update

        return capture_units(
            record, build, outputs=lambda: (self.outs, self.last_hidden_states),
            # Use GraphUnit's once-per-session static calibration on real inputs.
            capture_cls=open_native_capture,
            update=bind_captured_update(
                forward_batch_info, input_ids, positions,
            ),
        )

    def build_graph_for(self, forward_batch_info: ForwardBatchInfo, input_ids,
                        positions, intermediate_tensors=None, inputs_embeds=None):
        """Capture one shape and return its ``list[GraphUnit]``.

        The caller owns the units: there is no shape→graph table here. SGLang
        serving keeps its Sessions in ``MegaGraphBackend._sessions``; offline
        callers replay a returned unit with :meth:`replay_unit`.
        """
        from bladert.graph.compile.graph_unit import GraphUnit, noop_update

        self._last_forward_batch_info = forward_batch_info
        captured = self.capture_target_graph(forward_batch_info, input_ids, positions,
                                  intermediate_tensors, inputs_embeds)
        if isinstance(captured, list):
            units = captured
        else:
            units = [GraphUnit(
                replay=captured.run,
                outputs=(self.outs, self.last_hidden_states),
                update=noop_update,
                runtime=captured,
            )]
        torch.npu.synchronize()
        return units

    def replay_unit(self, unit, forward_batch_info: ForwardBatchInfo, input_ids,
                    positions):
        """Update and replay one captured unit, then return the logits.

        Offline counterpart of ``MegaGraphBackend._replay_target``: same
        ``update`` → ``replay`` order, no cache lookup.
        """
        self._last_forward_batch_info = forward_batch_info
        unit.update(forward_batch_info, input_ids, positions)
        self._last_graph = unit.runtime
        outputs = unit.outputs
        if outputs is None:
            raise RuntimeError(
                "The captured MegaKernel graph has no logits/hidden outputs."
            )
        self.outs, self.last_hidden_states = outputs
        unit.replay()
        return self.outs

    def dump_layer_outputs(
        self, dump_dir: str, *, dump_mode=None, layers=None, name_regex=None
    ) -> None:
        """Dump Native-compatible anchors or captured graph op tensors.

        ``MK_DUMP_MODE=semantic`` (the default) writes per-layer tensors at
        SGLang's semantic boundaries, plus the target model's final-normalized
        hidden states and LM-head output. ``ops`` writes graph-node
        inputs/outputs, and ``both`` writes both sets.

        Call AFTER :meth:`replay_unit` so the captured tensors have been
        filled with real results by ``graph.run()``.  Each tensor is saved
        as a ``.npy`` file under ``dump_dir`` named::

            # outputs (multi-output ops only use the _output{j} suffix)
            {stage}_{op_name}_{idx}_output{j}.npy
            {stage}_{op_name}_{idx}_input{j}.npy     # inputs

        where ``stage`` is the region label stamped on the OpNode
        (``layer0``/``layer1``/... for decoder layers, ``embed`` /
        ``final_norm`` / ``lm_head`` for the non-layer stages), ``idx`` is the
        1-based occurrence of ``op_name`` within that region, and ``j`` is the
        input/output index.  Every captured region thus gets a
        meaningful, unambiguous prefix — there is no catch-all "``layer-1``".

        For single-output ops the output file omits the ``_output0`` suffix
        (back-compat with existing tooling); inputs always carry ``_input{j}``.
        Intermediate tensors that are both an op's output and a downstream op's
        input will be dumped twice — once under each op — which is intentional
        for per-op debugging.

        The token-embedding op (``gather_v2``) uses an ``embed_`` prefix and
        the same input/output suffix convention::

            embed_{op_name}_{idx}_input{j}.npy   # weight / token ids
            embed_{op_name}_{idx}_output{j}.npy  # embedding vectors

        Args:
            dump_dir: Output directory (created if missing).
        """
        glm5_2_dump.dump_layer_outputs(
            self,
            dump_dir,
            dump_mode=dump_mode,
            layers=layers,
            name_regex=name_regex,
        )


    def load_weights(self, weights_dict) -> None:
        """Load and normalize GLM-5.2 checkpoint weights into the native model."""
        weights_dict = dict(weights_dict)

        # SGLang's ModelSlim post-load path exposes MXFP8 linear weights as
        # transposed [in, out] views and renames the checkpoint scale to
        # weight_scale_inv.  Remember the corresponding weight keys before
        # normalizing the scale names below.  Usually adapt_weight can infer
        # the transpose from shape, but TP8 q_b is square [2048, 2048], so
        # shape alone cannot distinguish [in, out] from [out, in].
        sglang_postprocessed_weight_keys = {
            key[: -len("weight_scale_inv")] + "weight"
            for key in weights_dict
            if key.endswith("weight_scale_inv")
        }

        def fix_q_b(key, source_weight, meta_t):
            return glm5_2_state_dict.fix_q_b_square_orientation(
                key, source_weight, meta_t, sglang_postprocessed_weight_keys
            )

        glm5_2_state_dict.install_state_dict(
            self.model,
            weights_dict,
            glm5_2_weights.prepare_qkv_a_weights(
                self.model, weights_dict, share_host=self._share_host_q_a,
            ),
            style="target",
            q_b_hook=fix_q_b,
        )
