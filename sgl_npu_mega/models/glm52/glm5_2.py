from dataclasses import dataclass

import torch
import torch.nn as nn
import torch_npu
from blockrt.runtime.tracer import DAGCapture

from sgl_npu_mega.models.glm52.glm5_2_model import Embedding, Glm52MegaModel
from sgl_npu_mega.models.glm52.model_args import ModelArgsGLM5, ForwardBatchInfo
from blockrt.runtime.model_cache import compute_graph_cache_key, ModelCache
from sgl_npu_mega.models.glm52.glm5_2_mtp import (
    Glm52MTPDraftOutput,
    Glm52MTPModel,
    Glm52MTPProposer,
    Glm52FusedMTPProposer,
)
from sgl_npu_mega.models.glm52.glm5_2_mtp_graph import Glm52MTPGraphRunner
from blockrt.runtime.registry import _reset_layer_id, _set_layer_id

def _tensor_to_numpy(t: torch.Tensor):
    """Copy a device tensor to host as a numpy array, casting non-numpy dtypes
    (bfloat16 / float8) to float32 so ``.npy`` save always succeeds.

    NPU tensors in an internal format (e.g. FRACTAL_NZ) cannot be copied to
    host directly — ``.detach().cpu()`` raises ``copy_`` not-supported.  Such
    tensors are first ``npu_format_cast`` back to ``ACL_FORMAT_ND`` (2) so the
    host copy sees a plain dense layout.
    """
    import numpy as np
    t = t.detach()
    # NPU internal-format tensors (FRACTAL_NZ etc.) must be cast to ND before
    # the host copy; otherwise torch_npu raises "copy_ do not support internal
    # format".  Guard with try/except: non-NPU or already-ND tensors are a
    # no-op for npu_format_cast, but some shapes/dtypes still reject the cast.
    if t.is_npu:
        try:
            t = torch.ops.npu.npu_format_cast(t, 2)  # ACL_FORMAT_ND = 2
        except Exception:
            pass
    t = t.cpu()
    if t.dtype in (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e8m0fnu):
        t = t.to(torch.float32)
    return t.numpy()

class Glm52MegaKernel:
    BF16 = "bf16"
    W4A8_MXFP = "w4a8_mxfp"
    W8A8_MXFP8 = "w8a8_mxfp8"

    @classmethod
    def _infer_mxfp_weight_scheme(
        cls,
        key: str,
        weight: torch.Tensor,
        scale: torch.Tensor | None,
        logical_k: int,
        logical_n: int,
    ) -> str:
        """Infer W4/W8 without changing an older weight representation.

        Supported W4 inputs include the old MegaKernel-native 4-D packed
        tensor, serialized 2-D packed tensors, and the newer SGLang logical
        [K, N] view over packed storage. W8 may be [N, K] or SGLang's [K, N]
        transpose view. Physical storage size remains authoritative because
        a logical W4 view and a real W8 tensor can have the same visible shape.
        """

        if logical_k <= 0 or logical_n <= 0:
            raise RuntimeError(
                f"Invalid logical geometry for {key}: "
                f"K={logical_k}, N={logical_n}."
            )
        if logical_k % 64 or logical_n % 16:
            raise RuntimeError(
                "MegaKernel MXFP MLP dimensions must be aligned to K=64 "
                f"and N=16: key={key}, K={logical_k}, N={logical_n}."
            )
        logical_elements = int(logical_k) * int(logical_n)
        packed_w4_bytes = logical_elements // 2
        mxfp8_bytes = logical_elements
        storage_bytes = int(weight.untyped_storage().nbytes())
        source_shape = tuple(weight.shape)

        w8_shapes = {
            (logical_n, logical_k),
            (logical_k, logical_n),
        }

        if weight.dtype in {torch.float16, torch.bfloat16, torch.float32}:
            expected_bytes = logical_elements * int(weight.element_size())
            if (
                scale is None
                and storage_bytes == expected_bytes
                and source_shape in w8_shapes
            ):
                return cls.BF16
            raise RuntimeError(
                "Floating-point MLP weight does not match a BF16-compatible "
                f"projection: key={key}, source_shape={source_shape}, "
                f"source_dtype={weight.dtype}, "
                f"source_storage_bytes={storage_bytes}, "
                f"expected_storage_bytes={expected_bytes}, "
                f"has_weight_scale={scale is not None}."
            )

        if scale is None:
            scale_key = f"{key[:-len('.weight')]}.weight_scale"
            raise RuntimeError(
                "MX quantized MLP weight has no matching scale: "
                f"weight={key}, expected={scale_key} or {scale_key}_inv."
            )
        w4_shapes = {
            # Original MegaKernel/SGLang handoff: physical packed storage is
            # already in the exact block layout declared by W4A8Linear.
            (logical_k // 64, logical_n // 16, 16, 32),
            # Serialized/raw packed matrices, including a transpose view.
            (logical_n, logical_k // 2),
            (logical_k // 2, logical_n),
            # Newer torch_npu revisions may expose full logical metadata while
            # retaining packed FP4 physical storage.
            (logical_k, logical_n),
        }

        if not (
            scale.dtype == torch.uint8
            and int(scale.untyped_storage().nbytes())
            == logical_elements // 32
            and tuple(scale.shape)
            in {
                (logical_n, logical_k // 32),
                (logical_k // 32, logical_n),
                (logical_n, logical_k // 64, 2),
                (logical_k // 64, logical_n, 2),
            }
        ):
            raise RuntimeError(
                "MXFP weight scale does not match its logical projection: "
                f"weight={key}, scale_shape={tuple(scale.shape)}, "
                f"scale_dtype={scale.dtype}, "
                f"scale_storage_bytes={scale.untyped_storage().nbytes()}, "
                f"logical_k={logical_k}, logical_n={logical_n}, "
                f"expected_scale_bytes={logical_elements // 32}."
            )

        is_w8 = (
            storage_bytes == mxfp8_bytes
            and source_shape in w8_shapes
            and weight.dtype == torch.float8_e4m3fn
        )
        w4_container_dtypes = {
            torch.uint8,
            torch.int8,
            torch.float8_e4m3fn,
        }
        packed_fp4_dtype = getattr(torch, "float4_e2m1fn_x2", None)
        if packed_fp4_dtype is not None:
            w4_container_dtypes.add(packed_fp4_dtype)

        is_w4 = (
            storage_bytes == packed_w4_bytes
            and source_shape in w4_shapes
            and weight.dtype in w4_container_dtypes
        )

        if is_w8:
            return cls.W8A8_MXFP8

        if is_w4:
            return cls.W4A8_MXFP

        raise RuntimeError(
            "Cannot infer the MegaKernel MLP quantization scheme from the "
            "SGLang rank-local tensor: "
            f"key={key}, source_shape={source_shape}, "
            f"source_dtype={weight.dtype}, "
            f"source_stride={tuple(weight.stride())}, "
            f"source_storage_bytes={storage_bytes}, "
            f"logical_k={logical_k}, logical_n={logical_n}, "
            f"expected_w4_bytes={packed_w4_bytes}, "
            f"expected_w8_bytes={mxfp8_bytes}."
        )

    @classmethod
    def _configure_mlp_quantization_plan(
        cls,
        model_args: ModelArgsGLM5,
        weight_dict: dict[str, torch.Tensor],
        tp_size: int,
    ) -> None:
        """Build a per-module W4/W8 plan before meta model construction."""

        tp_size = int(tp_size)
        hidden_size = int(model_args.hidden_size)
        dense_size = int(model_args.intermediate_size) // tp_size
        shared_size = int(model_args.moe_intermediate_size) // tp_size
        first_moe_layer = int(model_args.first_k_dense_replace)
        num_layers = int(model_args.num_hidden_layers)
        plan: dict[str, str] = {}

        for layer_id in range(num_layers):
            if layer_id < first_moe_layer:
                module_prefix = f"model.layers.{layer_id}.mlp"
                local_intermediate = dense_size
            else:
                module_prefix = (
                    f"model.layers.{layer_id}.mlp.shared_experts"
                )
                local_intermediate = shared_size

            gate_key = f"{module_prefix}.gate_up_proj.weight"
            down_key = f"{module_prefix}.down_proj.weight"
            if gate_key not in weight_dict or down_key not in weight_dict:
                missing = [
                    key
                    for key in (gate_key, down_key)
                    if key not in weight_dict
                ]
                raise RuntimeError(
                    "Cannot build the mixed MLP quantization plan because "
                    f"SGLang did not hand off {missing}."
                )

            gate_scheme = cls._infer_mxfp_weight_scheme(
                gate_key,
                weight_dict[gate_key],
                weight_dict.get(
                    f"{module_prefix}.gate_up_proj.weight_scale",
                    weight_dict.get(
                        f"{module_prefix}.gate_up_proj.weight_scale_inv"
                    ),
                ),
                logical_k=hidden_size,
                logical_n=2 * local_intermediate,
            )
            down_scheme = cls._infer_mxfp_weight_scheme(
                down_key,
                weight_dict[down_key],
                weight_dict.get(
                    f"{module_prefix}.down_proj.weight_scale",
                    weight_dict.get(
                        f"{module_prefix}.down_proj.weight_scale_inv"
                    ),
                ),
                logical_k=local_intermediate,
                logical_n=hidden_size,
            )
            if gate_scheme != down_scheme:
                raise RuntimeError(
                    "Mixed quantization inside one MLP module is not "
                    "supported: "
                    f"module={module_prefix}, gate_up={gate_scheme}, "
                    f"down={down_scheme}."
                )

            plan[module_prefix] = gate_scheme

        model_args.mlp_quantization_plan = plan
        counts = {
            scheme: sum(value == scheme for value in plan.values())
            for scheme in (cls.BF16, cls.W4A8_MXFP, cls.W8A8_MXFP8)
        }
        print(
            "[Glm52MegaKernel] inferred rank-local MLP quantization plan: "
            f"BF16={counts[cls.BF16]}, "
            f"W4A8_MXFP={counts[cls.W4A8_MXFP]}, "
            f"W8A8_MXFP8={counts[cls.W8A8_MXFP8]}",
            flush=True,
        )

    def __init__(self, model_args: ModelArgsGLM5, weight_dict=None, tp_size: int = 1, tp_rank: int = 0):
        """Build a GLM5.2 megakernel model.

        Passing ``weight_dict=None`` enables the fast smoke-test path: the
        model is created on the meta device and its parameters are materialized
        directly on the current NPU without reading or initializing checkpoint
        data.  The tensors intentionally contain unspecified values, so this
        mode validates graph construction and execution, not numerical output.
        """
        self.weight_dict = weight_dict
        self.outs = None
        self.last_hidden_states = None
        self.device_id = torch.npu.current_device()
        self.model_cache = ModelCache()
        # ModelCache owns all target graphs.  Keep the graph-bound logits and
        # final hidden tensor together under the same cache key so decode and
        # TARGET_VERIFY never need a second hidden-state graph/cache.
        self._graph_outputs = {}
        self.q_lora_rank = int(model_args.q_lora_rank)
        self._last_graph = None
        self._runtime_weights_prepared = False
        self._last_forward_batch_info = None
        if weight_dict is not None:
            self._configure_mlp_quantization_plan(
                model_args,
                weight_dict,
                tp_size,
            )
        with torch.device("meta"):
            self.model = Glm52MegaModel(model_args, weight_dict, tp_size=tp_size, tp_rank=tp_rank)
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

        finalize_modules = []
        for layer in self.model.model.layers:
            layer.self_attn.preprocess_weights()
            # preprocess_weights replaces the original KV-B parameter with
            # derived runtime tensors. Return its now-unused cached allocation
            # after each layer so a full 78-layer conversion does not retain
            # every released block until the end of this loop.
            torch.npu.empty_cache()
            experts = getattr(getattr(layer, "mlp", None), "experts", None)
            finalize = getattr(experts, "finalize_routing", None)
            if finalize is not None:
                finalize_modules.append(finalize)

        if finalize_modules:
            device = torch.npu.current_stream().device
            self._moe_finalize_workspace = torch.empty(
                64 * 1024 * 1024,
                dtype=torch.bfloat16,
                device=device,
            )
            for finalize in finalize_modules:
                finalize.user_ws = self._moe_finalize_workspace

        torch.npu.empty_cache()
        self.param_dict = dict(self.model.named_parameters())
        self._runtime_weights_prepared = True

    def __capture(self, forward_batch_info:ForwardBatchInfo, input_ids:torch.Tensor, positions, intermediate_tensors, inputs_embeds = None):
        # Finalize derived attention weights and bind every MoE layer to one
        # shared routing workspace before capture.  Without this call each
        # MoeFinalizeRouting lazily allocates its own 128 MiB workspace while
        # tracing, which adds roughly 9.75 GiB for a 78-layer model.
        self._prepare_runtime_weights()
        with DAGCapture() as cap:
            hidden_states = self.model.model(
                forward_batch_info,
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
            )
            # TARGET_VERIFY feeds this tensor into SGLang's eager MTP path.
            # It is also consumed by lm_head below, so mark it as a public graph
            # output before that consumption would release its eager storage.
            cap.retain_output(hidden_states)
            _lm_token = _set_layer_id("lm_head")
            try:
                self.outs = self.model.lm_head(hidden_states)
            finally:
                _reset_layer_id(_lm_token)
            # Retain the final-normalized target hidden tensor produced by this
            # same graph.  SGLang consumes it only for TARGET_VERIFY/MTP.
            self.last_hidden_states = hidden_states
        #print(f"{cap._nodes=}")
        num_experts = getattr(self.model.model_args, 'n_routed_experts', 0)
        skip_steps = 2 if num_experts else 0  # up_gate → swiglu → down_proj: skip 2 on inactive
        graph = cap.build(device_id=self.device_id,
                          callback="libskip_inactive_callback.so",
                          num_experts=num_experts,
                          skip_steps=skip_steps,
                          enable_static_fusion=True)
        self._last_graph = graph
        return graph

    def forward(self, forward_batch_info:ForwardBatchInfo, input_ids, positions, intermediate_tensors, inputs_embeds=None):
        self._last_forward_batch_info = forward_batch_info
        graph_cache_key = compute_graph_cache_key(forward_batch_info, input_ids)
        key_hash = getattr(graph_cache_key, "hash", None)
        graph_output_key = (
            int(key_hash()) if callable(key_hash) else hash(graph_cache_key)
        )
        graph = self.model_cache.get_graph(graph_cache_key)
        if graph is None:
            print("[forward]rebuild graph", flush = True)
            graph = self.__capture(forward_batch_info, input_ids, positions, intermediate_tensors, inputs_embeds)
            self.model_cache.insert_graph(graph_cache_key, graph)
            self._graph_outputs[graph_output_key] = (
                self.outs,
                self.last_hidden_states,
            )
            torch.npu.synchronize()
            print("[forward]cached graph", flush=True)
        else:
            pass
            #print("[forward]use exist graph", flush=True)
        # dump_layer_outputs() must inspect the graph that executed for this
        # invocation.  __capture() alone cannot maintain this invariant when
        # ModelCache returns an older graph for a different shape/cache key.
        self._last_graph = graph
        outputs = self._graph_outputs.get(graph_output_key)
        if outputs is None:
            raise RuntimeError(
                "MegaKernel graph cache has no matching logits/hidden outputs: "
                f"key={graph_output_key}."
            )
        self.outs, self.last_hidden_states = outputs
        # run内部直接获取并使用当前stream
        graph.run()
        return self.outs

    def dump_layer_outputs(self, dump_dir: str) -> None:
        """Dump Native-compatible anchors or captured graph op tensors.

        ``MK_DUMP_MODE=semantic`` (the default) writes only the per-layer
        tensors recorded at the same mathematical boundaries as SGLang's
        TensorDumper. ``ops`` writes graph-node inputs/outputs, and ``both``
        writes both sets.

        Call AFTER :meth:`forward` so the captured tensors have been
        filled with real results by ``graph.run()``.  Each tensor is saved
        as a ``.npy`` file under ``dump_dir`` named::

            {stage}_{op_name}_{idx}_output{j}.npy   # outputs (multi-output ops only use _output{j} suffix)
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
        import os
        import numpy as np
        import re
        if self._last_graph is None:
            raise RuntimeError("forward() must be called before dump_layer_outputs().")
        capture_stats = getattr(self._last_graph, "_capture_memory_stats", {})
        if not capture_stats.get("tensor_dump_enabled", False):
            raise RuntimeError(
                "Cannot dump MegaKernel graph intermediates because this graph "
                "was built by an ascendmk_rt library without tensor-dump "
                "support. Clean-rebuild with `./build.sh -c -t Dump`, verify "
                "`python3 -c \"import ascendmk_rt; print(ascendmk_rt.__file__, "
                "ascendmk_rt.TENSOR_DUMP_ENABLED)\"`, and restart serving."
            )
        torch.npu.synchronize()
        os.makedirs(dump_dir, exist_ok=True)

        def parse_ranges(value: str) -> set[int]:
            result = set()
            for item in value.split(","):
                item = item.strip()
                if not item:
                    continue
                if "-" in item:
                    start, end = item.split("-", 1)
                    result.update(range(int(start), int(end) + 1))
                else:
                    result.add(int(item))
            return result

        dump_mode = os.getenv("MK_DUMP_MODE", "semantic").strip().lower()
        if dump_mode not in {"semantic", "ops", "both"}:
            raise ValueError(
                "MK_DUMP_MODE must be one of semantic, ops, both; "
                f"got {dump_mode!r}"
            )
        layer_filter_value = os.getenv("MK_DUMP_LAYERS", "").strip()
        selected_layers = (
            parse_ranges(layer_filter_value) if layer_filter_value else None
        )
        name_filter_value = os.getenv("MK_DUMP_NAME_REGEX", "").strip()
        name_filter = re.compile(name_filter_value) if name_filter_value else None
        dump_inputs = os.getenv("MK_DUMP_INPUTS", "1").strip().lower() not in {
            "0", "false", "no", "off",
        }
        dump_weights = os.getenv("MK_DUMP_WEIGHTS", "0").strip().lower() in {
            "1", "true", "yes", "on",
        }
        parameter_storage = {
            (int(t.data_ptr()), int(t.numel())) for t in self.param_dict.values()
        }

        def selected(stage: str, op_name: str) -> bool:
            if selected_layers is not None and stage.startswith("layer"):
                try:
                    if int(stage[5:]) not in selected_layers:
                        return False
                except ValueError:
                    return False
            return name_filter is None or name_filter.search(op_name) is not None

        if dump_mode in {"semantic", "both"}:
            for layer in self.model.model.layers:
                stage = f"layer{layer.layer_idx}"
                for name, tensor in layer._semantic_dump_tensors.items():
                    if selected(stage, name):
                        self._safe_save(
                            os.path.join(dump_dir, f"{stage}_{name}.npy"),
                            tensor,
                        )
            info = self._last_forward_batch_info
            if info is not None:
                slots = info.slot_mapping.reshape(-1).to(torch.long)
                for layer_idx, cache in enumerate(info.k_cache):
                    stage = f"layer{layer_idx}"
                    name = "attention_packed_kv_cache_written"
                    if not selected(stage, name):
                        continue
                    # Preserve the packed 656-byte ABI exactly.  Dumping FP8
                    # numerically would discard the embedded BF16 RoPE and
                    # FP32 scale payloads in the same storage row.
                    cache_bytes = cache.view(torch.uint8).reshape(-1, 656)
                    written_rows = cache_bytes.index_select(0, slots)
                    self._safe_save(
                        os.path.join(dump_dir, f"{stage}_{name}.npy"),
                        written_rows,
                    )
                    # Sparse attention also consumes prefix/history rows that
                    # are not part of slot_mapping.  Gather the exact rows
                    # selected by top-k through the page table so the cache
                    # state itself can be compared across runtimes.
                    block_tables = info.block_tables
                    topk = self.model.model.layers[
                        layer_idx
                    ]._semantic_dump_tensors.get(
                        "attention_topk_indices"
                    )
                    if (
                        topk is not None
                        and block_tables is not None
                        and block_tables.shape[0] == 1
                    ):
                        logical = topk.reshape(-1).to(torch.long)
                        logical = logical[logical >= 0]
                        block_size = int(cache.shape[1])
                        logical_blocks = torch.div(
                            logical, block_size, rounding_mode="floor"
                        )
                        physical_blocks = block_tables[0].index_select(
                            0, logical_blocks
                        )
                        physical_slots = (
                            physical_blocks.to(torch.long) * block_size
                            + torch.remainder(logical, block_size)
                        )
                        consumed_rows = cache_bytes.index_select(
                            0, physical_slots
                        )
                        consumed_name = "attention_packed_kv_cache_consumed"
                        if selected(stage, consumed_name):
                            self._safe_save(
                                os.path.join(
                                    dump_dir, f"{stage}_{consumed_name}.npy"
                                ),
                                consumed_rows,
                            )
            if dump_mode == "semantic":
                return

        def is_parameter(t: torch.Tensor) -> bool:
            return (int(t.data_ptr()), int(t.numel())) in parameter_storage

        op_counts: dict[tuple[str, str], int] = {}
        for node in self._last_graph.nodes:
            if node.layer_id == "":  # untagged node — should never happen
                raise RuntimeError(
                    f"Op '{node.op_name}' captured without a stage label; "
                    "tag its region with _set_layer_id()"
                )
            key = (node.layer_id, node.op_name)
            op_counts[key] = op_counts.get(key, 0) + 1
            idx = op_counts[key]
            if not selected(node.layer_id, node.op_name):
                continue
            if node.layer_id == "embed":  # token-embedding lookup
                self._dump_embedding(
                    node,
                    idx,
                    dump_dir,
                    dump_inputs=dump_inputs,
                    dump_weights=dump_weights,
                    is_parameter=is_parameter,
                )
                continue
            for j, t in enumerate(node.outputs):
                suffix = f"_output{j}" if len(node.outputs) > 1 else ""
                fname = f"{node.layer_id}_{node.op_name}_{idx}{suffix}.npy"
                self._safe_save(os.path.join(dump_dir, fname), t)
            if dump_inputs:
                for j, t in enumerate(node.inputs):
                    if not dump_weights and is_parameter(t):
                        continue
                    fname = f"{node.layer_id}_{node.op_name}_{idx}_input{j}.npy"
                    self._safe_save(os.path.join(dump_dir, fname), t)

    @staticmethod
    def _safe_save(path: str, t: torch.Tensor) -> None:
        """Save a tensor to ``path`` as ``.npy``, never raising.

        Dump is best-effort: a single tensor that cannot be copied to host
        (e.g. an NPU internal-format tensor that rejects format_cast, or a
        quantized dtype with no host representation) must not abort the
        entire per-op dump.  Failures are logged to stderr and skipped.
        """
        import numpy as np
        try:
            np.save(path, _tensor_to_numpy(t))
        except Exception as e:
            import sys
            print(
                f"[dump] skipped {path}: {type(e).__name__}: {e}",
                file=sys.stderr, flush=True,
            )

    def _dump_embedding(
        self,
        node,
        idx: int,
        dump_dir: str,
        *,
        dump_inputs: bool = True,
        dump_weights: bool = False,
        is_parameter=None,
    ) -> None:
        """Dump the token-embedding op's input and output tensors.

        The embedding op is ``gather_v2(weight, indices)`` where ``indices``
        are the raw token ids and ``weight`` the embedding table.  Both its
        output (embedding vectors) and inputs (weight + token ids) are saved
        so the embedding stage is fully covered by the per-op dump.
        """
        import os
        if is_parameter is None:
            is_parameter = lambda _tensor: False
        for j, t in enumerate(node.outputs):
            suffix = f"_output{j}" if len(node.outputs) > 1 else ""
            fname = f"embed_{node.op_name}_{idx}{suffix}.npy"
            self._safe_save(os.path.join(dump_dir, fname), t)
        if dump_inputs:
            for j, t in enumerate(node.inputs):
                if not dump_weights and is_parameter(t):
                    continue
                fname = f"embed_{node.op_name}_{idx}_input{j}.npy"
                self._safe_save(os.path.join(dump_dir, fname), t)

    @staticmethod
    def _infer_split_dim(source, first_meta, second_meta):
        if source.ndim != first_meta.ndim or source.ndim != second_meta.ndim:
            return None

        candidates = []
        for dim in range(source.ndim):
            if source.shape[dim] != first_meta.shape[dim] + second_meta.shape[dim]:
                continue
            if all(
                source.shape[other]
                == first_meta.shape[other]
                == second_meta.shape[other]
                for other in range(source.ndim)
                if other != dim
            ):
                candidates.append(dim)
        return candidates[0] if len(candidates) == 1 else None

    def _expand_sglang_fused_qkv_a_weights(self, weights_dict, target_sd):
        marker = ".fused_qkv_a_proj_with_mqa."
        fused_keys = [key for key in list(weights_dict) if marker in key]
        print(
            f"[MegaKernel][unfuse-qkv-a] found {len(fused_keys)} fused state tensors",
            flush=True,
        )

        for fused_key in fused_keys:
            weight = weights_dict[fused_key]
            prefix, suffix = fused_key.split(marker, 1)
            q_key = f"{prefix}.q_a_proj.{suffix}"
            kv_key = f"{prefix}.kv_a_proj_with_mqa.{suffix}"
            if q_key not in target_sd and kv_key not in target_sd:
                continue
            if q_key not in target_sd or kv_key not in target_sd:
                raise RuntimeError(
                    f"Incomplete q_a/kv_a target pair for {fused_key}"
                )

            q_meta = target_sd[q_key]
            kv_meta = target_sd[kv_key]
            q_size = int(q_meta.shape[0])
            kv_size = int(kv_meta.shape[0])
            fused_size = q_size + kv_size

            if suffix == "weight":
                if weight.ndim != 2:
                    raise RuntimeError(
                        "SGLang fused q_a/kv_a projection weight must be "
                        f"2-D: key={fused_key}, shape={tuple(weight.shape)}"
                    )

                if int(weight.shape[-1]) == fused_size:
                    qkv_a_proj_weight = weight
                elif int(weight.shape[0]) == fused_size:
                    qkv_a_proj_weight = weight.transpose(0, 1)
                else:
                    raise RuntimeError(
                        "Unable to identify fused q_a/kv_a weight layout: "
                        f"key={fused_key}, source_shape={tuple(weight.shape)}, "
                        f"q_size={q_size}, kv_size={kv_size}"
                    )

                # The post-ModelSlim fused tensor is commonly a transposed
                # view.  A narrow of its kv tail retains a non-zero storage
                # offset even after the following transpose appears
                # contiguous.  npu_format_cast cannot consume that view, so
                # materialize each split into independent storage first.
                q_weight = qkv_a_proj_weight.narrow(
                    -1, 0, q_size
                ).clone()
                kv_weight = qkv_a_proj_weight.narrow(
                    -1, q_size, kv_size
                ).clone()
                weights_dict[q_key] = self._prepare_mxfp8_linear_weight(
                    q_weight, q_meta, q_key
                )
                weights_dict[kv_key] = self._prepare_mxfp8_linear_weight(
                    kv_weight, kv_meta, kv_key
                )
                continue

            if suffix != "weight_scale":
                continue

            if weight.ndim == 2 and int(weight.shape[0]) == fused_size:
                q_scale = weight.narrow(0, 0, q_size).clone()
                kv_scale = weight.narrow(0, q_size, kv_size).clone()
            elif (
                weight.ndim == 3
                and int(weight.shape[-1]) == 2
                and int(weight.shape[-2]) == fused_size
            ):
                q_scale = weight.narrow(
                    -2, 0, q_size
                ).transpose(-3, -2).clone()
                kv_scale = weight.narrow(
                    -2, q_size, kv_size
                ).transpose(-3, -2).clone()
            elif (
                weight.ndim == 3
                and int(weight.shape[-1]) == 2
                and int(weight.shape[0]) == fused_size
            ):
                q_scale = weight.narrow(0, 0, q_size).clone()
                kv_scale = weight.narrow(0, q_size, kv_size).clone()
            else:
                raise RuntimeError(
                    "Unable to identify fused q_a/kv_a scale layout: "
                    f"key={fused_key}, source_shape={tuple(weight.shape)}, "
                    f"q_shape={tuple(q_meta.shape)}, "
                    f"kv_shape={tuple(kv_meta.shape)}"
                )

            weights_dict[q_key] = q_scale
            weights_dict[kv_key] = kv_scale

    @staticmethod
    def _prepare_mxfp8_linear_weight(weight, meta_t, key):
        """Match a logical [K, N] split to MxFp8Linear's ND [N, K].

        Keep the result in ND format. ``MxFp8Linear.forward`` owns the one
        and only ND -> FRACTAL_NZ conversion. Converting here as well makes
        forward reinterpret an already-NZ tensor with ND strides and corrupts
        the Q-A/KV-A projection weights.
        """
        if tuple(weight.shape) == tuple(meta_t.shape):
            target_weight = weight
        elif (
            weight.ndim == 2
            and tuple(weight.transpose(0, 1).shape) == tuple(meta_t.shape)
        ):
            # Compatibility with older MegaKernel revisions whose state_dict
            # still declares Linear-style [N, K] parameters. New MLA-Prolog
            # modules should take the first branch and retain [K, N].
            target_weight = weight.transpose(0, 1).contiguous()
        else:
            raise RuntimeError(
                "MLA-Prolog split does not match the MegaKernel target: "
                f"key={key}, split_shape={tuple(weight.shape)}, "
                f"target_shape={tuple(meta_t.shape)}"
            )

        if target_weight.device.type == "npu":
            if torch_npu.get_npu_format(target_weight) == 29:
                # Do not call contiguous() on framework-owned internal-format
                # storage: even an apparently contiguous logical view may be
                # materialized by torch_npu.
                return target_weight
            # Normalize other NPU views to a dense logical matrix.
            target_weight = torch_npu.npu_format_cast(target_weight, 2)
        return target_weight.contiguous()

    @staticmethod
    def _to_dense_target_layout(weight, meta_t):
        if tuple(weight.shape) == tuple(meta_t.shape):
            return weight

        if not (
            weight.ndim >= 2
            and meta_t.ndim == weight.ndim + 2
            and tuple(meta_t.shape[-2:]) == (16, 32)
            and tuple(weight.shape[:-2]) == tuple(meta_t.shape[:-4])
        ):
            raise RuntimeError(
                "Cannot adapt dense tensor layout: "
                f"source_shape={tuple(weight.shape)}, "
                f"source_dtype={weight.dtype}, "
                f"source_numel={weight.numel()}, "
                f"target_shape={tuple(meta_t.shape)}, "
                f"target_dtype={meta_t.dtype}, "
                f"target_numel={meta_t.numel()}"
            )

        batch_shape = tuple(weight.shape[:-2])
        batch_ndim = len(batch_shape)
        outer_0 = int(meta_t.shape[-4])
        outer_1 = int(meta_t.shape[-3])

        # ModelSlim may expose a post-processed W4 tensor as logical [K, N]
        # while its storage remains FP4x2 packed. Rebind that storage to the
        # explicit physical MegaKernel shape without copying it. A real W8
        # tensor has twice the physical storage and is rejected here; its
        # module must have been constructed as MxFp8Linear by the plan above.
        processed_fp4_shape = (
            *batch_shape,
            outer_0 * 64,
            outer_1 * 16,
        )
        if tuple(weight.shape) == processed_fp4_shape:
            required_bytes = int(meta_t.numel()) * int(meta_t.element_size())
            source_storage = weight.untyped_storage()
            source_bytes = int(source_storage.nbytes())
            storage_offset = int(weight.storage_offset())
            if (
                meta_t.dtype != torch.uint8
                or storage_offset != 0
                or source_bytes != required_bytes
            ):
                raise RuntimeError(
                    "The logical [K, N] source is not a zero-copy packed-FP4 "
                    "storage match for the MegaKernel target: "
                    f"source_shape={tuple(weight.shape)}, "
                    f"source_dtype={weight.dtype}, "
                    f"source_stride={tuple(weight.stride())}, "
                    f"source_storage_offset={storage_offset}, "
                    f"source_storage_bytes={source_bytes}, "
                    f"target_shape={tuple(meta_t.shape)}, "
                    f"target_dtype={meta_t.dtype}, "
                    f"required_target_bytes={required_bytes}."
                )

            packed = torch.empty(
                (0,), dtype=meta_t.dtype, device=weight.device
            )
            packed.set_(
                source_storage,
                0,
                tuple(meta_t.shape),
                tuple(meta_t.stride()),
            )
            if packed.untyped_storage().data_ptr() != source_storage.data_ptr():
                raise RuntimeError(
                    "Creating the MegaKernel packed-FP4 view unexpectedly "
                    "changed the source storage pointer."
                )
            return packed

        if weight.numel() != meta_t.numel():
            raise RuntimeError(
                "Cannot adapt dense tensor layout without copying or "
                "requantizing: "
                f"source_shape={tuple(weight.shape)}, "
                f"source_dtype={weight.dtype}, "
                f"source_numel={weight.numel()}, "
                f"source_storage_bytes={weight.untyped_storage().nbytes()}, "
                f"target_shape={tuple(meta_t.shape)}, "
                f"target_dtype={meta_t.dtype}, "
                f"target_numel={meta_t.numel()}"
            )

        def supported_logical_shape(matrix_shape):
            return matrix_shape in (
                (outer_1 * 16, outer_0 * 32),
                (outer_1 * 32, outer_0 * 16),
                (outer_0 * 16, outer_1 * 32),
            )

        source_matrix_shape = tuple(weight.shape[-2:])
        restored = weight.transpose(-2, -1)

        if supported_logical_shape(tuple(restored.shape[-2:])):
            # ModelSlim performs format_cast before exposing a transposed view.
            # Undo the view and retain the already-retiled storage.
            return restored.reshape(meta_t.shape)

        if source_matrix_shape == (outer_1 * 16, outer_0 * 32):
            return (
                weight.reshape(*batch_shape, outer_1, 16, outer_0, 32)
                .permute(
                    *range(batch_ndim),
                    batch_ndim + 2,
                    batch_ndim,
                    batch_ndim + 1,
                    batch_ndim + 3,
                )
                .contiguous()
            )

        if source_matrix_shape == (outer_1 * 32, outer_0 * 16):
            return (
                weight.reshape(*batch_shape, outer_1, 32, outer_0, 16)
                .permute(
                    *range(batch_ndim),
                    batch_ndim + 2,
                    batch_ndim,
                    batch_ndim + 3,
                    batch_ndim + 1,
                )
                .contiguous()
            )

        if source_matrix_shape == (outer_0 * 16, outer_1 * 32):
            return (
                weight.reshape(*batch_shape, outer_0, 16, outer_1, 32)
                .permute(
                    *range(batch_ndim),
                    batch_ndim,
                    batch_ndim + 2,
                    batch_ndim + 1,
                    batch_ndim + 3,
                )
                .contiguous()
            )

        raise RuntimeError(
            "Cannot adapt dense tensor layout: "
            f"source_shape={tuple(weight.shape)}, "
            f"target_shape={tuple(meta_t.shape)}"
        )

    @staticmethod
    def _adapt_scale_layout(weight, meta_t):
        """Normalize raw and ModelSlim-transposed MX block scales."""
        if tuple(weight.shape) == tuple(meta_t.shape):
            return weight
        if weight.numel() != meta_t.numel():
            return weight

        if weight.ndim >= 3 and int(weight.shape[-1]) == 2:
            output_major = weight.transpose(-3, -2)
            if tuple(output_major.shape) == tuple(meta_t.shape):
                return output_major

            if (
                meta_t.ndim == output_major.ndim - 1
                and tuple(output_major.shape[:-2])
                == tuple(meta_t.shape[:-1])
                and int(output_major.shape[-2])
                * int(output_major.shape[-1])
                == int(meta_t.shape[-1])
            ):
                return output_major.reshape(meta_t.shape)

            if (
                meta_t.ndim == weight.ndim - 1
                and tuple(weight.shape[:-2]) == tuple(meta_t.shape[:-1])
                and int(weight.shape[-2]) * int(weight.shape[-1])
                == int(meta_t.shape[-1])
            ):
                return weight.reshape(meta_t.shape)

        if (
            meta_t.ndim == weight.ndim + 1
            and int(meta_t.shape[-1]) == 2
            and tuple(weight.shape[:-1]) == tuple(meta_t.shape[:-2])
            and int(weight.shape[-1])
            == int(meta_t.shape[-2]) * int(meta_t.shape[-1])
        ):
            return weight.reshape(meta_t.shape)

        if (
            weight.ndim == 2
            and meta_t.ndim == 3
            and int(meta_t.shape[-1]) == 2
        ):
            output_major = weight.transpose(0, 1)
            if (
                int(output_major.shape[0]) == int(meta_t.shape[0])
                and int(output_major.shape[1])
                == int(meta_t.shape[1]) * int(meta_t.shape[2])
            ):
                return output_major.reshape(meta_t.shape)

        return weight

    @staticmethod
    def _adapt_dtype(weight, meta_t):
        if weight.dtype == meta_t.dtype:
            return weight

        float_dtypes = {torch.float16, torch.bfloat16, torch.float32}
        if weight.dtype in float_dtypes and meta_t.dtype in float_dtypes:
            return weight.to(dtype=meta_t.dtype)

        byte_dtypes = {torch.int8, torch.uint8}
        for dtype_name in (
            "float8_e4m3fn",
            "float8_e8m0fnu",
            "float4_e2m1fn_x2",
        ):
            dtype = getattr(torch, dtype_name, None)
            if dtype is not None:
                byte_dtypes.add(dtype)

        if (
            weight.dtype in byte_dtypes
            and meta_t.dtype in byte_dtypes
            and weight.element_size() == meta_t.element_size()
        ):
            try:
                return weight.view(meta_t.dtype)
            except (RuntimeError, TypeError):
                if {weight.dtype, meta_t.dtype} <= {torch.int8, torch.uint8}:
                    return weight.to(dtype=meta_t.dtype)
                # Never numerically cast FP4/FP8 payload bytes. Leave the
                # mismatch visible if this torch_npu build cannot reinterpret
                # the dtype without changing the encoded values.
                return weight

        return weight

    @classmethod
    def _adapt_weight(cls, key, weight, meta_t):
        adapted = weight

        if tuple(adapted.shape) != tuple(meta_t.shape):
            if (
                adapted.ndim == 2
                and tuple(adapted.transpose(0, 1).shape)
                == tuple(meta_t.shape)
            ):
                adapted = adapted.transpose(0, 1)
            elif (
                ".mlp." in key
                and adapted.ndim >= 2
                and meta_t.ndim == adapted.ndim + 2
                and tuple(meta_t.shape[-2:]) == (16, 32)
                and tuple(adapted.shape[:-2])
                == tuple(meta_t.shape[:-4])
            ):
                adapted = cls._to_dense_target_layout(adapted, meta_t)
            elif key.endswith((".weight_scale", "_weight_scale")):
                adapted = cls._adapt_scale_layout(adapted, meta_t)

        if tuple(adapted.shape) == tuple(meta_t.shape):
            adapted = cls._adapt_dtype(adapted, meta_t)
        return adapted

    def load_weights(self, weights_dict) -> None:
        weights_dict = dict(weights_dict)
        target_sd = self.model.state_dict()

        # SGLang's ModelSlim post-load path exposes MXFP8 linear weights as
        # transposed [in, out] views and renames the checkpoint scale to
        # weight_scale_inv.  Remember the corresponding weight keys before
        # normalizing the scale names below.  Usually _adapt_weight can infer
        # the transpose from shape, but TP8 q_b is square [2048, 2048], so
        # shape alone cannot distinguish [in, out] from [out, in].
        sglang_postprocessed_weight_keys = {
            key[: -len("weight_scale_inv")] + "weight"
            for key in weights_dict
            if key.endswith("weight_scale_inv")
        }

        for key in list(weights_dict):
            if key.endswith("weight_scale_inv"):
                mapped = key[:-len("_inv")]
                if mapped not in weights_dict:
                    weights_dict[mapped] = weights_dict.pop(key)

        self._expand_sglang_fused_qkv_a_weights(weights_dict, target_sd)

        new_sd = {}
        missing = []
        shape_mismatch = []
        dtype_mismatch = []

        for key, meta_t in target_sd.items():
            if key not in weights_dict:
                missing.append((key, tuple(meta_t.shape), meta_t.dtype))
                continue

            source_weight = weights_dict[key]
            is_transposed_view = (
                source_weight.ndim == 2
                and source_weight.stride(0) == 1
                and source_weight.stride(1) == source_weight.shape[0]
            )
            if (
                (key in sglang_postprocessed_weight_keys or is_transposed_view)
                and key.endswith(".self_attn.q_b_proj.weight")
                and source_weight.ndim == 2
                and source_weight.shape[0] == source_weight.shape[1]
                and tuple(source_weight.shape) == tuple(meta_t.shape)
            ):
                source_weight = source_weight.transpose(0, 1)
                print(
                    f"[q_b TP square fix] restored SGLang [in,out] to "
                    f"[out,in]: key={key} shape={tuple(source_weight.shape)}",
                    flush=True,
                )

            weight = self._adapt_weight(key, source_weight, meta_t)
            if tuple(meta_t.shape) != tuple(weight.shape):
                shape_mismatch.append(
                    (key, tuple(meta_t.shape), tuple(weight.shape))
                )
                continue
            if meta_t.dtype != weight.dtype:
                dtype_mismatch.append((key, meta_t.dtype, weight.dtype))
                continue

            new_sd[key] = weight

        if missing or shape_mismatch or dtype_mismatch:
            for key, shape, dtype in missing:
                print(
                    f"[Weight Missing] {key} target shape is {shape}, "
                    f"target dtype is {dtype}",
                    flush=True,
                )
            for key, expected, actual in shape_mismatch:
                print(
                    f"[Weight Shape Mismatch] {key} target shape is "
                    f"{expected}, but get {actual}",
                    flush=True,
                )
            for key, expected, actual in dtype_mismatch:
                print(
                    f"[Weight dtype Mismatch] {key} target dtype is "
                    f"{expected}, but get {actual}",
                    flush=True,
                )
            raise RuntimeError(
                "SGLang ModelSlim-processed weights are not compatible with "
                "Glm52MegaModel after adaptation: "
                f"missing={len(missing)}, "
                f"shape_mismatch={len(shape_mismatch)}, "
                f"dtype_mismatch={len(dtype_mismatch)}"
            )

        # assign=True后不做数据拷贝和buffer申请
        self.model.load_state_dict(new_sd, strict=True, assign=True)

    def clear_graph_cache(self) -> None:
        self.model_cache.clear()
        self._graph_outputs.clear()
        self.outs = None
        self.last_hidden_states = None


class _Glm52MTPRuntimeModel(nn.Module):
    """Only the modules needed by the SGLang NextN worker."""

    def __init__(
        self,
        model_args: ModelArgsGLM5,
        tp_size: int,
        tp_rank: int,
    ) -> None:
        super().__init__()
        # Keep the embedding lookup inside the MegaKernel MTP DAG.  SGLang
        # passes the target-shared embedding Parameter through the MTP weight
        # dictionary; load_state_dict(assign=True) below binds this module to
        # that exact storage instead of allocating a second table.
        self.embed_tokens = Embedding(
            model_args.vocab_size,
            model_args.hidden_size,
            1,
            0,
        )
        self.mtp_model = Glm52MTPModel(
            model_args,
            tp_size=tp_size,
            tp_rank=tp_rank,
        )


class _Glm52SGLangMTPProposer(Glm52MTPProposer):
    """One-step proposer that leaves logits and sampling to SGLang.

    The upstream proposer used by ``test_mtp.py`` owns an autoregressive loop,
    executes the MTP vocabulary head and samples with argmax.  SGLang already
    performs that loop and must preserve its logits processor and sampler, so
    this adapter stops after the selected recurrent hidden states.  It keeps
    the upstream call signature so ``Glm52MTPGraphRunner`` can be reused
    without changing the reorganized MTP modules.
    """

    # forward_mtp_sequence supplies one row per request at every recurrent
    # step. Rows are already in batch order and decode positions are strictly
    # positive, so the generic gather and position-zero masking are redundant.
    identity_recurrent_sampling = True
    skip_position_zero_mask = True

    def forward(
        self,
        first_batch_info: ForwardBatchInfo,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        token_indices_to_sample: torch.Tensor,
        num_spec_steps: int,
        *,
        next_batch_infos=None,
        draft_token_ids_tensor: torch.Tensor | None = None,
        later_sample_indices: torch.Tensor | None = None,
        position_zero: torch.Tensor | None = None,
        return_step_logits: bool = False,
    ) -> Glm52MTPDraftOutput:
        if num_spec_steps > 1:
            # The fused SGLang path is restricted to a linear top-k=1 chain,
            # so its recurrent sampling is exactly the native proposer's
            # argmax loop.  Keep the one-step phase adapter below for the
            # ordinary path where SGLang owns logits processing.
            return super().forward(
                first_batch_info=first_batch_info,
                input_ids=input_ids,
                positions=positions,
                target_hidden_states=target_hidden_states,
                token_indices_to_sample=token_indices_to_sample,
                num_spec_steps=num_spec_steps,
                next_batch_infos=next_batch_infos,
                draft_token_ids_tensor=draft_token_ids_tensor,
                later_sample_indices=later_sample_indices,
                position_zero=position_zero,
                return_step_logits=return_step_logits,
            )
        if num_spec_steps != 1:
            raise ValueError(f"num_spec_steps must be positive, got {num_spec_steps}.")
        if return_step_logits:
            raise ValueError("SGLang owns MTP logits processing.")
        if draft_token_ids_tensor is None:
            raise ValueError("draft_token_ids_tensor must be preallocated.")
        if draft_token_ids_tensor.shape != (
            num_spec_steps,
            token_indices_to_sample.numel(),
        ):
            raise ValueError(
                "Invalid draft token buffer shape: "
                f"got={tuple(draft_token_ids_tensor.shape)}, expected="
                f"{(num_spec_steps, token_indices_to_sample.numel())}."
            )

        token_hidden = self.token_embedder(input_ids)
        _, recurrent_hidden_states, _ = self.mtp_model(
            first_batch_info,
            positions,
            token_hidden,
            target_hidden_states,
            position_zero=position_zero,
            spec_step_idx=0,
            prev_topk_indices=None,
            force_reuse_topk=False,
        )
        selected_hidden_states = self._select_rows(
            recurrent_hidden_states,
            token_indices_to_sample,
        )
        _, selected_positions = torch.ops.mk_ascendc.index(
            positions.reshape(-1, 1),
            token_indices_to_sample,
        )
        return Glm52MTPDraftOutput(
            # The buffer is part of the upstream output contract but is not
            # consumed by the SGLang phase API.
            token_ids=draft_token_ids_tensor.swapaxes(0, 1),
            final_hidden_states=selected_hidden_states,
            final_positions=selected_positions.reshape(-1),
            first_topk_indices=None,
            step_logits=None,
        )


@dataclass
class Glm52MTPPhaseOutput:
    hidden_states: torch.Tensor
    dsa_topk_indices: torch.Tensor | None


class Glm52MTPMegaKernel(Glm52MegaKernel):
    """Standalone MegaKernel runtime for an SGLang GLM-5.2 NextN worker.

    Unlike ``Glm52MegaKernel``, this class never constructs the target model's
    body/final norm/LM head. It owns the MTP layers plus a lightweight BlockRT
    embedding module whose Parameter aliases the target MegaKernel embedding
    storage. The lookup therefore executes inside the MTP DAG without a second
    embedding allocation.
    """

    def __init__(
        self,
        model_args: ModelArgsGLM5,
        weight_dict,
        tp_size: int = 1,
        tp_rank: int = 0,
    ) -> None:
        if int(model_args.num_nextn_predict_layers) <= 0:
            raise ValueError(
                "Glm52MTPMegaKernel requires num_nextn_predict_layers > 0"
            )
        self.weight_dict = weight_dict
        self.device_id = torch.npu.current_device()
        self.model_args = model_args
        self.tp_size = int(tp_size)
        self.tp_rank = int(tp_rank)
        with torch.device("meta"):
            self.model = _Glm52MTPRuntimeModel(
                model_args,
                tp_size=tp_size,
                tp_rank=tp_rank,
            )
        with torch.device(torch.npu.current_stream().device):
            self.load_weights(weight_dict)

        self.param_dict = dict(self.model.named_parameters())
        self._mtp_proposer = getattr(self, "suffix_proposer", _Glm52SGLangMTPProposer)(
            self.model.mtp_model,
            token_embedder=self.model.embed_tokens,
        )
        num_experts = int(getattr(model_args, "n_routed_experts", 0))
        self._mtp_graph_runner = Glm52MTPGraphRunner(
            proposer=self._mtp_proposer,
            device_id=self.device_id,
            num_experts=num_experts,
            skip_steps=2 if num_experts else 0,
            cache_capacity=16,
        )
        self._all_token_indices = {}

    def _map_sglang_mtp_weight_name(self, name: str) -> str | None:
        """Map post-processed SGLang NextN names to this runtime's names."""

        if name.startswith("mtp_model."):
            return name
        if name.startswith("embed_tokens."):
            return name
        if name.startswith("model.embed_tokens."):
            return "embed_tokens." + name[len("model.embed_tokens.") :]
        if name.startswith("lm_head."):
            return (
                "mtp_model.layers.0.shared_head.head."
                + name[len("lm_head.") :]
            )
        if name.startswith("model.shared_head."):
            return (
                "mtp_model.layers.0.shared_head."
                + name[len("model.shared_head.") :]
            )
        for module_name in ("enorm", "hnorm", "eh_proj"):
            prefix = f"model.{module_name}."
            if name.startswith(prefix):
                return (
                    f"mtp_model.layers.0.{module_name}." + name[len(prefix) :]
                )
        if name.startswith("model.decoder."):
            return (
                "mtp_model.layers.0.mtp_block."
                + name[len("model.decoder.") :]
            )

        layer_prefix = "model.layers."
        if name.startswith(layer_prefix):
            layer_text, relative_name = name[len(layer_prefix) :].split(".", 1)
            layer_id = int(layer_text)
            mtp_start = int(self.model.mtp_model.mtp_start_layer_idx)
            layer_offset = layer_id - mtp_start
            if not 0 <= layer_offset < self.model.mtp_model.num_mtp_layers:
                return None
            local_prefix = f"mtp_model.layers.{layer_offset}."
            if relative_name.startswith("embed_tokens."):
                return None
            if relative_name.startswith(
                ("enorm.", "hnorm.", "eh_proj.", "shared_head.")
            ):
                return local_prefix + relative_name
            return local_prefix + "mtp_block." + relative_name
        return None

    def load_weights(self, weights_dict) -> None:
        mapped_weights = {}
        for source_name, tensor in dict(weights_dict).items():
            target_name = self._map_sglang_mtp_weight_name(source_name)
            if target_name is None:
                continue
            if target_name in mapped_weights:
                raise RuntimeError(
                    "Multiple SGLang MTP tensors map to the same MegaKernel "
                    f"parameter: {target_name!r}."
                )
            mapped_weights[target_name] = tensor

        print(
            "[Glm52MTPMegaKernel] mapped "
            f"{len(mapped_weights)}/{len(weights_dict)} SGLang state tensors",
            flush=True,
        )

        fix_fused_q_b_layout = getattr(self, "sglang_postprocessed_layout", False)
        sglang_postprocessed_weight_keys = (
            {
                key[: -len("weight_scale_inv")] + "weight"
                for key in mapped_weights
                if key.endswith("weight_scale_inv")
            }
            if fix_fused_q_b_layout else set()
        )

        for key in list(mapped_weights):
            if key.endswith("weight_scale_inv"):
                mapped = key[: -len("_inv")]
                if mapped not in mapped_weights:
                    mapped_weights[mapped] = mapped_weights.pop(key)

        target_sd = self.model.state_dict()
        self._expand_sglang_fused_qkv_a_weights(mapped_weights, target_sd)

        new_sd = {}
        missing = []
        shape_mismatch = []
        dtype_mismatch = []
        for key, meta_t in target_sd.items():
            if key not in mapped_weights:
                missing.append((key, tuple(meta_t.shape), meta_t.dtype))
                continue
            source_weight = mapped_weights[key]
            if (
                fix_fused_q_b_layout
                and key.endswith(".self_attn.q_b_proj.weight")
                and source_weight.dtype == torch.float8_e4m3fn
                and source_weight.ndim == 2
                and source_weight.shape[0] == source_weight.shape[1]
                and tuple(source_weight.shape) == tuple(meta_t.shape)
                and (
                    key in sglang_postprocessed_weight_keys
                    or (
                        source_weight.stride(0) == 1
                        and source_weight.stride(1) == source_weight.shape[0]
                    )
                )
            ):
                # A transpose view restores orientation without touching FP8
                # payload bytes or adding per-forward work. Already-canonical
                # MK [out,in] weights and non-square adaptation stay unchanged.
                source_weight = source_weight.transpose(0, 1)
                print(
                    f"[MTP q_b TP square fix] restored SGLang [in,out] to "
                    f"[out,in]: key={key} shape={tuple(source_weight.shape)}",
                    flush=True,
                )
            weight = self._adapt_weight(key, source_weight, meta_t)
            if tuple(meta_t.shape) != tuple(weight.shape):
                shape_mismatch.append(
                    (key, tuple(meta_t.shape), tuple(weight.shape))
                )
                continue
            if meta_t.dtype != weight.dtype:
                dtype_mismatch.append((key, meta_t.dtype, weight.dtype))
                continue
            new_sd[key] = weight

        if missing or shape_mismatch or dtype_mismatch:
            for key, shape, dtype in missing:
                print(
                    f"[MTP Weight Missing] {key} target shape is {shape}, "
                    f"target dtype is {dtype}",
                    flush=True,
                )
            for key, expected, actual in shape_mismatch:
                print(
                    f"[MTP Weight Shape Mismatch] {key} target shape is "
                    f"{expected}, but get {actual}",
                    flush=True,
                )
            for key, expected, actual in dtype_mismatch:
                print(
                    f"[MTP Weight dtype Mismatch] {key} target dtype is "
                    f"{expected}, but get {actual}",
                    flush=True,
                )
            raise RuntimeError(
                "SGLang NextN weights are not compatible with "
                "Glm52MTPMegaKernel after adaptation: "
                f"missing={len(missing)}, "
                f"shape_mismatch={len(shape_mismatch)}, "
                f"dtype_mismatch={len(dtype_mismatch)}"
            )

        self.model.load_state_dict(new_sd, strict=True, assign=True)

    def run_mtp_sequence(
        self,
        first_batch_info: ForwardBatchInfo,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        token_indices_to_sample: torch.Tensor,
        num_spec_steps: int,
        next_batch_infos: tuple[ForwardBatchInfo, ...] | None = None,
        return_step_logits: bool = False,
    ) -> Glm52MTPDraftOutput:
        if num_spec_steps <= 0:
            raise ValueError(
                f"num_spec_steps must be positive, got {num_spec_steps}."
            )
        if num_spec_steps > 1 and (
            next_batch_infos is None
            or len(next_batch_infos) < num_spec_steps - 1
        ):
            raise ValueError(
                "A recurrent MTP sequence requires one ForwardBatchInfo for "
                "every step after the first: "
                f"num_spec_steps={num_spec_steps}, "
                f"next_batch_infos={len(next_batch_infos or ())}."
            )
        return self._mtp_graph_runner(
            first_batch_info=first_batch_info,
            input_ids=input_ids,
            positions=positions,
            target_hidden_states=target_hidden_states,
            token_indices_to_sample=token_indices_to_sample,
            num_spec_steps=num_spec_steps,
            next_batch_infos=next_batch_infos,
            return_step_logits=return_step_logits,
        )

    sglang_fused_extend_abi = 2

    def forward_mtp_fused_extend(
        self, *, first_batch_info, input_ids, positions, target_hidden_states,
        token_indices_to_sample, num_spec_steps, next_batch_infos,
        return_step_logits=False,
    ):
        """Separate opt-in graph family; never changes the normal decode runner."""
        if num_spec_steps <= 1 or len(next_batch_infos) != num_spec_steps - 1:
            raise ValueError("Fused MTP requires N>1 and exactly N-1 recurrent metadata objects")
        if not self.model.mtp_model.index_share_for_mtp_iteration:
            raise ValueError("Fused MTP requires MK-owned IndexShare=True")

        # Graph replay binds addresses, not the newly passed Python objects.
        # Fail before replay if a caller violates the stable-buffer contract.
        def tensor_binding(tensor):
            return (tensor.data_ptr(), tuple(tensor.shape), tensor.dtype,
                    tensor.device, tuple(tensor.stride()))

        infos = (first_batch_info, *next_batch_infos)
        bindings = [tensor_binding(t) for t in (
            input_ids, positions, target_hidden_states, token_indices_to_sample
        )]
        independent = ("block_tables", "slot_mapping", "kv_seq_len", "q_seq_len",
                       "index_rope_positions", "mla_cos_cache", "mla_sin_cache")
        from blockrt.opnode import _resolve_tensor_id

        for field in independent:
            tensors = [getattr(info, field) for info in infos]
            if len({_resolve_tensor_id(t) for t in tensors}) != len(infos):
                raise ValueError(f"Fused MTP {field} must have independent per-step storage")
            if any(t.storage_offset() or not t.is_contiguous() for t in tensors):
                raise ValueError(f"Fused MTP {field} requires zero-offset contiguous buffers")
            bindings.extend(tensor_binding(t) for t in tensors)
        for step, info in enumerate(infos):
            expected_tokens = num_spec_steps + 1 if step == 0 else 1
            if info.num_tokens != expected_tokens or info.index_rope_positions.shape != (expected_tokens,):
                raise ValueError("Fused MTP metadata does not match the extend/one-token shapes")
            if info.block_tables.shape != (1, 128):
                raise ValueError("Fused MTP requires a [1,128] page table for every step")
            bindings.append((info.num_tokens, info.num_blocks, info.mask_type))
            for field in ("k_cache", "index_k_buffer", "index_k_scale_buffer"):
                bindings.extend(tensor_binding(t) for t in getattr(info, field) if t is not None)
            bindings.append(tensor_binding(info.index_cos_sin_cache))
        bindings = tuple(bindings)
        key = (num_spec_steps, bool(return_step_logits))
        previous = getattr(self, "_fused_extend_bindings", {}).get(key)
        if previous is not None and previous != bindings:
            raise RuntimeError("Fused MTP replay inputs changed address/shape; rebuild the runtime")

        runner = getattr(self, "_fused_extend_graph_runner", None)
        if runner is None:
            proposer = Glm52FusedMTPProposer(self.model.mtp_model, self.model.embed_tokens)
            runner = Glm52MTPGraphRunner(
                proposer, device_id=self.device_id,
                num_experts=int(getattr(self.model_args, "n_routed_experts", 0)),
            )
            self._fused_extend_graph_runner = runner
            self._fused_extend_bindings = {}
        output = runner(
            first_batch_info=first_batch_info, input_ids=input_ids, positions=positions,
            target_hidden_states=target_hidden_states,
            token_indices_to_sample=token_indices_to_sample, num_spec_steps=num_spec_steps,
            next_batch_infos=next_batch_infos, return_step_logits=return_step_logits,
        )
        self._fused_extend_bindings[key] = bindings
        return output

    def forward_mtp_sequence(
        self,
        phase: str,
        first_batch_info: ForwardBatchInfo,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        num_forward_steps: int,
        next_batch_infos: tuple[ForwardBatchInfo, ...] | None = None,
    ) -> Glm52MTPDraftOutput:
        """Run SGLang's greedy recurrent draft suffix in one MegaKernel DAG."""

        if phase != "mtp_decode":
            raise ValueError(
                "Recurrent MegaKernel MTP only supports mtp_decode, got "
                f"{phase!r}."
            )
        if previous_hidden_states.ndim != 2:
            raise ValueError(
                "previous_hidden_states must be two-dimensional, got "
                f"shape={tuple(previous_hidden_states.shape)}."
            )
        batch_size = int(input_ids.numel())
        if previous_hidden_states.shape[0] != batch_size:
            raise ValueError(
                "previous_hidden_states must match the recurrent MTP input: "
                f"rows={previous_hidden_states.shape[0]}, tokens={batch_size}."
            )

        index_key = (batch_size, input_ids.device)
        token_indices_to_sample = self._all_token_indices.get(index_key)
        if token_indices_to_sample is None:
            token_indices_to_sample = torch.arange(
                batch_size,
                device=input_ids.device,
                dtype=torch.int64,
            )
            self._all_token_indices[index_key] = token_indices_to_sample

        return self.run_mtp_sequence(
            first_batch_info=first_batch_info,
            input_ids=input_ids,
            positions=positions,
            target_hidden_states=previous_hidden_states,
            token_indices_to_sample=token_indices_to_sample,
            num_spec_steps=num_forward_steps,
            next_batch_infos=next_batch_infos,
            return_step_logits=False,
        )

    def forward_mtp_phase(
        self,
        phase: str,
        batch_info: ForwardBatchInfo,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        prev_dsa_topk_indices: torch.Tensor | None = None,
        capture_dsa_topk_indices: bool = False,
    ) -> Glm52MTPPhaseOutput:
        del phase, prev_dsa_topk_indices
        if (
            previous_hidden_states.ndim != 2
            or previous_hidden_states.shape[0] != input_ids.numel()
        ):
            raise ValueError(
                "previous_hidden_states must match the flattened MTP token "
                "layout, got "
                f"shape={tuple(previous_hidden_states.shape)}, "
                f"num_tokens={input_ids.numel()}."
            )
        if capture_dsa_topk_indices:
            raise ValueError(
                "The SGLang one-step MTP phase does not export DSA top-k "
                "indices; the current integration recomputes them per step."
            )
        # SGLang performs logits processing and sampling after this call.  Ask
        # the existing one-step runner for every input row so the returned
        # normalized hidden states retain the flattened SGLang token layout.
        index_key = (int(input_ids.numel()), input_ids.device)
        token_indices_to_sample = self._all_token_indices.get(index_key)
        if token_indices_to_sample is None:
            token_indices_to_sample = torch.arange(
                input_ids.numel(),
                device=input_ids.device,
                dtype=torch.int64,
            )
            self._all_token_indices[index_key] = token_indices_to_sample
        output = self.run_mtp_sequence(
            first_batch_info=batch_info,
            input_ids=input_ids,
            positions=positions,
            target_hidden_states=previous_hidden_states,
            token_indices_to_sample=token_indices_to_sample,
            num_spec_steps=1,
            next_batch_infos=None,
            return_step_logits=False,
        )
        return Glm52MTPPhaseOutput(
            hidden_states=output.final_hidden_states[: input_ids.numel()],
            dsa_topk_indices=None,
        )

    def clear_graph_cache(self) -> None:
        self._mtp_graph_runner.graph_cache.clear()
        fused = getattr(self, "_fused_extend_graph_runner", None)
        if fused is not None:
            fused.graph_cache.clear()
            self._fused_extend_graph_runner = None
            self._fused_extend_bindings = {}

    def close(self) -> None:
        self.clear_graph_cache()
        self._all_token_indices.clear()
        self._mtp_proposer = None
        self._mtp_graph_runner = None
