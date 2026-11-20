"""Optional, bounded native/Mega tensor capture for integration diagnostics."""

from contextlib import contextmanager
import json
import os
from dataclasses import replace
from pathlib import Path

import torch

from sgl_npu_mega.models.glm52.glm5_2 import _tensor_to_numpy


class VllmMegaDebug:
    def __init__(self, root, rank):
        self.root = Path(root) / f"rank_{rank}"
        self.native_step = 0
        self.mega_step = 0
        self.profile_step = 0

    def repeat_target(self, runtime, directory, count):
        """Check fixed bindings without draft work or another request's KV state.

        Raw profiling must be disabled by the caller. These diagnostic replays
        are saved separately and never counted as latency samples.
        """
        if not isinstance(count, int) or isinstance(count, bool) or not 0 <= count <= 2:
            raise ValueError("profile_replays must be an integer in [0, 2]")
        if not count:
            return
        hidden = runtime.last_hidden_states
        original = hidden.clone()
        try:
            for index in range(count):
                runtime._last_graph.run()
                torch.npu.synchronize()
                self.save(directory, f"target_hidden_replay_{index}", hidden, last_row=False)
        finally:
            hidden.copy_(original)
            torch.npu.synchronize()

    def save_cache_fingerprints(self, directory, batch, suffix=""):
        """Hash logical prefix rows, excluding slots written by this verify."""
        import hashlib
        import numpy as np

        if batch.q_seq_len.numel() != 1:
            raise ValueError("Prefix fingerprints currently require batch size 1")
        prefix = int(batch.index_rope_positions[0].item())
        records = []
        for index, cache in enumerate(batch.k_cache):
            block_size = cache.shape[1]
            logical = torch.arange(prefix, device=cache.device, dtype=torch.int64)
            pages = batch.block_tables[0].index_select(0, logical // block_size).long()
            slots = pages * block_size + logical % block_size
            rows = cache.view(torch.uint8).reshape(-1, cache.shape[-1]).index_select(0, slots)
            payload = rows.cpu().numpy().tobytes()
            record = dict(layer=index, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
            for field in ("index_k_buffer", "index_k_scale_buffer"):
                tensor = getattr(batch, field)[index]
                if tensor.numel():
                    width = tensor.shape[-1] * tensor.element_size()
                    selected = tensor.view(torch.uint8).reshape(-1, width).index_select(0, slots)
                    raw = selected.cpu().numpy().tobytes()
                    record[field + "_sha256"] = hashlib.sha256(raw).hexdigest()
                    record[field + "_layout"] = dict(dtype=str(tensor.dtype),
                        shape=list(tensor.shape), stride=list(tensor.stride()),
                        storage_offset=tensor.storage_offset(), data_ptr=tensor.data_ptr(),
                        inference=tensor.is_inference())
                    if field == "index_k_scale_buffer":
                        np.save(directory / f"layer{index}_index_scale_prefix{suffix}.npy",
                                np.frombuffer(raw, dtype=np.uint8))
            records.append(record)
        (directory / f"prefix_cache_hashes{suffix}.json").write_text(json.dumps(dict(
            prefix_tokens=prefix, scope="logical prefix rows " + ("before" if suffix else "after") + " verify", layers=records
        ), indent=2) + "\n")

    @contextmanager
    def profile_target(self, runtime, batch, *, attention_state=None):
        control = self.controls()
        tokens = int(batch.num_tokens)
        enabled = (control.get("profile_target", False)
                   and self.profile_step < control.get("profile_limit", 1)
                   and tokens == control.get("profile_tokens", 8))
        if not enabled:
            yield
            return
        directory = self.root / f"target_profile_{self.profile_step}"
        self.profile_step += 1
        directory.mkdir(parents=True, exist_ok=False)
        metadata = dict(tokens=tokens, q_seq_len=batch.q_seq_len.cpu().tolist(),
                        kv_seq_len=batch.kv_seq_len.cpu().tolist(),
                        attention_state=attention_state,
                        executions=1, scope="target Mega graph; excludes draft, logits head and sampler")
        settings = dict(ENABLE_PROFILE="ON", ENABLE_PROFILE_AICORE="ON",
                        PROFILE_FILTER_LEVEL="0", MEGA_PROFILE_OUTPUT_DIR=str(directory / "raw"))
        previous = {key: os.environ.get(key) for key in settings}
        torch.npu.synchronize()
        if control.get("profile_hash_prefix", False):
            self.save_cache_fingerprints(directory, batch, suffix="_before")
        # Filesystem/metadata preparation can skew launches between ranks.
        # Use the TP coordinator's CPU barrier so other DP groups do not
        # participate, and do not profile the synchronization itself.
        tp_synchronized = False
        if control.get("profile_tp_barrier", True) and torch.distributed.is_initialized():
            from vllm.distributed import get_tp_group

            get_tp_group().barrier()
            tp_synchronized = True
        metadata["tp_synchronized"] = tp_synchronized
        os.environ.update(settings)
        try:
            yield
            torch.npu.synchronize()
            metadata.update(synchronized=True, graph_id=runtime._last_graph.graph_id)
            metadata["scheduling_mode"] = (
                "static" if runtime._last_graph._static_scheduling else "dynamic"
            )
            if control.get("profile_save_hidden", False):
                self.save(directory, "target_hidden", runtime.last_hidden_states, last_row=False)
                self.save(directory, "positions", batch.index_rope_positions, last_row=False)
                for node in runtime._last_graph.nodes:
                    if node.op_name == "mask_embedding":
                        self.save(directory, "input_ids", node.inputs[0].reshape(-1), last_row=False)
                        break
                self.save(directory, "block_tables", batch.block_tables, last_row=False)
                self.save(directory, "slot_mapping", batch.slot_mapping, last_row=False)
            # Keep extra diagnostics outside the raw export. The collector
            # disables profile_target during its separate NPU timing request.
            os.environ["ENABLE_PROFILE"] = "OFF"
            if control.get("profile_hash_prefix", False):
                self.save_cache_fingerprints(directory, batch)
            replays = control.get("profile_replays", 0)
            self.repeat_target(runtime, directory, replays)
            metadata["diagnostic_replays"] = replays
            (directory / "execution.json").write_text(json.dumps(metadata, indent=2) + "\n")
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def controls(self):
        path = self.root.parent / "control.json"
        return json.loads(path.read_text()) if path.exists() else {}

    @staticmethod
    def save(directory, name, tensor, *, last_row=True):
        import numpy as np

        if isinstance(tensor, (tuple, list)):
            for index, item in enumerate(tensor):
                VllmMegaDebug.save(directory, f"{name}_{index}", item, last_row=last_row)
        elif isinstance(tensor, torch.Tensor):
            directory.mkdir(parents=True, exist_ok=True)
            # Native prefill computes every prefix token. Its last row is
            # the reference for the teacher-forced Mega decode token.
            if last_row and tensor.ndim >= 2:
                tensor = tensor[-1:]
            np.save(directory / f"{name}.npy", _tensor_to_numpy(tensor))

    @contextmanager
    def native(self, model, input_ids, positions, metadata=None):
        control = self.controls()
        if control.get("retain_native_metadata") and metadata is not None:
            self.last_native_metadata = replace(
                metadata, block_table=metadata.block_table.clone(),
                slot_mapping=metadata.slot_mapping.clone(),
                seq_lens=metadata.seq_lens.clone(),
                seq_lens_cpu=metadata.seq_lens_cpu.clone(),
                cum_query_lens=metadata.cum_query_lens.clone(),
            )
        if self.native_step >= control.get("native_limit", 4):
            yield
            return
        directory = self.root / f"native_{self.native_step}"
        self.native_step += 1
        self.save(directory, "input_ids", input_ids)
        self.save(directory, "positions", positions)
        handles = []
        full_tokens = control.get("full_native_tokens", False)
        selected_layers = control.get("layers")

        def output_hook(name):
            return lambda module, args, output: self.save(directory, name, output, last_row=not full_tokens)

        def input_hook(name, index=0):
            return lambda module, args: self.save(directory, name, args[index], last_row=not full_tokens)

        for index, layer in enumerate(model.model.layers):
            if selected_layers is not None and index not in selected_layers:
                continue
            prefix = f"layer{index}_"
            handles.append(layer.register_forward_pre_hook(input_hook(prefix + "input_decoderLayerOp", 1)))
            handles.append(layer.register_forward_hook(output_hook(prefix + "output_postprocessLayerOp")))
            for attribute, output_name in (
                ("input_layernorm", "output_inputLayernormOp"),
                ("self_attn", "output_selfAttnOp"),
                ("post_attention_layernorm", "output_postAttnLayernormOp"),
                ("mlp", "output_mlpOp"),
            ):
                module = getattr(layer, attribute)
                handles.append(module.register_forward_hook(output_hook(prefix + output_name)))
            handles.append(layer.mlp.register_forward_pre_hook(input_hook(prefix + "input_mlpOp")))
            for name, module in layer.self_attn.named_modules():
                if name and "." not in name and name.endswith(("proj", "layernorm")):
                    handles.append(module.register_forward_hook(output_hook(prefix + "native_" + name)))
                    handles.append(module.register_forward_pre_hook(input_hook(prefix + "native_" + name + "_input")))
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()
        if control.get("cache_and_weights"):
            for index, layer in enumerate(model.model.layers):
                if selected_layers is not None and index not in selected_layers:
                    continue
                self_attn = layer.self_attn
                attention = getattr(self_attn, "mla_attn", None) or getattr(self_attn, "attn", None)
                attention = getattr(attention, "mla_attn", None) or attention
                implementation = getattr(attention, "impl", None)
                for name in ("W_UK_T", "W_UV"):
                    self.save(directory, f"layer{index}_{name}", getattr(implementation, name, None), last_row=False)
                cache = getattr(attention, "kv_cache", None)
                if isinstance(cache, (tuple, list)):
                    cache = cache[0]
                request = getattr(metadata, "req_metadata", None) or metadata
                slots = getattr(request, "slot_mapping", None)
                if isinstance(cache, torch.Tensor) and slots is not None:
                    slots = slots.reshape(-1).long()
                    slots = slots[slots >= 0]
                    rows = cache.view(torch.uint8).reshape(-1, cache.shape[-1]).index_select(0, slots)
                    self.save(directory, f"layer{index}_packed_cache", rows, last_row=False)
                rope = getattr(self_attn, "rotary_emb", None)
                table = getattr(rope, "cos_sin_cache", None)
                if isinstance(table, torch.Tensor):
                    self.save(directory, f"layer{index}_rope_table", table.index_select(0, positions.long()), last_row=False)

    def mega(self, runtime, input_ids, positions, batch):
        control = self.controls()
        if self.mega_step >= control.get("mega_limit", 2):
            return
        directory = self.root / f"mega_{self.mega_step}"
        self.mega_step += 1
        layer_ids = control.get("layers")
        runtime.dump_layer_outputs(
            str(directory), dump_mode=control.get("mega_dump_mode"),
            layers=",".join(map(str, layer_ids)) if layer_ids is not None else None,
            name_regex=control.get("mega_name_regex"),
        )
        for name, tensor in (
            ("input_ids", input_ids), ("positions", positions),
            ("kv_seq_len", batch.kv_seq_len), ("slot_mapping", batch.slot_mapping),
            ("block_tables", batch.block_tables),
        ):
            self.save(directory, name, tensor)
        if control.get("cache_and_weights"):
            for index, layer in enumerate(runtime.model.model.layers):
                if layer_ids is not None and index not in layer_ids:
                    continue
                for name in ("w_kc", "w_vc"):
                    self.save(directory, f"layer{index}_{name}", getattr(layer.self_attn, name), last_row=False)
            self.save(directory, "mla_cos", batch.mla_cos_cache, last_row=False)
            self.save(directory, "mla_sin", batch.mla_sin_cache, last_row=False)
