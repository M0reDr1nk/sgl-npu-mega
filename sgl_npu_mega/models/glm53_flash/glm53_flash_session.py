"""GLM-5.3-Flash Blade static session capture, dependency auditing, TP collective warmup, and tuning."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, fields
from hashlib import sha256
from heapq import merge
from itertools import chain
from pathlib import Path
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from sgl_npu_mega.integration.tensor_bind import AddressChangedError, copy_into

from .glm53_flash_cache import tensor_layout_meta

logger = logging.getLogger(__name__)


class FlashGraphStrategy:
    """Share the collective provider across all buckets of one graph backend."""

    @staticmethod
    def create_graph_owner():
        from sglang.srt.runtime_context import get_parallel

        from sgl_npu_mega.operators.collectives.provider import P2PGraphOwner

        return P2PGraphOwner(get_parallel().tp_group.cpu_group)

    @staticmethod
    def close_sessions(backend, sessions, close, *, owned_keys=None):
        """Keep each failed entry reachable for a later teardown attempt."""
        pending = tuple(sessions if owned_keys is None else owned_keys)
        if not pending:
            return
        backend._device_module.synchronize()
        errors = []
        for key in pending:
            try:
                if key in sessions:
                    close(sessions[key])
                    del sessions[key]
                if owned_keys is not None:
                    owned_keys.discard(key)
            except Exception as exc:
                errors.append((key, exc))
                logger.exception("Failed to close GLM-5.3-Flash graph for %s", key)
        if errors:
            raise RuntimeError(f"Graph cleanup failed for {[key for key, _ in errors]}") from errors[0][1]


def _current_rank() -> int:
    try:
        from sglang.srt.runtime_context import get_parallel

        return int(get_parallel().tp_rank)
    except Exception:
        import torch.distributed as dist

        return int(dist.get_rank()) if dist.is_available() and dist.is_initialized() else 0


def _audit_directory(npu_binding) -> Path:
    path = Path(npu_binding.audit) / f"tp{_current_rank()}"
    path.mkdir(exist_ok=True, parents=True)
    return path

_OPAQUE_NATIVE_LAUNCHES = frozenset((
    "npu::causal_conv1d", "npu::npu_recurrent_gated_delta_rule", "npu::swiglu_group_quant",
    "cann_ops_transformer::pool_key_indexer", "npu::npu_sparse_flash_attention",
    "npu::npu_moe_gating_top_k", "npu::npu_moe_init_routing_v2",
    "npu::npu_grouped_matmul", "npu::npu_moe_finalize_routing",
))


def _storage(tensor: torch.Tensor) -> int:
    return tensor.untyped_storage()._cdata


def _view(tensor: torch.Tensor):
    return _storage(tensor), tensor.storage_offset(), tensor_layout_meta(tensor)


def _cache_write_region(tensor: torch.Tensor):
    return (_storage(tensor), tensor.storage_offset(), tensor.numel(), tensor.dtype) if tensor.is_contiguous() else _view(tensor)


@dataclass
class StaticSession:
    """Reusable Blade static graph session supporting private slots and bound views."""

    inputs: tuple[torch.Tensor, ...]
    outputs: tuple[torch.Tensor, ...]
    runtime: Any
    bound_inputs: frozenset[int] = frozenset()
    input_aliases: tuple[tuple[int, int], ...] = ()

    def __post_init__(self):
        self.bound_views = {i: _view(self.inputs[i]) for i in self.bound_inputs}
        skipped = self.bound_inputs.union(i for i, _ in self.input_aliases)
        self._copied_inputs = tuple(i for i in range(len(self.inputs)) if i not in skipped)

    def verify_bound(self, index, value):
        if index in self.bound_views and (
            not isinstance(value, torch.Tensor) or _view(value) != self.bound_views[index]
        ):
            raise AddressChangedError(f"Draft bound input {index} changed, rebuild graph")

    def accepts(self, *inputs) -> bool:
        for i in self.bound_inputs:
            self.verify_bound(i, inputs[i] if i < len(inputs) else None)
        return (
            len(inputs) == len(self.inputs)
            and all((src.shape, src.dtype, src.device) == (dst.shape, dst.dtype, dst.device)
                    for src, dst in zip(inputs, self.inputs, strict=True))
            and all(inputs[i] is inputs[owner] or _view(inputs[i]) == _view(inputs[owner])
                    for i, owner in self.input_aliases)
        )

    def stage(self, *inputs):
        """Validate and copy local inputs before a potentially collective launch."""
        if not self.accepts(*inputs):
            raise ValueError("StaticSession replay input differs from the captured contract")
        for i in self._copied_inputs:
            copy_into(self.inputs[i], inputs[i], str(i), prefix="StaticSession")

    def replay(self, *inputs):
        self.stage(*inputs)
        return self.replay_staged()

    def replay_staged(self):
        self.runtime.run()
        return self.outputs

    def close(self) -> None:
        self.runtime.close()


class _RejectUnrecordedEffects(TorchDispatchMode):
    """Reject escaped collectives, host scalar syncs, opaque native launches, and untracked writes during capture."""

    def __init__(self, roots):
        super().__init__()
        self.protected, self.capture = {_storage(t) for t in roots}, None

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        from bladert.graph.capture import UnsupportedNativeCapture

        kwargs, name = kwargs or {}, function.name()
        if name.partition("::")[0] in ("c10d", "_c10d_functional", "_c10d_functional_autograd"):
            raise UnsupportedNativeCapture(f"Ascend MK unrecorded collective {function}")
        if name == "aten::_local_scalar_dense":
            raise UnsupportedNativeCapture("Ascend MK static capture cannot read a tensor scalar on the host")
        if name in _OPAQUE_NATIVE_LAUNCHES:
            raise UnsupportedNativeCapture(f"Ascend MK unrecorded Native launch {name}")
        for idx, param in enumerate(function._schema.arguments):
            if param.alias_info is None or not param.alias_info.is_write:
                continue
            arg = args[idx] if idx < len(args) else kwargs.get(param.name)
            dests = {_storage(t) for t in tree_leaves(arg) if isinstance(t, torch.Tensor)}
            if self.protected & dests or (
                self.capture is not None and any(_storage(o) in dests for n in self.capture.nodes for o in n.outputs)
            ):
                raise UnsupportedNativeCapture(f"Ascend MK unrecorded write {function}")
        return function(*args, **kwargs)


def _byte_regions(tensor):
    """Yield contiguous byte runs, coalescing dense dimensions in storage order."""
    start = tensor.storage_offset() * tensor.element_size()
    run = tensor.element_size()
    if not tensor.numel():
        return
    gaps = []
    for stride, size in sorted(zip(tensor.stride(), tensor.shape)):
        step = stride * tensor.element_size()
        if size <= 1 or not step:
            continue
        if step <= run:
            run += step * (size - 1)
        else:
            gaps.append((step, size))

    def regions(base, dim):
        if dim < 0:
            yield base, base + run
            return
        step, size = gaps[dim]
        for index in range(size):
            yield from regions(base + index * step, dim - 1)

    yield from regions(start, len(gaps) - 1)


class _RecordedRegions:
    """Track declared and produced bytes independently for each storage."""

    def __init__(self):
        self.producers = {}
        self.views = set()

    def add(self, tensor):
        view = _view(tensor)
        if view not in self.views:
            self.views.add(view)
            self.producers.setdefault(_storage(tensor), []).append(tensor)

    def covers(self, tensor):
        if _view(tensor) in self.views:
            return True
        producers = self.producers.get(_storage(tensor))
        if producers is None:
            return False
        # Stream the union only for a new view. A strided weight can have
        # millions of disjoint runs, even when every use is its exact view.
        runs = merge(*(_byte_regions(t) for t in producers))
        covered_end = 0
        for start, end in _byte_regions(tensor):
            while covered_end < end:
                region = next(runs, None)
                if region is None or region[0] > max(start, covered_end):
                    return False
                covered_end = max(covered_end, region[1])
        return True


def _check_recorded_dependencies(nodes, roots, outputs, required_writes):
    """Verify every graph input has a recorded producer or declared root storage and all required writes are recorded."""
    from bladert.graph.capture import UnsupportedNativeCapture

    available, written = _RecordedRegions(), set()
    for tensor in roots:
        available.add(tensor)
    for node_idx, node in enumerate(nodes):
        generated = {arg[0] for arg in node.native_tensor_lists}
        if getattr(node, "collective_owner", None) is not None:
            generated.update({"HcclAllReduce": (0,), "HcclAllGather": (1, 2, 3)}.get(node.op_name, ()))
        if node.native_compile is not None:
            compile_req = (
                node.native_compile.requests[0]
                if hasattr(node.native_compile, "requests")
                else node.native_compile
            )
            contract = compile_req.operator.contract
            constants, offset = contract.get("input_constants", {}), int(bool(contract.get("input_tensor_list")))
            generated.update(i + offset for i, spec in enumerate(contract["inputs"]) if spec[0] in constants)
            empty_lists = contract.get("empty_input_lists", {})
            if empty_lists:
                from bladert.graph.compile.tensor_list import named_descriptors

                base = len(contract["inputs"])
                generated.update(
                    base + i for i, name in enumerate(named_descriptors(contract)) if name in empty_lists
                )
        for idx, t in enumerate(node.inputs):
            if idx not in generated and not available.covers(t):
                raise UnsupportedNativeCapture(
                    f"Ascend MK {node.op_name} input {idx} has no recorded producer or declared storage "
                    f"(node#{node_idx}, shape={tuple(t.shape)}, dtype={t.dtype})"
                )
        written.update(_cache_write_region(t) for t in node.outputs)
        for tensor in node.outputs:
            available.add(tensor)
    if any(not available.covers(t) for t in outputs):
        raise UnsupportedNativeCapture("Ascend MK graph output was produced outside capture")
    if any(_cache_write_region(t) not in written for t in required_writes):
        raise UnsupportedNativeCapture("Ascend MK graph is missing a required cache write")


def _record_profile_graph(runtime, capture_nodes, *, model_label: str, device_id: int, shape) -> None:
    if not isinstance(graph_id := getattr(runtime, "graph_id", None), int):
        return
    try:
        from sgl_npu_mega.integration.graph_registry import dump_dag_nodes_to_file, record_graph

        rank = _current_rank()
        nodes = getattr(runtime, "op_names", None) or capture_nodes
        record_graph(nodes, model_label=model_label, graph_id=graph_id, tp_rank=rank,
                     device_id=int(device_id or 0), shape=shape)
        if rank == 0:
            dump_dag_nodes_to_file(nodes, model_label=model_label, graph_id=graph_id,
                                   tp_rank=rank, filename=f"dag_nodes_{model_label.lower()}.txt")
    except Exception:
        logger.debug("[sgl_npu_mega] failed to register profile graph metadata", exc_info=True)


def _capture_recorded_graph(
    record, roots, output_tensors, *, device_id, extra_native_ops, required_writes,
    static_fusion, default_native_ops=None, num_experts: int = 288, profile_label=None, shape=None,
):
    from bladert.graph.capture import UnsupportedNativeCapture

    from sgl_npu_mega.integration.policy import open_native_capture

    merged = {**(default_native_ops or {}), **(extra_native_ops or {})}
    with _RejectUnrecordedEffects(roots) as effects, open_native_capture(extra_native_ops=merged or None) as capture:
        effects.capture = capture
        outputs = record(capture)
        retained = tuple(output_tensors(outputs))
        groups = capture.segments()
        if capture.rejected or len(groups) != 1 or not groups[0]:
            raise UnsupportedNativeCapture("Ascend MK requires one complete captured group")
        _check_recorded_dependencies(groups[0], roots, retained, required_writes)
        for output in retained:
            capture.retain_output(output)
    options = {"callback": None}
    if static_fusion:
        from bladert.graph.compile.scheduling import moe_callback_options

        has_gmm = any(n.op_name in ("GroupedMatmul", "GroupedMatmulSwigluQuantV2") or n.op_name.startswith("tiled_grouped_matmul") for n in groups[0])
        options.update(moe_callback_options(num_experts if has_gmm else 0))
    runtime = capture.build(device_id=device_id, **options)
    if profile_label is not None:
        _record_profile_graph(runtime, groups[0], model_label=profile_label, device_id=device_id, shape=shape)
    return runtime, outputs


def capture_static_session(
    forward, input_templates, *, extra_native_ops=None, default_native_ops=None, borrowed=(),
    required_writes=(), bound_inputs=(), num_spec_steps=1, static_fusion: bool = False,
    num_experts: int = 288, profile_label: str = "DRAFT", input_aliases=(),
) -> StaticSession:
    """Capture private input slots and explicitly bound views."""
    bound_inputs = frozenset(bound_inputs)
    if any(not 0 <= i < len(input_templates) for i in bound_inputs):
        raise ValueError("invalid bound capture input indices")
    aliases = dict(input_aliases)
    inputs = []
    for i, tpl in enumerate(input_templates):
        if i in aliases:
            owner = aliases[i]
            if not 0 <= owner < i or i in bound_inputs or owner in bound_inputs or tpl is not input_templates[owner]:
                raise ValueError("invalid read-only capture input alias")
            inputs.append(inputs[owner])
        else:
            inputs.append(tpl if i in bound_inputs else torch.zeros_like(tpl, memory_format=torch.contiguous_format))
    inputs = tuple(inputs)
    runtime, outputs = _capture_recorded_graph(
        lambda capture: forward(capture, *inputs), (*inputs, *borrowed), iter,
        device_id=inputs[0].device.index, extra_native_ops=extra_native_ops, default_native_ops=default_native_ops,
        required_writes=required_writes, static_fusion=static_fusion, num_experts=num_experts, profile_label=profile_label,
        shape={"input_ids": list(inputs[0].shape), "batch_size": inputs[0].numel(), "num_spec_steps": num_spec_steps},
    )
    return StaticSession(inputs, outputs, runtime, bound_inputs, tuple(input_aliases))


def capture_bound_verify(
    forward, inputs, *, borrowed, required_writes, extra_native_ops=None, default_native_ops=None,
    refresh=None, output_adapter=None, num_experts: int = 288, profile_label: str = "TARGET", shape=None,
):
    """Capture a whole-graph Target Verify/Decode unit bound to persistent runner slots."""
    from bladert.graph.compile.graph_unit import GraphUnit

    def output_tensors(output):
        for f in fields(output):
            for leaf in tree_leaves(getattr(output, f.name, None)):
                if isinstance(leaf, torch.Tensor):
                    yield leaf

    runtime, output = _capture_recorded_graph(
        lambda capture: forward() if output_adapter is None else output_adapter(capture, forward()),
        (*inputs, *borrowed), output_tensors, device_id=inputs[0].device.index,
        extra_native_ops=extra_native_ops, default_native_ops=default_native_ops,
        required_writes=required_writes, static_fusion=True, num_experts=num_experts, profile_label=profile_label, shape=shape,
    )
    copies = sum(n.op_name in ("aten::copy_", "aten::clone", "copy_", "clone") for n in runtime.nodes)
    logger.info(
        "[sgl_npu_mega] %s compiled source_nodes=%d compiled_nodes=%d cache_writes=%d copy_or_clone_nodes=%d vocab_shard=%s graph_id=%d",
        profile_label, len(runtime.nodes), len(runtime.op_names), len(required_writes), copies,
        getattr(output, "next_token_logits_vocab_shard", None) is not None,
        runtime.graph_id,
    )
    bindings = tuple(_view(t) for t in inputs)

    def update(live_inputs):
        ok = len(live_inputs) == len(bindings) and all(_view(t) == b for t, b in zip(live_inputs, bindings, strict=True))
        if ok and refresh is not None:
            refresh(live_inputs)
        return ok

    return GraphUnit(replay=runtime.run, outputs=output, update=update, runtime=runtime)


def capture_draft_suffix(
    embed, projection, decoder_step, logits, tokens, hidden, write_slots, *,
    step_inputs, borrowed, cache_writes, extra_native_ops=None, default_native_ops=None,
    select_token=None, carried_indices=None, static_query_lengths=None, bind_seed=False, num_experts: int = 288,
    share_pages=False,
) -> StaticSession:
    """Compile a multi-step fused Draft Suffix into a single ``StaticSession``."""
    from .glm53_flash_mtp_decoder import run_draft_suffix

    steps, metadata_counts = len(write_slots), tuple(map(len, step_inputs))

    def forward(capture, token_ids, previous_hidden, *active_inputs):
        metadata = iter(active_inputs[steps:])
        per_step = tuple(tuple(next(metadata) for _ in range(c)) for c in metadata_counts)
        if carried_indices is not None:
            shared = next(metadata)
            per_step = tuple((*fs, shared) for fs in per_step)
        return run_draft_suffix(
            embed, projection, decoder_step, logits, token_ids, previous_hidden, active_inputs[:steps],
            step_inputs=per_step, retain=capture.retain_output, select_token=select_token,
        )

    inputs = (tokens, hidden, *write_slots, *chain.from_iterable(step_inputs))
    first_page = 2 + steps
    input_aliases = ()
    if share_pages and metadata_counts == (3,) * steps and all(meta[0] is step_inputs[0][0] for meta in step_inputs):
        input_aliases = tuple((first_page + 3 * i, first_page) for i in range(1, steps))
    bound_inputs = tuple(i for i in range(2 + steps, len(inputs)) if inputs[i] is static_query_lengths)
    if carried_indices is not None:
        inputs = (*inputs, carried_indices)
        if bind_seed:
            bound_inputs = (0, 1, *bound_inputs, len(inputs) - 1)
    return capture_static_session(
        forward, inputs, extra_native_ops=extra_native_ops, default_native_ops=default_native_ops,
        borrowed=borrowed, required_writes=cache_writes, static_fusion=True, num_experts=num_experts,
        bound_inputs=bound_inputs, num_spec_steps=steps + 1, input_aliases=input_aliases,
    )


def flash_tp_device_group(tp_group):
    """Use ``dist.group.WORLD`` when TP spans all ranks so Blade native static tuning works unchanged."""
    import torch.distributed as dist

    if dist.is_initialized() and tp_group.world_size == dist.get_world_size():
        return dist.group.WORLD
    return tp_group.device_group


def tp_sum(value: torch.Tensor, *, group_name: str) -> torch.Tensor:
    """Functional TP Sum AllReduce compatible with Blade static graph capture."""
    return torch.ops._c10d_functional.wait_tensor(torch.ops._c10d_functional.all_reduce(value, "sum", group_name))


def _tp_hashes_match(tp, payload) -> bool:
    """Verify all TP ranks agree on an exact SHA-256 digest over ``tp.cpu_group``."""
    import torch.distributed as dist

    if tp.world_size <= 1:
        return True
    local = torch.tensor(list(sha256(repr(payload).encode("utf-8")).digest()), dtype=torch.uint8, device="cpu")
    peers = [torch.empty_like(local) for _ in range(tp.world_size)]
    dist.all_gather(peers, local, group=tp.cpu_group)
    return all(torch.equal(p, local) for p in peers)


_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_ARTIFACT_SHA256_CACHE: dict[tuple[str, int, int, int], str] = {}


def _file_sha256(art) -> str:
    stat = art.stat()
    key = (str(art.resolve()), int(getattr(stat, "st_ino", 0)), int(stat.st_size), int(stat.st_mtime_ns))
    if key not in _ARTIFACT_SHA256_CACHE:
        _ARTIFACT_SHA256_CACHE[key] = sha256(art.read_bytes()).hexdigest()
    return _ARTIFACT_SHA256_CACHE[key]


def _artifact_signature(art):
    """Return a path-independent binary content signature verified against the actual file SHA-256."""
    if not hasattr(art, "name"):
        return str(art)
    name, actual = art.name, None
    if hasattr(art, "is_file"):
        if not art.is_file():
            raise RuntimeError(f"Collective artifact file is missing: {art}")
        try:
            actual = _file_sha256(art)
        except OSError as exc:
            raise RuntimeError(f"Failed to hash collective artifact {art}") from exc
    parent = getattr(art, "parent", None)
    if parent is not None and (manifest := parent / "artifacts.json").is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("artifacts.json root must be a JSON object")
            digest = data.get(name)
            if name in data and (not isinstance(digest, str) or not _SHA256_HEX_RE.fullmatch(digest)):
                raise ValueError(f"invalid SHA-256 hex digest for {name!r}")
        except (OSError, ValueError, TypeError) as exc:
            raise RuntimeError(f"Invalid collective artifact metadata {manifest}") from exc
        if actual is not None and digest is not None and digest != actual:
            raise RuntimeError(f"Collective artifact checksum mismatch for {art}: manifest={digest}, actual={actual}")
        actual = actual or digest
    return (name, actual) if actual is not None else name


def prepare_collectives(
    head, template, hidden_shape, hidden_dtype, logits_dtype, *, role: str,
    extra_gather_shapes=(), extra_reduce_shapes=(), gather_rows=None, include_gather: bool = True, p2p_policy=nullcontext,
) -> bool:
    """Prewarm and collectively admit AllReduce and optional vocab AllGather communicators across TP ranks."""
    import torch.distributed as dist
    from sglang.srt.runtime_context import get_parallel

    from sgl_npu_mega.integration.routing import all_admit

    parallel = get_parallel()
    tp = parallel.tp_group
    if tp.world_size == 1:
        return tp is parallel.attn_tp_group and head.tp_size == 1 and head.num_embeddings_per_partition > 0
    if not (dist.is_initialized() and dist.get_backend(tp.cpu_group) == "gloo"):
        logger.info("[sgl_npu_mega] %s collective preflight requires an initialized gloo TP group", role)
        return False

    declines = (NotImplementedError, RuntimeError, OSError, ValueError)

    @contextmanager
    def phase(name, expected=declines):
        # Every rank votes on unexpected errors before the normal admission vote.
        fatal = None
        try:
            yield
        except expected as exc:
            logger.info("[sgl_npu_mega] %s collective %s declined: %s", role, name, exc)
        except Exception as exc:
            logger.warning("[sgl_npu_mega] %s collective %s unexpected error: %s", role, name, exc)
            fatal = exc
        if not all_admit(fatal is None):
            raise RuntimeError(f"GLM-5.3-Flash {role} collective {name} failed on a TP rank") from fatal

    plan_spec = None
    with phase("preflight", (*declines, ImportError)):
        import importlib

        provider_mod = importlib.import_module("sgl_npu_mega.operators.collectives.provider")
        from sglang.srt.layers.moe.utils import post_experts_reduction_group, post_experts_sum_is_one_all_reduce

        from sgl_npu_mega.operators.native.toolkit import _vector_core_count

        provider_type = provider_mod.NativeCollectives
        if (
            tp is parallel.attn_tp_group and post_experts_sum_is_one_all_reduce()
            and tp is post_experts_reduction_group() and tp.world_size == head.tp_size
            and head.num_embeddings_per_partition > 0
            and provider_type.supports_group(group := flash_tp_device_group(tp))
        ):
            reductions = ((hidden_shape, hidden_dtype), *extra_reduce_shapes)
            gathers = tuple(extra_gather_shapes)
            if include_gather:
                rows = hidden_shape[0] if gather_rows is None else gather_rows
                gathers = (((rows, head.num_embeddings_per_partition), logits_dtype), *gathers)
            reduce_samples = tuple(template.new_empty(s, dtype=d) for s, d in reductions)
            gather_samples = tuple(template.new_empty(s, dtype=d) for s, d in gathers)
            blocks = _vector_core_count(template.device.index) if template.device.type == "npu" else None
            with p2p_policy():
                policy = provider_mod.current_p2p_policy()
            plan_spec = (
                policy, blocks,
                tuple((tuple(s.shape), str(s.dtype)) for s in reduce_samples),
                tuple((tuple(s.shape), str(s.dtype)) for s in gather_samples),
            )
    if not all_admit(plan_spec is not None):
        return False
    # Agree on the full call sequence before the provider initializes any communicator.
    if not _tp_hashes_match(tp, plan_spec):
        logger.info("[sgl_npu_mega] %s collective preflight plan differs across TP ranks", role)
        return False

    with torch.no_grad(), p2p_policy():
        provider = None
        with phase("initialization"):
            provider = provider_type.create(group, agree=lambda state: _tp_hashes_match(tp, state))
        if not all_admit(provider is not None):
            return False
        signatures = []
        for method, samples in (("prepare_all_reduce", reduce_samples), ("prepare_all_gather", gather_samples)):
            for sample in samples:
                ready = False
                with phase("preparation"):
                    kernel = getattr(provider, method)(sample, group)
                    if kernel is None:
                        raise NotImplementedError(f"{method} declined the sample")
                    signatures.append((
                        getattr(kernel, "entry", None), _artifact_signature(getattr(kernel, "artifact", None)),
                        getattr(kernel, "blocks", None), bool(getattr(kernel, "sync_all", False)),
                        bool(getattr(kernel, "fixed_vector_lanes", False)),
                        tuple((shape, str(dtype)) for _, shape, dtype in getattr(kernel, "outputs", ())),
                    ))
                    ready = True
                if not all_admit(ready):
                    return False
        if signatures and not _tp_hashes_match(tp, signatures):
            logger.info("[sgl_npu_mega] %s collective algorithm agreement failed across TP ranks", role)
            return False
    return True


def prepare_verify_collectives(model, input_ids, *, include_gather: bool = True, p2p_policy=nullcontext) -> bool:
    """Prewarm hidden AllReduce and optional vocab AllGather communicators for Target Verify."""
    head, logits, rows = model.lm_head, model.logits_processor, input_ids.numel()
    logits_dtype = torch.float32 if logits.use_fp32_lm_head else head.weight.dtype
    return prepare_collectives(
        head, input_ids, (rows, head.weight.shape[-1]), torch.bfloat16, logits_dtype,
        role="Verify", include_gather=include_gather, p2p_policy=p2p_policy,
    )


@contextmanager
def capture_phase(vote, phase):
    """Finish local work on every rank before entering the next collective."""
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    agreed = vote(error is None)
    if error is not None:
        raise error
    if not agreed:
        raise RuntimeError(f"GLM-5.3-Flash {phase} failed on a TP rank")


@contextmanager
def publish_session(backend, key, entry, owned_keys, close, vote):
    """Make the candidate visible only after staging warmup and tuning succeed."""
    try:
        with capture_phase(vote, "session publication"):
            yield
    except Exception:
        try:
            backend._device_module.synchronize()
        finally:
            close()
        raise
    backend._sessions[key] = entry
    owned_keys.add(key)


def _static_tuning_config(enabled: bool | Callable[[], bool], vote) -> bool:
    config_error = None
    try:
        requested = bool(enabled() if callable(enabled) else enabled)
    except Exception as exc:
        config_error, requested = exc, False
    if not vote(config_error is None):
        raise ValueError("GLM-5.3-Flash invalid static tuning configuration on a TP rank") from config_error
    return requested


def run_static_tuning(
    shape_key, runtime, *, enabled: bool | Callable[[], bool] = True, post_warmup_hook=None, tag: str = "", admit=None,
) -> bool:
    """Coordinate bucket agreement across TP ranks and run Blade's native static tuning."""
    import torch.distributed as dist
    from sglang.srt.runtime_context import get_parallel

    from sgl_npu_mega.integration.routing import all_admit

    from sgl_npu_mega.integration.graph_backend import warmup_config

    _, count = warmup_config()
    vote, group = (all_admit if admit is None else admit), get_parallel().tp_group
    if not vote(bool(getattr(runtime, "_static_scheduling", True))):
        return False
    requested = _static_tuning_config(enabled, vote)
    tune = getattr(runtime, "run_with_static_tuning", None) if requested else None
    capable = count > 0 and callable(tune) and (
        group.world_size == 1
        or (dist.is_initialized() and group.world_size == dist.get_world_size() and dist.get_backend(group.cpu_group) == "gloo")
    )
    if not vote(capable):
        return False
    if group.world_size > 1 and not _tp_hashes_match(group, (shape_key, getattr(runtime, "graph_id", None), count)):
        logger.info("[sgl_npu_mega]%s static tuning declined for different TP graph buckets", f" {tag}" if tag else "")
        return False
    with capture_phase(vote, "static tuning"):
        tune()
    # The existing tuning launch is the first warmup. Never tune more than once.
    for _ in range(1, count):
        with capture_phase(vote, "Session warmup"):
            runtime.run()
    if post_warmup_hook is not None:
        post_warmup_hook()
    return True


def write_json_binding(npu_binding, report: dict[str, object], *, suffix: str = "", shape_key=None) -> None:
    """Write a model-defined JSON binding summary under ``MK_AUDIT_DIR``."""
    if not getattr(npu_binding, "audit", None):
        return
    try:
        if shape_key is not None:
            raw = repr(shape_key)
            # A digest distinguishes keys that collide after sanitizing or truncating.
            safe = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_")[:64] or "shape"
            suffix += f"-{safe}-{sha256(raw.encode('utf-8')).hexdigest()[:16]}"
        path = _audit_directory(npu_binding) / f"bind-{npu_binding.role}{suffix}.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    except Exception:
        logger.exception("[sgl_npu_mega] audit write_json_binding failed")
