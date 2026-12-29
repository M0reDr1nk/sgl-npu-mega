"""SDK-backed A5 collective operators (AllReduce, AllGather, WaitTensor)."""

import torch

from bladert.graph.capture.node import OpNode
from bladert.graph.capture.registry import UnsupportedNativeCapture
from bladert.graph.compile.native_child import native_kernel_bundle

from ..native._helpers import register
from .provider import CollectiveKernel, NativeCollectives

_ALL_REDUCE = "_c10d_functional::all_reduce"
_ALL_GATHER = "_c10d_functional::all_gather_into_tensor"
_WAIT = "_c10d_functional::wait_tensor"


def supports_fixed_vector_lanes():
    """Probe Blade's bundle contract without compiling a kernel or exporting IPC memory."""
    try:
        from bladert.graph.capture.kernel import KernelBundle
    except ImportError:
        return False
    return hasattr(KernelBundle, "native_fixed_vector_lanes")


def _bind_args(function, args, kwargs):
    values = {arg.name: value for arg, value in zip(function._schema.arguments, args)}
    values.update(kwargs)
    return values[function._schema.arguments[0].name], values


def _resolve_provider(tensor, group_name):
    import torch.distributed as dist

    if tensor.device.type != "npu":
        return None, None
    if not dist.is_initialized():
        raise UnsupportedNativeCapture("A5 collective capture requires distributed initialization")
    from torch.distributed.distributed_c10d import _resolve_process_group

    group = _resolve_process_group(group_name)
    provider = NativeCollectives.create(group)
    if provider is None:
        raise UnsupportedNativeCapture("A5 collective capture requires an SDK HCCL provider")
    return group, provider


def _emit_collective_node(capture, label: str, device, group, provider, kernel: CollectiveKernel):
    outputs = [torch.empty(shape, dtype=dtype, device=device) for _, shape, dtype in kernel.outputs]
    plan = {
        "version": 1,
        "inputs": kernel.input_names,
        "repeat": kernel.blocks,
        "outputs": [
            dict(name=name, dtype=str(dtype).removeprefix("torch."), shape=shape, sizes=shape)
            for name, shape, dtype in kernel.outputs
        ],
    }
    bundle = native_kernel_bundle(kernel.artifact, {
        "abi": 4,
        "tile_plan": plan,
        "kernel": dict(
            name=kernel.entry,
            kernel_type="vector",
            blocks=kernel.blocks,
            workspace_sizes=kernel.workspace,
            native_resources=kernel.resources,
            sync_all=kernel.sync_all,
            **({"fixed_vector_lanes": True} if kernel.fixed_vector_lanes else {}),
        ),
    })
    if kernel.fixed_vector_lanes and not getattr(bundle, "native_fixed_vector_lanes", False):
        raise UnsupportedNativeCapture("P2P fixed Vector lanes require a matching Blade runtime")
    node = OpNode.from_capture(label, kernel.inputs, outputs, bundle)
    capture.record_collective(node, group, kernel.domain, provider, kernel.service)
    return outputs[0]


class _CollectiveOp:
    """Declarative wrapper connecting a Torch collective overload to a NativeCollectives prepare method."""

    def __init__(self, label: str, prepare_method: str, validate=None):
        self._label = label
        self._prepare_method = prepare_method
        self._validate = validate

    def capture_torch(self, capture, function, args, kwargs):
        tensor, values = _bind_args(function, args, kwargs)
        group, provider = _resolve_provider(tensor, values["group_name"])
        if provider is None:
            return NotImplemented
        if self._validate is not None:
            self._validate(tensor, group, values)
        try:
            kernel = getattr(provider, self._prepare_method)(tensor, group)
        except NotImplementedError as exc:
            raise UnsupportedNativeCapture(str(exc)) from exc
        return _emit_collective_node(capture, self._label, tensor.device, group, provider, kernel)


class _CollectiveWaitOp:
    """Pass through the tensor already produced by a captured collective node."""

    def capture_torch(self, capture, function, args, kwargs):
        tensor, _ = _bind_args(function, args, kwargs)
        return tensor if capture.is_collective_result(tensor) else NotImplemented


def collective_op(label: str, prepare_method: str, *, validate=None) -> _CollectiveOp:
    """Build a collective capture op backed by ``NativeCollectives.<prepare_method>``."""
    return _CollectiveOp(label, prepare_method, validate=validate)


def collective_wait() -> _CollectiveWaitOp:
    """Build a wait_tensor passthrough op for captured collectives."""
    return _CollectiveWaitOp()


def _check_all_reduce(_tensor, _group, values):
    if values["reduce_op"] != "sum":
        raise UnsupportedNativeCapture("Native AllReduce supports sum")


def _check_all_gather(tensor, group, values):
    import torch.distributed as dist

    if values["group_size"] != dist.get_world_size(group) or tensor.ndim == 0:
        raise UnsupportedNativeCapture("Native AllGather requires a matching group and a non-scalar tensor")


HcclAllReduce = register(
    _ALL_REDUCE,
    collective_op("HcclAllReduce", "prepare_all_reduce", validate=_check_all_reduce),
)
HcclAllGather = register(
    _ALL_GATHER,
    collective_op("HcclAllGather", "prepare_all_gather", validate=_check_all_gather),
)
HcclWaitTensor = register(_WAIT, collective_wait())
