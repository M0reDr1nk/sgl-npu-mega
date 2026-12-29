"""Host graph fixtures that also run without the NPU SDK."""

import sys
from contextlib import ExitStack, contextmanager
from importlib import import_module
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

try:
    import triton  # noqa: F401  # Keep native Triton backend loaded outside temporary sys.modules patches.
except ImportError:  # pragma: no cover
    pass

_ROOT = Path(__file__).resolve().parents[3]


@contextmanager
def ascendc_wrapper(module_name, *, register_module=False, restore_parents=False):
    """Load a wrapper with SDK stubs and optional module registration."""
    package = "sgl_npu_mega.operators.ascendc"
    path = _ROOT / "sgl_npu_mega/operators/ascendc" / f"{module_name}.py"
    spec = spec_from_file_location(f"{package}.{module_name}", path)
    wrapper = module_from_spec(spec)
    stubs = {
        "bladert.graph.ops": NS(
            AscendCOp=object, CaptureResult=NS, KernelType=NS(AscendC_VEC=1),
            OpType=NS(register=str), register=lambda *a, **kw: lambda cls: cls,
        ),
        "bladert.graph.capture": NS(UnsupportedNativeCapture=ValueError),
        f"{package}._payload": NS(ASCENDC_OPS=None),
    }
    if register_module:
        stubs[spec.name] = wrapper
    scope = patch_modules(stubs) if restore_parents else patch.dict(sys.modules, stubs)
    with scope:
        spec.loader.exec_module(wrapper)
        yield wrapper


def _cpu_collectives():
    """Load the real collectives capture and provider modules under isolated SDK import stubs."""
    path = _ROOT / "sgl_npu_mega/operators/collectives/__init__.py"
    spec = spec_from_file_location("_cpu_ops.collectives", path)
    module = module_from_spec(spec)
    stubs = {
        spec.name: module,
        "_cpu_ops.native._helpers": NS(register=lambda name, handler: handler),
        "_cpu_ops._device": NS(_vector_core_count=Mock()),
        "torch_npu": NS(),
        "fcntl": NS(),
        "bladert.graph.capture.node": NS(OpNode=NS(from_capture=Mock())),
        "bladert.graph.capture.registry": NS(UnsupportedNativeCapture=type("UnsupportedNativeCapture", (RuntimeError,), {})),
        "bladert.graph.compile.native_child": NS(native_kernel_bundle=Mock()),
        "bladert.graph.compile.cache_paths": NS(CACHE_ROOT=Path(".")),
        "bladert.graph.compile.native_resources": NS(child_vector_resources=Mock()),
        "bladert.graph.compile.tiled_arguments": NS(tensor_layout=Mock()),
        "bladert.graph.ops.tiled": NS(_toolkit=Mock()),
    }
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


def collectives_module():
    """Return usable collective modules, automatically falling back to stub-loaded versions on CPU."""
    if all(find_spec(name) is not None for name in ("bladert", "torch_npu")):
        return import_module("sgl_npu_mega.operators.collectives")
    return _cpu_collectives()


@contextmanager
def patch_modules(mods):
    """Patch sys.modules while saving and restoring parent-package attribute bindings."""
    with ExitStack() as stack:
        parents = {name[:i] for name in mods for i, char in enumerate(name) if char == "."}
        for name in parents:
            if (parent := sys.modules.get(name)) is not None:
                stack.enter_context(patch.dict(vars(parent)))
        with patch.dict(sys.modules, mods):
            yield
