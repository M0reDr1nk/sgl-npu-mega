import inspect

import triton
import triton.language as tl

from blade.graph.capture.kernel import KernelBundle
from blade.graph.capture.types import KernelType, OpType


@triton.jit
def restore_ptr_from_b64(addr_b64, dtype):
    addr_b64 = tl.load(addr_b64)
    ptr = addr_b64.to(tl.pointer_type(dtype))
    ptr = tl.multiple_of(ptr, 16)
    return ptr


def megakernel(
    mega_kernel=None,
    op_type: OpType=None,
    kernel_type: KernelType=None,
    schema_fn=None,
    tiling_fn=None,
    mk_kernel: bool = True,
):
    """Decorator that records mega-kernel metadata and captures constexprs.

    Apply **above** ``@triton.autotune`` / ``@triton.jit``::

        @megakernel(mega_kernel=mega_kernel_fn, 
                    schema_fn=_schema, tiling_fn=_tiling)
        @triton.autotune(configs=[...], key=[...])
        @triton.jit
        def my_kernel(...): ...

    After decoration the kernel carries:

    * ``.kernelBundle`` — a ``KernelBundle`` linking the mega kernel,
      ``schema_fn``, ``tiling_fn``, and metadata for
      DAG capture / runtime dispatch.
    * ``.constexprs`` — merged dict of the **last call** explicit constexprs
      plus the autotuner's ``best_config.kwargs`` (when available).

    Both the mega kernel and the regular kernel share identical constexpr
    signatures, so the captured config applies directly to the mega kernel.
    """

    def decorator(kernel):
        # Walk to the base JITFunction (through Autotuner / Heuristics / wrappers)
        base_jit = kernel
        while not hasattr(base_jit, "params") and hasattr(base_jit, "fn"):
            base_jit = base_jit.fn

        constexpr_names = [p.name for p in base_jit.params if p.is_constexpr]
        sig = inspect.signature(base_jit.fn)

        bundle_name = getattr(mega_kernel, "__name__", "unknown")

        class MegaWrapper:
            def __init__(self, kernel):
                self._kernel = kernel
                self._last_constexpr: dict = {}

                self.__name__ = base_jit.__name__
                self.__signature__ = sig

                self.kernelBundle = KernelBundle(
                    kernel_fn=mega_kernel,
                    kernel_name=bundle_name,
                    op_type=op_type,
                    kernel_type=kernel_type,
                    schema_fn=schema_fn,
                    tiling_fn=tiling_fn,
                    mk_kernel=mk_kernel,
                )

            @property
            def constexprs(self) -> dict:
                """Merged constexprs: last-call explicit args + autotune best config."""
                # copy
                merged = dict(self._last_constexpr)
                best = getattr(self._kernel, "best_config", None)
                if best is not None:
                    merged.update(best.kwargs)
                return merged

            def __getattr__(self, name):
                return getattr(self._kernel, name)

            def __call__(self, *args, **kwargs):
                return self._kernel(*args, **kwargs)

            def __getitem__(self, grid):
                def launcher(*args, **kwargs):
                    bound = sig.bind_partial(*args, **kwargs)
                    bound.apply_defaults()
                    self._last_constexpr = {
                        n: bound.arguments[n]
                        for n in constexpr_names
                        if n in bound.arguments
                    }
                    return self._kernel[grid](*args, **kwargs)

                return launcher

        return MegaWrapper(kernel)

    return decorator