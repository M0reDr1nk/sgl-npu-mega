"""SGLang general-plugin entry point. Registration does not initialize the device."""

from sgl_npu_mega.paths import ensure_operator_home

ensure_operator_home()


def register():
    from sglang.kernels.plugin_kernels.npu.spec import register as register_spec
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    for architecture, role in (
        ("GlmMoeDsaForCausalLM", "TARGET"),
        ("GlmMoeDsaForCausalLMNextN", "NEXTN"),
    ):
        register_spec(
            architecture=architecture, path=f"sgl_npu_mega.models.glm52.spec:{role}"
        )
    HookRegistry.register(
        "sglang.srt.model_executor.runner_backend.utils.resolve_decode_backend",
        _around_resolve_decode_backend,
        HookType.AROUND,
    )


def _around_resolve_decode_backend(original, cuda_graph_runner):
    """Return the plugin graph backend on NPU when this binding accepts the runner.

    ``graph_backend`` returns ``None`` for memory saver and for runner types
    other than decode / EAGLE draft. Those calls keep the original backend.
    """
    model_runner = cuda_graph_runner.model_runner
    if getattr(model_runner, "device", None) != "npu":
        return original(cuda_graph_runner)
    binding = getattr(model_runner, "ascend_binding", None)
    if binding is None:
        return original(cuda_graph_runner)
    from sglang.srt.runtime_context import get_exec

    backend = binding.graph_backend(
        cuda_graph_runner, get_exec().features.enable_memory_saver
    )
    if backend is None:
        return original(cuda_graph_runner)
    return backend
