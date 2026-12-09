"""Ascend NPU MegaKernel plugin for SGLang."""

from sgl_npu_mega.paths import ensure_operator_home

def register():
    """Register provider paths and install the SGLang-side hooks.

    Only provider paths are registered here; model imports and device resource
    allocation are deferred until the host looks up the architecture. Profile
    following and the arg-time config gate are installed here, without loading
    the model. The accepted NextN binding installs its draft dispatch when the
    host creates the draft graph backend.
    """
    from sglang.kernels.plugin_kernels.npu.spec import register as register_spec

    register_spec(architecture="GlmMoeDsaForCausalLM", path="sgl_npu_mega.models.glm52.spec:TARGET")
    register_spec(
        architecture="GlmMoeDsaForCausalLMNextN",
        path="sgl_npu_mega.models.glm52.spec:NEXTN",
    )

    from sgl_npu_mega.integration.arg_gate import install_arg_gate
    from sgl_npu_mega.integration.profile_follow import install_profile_follow

    install_profile_follow()
    install_arg_gate()


__all__ = ["ensure_operator_home", "register"]
