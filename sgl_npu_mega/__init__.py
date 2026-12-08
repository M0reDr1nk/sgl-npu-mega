"""Ascend NPU MegaKernel plugin for SGLang."""

from sgl_npu_mega.paths import ensure_operator_home

def register():
    """Register provider paths and install the SGLang-side hooks.

    Only provider paths are registered here; model imports and device resource
    allocation are deferred until the host looks up the architecture. Profile
    following and stepwise draft hooks are installed here, without loading the
    model.
    """
    from sglang.kernels.plugin_kernels.npu.spec import register as register_spec

    register_spec(architecture="GlmMoeDsaForCausalLM", path="sgl_npu_mega.models.glm52.spec:TARGET")
    register_spec(
        architecture="GlmMoeDsaForCausalLMNextN",
        path="sgl_npu_mega.models.glm52.spec:NEXTN",
    )

    from sgl_npu_mega.integration.draft_step import install_draft_step
    from sgl_npu_mega.integration.profile_follow import install_profile_follow

    install_profile_follow()
    install_draft_step()


__all__ = ["ensure_operator_home", "register"]
