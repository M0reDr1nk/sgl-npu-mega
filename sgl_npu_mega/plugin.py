"""Register lazy architecture specs and install the SGLang-side hooks."""

from sgl_npu_mega.integration.draft_step import install_draft_step
from sgl_npu_mega.integration.profile_follow import install_profile_follow


def register() -> None:
    from sglang.kernels.plugin_kernels.npu.spec import register as register_spec

    register_spec(
        architecture="GlmMoeDsaForCausalLM",
        path="sgl_npu_mega.models.glm52.spec:TARGET",
    )
    register_spec(
        architecture="GlmMoeDsaForCausalLMNextN",
        path="sgl_npu_mega.models.glm52.spec:NEXTN",
    )
    install_profile_follow()
    install_draft_step()
