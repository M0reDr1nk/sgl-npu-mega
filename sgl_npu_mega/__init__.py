"""Ascend NPU MegaKernel plugin for SGLang."""

from sgl_npu_mega.paths import ensure_operator_home

def register():
    """Register provider paths and install the SGLang-side hooks.

    仅登记 provider 路径，模型导入和设备资源分配留到宿主按架构查询后。
    Profile 跟随和分步 draft 的钩子在这里安装，仍不加载模型。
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
