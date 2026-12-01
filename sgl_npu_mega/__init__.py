"""Ascend NPU MegaKernel plugin for SGLang."""

from sgl_npu_mega.paths import ensure_operator_home

def register():
    """Register provider paths without loading models or allocating device state.

    仅登记 provider 路径，模型导入和设备资源分配留到宿主按架构查询后。
    """
    from sglang.kernels.plugin_kernels.npu.spec import register as register_spec

    register_spec(architecture="GlmMoeDsaForCausalLM", path="sgl_npu_mega.models.glm52.spec:TARGET")
    register_spec(architecture="GlmMoeDsaForCausalLMNextN", path="sgl_npu_mega.models.glm52.spec:NEXTN")


__all__ = ["ensure_operator_home", "register"]
