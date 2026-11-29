"""Register lazy architecture specs with SGLang's general plugin loader."""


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
