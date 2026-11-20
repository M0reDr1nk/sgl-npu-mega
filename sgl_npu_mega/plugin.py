"""SGLang general-plugin entry point. Registration does not initialize the device."""


def register():
    from sglang.kernels.plugin_kernels.npu.spec import register as register_spec

    for architecture, role in (
        ("GlmMoeDsaForCausalLM", "TARGET"),
        ("GlmMoeDsaForCausalLMNextN", "NEXTN"),
    ):
        register_spec(
            architecture=architecture, path=f"sgl_npu_mega.integration.glm52:{role}"
        )
