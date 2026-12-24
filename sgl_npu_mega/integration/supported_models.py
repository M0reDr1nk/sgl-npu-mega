"""Lazy provider paths and serving constraints shared by registration and validation."""

from dataclasses import dataclass

from .policy import ModelConstraints


@dataclass(frozen=True)
class ModelProvider:
    spec_path: str
    constraints: ModelConstraints


GLM52 = ModelConstraints(
    page_size=128,
    kv_cache_dtype="fp8_e4m3",
    tp_size=8,
)

GLM53_FLASH = ModelConstraints(
    page_size=512,
    kv_cache_dtype="bfloat16",
    tp_size=8,
    tp_sizes=(1, 2, 4, 8),
    min_spec_steps=1,
    max_spec_steps=7,
)

DSV41_FLASH = ModelConstraints(
    page_size=128,
    kv_cache_dtype=("fp8_e4m3", "bfloat16", "auto"),
    tp_size=8,
    tp_sizes=(1, 2, 4, 8),
    min_spec_steps=0,
    max_spec_steps=7,
    speculative_algorithms=("NEXTN", "EAGLE", "DSPARK"),
)

SUPPORTED_MODELS = {
    "GlmMoeDsaForCausalLM": ModelProvider("sgl_npu_mega.models.glm52.spec:TARGET", GLM52),
    "GlmMoeDsaForCausalLMNextN": ModelProvider("sgl_npu_mega.models.glm52.spec:NEXTN", GLM52),
    "Glm5NextForConditionalGeneration": ModelProvider(
        "sgl_npu_mega.models.glm53_flash.glm53_flash_spec:TARGET", GLM53_FLASH
    ),
    "Glm5NextForConditionalGenerationNextN": ModelProvider(
        "sgl_npu_mega.models.glm53_flash.glm53_flash_spec:NEXTN", GLM53_FLASH
    ),
    "DeepseekV4ForCausalLM": ModelProvider(
        "sgl_npu_mega.models.dsv41_flash.spec:TARGET", DSV41_FLASH
    ),
    "DeepseekV4ForCausalLMDSpark": ModelProvider(
        "sgl_npu_mega.models.dsv41_flash.spec:NEXTN", DSV41_FLASH
    ),
}
