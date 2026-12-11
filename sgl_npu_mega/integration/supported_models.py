"""Architectures this plugin serves, with the constraints the arg-time gate needs.

The gate runs while SGLang resolves arguments, before any model module is
imported. Importing ``models/<arch>/spec.py`` there would pull the model and
device stack into a step that is supposed to stay cheap, so the same values are
declared here as plain data and the model spec references its entry instead of
restating them. Adding a model means adding its architecture names here and
pointing its spec at the entry.
"""

from .policy import ModelConstraints

GLM52 = ModelConstraints(
    page_size=128,
    kv_cache_dtype="fp8_e4m3",
    tp_size=8,
)

SUPPORTED_MODELS: dict[str, ModelConstraints] = {
    "GlmMoeDsaForCausalLM": GLM52,
    "GlmMoeDsaForCausalLMNextN": GLM52,
}
