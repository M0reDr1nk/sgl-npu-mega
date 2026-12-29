"""Registration index: architecture -> spec path, plus the model's own constraints.

Each model declares its serving constraints in its own package
(``models/<arch>/constraints.py``, pure data). This module only indexes them and
is the single place the argument gate reads, so adding a model means adding a
package, not editing a second copy of its constraints here.
"""

from dataclasses import dataclass

from sgl_npu_mega.models.glm52.constraints import GLM52

from .policy import ModelConstraints


@dataclass(frozen=True)
class ModelProvider:
    spec_path: str
    constraints: ModelConstraints


SUPPORTED_MODELS = {
    "GlmMoeDsaForCausalLM": ModelProvider("sgl_npu_mega.models.glm52.spec:TARGET", GLM52),
    "GlmMoeDsaForCausalLMNextN": ModelProvider("sgl_npu_mega.models.glm52.spec:NEXTN", GLM52),
}
