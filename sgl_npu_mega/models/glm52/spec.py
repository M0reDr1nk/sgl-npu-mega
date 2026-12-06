"""GLM-5.2 registration. The shared install gates live in integration."""

from sglang.kernels.plugin_kernels.npu.spec import MegakernelSpec

from sgl_npu_mega.integration.binding import open_role
from sgl_npu_mega.integration.policy import ModelConstraints
from sgl_npu_mega.integration.preflight_log import log_failure
from sgl_npu_mega.models.glm52.build import build_runtime
from sgl_npu_mega.models.glm52.sglang_bridge import accept, target_shape_ok

GLM52_CONSTRAINTS = ModelConstraints(
    page_size=128,
    kv_cache_dtype="fp8_e4m3",
    tp_size=8,
)


def _prepare(label, runner, cfg):
    try:
        return open_role(
            runner,
            cfg,
            label,
            accept=accept,
            shape_ok=target_shape_ok,
            build_runtime=build_runtime,
            constraints=GLM52_CONSTRAINTS,
        )
    except Exception:
        log_failure(f"prepare_{label}")
        raise


def prepare_target(runner, cfg):
    """Prepare the Target provider for the runner configuration."""
    return _prepare("target", runner, cfg)


def prepare_nextn(runner, cfg):
    """Prepare the NextN provider for the runner configuration."""
    return _prepare("nextn", runner, cfg)

TARGET = MegakernelSpec("target", prepare_target)
NEXTN = MegakernelSpec("nextn", prepare_nextn)
