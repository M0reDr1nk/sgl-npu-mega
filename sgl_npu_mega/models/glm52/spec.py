"""GLM-5.2 registration. The shared install gates live in integration."""

from sglang.kernels.plugin_kernels.npu.spec import MegakernelSpec

from sgl_npu_mega.integration.binding import open_role
from sgl_npu_mega.models.glm52.build import build_runtime
from sgl_npu_mega.models.glm52.sglang_bridge import accept, target_shape_ok


def _prepare_role(runner, cfg, role):
    return open_role(
        runner,
        cfg,
        role,
        accept=accept,
        shape_ok=target_shape_ok,
        build_runtime=build_runtime,
    )


def prepare_target(runner, cfg):
    return _prepare_role(runner, cfg, "target")


def prepare_nextn(runner, cfg):
    return _prepare_role(runner, cfg, "nextn")

TARGET = MegakernelSpec("target", prepare_target)
NEXTN = MegakernelSpec("nextn", prepare_nextn)
