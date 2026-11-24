"""GLM-5.2 registration. The shared install gates live in integration."""

from sglang.kernels.plugin_kernels.npu.spec import MegakernelSpec

from sgl_npu_mega.integration.binding import open_role
from sgl_npu_mega.models.glm52.build import build_runtime
from sgl_npu_mega.models.glm52.handoff import accept, target_shape_ok


def prepare_target(runner, cfg):
    return open_role(
        runner,
        cfg,
        "target",
        accept=accept,
        shape_ok=target_shape_ok,
        build_runtime=build_runtime,
    )


def prepare_nextn(runner, cfg):
    return open_role(
        runner,
        cfg,
        "nextn",
        accept=accept,
        shape_ok=target_shape_ok,
        build_runtime=build_runtime,
    )


TARGET = MegakernelSpec("target", prepare_target)
NEXTN = MegakernelSpec("nextn", prepare_nextn)
