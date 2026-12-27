"""Ascend NPU MegaKernel plugin for SGLang."""

from sgl_npu_mega.paths import ensure_operator_home


def register():
    """Register provider paths and install the SGLang-side hooks.

    Only provider paths are registered here; model imports and device resource
    allocation are deferred until the host looks up the architecture. Profile
    following, the arg-time config gate, and the MXFP4 odd-K pad are installed
    here, without loading the model. The accepted NextN binding installs its
    draft dispatch when the host creates the draft graph backend.
    """
    from sglang.kernels.plugin_kernels.npu.spec import register as register_spec

    from sgl_npu_mega.integration.arg_gate import install_arg_gate
    from sgl_npu_mega.integration.mxfp4_pad import install_mxfp4_odd_k_pad
    from sgl_npu_mega.integration.profile_follow import install_profile_follow

    from sgl_npu_mega.integration.supported_models import SUPPORTED_MODELS

    for architecture, provider in SUPPORTED_MODELS.items():
        register_spec(architecture=architecture, path=provider.spec_path)

    install_profile_follow()
    install_arg_gate()
    install_mxfp4_odd_k_pad()


__all__ = ["ensure_operator_home", "register"]
