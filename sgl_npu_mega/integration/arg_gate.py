"""Arg-time configuration gate: warn about an unsupported setup before weights load.

``prepare`` (see :mod:`sgl_npu_mega.integration.binding`) still owns every
check that needs the model instance or the KV pool. The pure-configuration half
of it, :func:`sgl_npu_mega.integration.policy.serving_config_failures`, needs
neither, so the same reasons can be listed at argument resolution instead of
minutes later after the weights are loaded.

The gate never fails startup. An unsupported configuration is warned about once
per distinct reason set and the host keeps serving with its native NPU path;
``prepare`` then declines the megakernel as it always did.

The gate wraps one host resolution step through the existing
``register_resolution_hook`` mechanism, always calling ``previous`` first so
the host's own step (and the NPU defaults it declares) still runs.

Importing this module and installing the hook stays free of ``torch``, ``bladert``
and model modules, so a CPU-only process pays nothing at plugin load. The
wrapper's own imports run inside the host resolution pipeline, which has
already imported both of them by then.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# The step this gate wraps. Everything it reads is final at this position: the
# steps after it only declare CUDA-graph, chunked-prefill, memory and
# embedding-mode settings. `handle_platform_defaults` is too early -- page_size
# is still declared after it (NPU defaults, `_page_size_default`, model
# overrides) and the speculative fields are resolved by
# `handle_speculative_decoding`.
STEP = "handle_other_validations"

_installed = False  # pylint: disable=invalid-name
# Reason sets already warned about in this process. Resolution runs once per
# record and a process resolves several, so without this the same warning would
# repeat for every record and every process that resolves arguments.
_warned: set[str] = set()
_warned_batch: set[str] = set()


def _architectures(server_args) -> tuple:
    """Architectures of the model this record resolves; empty when unknown.

    Reads the model configuration the host memoized on the record during an
    earlier resolution step. Nothing is built here, so an absent memo means
    "unknown" and the gate stays silent rather than guessing.
    """
    model_config = getattr(server_args, "_model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    return tuple(getattr(hf_config, "architectures", None) or ())


def _evaluate(server_args) -> tuple[list, list]:
    """Return (admission failures, batch fallback warnings) for this record."""
    from sglang.srt.arg_groups.model_override_base import resolved_view

    from .policy import serving_batch_warnings, serving_config_failures
    from .supported_models import SUPPORTED_MODELS

    # `resolved_view` layers the resolution declarations over the raw record,
    # which is what `prepare` reads, so both see the same values.
    cfg = resolved_view(server_args)
    if cfg.device != "npu":
        return [], []
    if not getattr(cfg, "enable_npu_megakernel", False):
        # Opt-in flag: without it the host never installs a megakernel.
        return [], []
    architectures = _architectures(server_args)
    if not architectures:
        # The host memoizes the model configuration during an earlier step. A
        # record without it cannot be classified, so stay silent rather than
        # guess; `prepare` still checks this record.
        logger.debug(
            "[sgl_npu_mega] arg-time config gate skipped: architectures unknown"
        )
        return [], []
    matched = next(
        (name for name in architectures if name in SUPPORTED_MODELS),
        None,
    )
    if matched is None:
        return [], []
    constraints = SUPPORTED_MODELS[matched].constraints
    role = "nextn" if matched.endswith("NextN") else "target"
    return (
        serving_config_failures(cfg, constraints=constraints, role=role),
        serving_batch_warnings(cfg, constraints=constraints, role=role),
    )


def _failures(server_args) -> list:
    """Every pure-configuration reason this record cannot run the megakernel."""
    return _evaluate(server_args)[0]


def _message(failures) -> str:
    """The warning text: every reason, then what the host does instead."""
    return (
        "the Ascend NPU megakernel cannot run this configuration; the host "
        "keeps serving with its native NPU path and `prepare` declines the "
        "megakernel:\n  - " + "\n  - ".join(failures)
    )


def _warn_once(failures) -> None:
    message = _message(failures)
    if message in _warned:
        return
    _warned.add(message)
    logger.warning("%s", message)


def _batch_message(warnings) -> str:
    """The warning text for batches that fall back while other shapes stay on MK."""
    return (
        "some configured batch sizes exceed the Ascend NPU megakernel limits; "
        "those shapes fall back to the host graph:\n  - " + "\n  - ".join(warnings)
    )


def _warn_batch_once(warnings) -> None:
    message = _batch_message(warnings)
    if message in _warned_batch:
        return
    _warned_batch.add(message)
    logger.warning("%s", message)


def _around(server_args, previous) -> None:
    """Run the host step, then warn about a configuration the megakernel cannot run."""
    previous(server_args)
    try:
        failures, batch_warnings = _evaluate(server_args)
    except Exception:
        # An unexpected host shape must not turn into a startup failure; the
        # same gates still run in `prepare`.
        logger.exception("[sgl_npu_mega] arg-time config gate could not read the config")
        return
    if failures:
        _warn_once(failures)
    if batch_warnings:
        _warn_batch_once(batch_warnings)


def install_arg_gate() -> bool:
    """Register the arg-time gate. Never raises and never writes env."""
    global _installed
    if _installed:
        return True
    try:
        from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook

        register_resolution_hook(STEP)(_around)
    except Exception:
        logger.exception("[sgl_npu_mega] arg-time config gate is not installed")
        return False
    _installed = True
    logger.info("[sgl_npu_mega] arg-time config gate installed on %s", STEP)
    return True


def reset_for_tests() -> None:
    """Reset module-level gate state (test isolation only)."""
    global _installed
    _installed = False
    _warned.clear()
    _warned_batch.clear()
