"""Runtime path helpers for the sgl-npu-mega plugin."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parent
_PKG_RUNTIME = _PKG_ROOT / "operators" / "runtime"

#: AscendC payload library. ``blockrt_ops.so`` is the pre-2026-12 name and is
#: still accepted for older payload directories; new builds emit
#: ``ascendc_ops.so``.
PAYLOAD_SO_NAME = "ascendc_ops.so"
LEGACY_PAYLOAD_SO_NAME = "blockrt_ops.so"
_PAYLOAD_SO_NAMES = (PAYLOAD_SO_NAME, LEGACY_PAYLOAD_SO_NAME)


def _payload_so(home: Path) -> Path | None:
    """Return the payload library under ``home``, new name first."""
    for name in _PAYLOAD_SO_NAMES:
        for candidate in (home / name, home / "lib" / name):
            if candidate.is_file():
                return candidate
    return None


@lru_cache(maxsize=1)
def packaged_ascendc_root() -> Path | None:
    """Return the AscendC payload packaged inside the wheel, if present."""
    for candidate in (
        _PKG_RUNTIME,
        _PKG_ROOT / "operators" / "ascendc",
        _PKG_ROOT / "ascendc",
    ):
        if _payload_so(candidate) is not None:
            return candidate
    return None


packaged_native_root = packaged_ascendc_root


def _has_payload_so(home: Path) -> bool:
    return _payload_so(home) is not None


def resolve_operator_home() -> Path:
    """AscendC payload root selected for this process.

    The installed wheel payload wins; a source checkout falls back to
    ``output/ascendc``. The result is published to BladeRT through
    :func:`bladert.graph.constants.set_operator_home`, not through the
    environment. A native-only install has no payload and keeps BladeRT's own
    resolution untouched.
    """
    packaged = packaged_ascendc_root()
    if packaged is not None:
        return packaged.resolve()
    return (_PKG_ROOT.parent / "output" / "ascendc").resolve()


def ascendc_payload_so() -> Path:
    """Locate the AscendC payload library for this process.

    The selected directory must match ``resolve_operator_home()`` so the
    Python extension cannot come from one payload while BladeRT resolves
    kernels from another.
    """
    home = resolve_operator_home()
    found = _payload_so(home)
    if found is not None:
        return found.resolve()
    candidates = tuple(
        home / name for name in _PAYLOAD_SO_NAMES
    ) + tuple(home / "lib" / name for name in _PAYLOAD_SO_NAMES)
    try:
        from bladert.graph.artifacts import (  # pylint: disable=import-outside-toplevel
            operator_blockrt_so,
        )

        ensure_operator_home()
        path = Path(operator_blockrt_so())
        if path.is_file():
            return path.resolve()
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"{PAYLOAD_SO_NAME} not found. Install a platform wheel or run "
        f"scripts/build.sh. Looked in: {searched}"
    )


#: Pre-2026-12 name of :func:`ascendc_payload_so`.
blockrt_ops_so = ascendc_payload_so


def declare_operator_objects(home: Path) -> None:
    """Bind kernel object names to absolute ``.o`` paths for this process."""
    objects: dict[str, str] = {}
    manifest = home / "artifacts.json"
    if manifest.is_file():
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = {}
        kernels = payload.get("kernels") if isinstance(payload, dict) else None
        if isinstance(kernels, dict):
            for name, rel in kernels.items():
                path = (home / str(rel)).resolve()
                if path.is_file():
                    objects[str(name)] = str(path)
    kernels_dir = home / "kernels"
    if kernels_dir.is_dir():
        for obj in sorted(kernels_dir.glob("*.o")):
            objects.setdefault(obj.stem, str(obj.resolve()))
    if not objects:
        return
    from bladert.graph import artifacts  # pylint: disable=import-outside-toplevel

    declare = getattr(artifacts, "declare", None)
    if declare is not None:
        declare(objects)


def ensure_operator_home() -> Path:
    """Publish the AscendC payload, if this install carries one.

    A native-only wheel has no AscendC payload; in that case leave BladeRT's
    native operator resolution untouched. The selected root is passed through
    BladeRT's configuration API so sgl-npu-mega and BladeRT do not coordinate
    through an environment variable.
    """
    home = resolve_operator_home()
    if _has_payload_so(home) or (home / "kernels").is_dir():
        from bladert.graph.constants import (  # pylint: disable=import-outside-toplevel
            set_operator_home,
        )

        set_operator_home(home)
        declare_operator_objects(home)
    return home


ensure_runtime_env = ensure_operator_home
resolve_mega_kernel_home = resolve_operator_home
