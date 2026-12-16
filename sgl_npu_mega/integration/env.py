"""Typed environment-variable parsing shared by the plugin."""

from __future__ import annotations

from sgl_npu_mega._env import _value, env_flag

__all__ = ["env_flag", "env_int", "warmup_enabled"]


def env_int(
    name: str,
    *,
    default: int = 0,
    minimum: int | None = None,
    maximum: int | None = None,
    strict: bool = False,
) -> int:
    """Parse an integer environment switch with optional bounds.

    ``strict=True`` raises ``ValueError`` for a non-integer or out-of-range
    value; otherwise the default is returned. Empty values count as unset.
    """
    value = _value(name)
    if value is None:
        return default
    try:
        parsed = int(value, 10)
    except ValueError:
        if strict:
            raise ValueError(
                f"Invalid value for {name}: {value!r}; expected an integer"
            ) from None
        return default
    if minimum is not None and parsed < minimum:
        if strict:
            raise ValueError(
                f"Invalid value for {name}: {parsed}; expected >= {minimum}"
            )
        return default
    if maximum is not None and parsed > maximum:
        if strict:
            raise ValueError(
                f"Invalid value for {name}: {parsed}; expected <= {maximum}"
            )
        return default
    return parsed


def warmup_enabled(name: str) -> bool:
    """Warmup is opt-out. Preserve its historical four explicit off values."""
    return (_value(name) or "").lower() not in ("0", "off", "false", "no")
