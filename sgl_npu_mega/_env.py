"""Typed environment-variable parsing shared by the plugin."""

from __future__ import annotations

import os

_TRUE = frozenset(("true", "1", "yes", "y", "on"))
_FALSE = frozenset(("false", "0", "no", "n", "off"))


def _value(name: str) -> str | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    value = raw.strip()
    return value or None


def env_flag(name: str, *, default: bool = False, strict: bool = False) -> bool:
    """Parse a boolean environment switch.

    ``strict=True`` raises ``ValueError`` for an unrecognized value;
    otherwise the default is returned. Empty values count as unset.
    """
    value = _value(name)
    if value is None:
        return default
    normalized = value.lower()
    if normalized in _TRUE:
        return True
    if normalized in _FALSE:
        return False
    if strict:
        raise ValueError(
            f"Invalid value for {name}: {value!r}; expected one of "
            "'true/1/yes/y/on' or 'false/0/no/n/off'"
        )
    return default
