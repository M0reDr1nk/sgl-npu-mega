"""Typed environment-variable parsing shared by the plugin."""

from __future__ import annotations

import os

_TRUE = frozenset(("true", "1", "yes", "y", "on"))
_FALSE = frozenset(("false", "0", "no", "n", "off"))


def env_value(name: str) -> str | None:
    """Return the trimmed value of ``name``, or ``None`` when unset or blank."""
    raw = os.environ.get(name)
    if raw is None:
        return None
    value = raw.strip()
    return value or None


_value = env_value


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


def env_choice(
    name: str,
    *,
    default: str | None,
    choices: tuple[str, ...],
    strict: bool = True,
) -> str | None:
    """Parse an enum-like environment switch.

    Matching is case-insensitive after stripping. Empty values count as unset.
    ``strict=True`` raises ``ValueError`` for an unrecognized value.
    """
    value = _value(name)
    if value is None:
        return default
    normalized = value.lower()
    allowed = tuple(choice.lower() for choice in choices)
    if normalized in allowed:
        return choices[allowed.index(normalized)]
    if strict:
        expected = ", ".join(choices)
        raise ValueError(
            f"Invalid value for {name}: {value!r}; expected one of {expected}"
        )
    return default


def warmup_enabled(name: str) -> bool:
    """Return whether an opt-out warmup switch is enabled (default: True)."""
    return env_flag(name, default=True)
