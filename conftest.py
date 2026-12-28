"""Keep the configured ``filterwarnings`` entries at the front of the filters.

pytest applies ``filterwarnings`` from pyproject.toml at the start of every
phase, but torch and its dependencies prepend catch-all entries to
``warnings.filters`` while they are imported, for example
``('once', None, FutureWarning, None, 0)``. Those entries outrank the configured
ones for every warning raised after the import, so the configured filters are
re-applied after each call that touches the list. The entries themselves stay in
pyproject.toml; nothing here adds or widens a filter.
"""

from __future__ import annotations

import warnings

from _pytest.config import parse_warning_filter


def pytest_configure(config) -> None:
    applied = [
        parse_warning_filter(arg, escape=False) for arg in config.getini("filterwarnings")
    ]
    applied += [
        parse_warning_filter(arg, escape=True)
        for arg in (config.known_args_namespace.pythonwarnings or [])
    ]
    if not applied:
        return

    filterwarnings = warnings.filterwarnings

    def reapply() -> None:
        for entry in applied:
            filterwarnings(*entry)

    def wrap(original):
        def wrapper(*args, **kwargs):
            original(*args, **kwargs)
            reapply()

        return wrapper

    for name in ("filterwarnings", "simplefilter", "resetwarnings"):
        setattr(warnings, name, wrap(getattr(warnings, name)))
