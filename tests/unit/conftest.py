"""Resolve the MK page geometry for the unit suite.

``policy.page_slots()`` falls back to 128 pages and warns when SGLang's global
server args are unavailable, which is the case in every unit test, so any test
that consults the admission window would emit that warning. Only
``test_policy_constraints.PageSlotsFallbackTests`` is about the fallback: it
patches the reader itself and clears the cache in ``setUp``. Everything else
runs with a resolved geometry, so the warning does not leak into the gate.

``page_size`` 128 with a 16384-token context resolves to 128 pages, the same
window the fallback produces, so expectations that depend on the window (a
16385-token sequence being declined, for example) do not change.
"""

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sgl_npu_mega.integration import policy

RESOLVED_SERVER_ARGS = SimpleNamespace(page_size=128, context_length=16384)


@pytest.fixture(autouse=True, scope="session")
def plan_stream_switch_unset():
    """Keep the caller's plan stream switch out of the suite.

    ``serving_config_failures()`` reads ``SGLANG_ENABLE_OVERLAP_PLAN_STREAM``,
    so the tests that assert exact reason lists must not depend on the
    environment the gate happened to be started in. Tests that exercise the
    switch set it themselves.
    """
    os.environ.pop("SGLANG_ENABLE_OVERLAP_PLAN_STREAM", None)


@pytest.fixture(autouse=True, scope="session")
def resolved_page_geometry():
    policy._reset_page_geometry_cache()
    with patch(
        "sgl_npu_mega.integration.policy._read_server_args",
        return_value=RESOLVED_SERVER_ARGS,
    ):
        yield
    policy._reset_page_geometry_cache()
