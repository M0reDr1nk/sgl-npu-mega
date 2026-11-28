"""Keep the dependency on megakernel inside its declared interface surface.

Two things are pinned here:

* the ``blockrt`` modules this package is allowed to import (the 12 categories
  agreed with megakernel), so a stray import of an implementation module fails
  here instead of in a device run;
* no access to private (underscore) capture fields, which are megakernel L3 and
  may change without notice — the public ``nodes`` / ``node_groups()`` surface
  exists for exactly that use.

Environment-gated modules (torch / shmem) are reported, not failed: this test
runs on hosts without the device stack too.
"""

from __future__ import annotations

import ast
import importlib
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "sgl_npu_mega"

#: ``blockrt`` modules this package may import (agreed interface surface).
ALLOWED = {
    "blockrt",
    "blockrt.artifacts",
    "blockrt.constants",
    "blockrt.dist.utils",
    "blockrt.opnode",
    "blockrt.opnode.kernel",
    "blockrt.opnode.types",
    "blockrt.runtime.graph_unit",
    "blockrt.runtime.model_cache",
    "blockrt.runtime.registry",
    "blockrt.runtime.tracer",
    "blockrt.scheduling",
}

#: Missing runtime dependency vs. a genuinely broken interface.
_ENV_TOKENS = (
    "No module named 'torch'",
    "No module named 'torch_npu'",
    "No module named 'shmem'",
    "No module named 'ash'",
    "No module named 'ascendmk",
    "No module named 'triton'",
)

#: Private capture members that must not be read (megakernel L3).
_PRIVATE_FIELDS = ("_nodes", "_segments", "_hosts", "_aliases")


def _modules_imported() -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for path in PACKAGE.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            module = None
            if isinstance(node, ast.ImportFrom) and node.module:
                module = node.module
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("blockrt"):
                        found.setdefault(alias.name, set()).add(str(path.relative_to(ROOT)))
                continue
            if module and module.startswith("blockrt"):
                found.setdefault(module, set()).add(str(path.relative_to(ROOT)))
    return found


class InterfaceSurfaceTests(unittest.TestCase):
    def test_only_declared_blockrt_modules_are_imported(self):
        imported = set(_modules_imported())
        self.assertEqual(sorted(imported - ALLOWED), [], "undeclared blockrt import")

    def test_every_declared_module_still_imports(self):
        """Import each module; skip on a missing runtime dependency only."""
        gated, broken = [], {}
        for name in sorted(ALLOWED):
            try:
                importlib.import_module(name)
            except Exception as exc:  # noqa: BLE001 - classification is the point
                message = str(exc)
                if any(token in message for token in _ENV_TOKENS):
                    gated.append(name)
                else:
                    broken[name] = message
        self.assertEqual(broken, {}, "blockrt interface regressions")
        if gated:
            print(f"\n[blockrt-interface] environment-gated: {gated}")

    def test_no_private_capture_fields_are_read(self):
        offenders = []
        for path in PACKAGE.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            for field in _PRIVATE_FIELDS:
                for match in re.finditer(rf"\.({re.escape(field)})\b", text):
                    line = text.count("\n", 0, match.start()) + 1
                    offenders.append(f"{path.relative_to(ROOT)}:{line} {match.group(1)}")
        self.assertEqual(offenders, [], "use cap.nodes / cap.node_groups() instead")


class PackagingContractTests(unittest.TestCase):
    def test_pin_tracks_the_supported_blade_distribution(self):
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        match = re.search(r'blade==([0-9][^"\s]*)', text)
        self.assertIsNotNone(match, "blade distribution pin missing")
        self.assertEqual(match.group(1), "0.3.1")


if __name__ == "__main__":
    unittest.main()
