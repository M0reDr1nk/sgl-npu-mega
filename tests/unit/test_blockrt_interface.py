"""Keep the dependency on megakernel inside its declared interface surface.

Two things are pinned here:

* the ``blade`` modules this package is allowed to import, so a stray import
  of an implementation module fails here instead of in a device run;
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

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "sgl_npu_mega"

#: ``blade`` modules this package may import.
ALLOWED = {
    "blade",
    "blade.cann",
    "blade.graph.native",
    "blade.graph.profiling",
    "blade.graph.artifacts",
    "blade.graph.constants",
    "blade.graph.compile.shmem",
    "blade.graph.compile.graph_unit",
    "blade.graph.compile.scheduling",
    "blade.graph.capture",
    "blade.graph.capture.kernel",
    "blade.graph.capture.types",
    "blade.graph.capture.registry",
    "blade.graph.capture.dag",
    "blade.graph.cache.model",
    "blade.graph.ops",
    # Declaration-only ops share the process-lifetime Library with @register.
    "blade.graph.ops.base",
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
                    if alias.name == "blockrt" or alias.name.startswith("blockrt."):
                        found.setdefault(alias.name, set()).add(str(path.relative_to(ROOT)))
                    elif alias.name == "blade" or alias.name.startswith("blade."):
                        found.setdefault(alias.name, set()).add(str(path.relative_to(ROOT)))
                continue
            if module and (module == "blockrt" or module.startswith("blockrt.")
                           or module == "blade" or module.startswith("blade.")):
                found.setdefault(module, set()).add(str(path.relative_to(ROOT)))
    return found


class InterfaceSurfaceTests(unittest.TestCase):
    def test_only_declared_blockrt_modules_are_imported(self):
        imported = set(_modules_imported())
        self.assertEqual(
            sorted(name for name in imported if name == "blockrt" or name.startswith("blockrt.")),
            [],
            "the blockrt package is gone; import blade",
        )
        self.assertEqual(sorted(imported - ALLOWED), [], "undeclared blade import")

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
        self.assertEqual(broken, {}, "blade interface regressions")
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
