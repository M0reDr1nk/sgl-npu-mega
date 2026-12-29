"""Static AST guardrails enforcing package layer boundaries."""

from __future__ import annotations

import ast
import re
import unittest
from importlib.util import resolve_name
from pathlib import Path
from unittest.mock import patch

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "sgl_npu_mega"


def _imported_modules(py_file: Path) -> list[tuple[int, str]]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imports: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            package = ".".join(py_file.parent.relative_to(PACKAGE_ROOT.parent).parts)
            module = resolve_name("." * node.level + (node.module or ""), package)
            imports.extend((node.lineno, f"{module}.{alias.name}") for alias in node.names)
    return imports


def _collect_violations(subdir: str, forbidden_prefixes: tuple[str, ...]) -> list[str]:
    base = PACKAGE_ROOT / subdir
    violations: list[str] = []
    for path in [base] if base.is_file() else sorted(base.rglob("*.py")):
        rel = path.relative_to(PACKAGE_ROOT.parent)
        for lineno, module in _imported_modules(path):
            if any(
                module == prefix or module.startswith(prefix + ".")
                for prefix in forbidden_prefixes
            ):
                violations.append(f"{rel}:{lineno} imports {module}")
    return violations


class LayerBoundaryTests(unittest.TestCase):
    def test_integration_only_imports_model_constraints_modules(self):
        self.assertFalse(
            (PACKAGE_ROOT / "integration" / "models").exists(),
            "integration/ must not contain a models/ subdirectory",
        )
        # A model declares its serving constraints in its own package, and the
        # argument gate must read them without importing any implementation
        # module. Only models/<arch>/constraints.py is allowed across the layer.
        allowed = re.compile(r"^sgl_npu_mega\.models\.\w+\.constraints(\.\w+)?$")
        violations = []
        for path in sorted((PACKAGE_ROOT / "integration").rglob("*.py")):
            rel = path.relative_to(PACKAGE_ROOT.parent)
            for lineno, module in _imported_modules(path):
                if module.startswith("sgl_npu_mega.models") and not allowed.match(module):
                    violations.append(f"{rel}:{lineno} imports {module}")
        self.assertEqual(violations, [], "\n".join(violations))

    def test_layers_does_not_import_models_or_integration(self):
        violations = _collect_violations(
            "layers",
            ("sgl_npu_mega.models", "sgl_npu_mega.integration", "sglang"),
        )
        self.assertEqual(violations, [], "\n".join(violations))

    def test_operators_does_not_import_higher_layers(self):
        violations = _collect_violations(
            "operators",
            (
                "sgl_npu_mega.models",
                "sgl_npu_mega.integration",
                "sgl_npu_mega.layers",
            ),
        )
        self.assertEqual(violations, [], "\n".join(violations))

    def test_collectives_provider_does_not_import_native(self):
        violations = _collect_violations("operators/collectives/provider.py", ("sgl_npu_mega.operators.native",))
        self.assertEqual(violations, [], "\n".join(violations))

    def test_relative_imports_include_package_members(self):
        provider = PACKAGE_ROOT / "operators/collectives/provider.py"
        source = "from .. import native as ops\nfrom ...operators.native import swiglu\nfrom . import build"
        with patch.object(Path, "read_text", return_value=source):
            self.assertEqual(_imported_modules(provider), [
                (1, "sgl_npu_mega.operators.native"),
                (2, "sgl_npu_mega.operators.native.swiglu"),
                (3, "sgl_npu_mega.operators.collectives.build"),
            ])

    def test_parallel_module_is_standalone(self):
        from sgl_npu_mega.parallel import ExpertPartition, ParallelTopology

        topo = ParallelTopology.from_coords(ep_size=1, ep_rank=0, tp_size=8, tp_rank=3)
        self.assertEqual((topo.world_size, topo.world_rank), (8, 3))
        part = ExpertPartition(num_experts=256, ep_size=4, ep_rank=2)
        self.assertEqual((part.start, part.stop, part.local_id(130)), (128, 192, 2))


if __name__ == "__main__":
    unittest.main()
