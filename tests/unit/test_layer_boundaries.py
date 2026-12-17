"""Static AST guardrails enforcing package layer boundaries."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "sgl_npu_mega"


def _imported_modules(py_file: Path) -> list[tuple[int, str]]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imports: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append((node.lineno, node.module))
    return imports


def _collect_violations(subdir: str, forbidden_prefixes: tuple[str, ...]) -> list[str]:
    base = PACKAGE_ROOT / subdir
    violations: list[str] = []
    for path in sorted(base.rglob("*.py")):
        rel = path.relative_to(PACKAGE_ROOT.parent)
        for lineno, module in _imported_modules(path):
            if any(
                module == prefix or module.startswith(prefix + ".")
                for prefix in forbidden_prefixes
            ):
                violations.append(f"{rel}:{lineno} imports {module}")
    return violations


class LayerBoundaryTests(unittest.TestCase):
    def test_integration_has_no_models_directory_or_imports(self):
        self.assertFalse(
            (PACKAGE_ROOT / "integration" / "models").exists(),
            "integration/ must not contain a models/ subdirectory",
        )
        violations = _collect_violations("integration", ("sgl_npu_mega.models",))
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

    def test_flash_modules_stay_in_the_model_package(self):
        model = PACKAGE_ROOT / "models" / "glm53_flash"
        self.assertTrue((model / "glm53_flash_mtp_decoder.py").is_file())
        self.assertTrue((model / "__init__.py").is_file())
        for module in model.glob("*.py"):
            if module.name != "__init__.py":
                self.assertTrue(module.name.startswith("glm53_flash_"), module.name)
        self.assertFalse((PACKAGE_ROOT / "layers" / "mtp_decoder.py").exists())
        for path, symbol in (("layers/quant_linear.py", "native_mxfp8_expert_weights"),
                             ("integration/graph_backend.py", "P2PGraphOwner")):
            self.assertNotIn(symbol, (PACKAGE_ROOT / path).read_text(encoding="utf-8"))

    def test_parallel_module_is_standalone(self):
        from sgl_npu_mega.parallel import ExpertPartition, ParallelTopology

        topo = ParallelTopology.from_coords(ep_size=1, ep_rank=0, tp_size=8, tp_rank=3)
        self.assertEqual((topo.world_size, topo.world_rank), (8, 3))
        part = ExpertPartition(num_experts=256, ep_size=4, ep_rank=2)
        self.assertEqual((part.start, part.stop, part.local_id(130)), (128, 192, 2))


if __name__ == "__main__":
    unittest.main()
