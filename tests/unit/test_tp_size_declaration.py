"""Declared constraints must stay pure data and match what is implemented.

Every model declares its serving constraints in ``models/<arch>/constraints.py``.
Three properties matter:

* the module is imported while SGLang resolves arguments, so it must not pull
  torch, bladert, sglang, model implementation code, or any other plugin module
  (only ``integration.policy``, which defines ``ModelConstraints``);
* importing the supported-model index must stay device-free;
* the declared TP sizes must be among the world sizes the collective layer
  actually accepts, so the admission gate can never be wider than the
  implementation.

The scans are source-level so they also run on a CPU-only runner.
"""

import ast
import pathlib
import re
import subprocess
import sys
import unittest

from sgl_npu_mega.integration.supported_models import SUPPORTED_MODELS

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODELS = ROOT / "sgl_npu_mega" / "models"
PROVIDER = ROOT / "sgl_npu_mega" / "operators" / "collectives" / "provider.py"
_WORLD_SIZE_RE = re.compile(r"get_world_size\(group\)\s+not in\s*\(([^)]*)\)")
_FORBIDDEN_ROOTS = ("torch", "bladert", "sglang")
_ALLOWED_PLUGIN_MODULES = ("sgl_npu_mega.integration.policy",)


def _collective_world_sizes() -> set[int]:
    matches = _WORLD_SIZE_RE.findall(PROVIDER.read_text(encoding="utf-8"))
    assert len(matches) == 1, f"expected one world-size guard, found {len(matches)}"
    return {int(value.strip()) for value in matches[0].split(",") if value.strip()}


def _imports(path: pathlib.Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.append(node.module or "")
    return modules


class DeclaredConstraintTests(unittest.TestCase):
    def test_declared_tp_sizes_are_supported_by_collectives(self):
        supported = _collective_world_sizes()
        self.assertTrue(supported)
        for architecture, provider in SUPPORTED_MODELS.items():
            constraints = provider.constraints
            declared = constraints.declared_tp_sizes()
            self.assertTrue(declared)
            self.assertIn(constraints.tp_size, declared)
            for size in declared:
                self.assertIn(
                    size,
                    supported,
                    f"{architecture} declares tp_size {size}, collectives support {sorted(supported)}",
                )

    def test_launcher_fallback_matches_the_declaration(self):
        scripts = ROOT / "scripts"
        fallback = re.search(r'constraints_line="(page_size=[^"]+)"', (scripts / "launch.sh").read_text(encoding="utf-8"))
        self.assertIsNotNone(fallback)
        result = subprocess.run(
            [sys.executable, str(scripts / "model_constraints.py"), "GlmMoeDsaForCausalLM"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(result.stdout.strip(), fallback.group(1))

    def test_constraint_modules_stay_pure_data(self):
        modules = sorted(MODELS.glob("*/constraints.py"))
        self.assertTrue(modules, "every model must declare its own constraints")
        for path in modules:
            for module in _imports(path):
                root = module.split(".", 1)[0]
                self.assertNotIn(
                    root,
                    _FORBIDDEN_ROOTS,
                    f"{path.relative_to(ROOT)} imports {module}",
                )
                if module.startswith("sgl_npu_mega"):
                    self.assertIn(
                        module,
                        _ALLOWED_PLUGIN_MODULES,
                        f"{path.relative_to(ROOT)} imports {module}; a constraints "
                        "module may only depend on integration.policy",
                    )

    def test_model_packages_stay_import_light(self):
        packages = [MODELS / "__init__.py", *sorted(MODELS.glob("*/__init__.py"))]
        for path in packages:
            for module in _imports(path):
                self.assertNotIn(
                    module.split(".", 1)[0],
                    _FORBIDDEN_ROOTS,
                    f"{path.relative_to(ROOT)} imports {module}",
                )

    def test_importing_the_index_stays_device_free(self):
        code = (
            "import sys; import sgl_npu_mega.integration.supported_models as m;"
            "assert m.SUPPORTED_MODELS;"
            "assert 'torch' not in sys.modules, 'torch imported';"
            "assert 'bladert' not in sys.modules, 'bladert imported';"
            "assert 'sglang' not in sys.modules, 'sglang imported'"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_batch_limits_are_declared_on_constraints(self):
        for architecture, provider in SUPPORTED_MODELS.items():
            constraints = provider.constraints
            self.assertEqual(
                constraints.max_batch_size,
                16,
                f"{architecture} must declare max_batch_size=16",
            )
            self.assertEqual(
                constraints.max_verify_tokens,
                128,
                f"{architecture} must declare max_verify_tokens=128",
            )


if __name__ == "__main__":
    unittest.main()
