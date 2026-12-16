"""Contract between this plugin and the SGLang host it is served with.

Our side is asserted statically (AST), so the test runs on a CPU runner without
bladert, torch_npu or SGLang. The host side is probed instead of gated: it runs
wherever the three host modules that carry the NPU hooks import, which is the
case with the SGLang build this plugin is served with, and it skips itself,
naming what is missing, on a CPU runner whose stock SGLang does not have them.
``SGLANG_NPU_MEGA_HOST_CONTRACT=1`` keeps the strict mode: a host module that
does not import, or a host symbol that is missing, then fails the test instead
of skipping it.
"""

import ast
import importlib
import os
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def parse(rel: str) -> ast.Module:
    return ast.parse((ROOT / rel).read_text(encoding="utf-8"))


def top_level_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return names


def class_methods(tree: ast.Module, class_name: str) -> set[str]:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {
                child.name
                for child in node.body
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
    return set()


class PluginSurfaceTests(unittest.TestCase):
    """What the host calls into on our side."""

    def test_register_entry_point_exists(self):
        self.assertIn("register", top_level_names(parse("sgl_npu_mega/__init__.py")))

    def test_register_uses_the_host_spec_registry(self):
        source = (ROOT / "sgl_npu_mega/__init__.py").read_text(encoding="utf-8")
        self.assertIn("sglang.kernels.plugin_kernels.npu.spec", source)

    def test_register_binds_both_architectures(self):
        source = (ROOT / "sgl_npu_mega/__init__.py").read_text(encoding="utf-8")
        for architecture, path in (
            ("GlmMoeDsaForCausalLM", "sgl_npu_mega.models.glm52.spec:TARGET"),
            ("GlmMoeDsaForCausalLMNextN", "sgl_npu_mega.models.glm52.spec:NEXTN"),
        ):
            self.assertIn(architecture, source)
            self.assertIn(path, source)

    def test_spec_module_exposes_target_and_nextn(self):
        names = top_level_names(parse("sgl_npu_mega/models/glm52/spec.py"))
        self.assertLessEqual({"TARGET", "NEXTN"}, names)

    def test_graph_backend_surface(self):
        methods = class_methods(parse("sgl_npu_mega/integration/graph_backend.py"), "MegaGraphBackend")
        self.assertLessEqual({"capture_one", "replay", "cleanup"}, methods)

    def test_binding_surface(self):
        methods = class_methods(parse("sgl_npu_mega/integration/binding.py"), "Binding")
        self.assertLessEqual({"graph_backend", "target_route"}, methods)


HOST_MODULES = {
    "sglang.kernels.plugin_kernels.npu.spec": ("register",),
    "sglang.srt.kernel_plugins.npu": ("install_npu_megakernel",),
    "sglang.srt.model_executor.runner_backend.utils": ("resolve_decode_backend",),
}


def missing_host_modules() -> list[str]:
    """The host modules that cannot be imported here, each with its reason."""
    missing = []
    for module_name in HOST_MODULES:
        try:
            importlib.import_module(module_name)
        except Exception as exc:  # not installed, or a build that breaks on import
            missing.append(f"{module_name} ({type(exc).__name__}: {exc})")
    return missing


class HostContractTests(unittest.TestCase):
    """Runs wherever the host SGLang build with the NPU hooks is importable."""

    def setUp(self):
        missing = missing_host_modules()
        if not missing:
            return
        reason = "host modules are not importable here: " + "; ".join(missing)
        if os.environ.get("SGLANG_NPU_MEGA_HOST_CONTRACT") == "1":
            self.fail(reason)
        self.skipTest(reason)

    def test_host_symbols_exist(self):
        for module_name, symbols in HOST_MODULES.items():
            module = importlib.import_module(module_name)
            for symbol in symbols:
                self.assertTrue(hasattr(module, symbol), f"{module_name}.{symbol} is missing")


if __name__ == "__main__":
    unittest.main()
