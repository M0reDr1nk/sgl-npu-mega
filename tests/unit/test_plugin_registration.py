import subprocess
import sys
import textwrap
import unittest
from pathlib import Path


class PluginRegistrationTests(unittest.TestCase):
    def test_general_registration_only_records_lazy_specs(self):
        script = textwrap.dedent(
            """\
            import os
            import sys
            from types import ModuleType

            sys.path.insert(0, sys.argv[1])
            calls = []
            spec = ModuleType("sglang.kernels.plugin_kernels.npu.spec")
            spec.register = lambda **kw: calls.append((kw["architecture"], kw["path"]))
            sys.modules[spec.__name__] = spec

            original_environment = dict(os.environ)
            from sgl_npu_mega.plugin import register

            register()
            assert calls == [
                ("GlmMoeDsaForCausalLM", "sgl_npu_mega.models.glm52.spec:TARGET"),
                ("GlmMoeDsaForCausalLMNextN", "sgl_npu_mega.models.glm52.spec:NEXTN"),
            ], calls
            assert dict(os.environ) == original_environment
            runtime_modules = {"blade", "torch", "torch_npu", "sgl_npu_mega.models"}
            assert runtime_modules.isdisjoint(sys.modules)
            """
        )
        root = Path(__file__).resolve().parents[2]
        subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", script, str(root)], check=True
        )


if __name__ == "__main__":
    unittest.main()
