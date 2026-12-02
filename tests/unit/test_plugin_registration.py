import subprocess
import sys
import textwrap
import unittest
from pathlib import Path


class PluginRegistrationTests(unittest.TestCase):
    def test_general_plugin_installs_profile_follow_and_declares_providers(self):
        script = textwrap.dedent(
            """\
            import os
            import sys
            import tomllib
            from pathlib import Path
            from types import ModuleType

            sys.path.insert(0, sys.argv[1])
            original_environment = dict(os.environ)
            calls = []
            spec_calls = []

            spec = ModuleType("sglang.kernels.plugin_kernels.npu.spec")
            spec.register = lambda **kw: spec_calls.append(
                (kw["architecture"], kw["path"])
            )
            sys.modules[spec.__name__] = spec

            import sgl_npu_mega.plugin as plugin

            plugin.install_profile_follow = lambda: calls.append("profile_follow")
            plugin.install_draft_step = lambda: calls.append("draft_step")
            plugin.register()
            assert spec_calls == [
                ("GlmMoeDsaForCausalLM", "sgl_npu_mega.models.glm52.spec:TARGET"),
                ("GlmMoeDsaForCausalLMNextN", "sgl_npu_mega.models.glm52.spec:NEXTN"),
            ], spec_calls
            assert calls == ["profile_follow", "draft_step"], calls
            assert dict(os.environ) == original_environment
            runtime_modules = {"blade", "torch", "torch_npu", "sgl_npu_mega.models"}
            assert runtime_modules.isdisjoint(sys.modules)

            entry_points = tomllib.loads(
                (Path(sys.argv[1]) / "pyproject.toml").read_text()
            )["project"]["entry-points"]["sglang.srt.npu_megakernels"]
            assert entry_points == {
                "GlmMoeDsaForCausalLM": "sgl_npu_mega.models.glm52.spec:TARGET",
                "GlmMoeDsaForCausalLMNextN": "sgl_npu_mega.models.glm52.spec:NEXTN",
            }, entry_points
            """
        )
        root = Path(__file__).resolve().parents[2]
        subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", script, str(root)], check=True
        )


if __name__ == "__main__":
    unittest.main()
