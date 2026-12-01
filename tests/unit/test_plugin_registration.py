"""Check provider discovery through the installed SGLang entry-point contract."""

import unittest
import tomllib
from importlib.metadata import EntryPoint, EntryPoints
from pathlib import Path
from unittest.mock import patch


class PluginRegistrationTests(unittest.TestCase):
    def test_entry_points_follow_the_host_discovery_contract(self):
        root = Path(__file__).resolve().parents[2]
        config = tomllib.loads((root / "pyproject.toml").read_text())
        points = config["project"]["entry-points"]
        group = "sglang.srt.npu_megakernels"
        self.assertNotIn("sglang.srt.plugins", points)
        self.assertEqual(points[group], {
            "GlmMoeDsaForCausalLM": "sgl_npu_mega.models.glm52.spec:TARGET",
            "GlmMoeDsaForCausalLMNextN": "sgl_npu_mega.models.glm52.spec:NEXTN",
        })
        # Use the real host discovery, without loading device-dependent models.
        # 复用宿主真实的发现逻辑，仅将设备模型加载替换为契约对象。
        from sglang.kernels.plugin_kernels.npu import spec

        providers = EntryPoints(EntryPoint(name, value, group)
                               for name, value in points[group].items())
        with patch.object(spec, "entry_points", return_value=providers) as discover:
            for architecture, role in (("GlmMoeDsaForCausalLM", "target"),
                                       ("GlmMoeDsaForCausalLMNextN", "nextn")):
                expected = spec.MegakernelSpec(role, lambda resources, cfg: None)
                with patch.object(EntryPoint, "load", return_value=expected):
                    self.assertIs(spec.find_spec(architecture), expected)
                discover.assert_called_with(group=group)
            self.assertIsNone(spec.find_spec("UnregisteredModel"))


if __name__ == "__main__":
    unittest.main()
