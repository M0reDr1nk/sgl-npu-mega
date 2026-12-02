"""Check provider registration through SGLang's real general plugin loader."""

import unittest
import tomllib
from importlib.metadata import EntryPoint, EntryPoints
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class PluginRegistrationTests(unittest.TestCase):
    def test_entry_points_follow_the_host_discovery_contract(self):
        root = Path(__file__).resolve().parents[2]
        config = tomllib.loads((root / "pyproject.toml").read_text())
        points = config["project"]["entry-points"]
        group = "sglang.srt.plugins"
        self.assertNotIn("sglang.srt.npu_megakernels", points)
        self.assertEqual(points[group], {"npu_megakernel": "sgl_npu_mega:register"})
        from sglang.kernels.plugin_kernels.npu import spec
        from sglang.srt import plugins

        providers = EntryPoints(EntryPoint(name, value, group)
                               for name, value in points[group].items())
        # Run the real loader and callback; only spec lookup substitutes models.
        # 运行宿主真实加载器及注册回调，仅在 spec 查询时替换模型导入。
        with (
            patch.dict(spec._registry, clear=True),
            patch.object(plugins, "entry_points", return_value=providers) as discover,
            patch.object(plugins.envs.SGLANG_PLUGINS, "get", return_value=None),
            # Provider discovery is the subject here; the profile and draft hooks
            # need a fully initialized scheduler and have their own tests.
            patch(
                "sgl_npu_mega.integration.profile_follow.install_profile_follow",
                return_value=True,
            ),
            patch(
                "sgl_npu_mega.integration.draft_step.install_draft_step",
                return_value=False,
            ),
        ):
            loaded = plugins.load_plugins_by_group(group)
            callback, _ = loaded["npu_megakernel"]
            callback()
            callback()  # Repeated startup registration must stay unambiguous.
            discover.assert_called_with(group=group)
            for architecture, role, attribute in (
                ("GlmMoeDsaForCausalLM", "target", "TARGET"),
                ("GlmMoeDsaForCausalLMNextN", "nextn", "NEXTN"),
            ):
                expected = spec.MegakernelSpec(role, lambda resources, cfg: None)
                with patch.object(spec, "import_module", return_value=SimpleNamespace(
                    **{attribute: expected}
                )) as load:
                    self.assertIs(spec.find_spec(architecture), expected)
                    load.assert_called_once_with("sgl_npu_mega.models.glm52.spec")
            self.assertIsNone(spec.find_spec("UnregisteredModel"))


if __name__ == "__main__":
    unittest.main()
