"""Check provider registration through SGLang's real general plugin loader."""

import unittest

try:  # host / NPU-only dependencies: the CPU unit gate must skip, not fail
    import sglang.kernels.plugin_kernels.npu.spec  # noqa: F401
    import sglang.srt.plugins  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires sglang.kernels.plugin_kernels.npu.spec, sglang.srt.plugins: {exc}") from exc

import tomllib
from importlib.metadata import EntryPoint, EntryPoints
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class PluginRegistrationTests(unittest.TestCase):
    def test_entry_points_follow_the_host_discovery_contract(self):
        root = Path(__file__).resolve().parents[2]
        config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        points = config["project"]["entry-points"]
        group = "sglang.srt.plugins"
        self.assertNotIn("sglang.srt.npu_megakernels", points)
        self.assertEqual(points[group], {"npu_megakernel": "sgl_npu_mega:register"})
        from sglang.kernels.plugin_kernels.npu import spec
        from sglang.srt import plugins

        providers = EntryPoints(EntryPoint(name, value, group)
                               for name, value in points[group].items())
        # Run the real loader and callback; only spec lookup substitutes models.
        with (
            patch.dict(spec._registry, clear=True),
            patch.object(plugins, "entry_points", return_value=providers) as discover,
            patch.object(plugins.envs.SGLANG_PLUGINS, "get", return_value=None),
            # Provider discovery is the subject here; the profile hook needs a
            # fully initialized scheduler and has its own tests.
            patch(
                "sgl_npu_mega.integration.profile_follow.install_profile_follow",
                return_value=True,
            ),
            patch(
                "sgl_npu_mega.integration.mxfp4_pad.install_mxfp4_odd_k_pad",
                return_value=True,
            ),
        ):
            loaded = plugins.load_plugins_by_group(group)
            callback, _ = loaded["npu_megakernel"]
            callback()
            callback()  # Repeated startup registration must stay unambiguous.
            discover.assert_called_with(group=group)
            for architecture, role, module_path, attribute in (
                ("GlmMoeDsaForCausalLM", "target", "glm52.spec", "TARGET"),
                ("GlmMoeDsaForCausalLMNextN", "nextn", "glm52.spec", "NEXTN"),
                ("Glm5NextForConditionalGeneration", "target", "glm53_flash.glm53_flash_spec", "TARGET"),
                ("Glm5NextForConditionalGenerationNextN", "nextn", "glm53_flash.glm53_flash_spec", "NEXTN"),
            ):
                expected = spec.MegakernelSpec(role, lambda resources, cfg: None)
                with patch.object(spec, "import_module", return_value=SimpleNamespace(
                    **{attribute: expected}
                )) as load:
                    self.assertIs(spec.find_spec(architecture), expected)
                    load.assert_called_once_with(f"sgl_npu_mega.models.{module_path}")
            self.assertIsNone(spec.find_spec("UnregisteredModel"))


if __name__ == "__main__":
    unittest.main()
