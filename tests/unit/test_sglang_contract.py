"""Contract between this plugin and the SGLang host it is served with.

Static checks and lightweight fakes exercise the plugin on CPU without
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
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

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

    def test_registration_uses_lazy_model_descriptors(self):
        from sgl_npu_mega import register
        from sgl_npu_mega.integration.policy import ModelConstraints
        from sgl_npu_mega.integration.supported_models import ModelProvider, SUPPORTED_MODELS

        provider = ModelProvider("example.spec:TARGET", ModelConstraints(64, "bf16", 4))
        registry = Mock()
        with (
            patch.dict(SUPPORTED_MODELS, ExampleTarget=provider),
            patch.dict(sys.modules, {
                "sglang.kernels.plugin_kernels.npu.spec": SimpleNamespace(register=registry)
            }),
            patch("sgl_npu_mega.integration.arg_gate.install_arg_gate"),
            patch("sgl_npu_mega.integration.profile_follow.install_profile_follow"),
            patch("sgl_npu_mega.integration.mxfp4_pad.install_mxfp4_odd_k_pad"),
        ):
            register()
        self.assertEqual(
            {c.kwargs["architecture"]: c.kwargs["path"] for c in registry.call_args_list},
            {
                "GlmMoeDsaForCausalLM": "sgl_npu_mega.models.glm52.spec:TARGET",
                "GlmMoeDsaForCausalLMNextN": "sgl_npu_mega.models.glm52.spec:NEXTN",
                "Glm5NextForConditionalGeneration": "sgl_npu_mega.models.glm53_flash.glm53_flash_spec:TARGET",
                "Glm5NextForConditionalGenerationNextN": "sgl_npu_mega.models.glm53_flash.glm53_flash_spec:NEXTN",
                "DeepseekV4ForCausalLM": "sgl_npu_mega.models.dsv41_flash.spec:TARGET",
                "DeepseekV4ForCausalLMDSpark": "sgl_npu_mega.models.dsv41_flash.spec:NEXTN",
                "ExampleTarget": "example.spec:TARGET",
            },
        )

    def test_target_only_model_uses_its_own_constraints(self):
        from sgl_npu_mega.integration import arg_gate
        from sgl_npu_mega.integration.policy import ModelConstraints
        from sgl_npu_mega.integration.supported_models import ModelProvider, SUPPORTED_MODELS

        provider = ModelProvider("example.spec:TARGET", ModelConstraints(64, "bf16", 4))
        config = SimpleNamespace(device="npu", enable_npu_megakernel=True)
        host = SimpleNamespace(resolved_view=lambda _: config)
        with (
            patch.dict(SUPPORTED_MODELS, ExampleTarget=provider),
            patch.dict(sys.modules, {"sglang.srt.arg_groups.model_override_base": host}),
            patch.object(arg_gate, "_architectures", return_value=("ExampleTarget",)),
            patch("sgl_npu_mega.integration.policy.serving_config_failures") as check,
        ):
            arg_gate._failures(config)
        check.assert_called_once_with(config, constraints=provider.constraints)

    def test_binding_audit_is_optional(self):
        import torch

        from sgl_npu_mega import integration

        host = {
            "sglang.kernels.plugin_kernels.npu.spec": Mock(),
            "sglang.srt.environ": Mock(),
            "sglang.srt.model_executor.runner.decode_cuda_graph_runner": Mock(),
            "sglang.srt.runtime_context": Mock(),
            "sglang.srt.speculative.eagle_draft_cuda_graph_runner": Mock(),
        }
        with patch.dict(vars(integration)), patch.dict(sys.modules, host):
            from sgl_npu_mega.integration import binding

        bridge = SimpleNamespace(binding_layout=Mock(return_value={"model": "example"}))
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, MK_AUDIT_DIR=directory),
            patch.object(binding, "check_tp_routing"),
            patch.object(binding, "get_parallel", return_value=SimpleNamespace(tp_rank=2)),
        ):
            provider = binding.Binding(
                "target", "stepwise", 7, object(), build_runtime=Mock(), constraints=Mock()
            )
            model = torch.nn.Linear(2, 2)
            provider.build(model)
            self.assertFalse(list(Path(directory).iterdir()))

            provider.bridge = bridge
            provider.build(model)
            bridge.binding_layout.assert_called_once_with(provider.runtime)
            self.assertEqual(
                json.loads((Path(directory) / "tp2/bind-target.json").read_text()),
                {"model": "example"},
            )

    def test_spec_module_exposes_target_and_nextn(self):
        binding = parse("sgl_npu_mega/integration/binding.py")
        gate = next(n for n in binding.body if isinstance(n, ast.FunctionDef) and n.name == "open_role")
        for name in ("glm52/spec", "glm53_flash/glm53_flash_spec"):
            spec = parse(f"sgl_npu_mega/models/{name}.py")
            self.assertLessEqual({"TARGET", "NEXTN"}, top_level_names(spec))
            for node in ast.walk(spec):
                if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("sgl_npu_mega."):
                    path = ROOT.joinpath(*node.module.split("."))
                    self.assertTrue(path.with_suffix(".py").is_file() or path.is_dir(), node.module)
                if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "open_role":
                    self.assertEqual({kw.arg for kw in node.keywords}, {kw.arg for kw in gate.args.kwonlyargs})

    def test_graph_backend_surface(self):
        methods = class_methods(parse("sgl_npu_mega/integration/graph_backend.py"), "MegaGraphBackend")
        self.assertLessEqual({"capture_one", "can_run", "replay", "cleanup"}, methods)

    def test_binding_surface(self):
        methods = class_methods(parse("sgl_npu_mega/integration/binding.py"), "Binding")
        self.assertLessEqual({"graph_backend", "target_route"}, methods)


class RunnerPoolTests(unittest.TestCase):
    def setUp(self):
        import sgl_npu_mega.integration as integration

        stubs = {
            "sglang.kernels.plugin_kernels.npu.spec": SimpleNamespace(Decline=Mock()),
            "sglang.srt.environ": SimpleNamespace(envs=SimpleNamespace(SGLANG_ENABLE_OVERLAP_PLAN_STREAM=SimpleNamespace(get=lambda: False))),
            "sglang.srt.runtime_context": SimpleNamespace(get_parallel=Mock()),
            "sglang.srt.model_executor.runner.decode_cuda_graph_runner": SimpleNamespace(DecodeCudaGraphRunner=object),
            "sglang.srt.speculative.eagle_draft_cuda_graph_runner": SimpleNamespace(EAGLEDraftCudaGraphRunner=object),
        }
        missing = {name: mod for name, mod in stubs.items() if name not in sys.modules and importlib.util.find_spec("sglang") is None}
        if missing:
            self.enterContext(patch.dict(sys.modules, missing))
            self.enterContext(patch.dict(vars(integration)))
            sys.modules.pop("sgl_npu_mega.integration.binding", None)
        self.binding = importlib.import_module("sgl_npu_mega.integration.binding")

    def test_dispatch_logging(self):
        binding = self.binding.Binding("target", "fused", 5, Mock(), constraints=Mock())
        binding.dispatch_log_every = 3
        with patch.object(self.binding, "_current_rank", return_value=0) as rank:
            for route in ("verify", "verify", "draft", "verify", "draft", "draft"):
                binding.hit(route, shape=16)
            self.assertEqual((binding.dispatch_counts, rank.call_count), ({"verify": 3, "draft": 3}, 3))

    def test_audit_failure_is_optional_and_build_failure_restores_weight_policy(self):
        import torch

        module = self.binding
        bridge = Mock()
        bridge.binding_layout.side_effect = RuntimeError("snapshot")
        binding = module.Binding("target", "fused", 5, bridge, constraints=Mock(), build_runtime=Mock())
        binding.audit = "unused"
        with patch.object(module, "check_tp_routing"):
            with self.assertLogs(module.logger, "ERROR"):
                binding.build(torch.nn.Linear(2, 2))
            self.assertIsNotNone(binding.runtime)
            for initial in (None, "existing", "absent"):
                model = torch.nn.Linear(2, 2)
                if initial != "absent":
                    model._derived_weight_cache_error = initial
                with patch.object(binding, "_write_audit", side_effect=RuntimeError("failed")), self.assertRaises(RuntimeError):
                    binding.build(model)
                self.assertIsNone(binding.runtime)
                self.assertEqual(getattr(model, "_derived_weight_cache_error", "absent"), initial)

    def test_host_weight_rollback(self):
        import torch

        binding = self.binding
        model = torch.nn.Linear(2, 2)
        model.register_buffer("scratch", torch.ones(2), persistent=False)
        before = binding._weight_storages(model)
        for replacement in (model.scratch.clone(), None):
            model.scratch = replacement
            with self.assertRaisesRegex(RuntimeError, "scratch"):
                binding._assert_host_weights_intact(model, before)
        runtime = binding.Binding("target", "fused", 5, Mock(), constraints=Mock(),
                                  build_runtime=lambda m, **kw: (setattr(m, "weight", None), SimpleNamespace())[1])
        with patch.object(binding, "check_tp_routing") as check, self.assertRaisesRegex(RuntimeError, "weight"):
            runtime.build(model)
        check.assert_called_once_with(vote_mode=runtime.vote_mode, pd_decode=runtime.pd_decode)
        self.assertIsNone(runtime.runtime)

    def test_pool_is_required_and_passed_by_identity_for_both_roles(self):
        binding = self.binding
        cfg = SimpleNamespace(speculative_num_steps=5, disaggregation_mode="null")
        with (
            patch.object(binding, "serving_config_failures", return_value=[]),
            patch.object(binding, "mk_draft_enabled", return_value=True),
            patch.object(binding, "draft_mode", return_value="fused"),
            patch.object(binding, "Binding"),
        ):
            for role in ("target", "nextn"):
                runner = SimpleNamespace(physical_slots=True, model=object())
                accept = Mock(return_value=([], object()))
                kwargs = dict(accept=accept, build_runtime=Mock(), constraints=Mock())
                with self.subTest(role=role), self.assertRaisesRegex(AttributeError, "token_to_kv_pool"):
                    binding.open_role(runner, cfg, role, **kwargs)
                accept.assert_not_called()
                runner.token_to_kv_pool = object()
                binding.open_role(runner, cfg, role, **kwargs)
                accept.assert_called_once_with(runner.model, runner.token_to_kv_pool, draft=role == "nextn")


HOST_MODULES = {
    "sglang.kernels.plugin_kernels.npu.spec": ("register", "find_spec", "MegakernelSpec", "PreparationView", "Decline"),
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

    def test_install_entry_points(self):
        package = importlib.import_module("sglang.srt.kernel_plugins.npu")
        self.assertTrue(callable(getattr(package, "install_npu_megakernel", None)))
        binding = importlib.import_module("sglang.srt.kernel_plugins.npu.binding")
        self.assertTrue(callable(getattr(binding, "install_megakernels", None)))

    def test_draft_dispatch_surface(self):
        runtime = importlib.import_module("sglang.srt.speculative.eagle_megakernel").EagleDraftRuntime
        runner = importlib.import_module("sglang.srt.speculative.eagle_draft_cuda_graph_runner").EAGLEDraftCudaGraphRunner
        for name in ("bind_draft_graphs", "begin_draft_round"):
            self.assertTrue(callable(getattr(runtime, name, None)), name)
        for name in ("can_run_graph", "_make_graph_key", "_sampling_variant", "_resolve_attention_variant"):
            self.assertTrue(callable(getattr(runner, name, None)), name)

    def test_host_symbols_exist(self):
        for module_name, symbols in HOST_MODULES.items():
            module = importlib.import_module(module_name)
            for symbol in symbols:
                self.assertTrue(hasattr(module, symbol), f"{module_name}.{symbol} is missing")

    def test_tp_routing_checked_before_runtime_build(self):
        import torch

        from sgl_npu_mega.integration import routing
        from sgl_npu_mega.integration.binding import Binding
        from sgl_npu_mega.integration.supported_models import GLM52

        model = torch.nn.Linear(2, 2)
        builder = Mock()
        with patch.dict(os.environ, SGLANG_NPU_MK_TP_VOTE="always"):
            binding = Binding(
                "target", "stepwise", 7, Mock(), build_runtime=builder, constraints=GLM52
            )
        parallel = SimpleNamespace(tp_group=SimpleNamespace(cpu_group=object()))

        def gather(configs, local, *, group):
            self.assertIs(group, parallel.tp_group.cpu_group)
            self.assertEqual(local, ("always", False))
            configs[:] = [local, peer]

        with (
            patch.object(routing, "get_parallel", return_value=parallel),
            patch.object(routing.dist, "get_world_size", return_value=2),
            patch.object(routing.dist, "all_gather_object", side_effect=gather),
        ):
            for peer in (("replicated", False), ("always", True)):
                with self.subTest(peer=peer):
                    with self.assertRaisesRegex(RuntimeError, "TP ranks"):
                        binding.build(model)
                    builder.assert_not_called()
            peer = ("always", False)
            binding.build(model)
            builder.assert_called_once_with(model, draft=False)

    def test_draft_graph_admission_is_bound_once_per_runner(self):
        from sgl_npu_mega.integration.draft import NpuEagleDraftRuntime

        for mode in ("stepwise", "fused"):
            with self.subTest(mode=mode):
                binding = SimpleNamespace(draft_mode=mode, pd_decode=False)
                runtime = NpuEagleDraftRuntime(Mock(), binding)
                first, second = Mock(), Mock()
                runtime.bind_draft_graphs(first)
                installed = first.can_run_graph
                runtime.bind_draft_graphs(second)
                runtime.bind_draft_graphs(first)
                self.assertIs(first.can_run_graph, installed)
                first.backend = Mock()
                for runner in (first, second):
                    batch = SimpleNamespace()
                    with patch.object(
                        runtime, "_prepare_stepwise", return_value=False
                    ) as prepare:
                        runner.can_run_graph(batch)
                        if mode == "stepwise":
                            prepare.assert_called_once_with(runner, runner.backend, batch)
                        else:
                            self.assertIs(runtime._prepared_batch, batch)

                replacement = NpuEagleDraftRuntime(Mock(), binding)
                replacement.bind_draft_graphs(first)
                self.assertIs(first.can_run_graph.__wrapped__, installed.__wrapped__)

    def test_runtime_build_blocks_online_updates_without_replacing_a_guard(self):
        import torch

        from sgl_npu_mega.integration import binding
        from sgl_npu_mega.integration.supported_models import GLM52

        with patch.object(binding, "check_tp_routing"):
            for role in ("target", "nextn"):
                model = torch.nn.Linear(2, 2)
                provider = binding.Binding(
                    role, "stepwise", 7, Mock(), build_runtime=Mock(), constraints=GLM52
                )
                provider.build(model)
                self.assertIn("megakernel", model._derived_weight_cache_error)
                model._derived_weight_cache_error = "existing restriction"
                provider.build(model)
                self.assertEqual(model._derived_weight_cache_error, "existing restriction")

    def test_host_weight_guard_checks_each_original_key(self):
        import torch

        from sgl_npu_mega.integration.binding import _assert_host_weights_intact, _weight_storages

        model = torch.nn.Linear(2, 2)
        model.tied = model.weight
        before = _weight_storages(model)
        _assert_host_weights_intact(model, before)
        model.register_buffer("extra", torch.zeros(1))
        _assert_host_weights_intact(model, before)

        del model.tied
        with self.assertRaisesRegex(RuntimeError, "tied: .* -> missing"):
            _assert_host_weights_intact(model, before)
        model.tied = model.weight
        model.bias = None
        with self.assertRaisesRegex(RuntimeError, "bias: .* -> missing"):
            _assert_host_weights_intact(model, before)

    def test_host_weight_guard_checks_address_and_size(self):
        import torch

        from sgl_npu_mega.integration.binding import _assert_host_weights_intact, _weight_storages

        model = torch.nn.Module()
        data = bytearray(8)
        model.register_buffer("buf", torch.frombuffer(data, dtype=torch.uint8))
        before = _weight_storages(model)
        model.buf = model.buf.clone()
        with self.assertRaisesRegex(RuntimeError, "buf: "):
            _assert_host_weights_intact(model, before)
        model.buf = torch.frombuffer(data, dtype=torch.uint8, count=4)
        self.assertEqual(model.buf.data_ptr(), before["buf"][0])
        with self.assertRaisesRegex(RuntimeError, "buf: "):
            _assert_host_weights_intact(model, before)


if __name__ == "__main__":
    unittest.main()
