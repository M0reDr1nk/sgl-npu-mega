"""Contract between this plugin and the SGLang host.

Set ``SGLANG_NPU_MEGA_HOST_CONTRACT=1`` to fail instead of skip when host NPU hooks are absent.
"""

import ast
import importlib
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
HOST_MODULES = {
    "sglang.kernels.plugin_kernels.npu.spec": ("register", "Decline", "MegakernelSpec"),
    "sglang.srt.kernel_plugins.npu": ("install_npu_megakernel",),
    "sglang.srt.model_executor.runner_backend.utils": ("resolve_decode_backend",),
    "sglang.srt.speculative.eagle_megakernel": ("EagleDraftRuntime",),
    "sglang.srt.speculative.eagle_draft_cuda_graph_runner": ("EAGLEDraftCudaGraphRunner",),
    "sglang.srt.model_executor.runner.decode_cuda_graph_runner": ("DecodeCudaGraphRunner",),
    "sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend": ("NPUCudaGraphBackend",),
    "sglang.srt.hardware_backend.npu.attention.mla_preprocess": ("is_mla_preprocess_enabled",),
    "sglang.srt.arg_groups.model_override_base": ("resolved_view",),
    "sglang.srt.arg_groups.resolution_hooks": ("register_resolution_hook",),
    "sglang.srt.plugins.hook_registry": ("HookRegistry", "HookType"),
    "sglang.srt.managers.scheduler_components.profiler_manager": ("SchedulerProfilerManager",),
    "sglang.srt.disaggregation.decode": ("DecodeTransferQueue", "FINISH_ABORT", "_is_fake_transfer"),
    "sglang.srt.speculative.eagle_utils": ("per_step_draft_out_cache_loc",),
    "sglang.srt.model_executor.forward_context": (
        "get_req_to_token_pool",
        "get_token_to_kv_pool",
    ),
    "sglang.srt.runtime_context": ("get_parallel", "get_server_args"),
    "sglang.srt.model_executor.model_runner": ("ModelRunner",),
    "sglang.srt.speculative.eagle_worker_v2": ("EagleDraftWorker",),
    "sglang.srt.speculative.base_spec_worker": ("EagleDraftWorkerBase",),
}
HOST_PRIVATE_METHODS = {
    "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner": (
        "_make_graph_key",
        "_resolve_attention_variant",
    ),
    "sglang.srt.speculative.eagle_draft_cuda_graph_runner.EAGLEDraftCudaGraphRunner": (
        "_make_graph_key",
        "_sampling_variant",
        "_resolve_attention_variant",
    ),
}
HOST_PRIVATE_ATTRS = {
    "sglang.srt.model_executor.model_runner.ModelRunner": ("canary_manager",),
    "sglang.srt.speculative.base_spec_worker.EagleDraftWorkerBase": (
        "_topk1_parents_prealloc",
        "_topk1_score_indices_prealloc",
    ),
    "sglang.srt.plugins.hook_registry.HookRegistry": ("_patched",),
}
HOST_PRIVATE_SOURCE = {
    "sglang.srt.model_executor.model_runner": (
        "self.capture_head_hooks",
        "self.capture_tail_hooks",
        "self.canary_manager",
    ),
    "sglang.srt.arg_groups.model_override_base": ("server_args._model_config",),
}
BLADERT_PRIVATE = {
    "bladert.graph.compile.runtime.MegakernelRuntime": ("_run_with_static_tuning",),
    "bladert.graph.capture.dag.MegaCapture": (),
}
HOST_CLASS_ATTRS = {
    ("sglang.srt.speculative.eagle_megakernel", "EagleDraftRuntime"): (
        "bind_draft_graphs", "begin_draft_round", "run_draft_loop",
    ),
    ("sglang.srt.speculative.eagle_worker_v2", "EagleDraftWorker"): (
        "draft", "draft_forward",
    ),
    ("sglang.srt.speculative.eagle_draft_cuda_graph_runner", "EAGLEDraftCudaGraphRunner"): (
        "can_run_graph", "_make_graph_key", "_sampling_variant", "_resolve_attention_variant",
    ),
    ("sglang.srt.model_executor.runner.decode_cuda_graph_runner", "DecodeCudaGraphRunner"): (
        "_resolve_attention_variant",
    ),
    ("sglang.srt.managers.scheduler_components.profiler_manager", "SchedulerProfilerManager"): (
        "_start_profile", "_stop_profile",
    ),
    ("sglang.srt.disaggregation.decode", "DecodeTransferQueue"): (
        "_commit_transfer_to_req",
    ),
}


def _parse(rel: str) -> ast.Module:
    return ast.parse((ROOT / rel).read_text(encoding="utf-8"))


def _top_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return names


def _class_methods(tree: ast.Module, cls: str) -> set[str]:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            return {c.name for c in node.body if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef))}
    return set()


class PluginSurfaceTests(unittest.TestCase):
    def test_public_plugin_surfaces_exist(self):
        self.assertIn("register", _top_names(_parse("sgl_npu_mega/__init__.py")))
        self.assertIn("sglang.kernels.plugin_kernels.npu.spec", (ROOT / "sgl_npu_mega/__init__.py").read_text(encoding="utf-8"))
        self.assertLessEqual({"TARGET", "NEXTN"}, _top_names(_parse("sgl_npu_mega/models/glm52/spec.py")))
        self.assertLessEqual({"capture_one", "replay", "cleanup"}, _class_methods(_parse("sgl_npu_mega/integration/graph_backend.py"), "MegaGraphBackend"))
        self.assertLessEqual({"graph_backend", "target_route"}, _class_methods(_parse("sgl_npu_mega/integration/binding.py"), "Binding"))

    def test_lazy_registration_and_model_specific_constraints(self):
        from sgl_npu_mega import register
        from sgl_npu_mega.integration import arg_gate
        from sgl_npu_mega.integration.policy import ModelConstraints
        from sgl_npu_mega.integration.supported_models import ModelProvider, SUPPORTED_MODELS

        provider = ModelProvider("example.spec:TARGET", ModelConstraints(64, "bf16", 4))
        registry = Mock()
        with (
            patch.dict(SUPPORTED_MODELS, ExampleTarget=provider),
            patch.dict(sys.modules, {"sglang.kernels.plugin_kernels.npu.spec": NS(register=registry)}),
            patch("sgl_npu_mega.integration.arg_gate.install_arg_gate"),
            patch("sgl_npu_mega.integration.profile_follow.install_profile_follow"),
        ):
            register()
        self.assertEqual(
            {c.kwargs["architecture"]: c.kwargs["path"] for c in registry.call_args_list},
            {
                "GlmMoeDsaForCausalLM": "sgl_npu_mega.models.glm52.spec:TARGET",
                "GlmMoeDsaForCausalLMNextN": "sgl_npu_mega.models.glm52.spec:NEXTN",
                "ExampleTarget": "example.spec:TARGET",
            },
        )

        cfg = NS(device="npu", enable_npu_megakernel=True)
        with (
            patch.dict(SUPPORTED_MODELS, ExampleTarget=provider),
            patch.dict(sys.modules, {"sglang.srt.arg_groups.model_override_base": NS(resolved_view=lambda _: cfg)}),
            patch.object(arg_gate, "_architectures", return_value=("ExampleTarget",)),
            patch("sgl_npu_mega.integration.policy.serving_config_failures") as check,
        ):
            arg_gate._failures(cfg)
        check.assert_called_once_with(cfg, constraints=provider.constraints)

    def test_binding_audit_is_optional(self):
        import torch
        from sgl_npu_mega import integration

        host = {m: Mock() for m in (
            "sglang.kernels.plugin_kernels.npu.spec", "sglang.srt.environ",
            "sglang.srt.model_executor.runner.decode_cuda_graph_runner",
            "sglang.srt.runtime_context", "sglang.srt.speculative.eagle_draft_cuda_graph_runner",
        )}
        with patch.dict(vars(integration)), patch.dict(sys.modules, host):
            from sgl_npu_mega.integration import binding

        bridge = NS(binding_layout=Mock(return_value={"model": "example"}))
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, MK_AUDIT_DIR=directory),
            patch.object(binding, "check_tp_routing"),
            patch.object(binding, "get_parallel", return_value=NS(tp_rank=2)),
        ):
            provider = binding.Binding("target", "stepwise", 7, object(), build_runtime=Mock(), constraints=Mock())
            model = torch.nn.Linear(2, 2)
            provider.build(model)
            self.assertFalse(list(Path(directory).iterdir()))
            provider.bridge = bridge
            provider.build(model)
            self.assertEqual(json.loads((Path(directory) / "tp2/bind-target.json").read_text()), {"model": "example"})


class HostContractTests(unittest.TestCase):
    def setUp(self):
        missing = []
        for mod in HOST_MODULES:
            try:
                importlib.import_module(mod)
            except Exception as exc:
                missing.append(f"{mod} ({type(exc).__name__}: {exc})")
        if missing:
            reason = "host modules unavailable: " + "; ".join(missing)
            if os.environ.get("SGLANG_NPU_MEGA_HOST_CONTRACT") == "1":
                self.fail(reason)
            self.skipTest(reason)

    def test_host_symbols_and_entry_point_discovery(self):
        import tomllib
        from importlib.metadata import EntryPoint, EntryPoints
        from sglang.kernels.plugin_kernels.npu import spec
        from sglang.srt import plugins

        for mod_name, symbols in HOST_MODULES.items():
            mod = importlib.import_module(mod_name)
            for sym in symbols:
                self.assertTrue(hasattr(mod, sym), f"{mod_name}.{sym} is missing")
        for (mod_name, cls_name), attrs in HOST_CLASS_ATTRS.items():
            cls = getattr(importlib.import_module(mod_name), cls_name)
            for attr in attrs:
                self.assertTrue(hasattr(cls, attr), f"{mod_name}.{cls_name}.{attr} is missing")

        points = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["entry-points"]
        group = "sglang.srt.plugins"
        self.assertEqual(points[group], {"npu_megakernel": "sgl_npu_mega:register"})
        providers = EntryPoints(EntryPoint(n, v, group) for n, v in points[group].items())
        with (
            patch.dict(spec._registry, clear=True),
            patch.object(plugins, "entry_points", return_value=providers),
            patch.object(plugins.envs.SGLANG_PLUGINS, "get", return_value=None),
            patch("sgl_npu_mega.integration.profile_follow.install_profile_follow", return_value=True),
        ):
            callback, _ = plugins.load_plugins_by_group(group)["npu_megakernel"]
            callback()
            callback()
            for arch, role, attr in (("GlmMoeDsaForCausalLM", "target", "TARGET"), ("GlmMoeDsaForCausalLMNextN", "nextn", "NEXTN")):
                exp = spec.MegakernelSpec(role, lambda resources, cfg: None)
                with patch.object(spec, "import_module", return_value=NS(**{attr: exp})) as load:
                    self.assertIs(spec.find_spec(arch), exp)
                    load.assert_called_once_with("sgl_npu_mega.models.glm52.spec")
            self.assertIsNone(spec.find_spec("UnregisteredModel"))

    def test_tp_routing_checked_and_online_updates_guarded(self):
        import torch
        from sgl_npu_mega.integration import binding, routing
        from sgl_npu_mega.integration.supported_models import GLM52

        model, builder = torch.nn.Linear(2, 2), Mock()
        with patch.dict(os.environ, SGLANG_NPU_MK_TP_VOTE="always"):
            b = binding.Binding("target", "stepwise", 7, Mock(), build_runtime=builder, constraints=GLM52)
        parallel = NS(tp_group=NS(cpu_group=object()))

        def gather(configs, local, *, group):
            self.assertIs(group, parallel.tp_group.cpu_group)
            configs[:] = [local, peer]

        with (
            patch.object(routing, "get_parallel", return_value=parallel),
            patch.object(binding, "get_parallel", return_value=parallel),
            patch.object(routing.dist, "get_world_size", return_value=2),
            patch.object(routing.dist, "all_gather_object", side_effect=gather),
        ):
            for peer in (("replicated", False), ("always", True)):
                with self.assertRaisesRegex(RuntimeError, "TP ranks"):
                    b.build(model)
                builder.assert_not_called()
            peer = ("always", False)
            # Build also coordinates per-rank runtime failures across TP ranks.
            peer_build_error = None

            def gather_any(configs, local, *, group):
                self.assertIs(group, parallel.tp_group.cpu_group)
                if isinstance(local, tuple):
                    configs[:] = [local, peer]
                else:
                    configs[:] = [local, peer_build_error]

            with patch.object(routing.dist, "all_gather_object", side_effect=gather_any):
                peer_build_error = "RuntimeError: peer OOM"
                with self.assertRaisesRegex(RuntimeError, "peer TP rank"):
                    b.build(model)
                builder.reset_mock()
                peer_build_error = None
                b.build(model)
                builder.assert_called_once_with(model, draft=False)
                self.assertIn("megakernel", model._derived_weight_cache_error)
                model._derived_weight_cache_error = "existing restriction"
                b.build(model)
                self.assertEqual(model._derived_weight_cache_error, "existing restriction")

    def test_draft_admission_bound_once_and_host_weight_storage_guard(self):
        import torch
        from sgl_npu_mega.integration.binding import _assert_host_weights_intact, _weight_storages
        from sgl_npu_mega.integration.draft import NpuEagleDraftRuntime

        for mode in ("stepwise", "fused"):
            rt = NpuEagleDraftRuntime(Mock(), NS(draft_mode=mode, pd_decode=False))
            first, second = Mock(), Mock()
            rt.bind_draft_graphs(first)
            installed = first.can_run_graph
            rt.bind_draft_graphs(second)
            rt.bind_draft_graphs(first)
            self.assertIs(first.can_run_graph, installed)
            replacement = NpuEagleDraftRuntime(Mock(), NS(draft_mode=mode, pd_decode=False))
            replacement.bind_draft_graphs(first)
            self.assertIs(first.can_run_graph.__wrapped__, installed.__wrapped__)

        # Stepwise wrappers on worker.draft, worker.draft_forward, draft_runner.forward,
        # and draft_attn_backend.init_forward_metadata are all idempotent.
        sw_worker = Mock()
        sw_orig_draft = sw_worker.draft
        sw_orig_loop = sw_worker.draft_forward
        sw_orig_fwd = sw_worker.draft_runner.forward
        sw_runner = Mock()
        sw_rt = NpuEagleDraftRuntime(sw_worker, NS(draft_mode="stepwise", pd_decode=True))
        installed_draft = sw_worker.draft
        installed_loop = sw_worker.draft_forward
        installed_fwd = sw_worker.draft_runner.forward
        sw_rt._install_pd_draft_guard()
        self.assertIs(sw_worker.draft, installed_draft)
        sw_rt2 = NpuEagleDraftRuntime(sw_worker, NS(draft_mode="stepwise", pd_decode=True))
        self.assertIs(sw_worker.draft.__wrapped__, sw_orig_draft)
        self.assertIs(sw_worker.draft_forward, installed_loop)
        self.assertIs(sw_worker.draft_runner.forward, installed_fwd)
        self.assertIs(sw_worker.draft_forward.__wrapped__, sw_orig_loop)
        self.assertIs(sw_worker.draft_runner.forward.__wrapped__, sw_orig_fwd)
        sw_rt2.bind_draft_graphs(sw_runner)
        installed_init = sw_runner.draft_attn_backend.init_forward_metadata
        sw_rt2.bind_draft_graphs(sw_runner)
        self.assertIs(sw_runner.draft_attn_backend.init_forward_metadata, installed_init)

        model = torch.nn.Linear(2, 2)
        model.tied = model.weight
        before = _weight_storages(model)
        model.register_buffer("extra", torch.zeros(1))
        _assert_host_weights_intact(model, before)
        del model.tied
        with self.assertRaisesRegex(RuntimeError, "tied: .* -> missing"):
            _assert_host_weights_intact(model, before)

        m2, data = torch.nn.Module(), bytearray(8)
        m2.register_buffer("buf", torch.frombuffer(data, dtype=torch.uint8))
        b2 = _weight_storages(m2)
        m2.buf = m2.buf.clone()
        with self.assertRaisesRegex(RuntimeError, "buf: "):
            _assert_host_weights_intact(m2, b2)
        m2.buf = torch.frombuffer(data, dtype=torch.uint8, count=4)
        with self.assertRaisesRegex(RuntimeError, "buf: "):
            _assert_host_weights_intact(m2, b2)

    def test_private_host_and_bladert_surfaces(self):
        import inspect

        for qualname, methods in HOST_PRIVATE_METHODS.items():
            module_name, _, attr = qualname.rpartition(".")
            owner = getattr(importlib.import_module(module_name), attr)
            for method in methods:
                self.assertTrue(callable(getattr(owner, method, None)), f"{qualname}.{method} is missing")

        for qualname, attrs in HOST_PRIVATE_ATTRS.items():
            module_name, _, attr = qualname.rpartition(".")
            owner = getattr(importlib.import_module(module_name), attr)
            for name in attrs:
                self.assertTrue(hasattr(owner, name), f"{qualname}.{name} is missing")

        for module_name, needles in HOST_PRIVATE_SOURCE.items():
            source = inspect.getsource(importlib.import_module(module_name))
            for needle in needles:
                self.assertIn(needle, source, f"{module_name} no longer mentions {needle}")

        missing = []
        for qualname, attrs in BLADERT_PRIVATE.items():
            module_name, _, attr = qualname.rpartition(".")
            try:
                owner = getattr(importlib.import_module(module_name), attr)
            except Exception as exc:
                missing.append(f"{qualname} ({type(exc).__name__}: {exc})")
                continue
            for name in attrs:
                if not hasattr(owner, name):
                    missing.append(f"{qualname}.{name}")
        try:
            capture_src = inspect.getsource(importlib.import_module("bladert.graph.capture.dag"))
            runtime_src = inspect.getsource(importlib.import_module("bladert.graph.compile.runtime"))
        except Exception as exc:
            missing.append(f"bladert sources ({type(exc).__name__}: {exc})")
            capture_src = runtime_src = ""
        if "self._release_intermediate_storage" not in capture_src:
            missing.append("MegaCapture._release_intermediate_storage")
        if "self._static_scheduling" not in runtime_src:
            missing.append("MegakernelRuntime._static_scheduling")
        if missing:
            reason = "bladert private surfaces unavailable: " + "; ".join(missing)
            if os.environ.get("SGLANG_NPU_MEGA_HOST_CONTRACT") == "1":
                self.fail(reason)
            self.skipTest(reason)

        model = NS()
        self.assertIsNone(getattr(model, "_derived_weight_cache_error", None))
        model._derived_weight_cache_error = "guard"
        self.assertEqual(model._derived_weight_cache_error, "guard")

    def test_prepare_declines_on_unexpected_exception(self):
        from sglang.kernels.plugin_kernels.npu.spec import Decline
        from sgl_npu_mega.models.glm52 import spec

        with (
            patch.object(spec, "open_role", side_effect=RuntimeError("rank boom")),
            self.assertLogs("sgl_npu_mega.models.glm52.spec", level="ERROR"),
        ):
            result = spec.prepare_target(Mock(), Mock())
        self.assertIsInstance(result, Decline)
        self.assertIn("rank boom", result.reason)


if __name__ == "__main__":
    unittest.main()
