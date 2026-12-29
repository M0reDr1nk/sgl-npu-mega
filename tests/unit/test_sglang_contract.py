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
import inspect
import json
import os
import sys
import unittest
from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests.unit.fixtures.graph_backend import patch_modules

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
        ):
            register()
            self.assertEqual(registry.call_count, len(SUPPORTED_MODELS))
        self.assertEqual(
            {c.kwargs["architecture"]: c.kwargs["path"] for c in registry.call_args_list},
            {
                "GlmMoeDsaForCausalLM": "sgl_npu_mega.models.glm52.spec:TARGET",
                "GlmMoeDsaForCausalLMNextN": "sgl_npu_mega.models.glm52.spec:NEXTN",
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
        check.assert_called_once_with(config, constraints=provider.constraints, role="target")

    def test_binding_audit_is_optional(self):
        import torch

        host = {
            "sglang.kernels.plugin_kernels.npu.spec": Mock(),
            "sglang.srt.environ": Mock(),
            "sglang.srt.model_executor.runner.decode_cuda_graph_runner": Mock(),
            "sglang.srt.runtime_context": Mock(),
            "sglang.srt.speculative.eagle_draft_cuda_graph_runner": Mock(),
        }
        with patch_modules(host | {"sgl_npu_mega.integration.binding": None}):
            del sys.modules["sgl_npu_mega.integration.binding"]
            binding = importlib.import_module("sgl_npu_mega.integration.binding")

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

            bridge.binding_layout.side_effect = OSError("audit failed")
            with self.assertRaisesRegex(OSError, "audit failed"):
                provider.build(model)

    def test_spec_module_exposes_target_and_nextn(self):
        names = top_level_names(parse("sgl_npu_mega/models/glm52/spec.py"))
        self.assertLessEqual({"TARGET", "NEXTN"}, names)

    def test_graph_backend_surface(self):
        methods = class_methods(parse("sgl_npu_mega/integration/graph_backend.py"), "MegaGraphBackend")
        self.assertLessEqual({"capture_one", "can_run", "replay", "cleanup"}, methods)

    def test_binding_surface(self):
        methods = class_methods(parse("sgl_npu_mega/integration/binding.py"), "Binding")
        self.assertLessEqual({"graph_backend", "target_route"}, methods)


HOST_MODULES = {
    "sglang.kernels.plugin_kernels.npu.spec": ("register",),
    "sglang.srt.kernel_plugins.npu": ("install_npu_megakernel",),
    "sglang.srt.model_executor.runner_backend.utils": ("resolve_decode_backend",),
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


def missing_host_modules(module_names=HOST_MODULES) -> list[str]:
    """The host modules that cannot be imported here, each with its reason."""
    missing = []
    for module_name in module_names:
        try:
            importlib.import_module(module_name)
        except Exception as exc:  # not installed, or a build that breaks on import
            missing.append(f"{module_name} ({type(exc).__name__}: {exc})")
    return missing


class HostContractTests(unittest.TestCase):
    """Runs wherever the host SGLang build with the NPU hooks is importable."""

    def setUp(self):
        self.require_modules(HOST_MODULES)

    def require_modules(self, module_names):
        missing = missing_host_modules(module_names)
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
        extra_modules = tuple({module_name for module_name, _ in HOST_CLASS_ATTRS})
        self.require_modules(extra_modules)
        for (module_name, class_name), attrs in HOST_CLASS_ATTRS.items():
            cls = getattr(importlib.import_module(module_name), class_name)
            for attr in attrs:
                self.assertTrue(
                    hasattr(cls, attr),
                    f"{module_name}.{class_name}.{attr} is missing",
                )

    def test_draft_execute_fills_buffers_before_metadata_and_replay(self):
        module_name = "sglang.srt.speculative.eagle_draft_cuda_graph_runner"
        self.require_modules((module_name,))
        runner = importlib.import_module(module_name).EAGLEDraftCudaGraphRunner
        execute = runner.execute
        runner_arg, batch_arg = inspect.signature(execute).parameters
        tree = ast.parse(dedent(inspect.getsource(execute)))
        nodes = list(ast.walk(tree))

        def named(node, name):
            return isinstance(node, ast.Name) and node.id == name

        def attr_of(node, attr, owner):
            return isinstance(node, ast.Attribute) and node.attr == attr and named(node.value, owner)

        calls = [node for node in nodes if isinstance(node, ast.Call)]

        def one_call(name, owner=None):
            matches = [
                node for node in calls
                if (named(node.func, name) if owner is None else (
                    isinstance(node.func, ast.Attribute) and node.func.attr == name and owner(node.func.value)
                ))
            ]
            self.assertEqual(len(matches), 1, name)
            return matches[0]

        grouped = one_call("_grouped_foreach_copy_")
        metadata = one_call("init_forward_metadata_out_graph", lambda node: attr_of(node, "draft_attn_backend", runner_arg))
        replay = one_call("_replay_graph", lambda node: named(node, runner_arg))
        assert grouped.lineno < metadata.lineno < replay.lineno
        assert named(replay.args[-1], batch_arg)

        def writes(name, before):
            for node in nodes:
                if isinstance(node, ast.Assign):
                    targets = node.targets
                elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                    targets = (node.target,)
                else:
                    continue
                if node.lineno < before and any(named(target, name) for target in targets):
                    yield node

        aliases = {
            target.id for node in nodes
            if isinstance(node, ast.Assign) and attr_of(node.value, "buffers", runner_arg)
            for target in node.targets if isinstance(target, ast.Name)
        }

        def buffer_names(expression):
            return {
                node.attr for node in ast.walk(expression) if isinstance(node, ast.Attribute)
                and (attr_of(node.value, "buffers", runner_arg) or any(named(node.value, alias) for alias in aliases))
            }

        destination = grouped.args[0]
        sources = [destination]
        if isinstance(destination, ast.Name):
            sources.extend(node.value for node in writes(destination.id, grouped.lineno) if node.value is not None)
            sources.extend(node for node in calls if node.lineno < grouped.lineno
                           and any(attr_of(node.func, method, destination.id) for method in ("append", "extend")))
        assert {"seq_lens", "out_cache_loc", "positions", "req_pool_indices", "topk_index"} <= set().union(
            *(buffer_names(source) for source in sources)
        )

        for name in ("hidden_states", "dsa_seed_topk"):
            fills = [node.lineno for node in calls if isinstance(node.func, ast.Attribute)
                     and node.func.attr in {"copy_", "zero_"} and name in buffer_names(node.func.value)]
            assert fills and max(fills) < metadata.lineno, name

        assert not metadata.keywords
        view, = metadata.args
        if isinstance(view, ast.Name):
            view = max(writes(view.id, metadata.lineno), key=lambda node: node.lineno).value
        assert isinstance(view, ast.Call)
        globals_ = execute.__globals__
        if isinstance(view.func, ast.Name):
            constructor = globals_.get(view.func.id)
        else:
            assert isinstance(view.func, ast.Attribute) and isinstance(view.func.value, ast.Name)
            constructor = getattr(globals_.get(view.func.value.id), view.func.attr, None)
        assert constructor is SimpleNamespace

        def copies_live_fields(value):
            return attr_of(value, "__dict__", batch_arg) or (
                isinstance(value, ast.Call) and named(value.func, "vars")
                and len(value.args) == 1 and named(value.args[0], batch_arg)
            )

        assert any(kw.arg is None and copies_live_fields(kw.value) for kw in view.keywords)
        assert "num_padding" in {kw.arg for kw in view.keywords}

    def test_ascend_dsa_draft_metadata_contract(self):
        module_name = "sglang.srt.hardware_backend.npu.attention.ascend_dsa_backend"
        self.require_modules((module_name,))
        module = importlib.import_module(module_name)
        draft_backend = module.AscendDSAAttnMultiStepDraftBackend
        self.assertIs(draft_backend.backend_cls, module.AscendDSAAttnBackend)
        inspect.signature(draft_backend).bind(object(), topk=1, speculative_num_steps=5)
        for backend in (draft_backend, module.AscendDSAAttnBackend):
            with self.subTest(backend=backend):
                signature = inspect.signature(backend.init_forward_metadata_out_graph)
                signature.bind(object(), object())
                signature.bind(object(), object(), in_capture=True)
                self.assertIs(signature.parameters["in_capture"].default, False)
        inspect.signature(module.AscendDSAAttnBackend).bind(object(), speculative_step_id=0)
        self.assertLessEqual(
            {"block_tables", "actual_seq_lengths_q", "actual_seq_lengths_kv", "seq_lens_cpu_int",
             "seq_lens", "page_size", "cache_lens_int32", "real_page_table"},
            {field.name for field in fields(module.AscendDSAForwardMetadata)},
        )
        tree = ast.parse(dedent(inspect.getsource(draft_backend.common_template)))
        backend_arg = next(iter(inspect.signature(draft_backend.common_template).parameters))
        bounds = [
            node.iter.args[0] for node in ast.walk(tree)
            if isinstance(node, ast.For) and isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Name) and node.iter.func.id == "range"
            and len(node.iter.args) == 1
        ]
        self.assertTrue(any(
            isinstance(bound, ast.BinOp) and isinstance(bound.op, ast.Sub)
            and isinstance(bound.left, ast.Attribute) and bound.left.attr == "speculative_num_steps"
            and isinstance(bound.left.value, ast.Name) and bound.left.value.id == backend_arg
            and isinstance(bound.right, ast.Constant) and bound.right.value == 1
            for bound in bounds
        ))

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
