"""Check the shared runner contract without loading the NPU host."""

from importlib import import_module
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

import sgl_npu_mega.integration as integration


class RunnerPoolTests(unittest.TestCase):
    def test_pool_is_required_and_passed_by_identity_for_both_roles(self):
        modules = {
            "sglang.kernels.plugin_kernels.npu.spec": NS(Decline=Mock()),
            "sglang.srt.environ": NS(envs=NS(SGLANG_ENABLE_OVERLAP_PLAN_STREAM=NS(get=lambda: False))),
            "sglang.srt.runtime_context": NS(get_parallel=Mock()),
            "sglang.srt.model_executor.runner.decode_cuda_graph_runner": NS(DecodeCudaGraphRunner=object),
            "sglang.srt.speculative.eagle_draft_cuda_graph_runner": NS(EAGLEDraftCudaGraphRunner=object),
        }
        with patch.dict(sys.modules, modules), patch.dict(vars(integration)):
            sys.modules.pop("sgl_npu_mega.integration.binding", None)
            binding = import_module("sgl_npu_mega.integration.binding")
        model = torch.nn.Linear(2, 2)
        model.register_buffer("scratch", torch.ones(2), persistent=False)
        before = binding._weight_storages(model)
        del model.scratch
        with self.assertRaisesRegex(RuntimeError, "scratch: .* -> missing"):
            binding._assert_host_weights_intact(model, before)

        cfg = NS(speculative_num_steps=5, disaggregation_mode="null")
        with (
            patch.object(binding, "serving_config_failures", return_value=[]),
            patch.object(binding, "mk_draft_enabled", return_value=True),
            patch.object(binding, "draft_mode", return_value="fused"),
            patch.object(binding, "Binding"),
        ):
            for role in ("target", "nextn"):
                runner = NS(physical_slots=True, model=object())
                accept = Mock(return_value=([], object()))
                kwargs = dict(accept=accept, build_runtime=Mock(), constraints=Mock())
                with self.subTest(role=role), self.assertRaisesRegex(AttributeError, "token_to_kv_pool"):
                    binding.open_role(runner, cfg, role, **kwargs)
                accept.assert_not_called()
                runner.token_to_kv_pool = object()
                binding.open_role(runner, cfg, role, **kwargs)
                accept.assert_called_once_with(runner.model, runner.token_to_kv_pool, draft=role == "nextn")
