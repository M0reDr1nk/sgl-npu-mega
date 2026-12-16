"""CPU contracts for the shared Draft capture hook and host logits boundary."""

import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from importlib import import_module

import sgl_npu_mega.integration as integration

if __package__:
    from .graph_backend_fixtures import warmup_modules
else:
    from graph_backend_fixtures import warmup_modules

graph, _ = warmup_modules()


class DraftHostHookTests(unittest.TestCase):
    def test_tail_hook_filters_runner_and_is_removed_on_failure(self):
        hooks = [Mock()]
        runner = NS(model_runner=NS(capture_tail_hooks=hooks))
        batch = object()

        def capture():
            hooks[-1](runner, None, batch, 1)
            hooks[-1](object(), None, object(), 1)

        self.assertIs(graph.capture_draft_batch(runner, capture), batch)
        self.assertEqual(len(hooks), 1)
        with self.assertRaisesRegex(RuntimeError, "native capture"):
            graph.capture_draft_batch(runner, Mock(side_effect=RuntimeError("native capture")))
        self.assertEqual(len(hooks), 1)

    def test_host_processor_preserves_wrapped_output_and_wraps_raw_logits(self):
        model = NS(logits_processor=Mock(), lm_head=object())
        batch = NS(input_ids=object())
        hidden = object()
        modules = {"sglang.srt.layers.logits_processor": NS(LogitsProcessorOutput=NS)}
        modules["sglang.srt.speculative.eagle_megakernel"] = NS(EagleDraftRuntime=object)
        modules["sglang.srt.runtime_context"] = NS(get_parallel=Mock())
        for parent in ("sglang.srt.layers", "sglang.srt.speculative", "sglang.srt"):
            mod = sys.modules.get(parent)
            if mod is not None and hasattr(mod, "__dict__"):
                self.enterContext(patch.dict(vars(mod)))
        with patch.dict(sys.modules, modules), patch.dict(vars(integration)):
            draft = import_module("sgl_npu_mega.integration.draft")
            wrapped = NS(next_token_logits=object())
            model.logits_processor.return_value = wrapped
            self.assertIs(draft.process_logits(model, batch, hidden), wrapped)
            model.logits_processor.assert_called_once_with(batch.input_ids, hidden, model.lm_head, batch, None)
            model.logits_processor.return_value = wrapped.next_token_logits
            self.assertIs(draft.process_logits(model, batch, hidden).next_token_logits, wrapped.next_token_logits)
