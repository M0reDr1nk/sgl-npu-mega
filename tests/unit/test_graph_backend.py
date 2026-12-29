"""MegaGraphBackend: capture admission, replay routing and output copies."""

import ast
import inspect
import os
import pathlib
import unittest
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, call, patch

from tests.unit.fixtures.npu import require

require("sglang", "bladert", "torch_npu")


import sglang
import torch
from sglang.srt.model_executor.runner.shape_key import ShapeKey

from sgl_npu_mega.integration import graph_backend as graph
from sgl_npu_mega.integration.binding import Binding, ModelBridge, TargetRoute
from sgl_npu_mega.integration.policy import draft_mode, serving_config_failures
from sgl_npu_mega.integration.supported_models import GLM52
from sgl_npu_mega.models.glm52.sglang_bridge import Glm52PackedDecodeBridge, NextNBridge

from tests.unit._fixtures import serving_args

# The host owns both hook lists and decides how many positional arguments it
# passes; the plugin only chooses which list to append to.
HOST_HOOK_ARITY = {"capture_head_hooks": 2, "capture_tail_hooks": 4}


def _hook_list_kind(node, aliases):
    """Name the hook list an expression refers to, following plain aliases."""
    if isinstance(node, ast.Attribute):
        return node.attr if node.attr in HOST_HOOK_ARITY else None
    if isinstance(node, ast.Name):
        return aliases.get(node.id)
    return None


def _host_hook_call_sites():
    """Every host call of a capture hook as ``(path, line, list, source, args, star, kw)``.

    The host modules cannot be imported without an NPU device, so the installed
    sources are parsed instead. A renamed list, a moved call site, or a new one
    therefore fails here rather than silently at capture time on a card.
    """
    root = pathlib.Path(sglang.__file__).resolve().parent / "srt"
    sites = []
    for path in sorted(root.rglob("*.py")):
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if not any(name in source for name in HOST_HOOK_ARITY):
            continue
        tree = ast.parse(source)
        aliases = {}
        for _ in range(3):  # e.g. hooks = self.model_runner.capture_tail_hooks
            for node in ast.walk(tree):
                targets = getattr(node, "targets", None)
                if not isinstance(node, ast.Assign) or len(targets) != 1:
                    continue
                if not isinstance(targets[0], ast.Name):
                    continue
                kind = _hook_list_kind(node.value, aliases)
                if kind:
                    aliases[targets[0].id] = kind
        for node in ast.walk(tree):
            if not isinstance(node, ast.For) or not isinstance(node.target, ast.Name):
                continue
            kind = _hook_list_kind(node.iter, aliases)
            if kind is None:
                continue
            for inner in ast.walk(node):
                if not isinstance(inner, ast.Call) or not isinstance(inner.func, ast.Name):
                    continue
                if inner.func.id != node.target.id:
                    continue
                sites.append(
                    (
                        str(path.relative_to(root)),
                        inner.lineno,
                        kind,
                        ast.unparse(inner),
                        len(inner.args),
                        any(isinstance(arg, ast.Starred) for arg in inner.args),
                        len(inner.keywords),
                    )
                )
    return sites


def _new_backend():
    backend = object.__new__(graph.MegaGraphBackend)
    backend._output_copies = {}
    backend._graphs = {}
    backend._step_sessions = {}
    backend._prepared_target_replay = None
    return backend


def _capture_bridge(bridge_type=Glm52PackedDecodeBridge):
    bridge = bridge_type(NS(config=NS()))
    bridge.stage_capture_batch = Mock(side_effect=lambda batch, **_: nullcontext(batch))
    return bridge


class CaptureBackendTests(unittest.TestCase):
    def setUp(self):
        # Capture-time replay warm-up is on by default, and it replays the unit
        # once while the scratch KV is borrowed. These tests assert the
        # "capture never replays" contract, so they run with it disabled;
        # tests/unit/test_session_warmup.py covers the warm-up path.
        os.environ["SGLANG_NPU_MK_SESSION_WARMUP"] = "0"
        self.addCleanup(os.environ.pop, "SGLANG_NPU_MK_SESSION_WARMUP", None)
        for name in ("agree_target_route", "all_admit"):
            vote = patch.object(graph, name, side_effect=lambda value: value)
            vote.start()
            self.addCleanup(vote.stop)

    def _set_target_runner(self, backend):
        stock = Mock(return_value="native forward")
        model = NS(forward=stock)
        backend._decode_runner = NS(model_runner=NS(model=model), bs=1)
        return stock

    def test_plugin_capture_hooks_take_the_host_number_of_arguments(self):
        """Each hook the plugin appends must accept exactly the host's arguments."""
        shape_key = object()
        batch = NS(batch_size=1)
        for role, attribute, host_call in (
            ("target", "capture_head_hooks", lambda runner: (runner, batch)),
            ("nextn", "capture_tail_hooks", lambda runner: (runner, "out", batch, 8)),
        ):
            arity = len(host_call(None))
            with self.subTest(role=role):
                backend = _new_backend()
                backend._device_module = Mock()
                backend._sessions = {}
                backend._short_sessions = {}
                backend._capture_session = Mock()
                npu_binding = backend.npu_binding = Mock(role=role, draft_mode="fused")
                npu_binding.target_route.return_value = TargetRoute.GENERIC
                npu_binding.bridge.supports_batch_layout.return_value = True
                npu_binding.bridge.can_use_short_context.return_value = False
                hooks = []
                runner = backend._decode_runner = NS(
                    model_runner=NS(**{attribute: hooks})
                )
                installed = []

                def check_signature(hook):
                    parameters = inspect.signature(hook).parameters
                    self.assertEqual(
                        len(parameters),
                        arity,
                        f"{attribute} hook takes {len(parameters)} arguments, "
                        f"the host passes {arity}",
                    )
                    for name, parameter in parameters.items():
                        self.assertIs(
                            parameter.kind,
                            inspect.Parameter.POSITIONAL_OR_KEYWORD,
                            f"{attribute} hook parameter {name!r} is not positional",
                        )
                        self.assertIs(
                            parameter.default,
                            inspect.Parameter.empty,
                            f"{attribute} hook parameter {name!r} has a default",
                        )

                def capture_native(key, forward_fn, capture_inputs, post_warmup_hook):
                    installed.append(hooks[-1])
                    check_signature(hooks[-1])
                    forward_fn()

                def forward_fn():
                    for hook in hooks:
                        # The host passes the graph runner first, then the batch.
                        hook(*host_call(runner))

                with patch.object(
                    graph.NPUCudaGraphBackend, "capture_one", side_effect=capture_native
                ):
                    backend.capture_one(shape_key, forward_fn)

                self.assertEqual(hooks, [], "the hook outlived the capture")
                self.assertEqual(len(installed), 1)
                hook = installed[0]
                # The batch reaches the plugin through the host's own slot, so a
                # reordering that keeps the count would still break the capture.
                self.assertEqual(
                    backend._capture_session.call_args.args, (shape_key, batch)
                )
                with self.assertRaises(TypeError):
                    hook(*host_call(runner), "one too many")

    def test_host_calls_capture_hooks_with_the_contract_arity(self):
        """Every host call site passes 2 head / 4 tail positional arguments."""
        sites = _host_hook_call_sites()
        self.assertTrue(
            sites,
            "no host capture hook call site found under "
            f"{pathlib.Path(sglang.__file__).resolve().parent / 'srt'}",
        )
        found = set()
        for relative, line, kind, source, args, starred, keywords in sites:
            where = f"{relative}:{line}"
            with self.subTest(site=where):
                self.assertFalse(
                    starred, f"{where} spreads *args into a {kind} hook: {source}"
                )
                self.assertEqual(
                    keywords, 0, f"{where} passes keywords to a {kind} hook: {source}"
                )
                self.assertEqual(
                    args,
                    HOST_HOOK_ARITY[kind],
                    f"{where} calls a {kind} hook with {args} arguments, "
                    f"the contract is {HOST_HOOK_ARITY[kind]}: {source}",
                )
            found.add((relative, kind))
        # A renamed list or a moved call site has to fail here, not on a card.
        self.assertEqual(
            found,
            {
                ("model_executor/runner/decode_cuda_graph_runner.py", "capture_head_hooks"),
                ("model_executor/runner/decode_cuda_graph_runner.py", "capture_tail_hooks"),
                ("speculative/eagle_draft_cuda_graph_runner.py", "capture_tail_hooks"),
                (
                    "speculative/eagle_draft_extend_cuda_graph_runner.py",
                    "capture_tail_hooks",
                ),
            },
            "the host's capture hook call sites changed: "
            + ", ".join(f"{path}:{kind}" for path, kind in sorted(found)),
        )

    def test_backend_does_not_configure_blade_workspace_arena(self):
        source = pathlib.Path(graph.__file__).read_text(encoding="utf-8")
        self.assertNotIn("workspace_arena", source)
        self.assertNotIn("SGLANG_ASCEND_MK_WORKSPACE", source)
        backend = _new_backend()
        self.assertFalse(hasattr(backend, "_workspace_arena"))

    def test_switch_is_independent_and_legacy_values_fail(self):
        self.addCleanup(draft_mode.cache_clear)
        for env, expected in (
            ({}, "fused"),
            ({"SGLANG_NPU_FUSE_DRAFT_DECODE": "0"}, "stepwise"),
            ({"SGLANG_NPU_FUSE_DRAFT_DECODE": "1"}, "fused"),
            ({"MK_FUSED_DRAFT": "0"}, None),
        ):
            with patch.dict(os.environ, env, clear=True):
                draft_mode.cache_clear()
                if expected:
                    self.assertEqual(draft_mode(), expected)
                else:
                    with self.assertRaises(ValueError):
                        draft_mode()

    def test_draft_captures_once_and_replays_with_fresh_inputs(self):
        backend = _new_backend()
        existing_hook = Mock()
        hooks = [existing_hook]
        runner = backend._decode_runner = NS(
            model_runner=NS(capture_tail_hooks=hooks),
            draft_attn_backend=NS(attn_backends=[object()]),
            eagle_worker=NS(
                _topk1_parents_prealloc=torch.zeros(1, 6),
                _topk1_score_indices_prealloc=torch.arange(7).view(1, 7),
            ),
            raw_bs=1,
        )
        backend._sessions = {}
        backend._short_sessions = {}
        backend._output_copies = {}
        backend._graphs = {}
        backend._outputs = {}
        backend._tp_group = Mock()
        backend._device_module = Mock()
        npu_binding = backend.npu_binding = Mock(
            role="nextn", steps=7, bridge=_capture_bridge(NextNBridge)
        )
        npu_binding.draft_mode = "fused"
        npu_binding.bridge.short_verify = False
        seed = NS(topk_index=torch.tensor([[19]]), hidden_states=torch.ones(1, 4))
        batch = NS(
            batch_size=1,
            req_pool_indices=torch.tensor([0]),
            spec_info=seed,
            positions=torch.tensor([128]),
            out_cache_loc=torch.arange(7),
        )
        infos = [NS(block_tables=torch.zeros(1, 128)) for _ in range(6)]

        draft_tokens = torch.zeros(7, 1, dtype=torch.int32)

        def suffix(batch, ids, positions, hidden, slots, *, short=False):
            return NS(info=infos[0], ids=ids, positions=positions, hidden=hidden,
                      draft_tokens=draft_tokens), tuple(infos[1:])

        npu_binding.bridge.suffix = Mock(side_effect=suffix)
        first_key, second_key = ShapeKey(1), ShapeKey(1, attention_variant="other")
        first = Mock(outputs=NS(token_ids=torch.arange(1, 8).reshape(1, 7)))
        second = Mock(outputs=NS(token_ids=torch.arange(7).reshape(1, 7)))
        short = Mock(outputs=NS(token_ids=torch.arange(2, 9).reshape(1, 7)))
        npu_binding.runtime.capture_suffix_graph.side_effect = [first, second, short]

        def capture_native(key, forward_fn, capture_inputs, post_warmup_hook):
            calls_before = npu_binding.runtime.capture_suffix_graph.call_count
            for _ in range(3):  # Two warmups and one recording.
                forward_fn()
            self.assertEqual(
                npu_binding.runtime.capture_suffix_graph.call_count, calls_before
            )
            backend._graphs[key] = object()

        def draft_forward():
            for hook in hooks:
                hook(runner, None, batch, batch.batch_size)

        with (
            patch.object(
                graph.NPUCudaGraphBackend, "capture_one", side_effect=capture_native
            ) as native,
            patch.object(graph, "forward_context", return_value=nullcontext()),
            patch(
                "sgl_npu_mega.integration.policy.open_native_capture",
                side_effect=lambda: nullcontext(NS(rejected=False, segments=tuple)),
            ),
        ):
            backend.capture_one(first_key, Mock(), batch)
            npu_binding.bridge.short_verify = True
            backend.capture_one(second_key, draft_forward)
            self.assertEqual(hooks, [existing_hook])
            backend.capture_one("native-only", Mock())
            self.assertIn("native-only", backend._graphs)
            self.assertIsNone(backend.get_draft_graph("native-only"))
            with self.assertRaisesRegex(RuntimeError, "native capture failed"):
                backend.capture_one(
                    "failed", Mock(side_effect=RuntimeError("native capture failed"))
                )
            self.assertEqual(hooks, [existing_hook])
            for key, unit in ((first_key, first), (second_key, second), (second_key, short)):
                batch._npu_mk_draft_graph = (backend, key, unit)
                parents, scores, tokens, probs = backend.replay(key, batch)
                self.assertIsNone(probs)
                torch.testing.assert_close(parents, runner.eagle_worker._topk1_parents_prealloc)
                torch.testing.assert_close(
                    scores, runner.eagle_worker._topk1_score_indices_prealloc
                )
                self.assertEqual(
                    parents.data_ptr(), runner.eagle_worker._topk1_parents_prealloc.data_ptr()
                )
                self.assertEqual(
                    scores.data_ptr(), runner.eagle_worker._topk1_score_indices_prealloc.data_ptr()
                )
                torch.testing.assert_close(tokens, unit.outputs.token_ids)
                self.assertNotEqual(tokens.data_ptr(), unit.outputs.token_ids.data_ptr())
            self.assertTrue(npu_binding.bridge.suffix.call_args.kwargs["short"])
        self.assertEqual(native.call_count, 4)
        first.runtime.warmup_static.assert_called_once()
        second.runtime.warmup_static.assert_called_once()
        short.runtime.warmup_static.assert_called_once()
        self.assertIsNone(backend.get_draft_graph("uncaptured"))
        self.assertIs(backend.get_draft_graph(first_key), first)
        self.assertIs(backend.get_draft_graph(second_key), second)
        self.assertIs(backend.get_draft_graph(second_key, short=True), short)
        npu_binding.runtime.capture_suffix_graph.assert_called()
        self.assertEqual(npu_binding.runtime.capture_suffix_graph.call_count, 3)
        self.assertIs(npu_binding.runtime.capture_suffix_graph.call_args.kwargs["draft_output_buffer"],
                      draft_tokens)
        self.assertNotIn("draft_output_buffer", second.update.call_args.kwargs)
        self.assertEqual(second.update.call_args.kwargs["input_ids"].item(), 19)
        first.replay.assert_called_once()
        second.replay.assert_called_once()
        with patch.object(graph.NPUCudaGraphBackend, "cleanup", create=True):
            backend.cleanup()
        self.assertIsNone(backend.get_draft_graph(first_key))

    def test_stepwise_draft_records_one_step_per_shape_and_replays_it(self):
        backend = _new_backend()
        hooks = []
        runner = backend._decode_runner = NS(
            model_runner=NS(capture_tail_hooks=hooks),
            draft_attn_backend=NS(attn_backends=[object()]),
        )
        backend._sessions = {}
        backend._short_sessions = {}
        backend._step_sessions = {}
        backend._output_copies = {}
        backend._graphs = {}
        backend._outputs = {}
        backend._tp_group = Mock()
        backend._device_module = Mock()
        npu_binding = backend.npu_binding = Mock(
            role="nextn", steps=7, bridge=_capture_bridge(NextNBridge)
        )
        npu_binding.draft_mode = "stepwise"
        # A short variant is fused-only; the stepwise mode must not record one.
        npu_binding.bridge.short_verify = True
        seed = NS(topk_index=torch.tensor([[19]]), hidden_states=torch.ones(1, 4))
        batch = NS(
            batch_size=1,
            req_pool_indices=torch.tensor([0]),
            spec_info=seed,
            positions=torch.tensor([128]),
            out_cache_loc=torch.arange(7),
            input_ids=torch.tensor([19]),
        )
        step = NS(
            info=NS(block_tables=torch.ones(1, 128)),
            ids=batch.input_ids,
            positions=batch.positions,
            hidden=seed.hidden_states,
        )
        npu_binding.bridge.suffix = Mock(return_value=(step, ()))
        unit = Mock(outputs=torch.ones(1, 4))
        npu_binding.runtime.capture_step_graph.return_value = unit
        shape_key = object()
        # draft_forward hands one step at a time: one write slot per request.
        step_batch = NS(**{**vars(batch), "out_cache_loc": batch.out_cache_loc[:1]})
        npu_binding.bridge.stage_capture_batch.return_value = nullcontext(step_batch)
        npu_binding.bridge.stage_capture_batch.side_effect = None

        def capture_native(key, forward_fn, capture_inputs, post_warmup_hook):
            forward_fn()
            backend._graphs[key] = object()

        def forward_fn():
            for hook in hooks:
                hook(runner, None, batch, batch.batch_size)

        with (
            patch.object(
                graph.NPUCudaGraphBackend, "capture_one", side_effect=capture_native
            ),
            patch.object(graph, "forward_context", return_value=nullcontext()),
            patch(
                "sgl_npu_mega.integration.policy.open_native_capture",
                side_effect=lambda: nullcontext(NS(rejected=False, segments=tuple)),
            ),
        ):
            backend.capture_one(shape_key, forward_fn)

        # The host graph stays available as the fallback and the fused slots
        # stay empty: this mode owns one step, not the whole round.
        self.assertIn(shape_key, backend._graphs)
        self.assertEqual(backend._sessions, {})
        self.assertEqual(backend._short_sessions, {})
        self.assertIs(backend.get_draft_step_graph(shape_key), unit)
        self.assertIsNone(backend.get_draft_graph(shape_key))
        # One write slot per request, and SGLang keeps logits and sampling.
        slots = npu_binding.bridge.suffix.call_args.args[-1]
        self.assertEqual(tuple(slots.shape), (1, 1))
        recorded = npu_binding.runtime.capture_step_graph.call_args.kwargs
        self.assertEqual(
            set(recorded), {"batch_info", "input_ids", "positions", "previous_hidden_states"}
        )
        self.assertIs(recorded["batch_info"], step.info)
        self.assertEqual(npu_binding.bridge.suffix.call_args.kwargs["phase"], "draft_step")
        unit.runtime.warmup_static.assert_called_once()
        npu_binding.runtime.capture_suffix_graph.assert_not_called()
        unit.replay.assert_not_called()

        hidden = backend.execute_draft_step(unit, step_batch)
        self.assertIs(hidden, unit.outputs)
        self.assertEqual(
            tuple(npu_binding.bridge.suffix.call_args.args[-1].shape), (1, 1)
        )
        self.assertEqual(
            npu_binding.bridge.suffix.call_args.args[-1].data_ptr(),
            step_batch.out_cache_loc.data_ptr(),
        )
        update = unit.update.call_args.kwargs
        self.assertIs(update["batch_info"], step.info)
        self.assertEqual(update["input_ids"].tolist(), [19])
        self.assertIs(update["previous_hidden_states"], seed.hidden_states)
        unit.replay.assert_called_once()
        npu_binding.hit.assert_any_call("replay_draft_decode_step")

        with patch.object(graph.NPUCudaGraphBackend, "cleanup", create=True):
            backend.cleanup()
        self.assertIsNone(backend.get_draft_step_graph(shape_key))

    def test_stepwise_record_retains_hidden_and_reuses_fixed_input_storage(self):
        from dataclasses import replace

        from sgl_npu_mega.integration.tensor_bind import AddressChangedError
        from sgl_npu_mega.models.glm52.glm5_2_mtp import Glm52MTPProposer
        from sgl_npu_mega.models.glm52.glm5_2_mtp_graph import Glm52MTPGraphRunner
        from sgl_npu_mega.models.glm52.model_args import ForwardBatchInfo

        ids = torch.tensor([1, 2], dtype=torch.int32)
        positions = torch.tensor([127, 255])
        hidden = torch.randn(2, 4, dtype=torch.bfloat16)
        recurrent = torch.ones_like(hidden)
        info = ForwardBatchInfo(
            sin_cos_cache=None, k_cache=[], v_cache=[], num_blocks=3,
            block_tables=torch.tensor([[0, -1], [1, 2]], dtype=torch.int32),
            slot_mapping=torch.tensor([[127], [255]]),
            kv_seq_len=torch.tensor([128, 256], dtype=torch.int32),
            q_seq_len=torch.ones(2, dtype=torch.int32),
            num_tokens=2, mask=None, index_rope_positions=positions,
        )
        mtp = Mock(return_value=(hidden, recurrent, None))
        proposer = Glm52MTPProposer(mtp, Mock(return_value=hidden, global_vocab_size=8))
        runner = Glm52MTPGraphRunner(proposer, device_id=0)
        capture = Mock()
        runtime = Mock()
        with (
            patch("bladert.graph.capture.current_capture", return_value=capture),
            patch.object(runner, "_build_recorded", return_value=runtime),
        ):
            unit = runner.record_step(info, ids, positions, hidden)

        capture.retain_output.assert_called_once_with(recurrent)
        mtp.compute_logits.assert_not_called()
        self.assertIs(unit.outputs, recurrent)
        self.assertIs(mtp.call_args.args[0].block_tables, info.block_tables)
        self.assertFalse(mtp.call_args.kwargs["mask_position_zero"])

        ids.add_(1)
        info.slot_mapping.add_(1)
        with patch("sgl_npu_mega.integration.tensor_bind.copy_into") as copy:
            unit.update(
                batch_info=replace(info), input_ids=ids.view_as(ids),
                positions=positions, previous_hidden_states=hidden,
            )
            copy.assert_not_called()
        with self.assertRaises(AddressChangedError):
            unit.update(
                batch_info=replace(info, slot_mapping=info.slot_mapping.clone()),
                input_ids=ids, positions=positions, previous_hidden_states=hidden,
            )

    def test_build_unit_zeroes_uninitialized_draft_output_buffer_rows(self):
        from sgl_npu_mega.models.glm52.glm5_2_mtp import Glm52MTPProposer
        from sgl_npu_mega.models.glm52.glm5_2_mtp_graph import Glm52MTPGraphRunner
        from sgl_npu_mega.models.glm52.model_args import ForwardBatchInfo

        packed = torch.tensor([[3, 5], [-1153131333, 2147483647], [9999999, -42]], dtype=torch.int32)
        ids = packed[0].detach()
        positions = torch.tensor([1, 2], dtype=torch.int32)
        hidden = torch.zeros(2, 4, dtype=torch.bfloat16)
        sample_idx = torch.arange(2, dtype=torch.int64)
        info = ForwardBatchInfo(
            sin_cos_cache=None, k_cache=[], v_cache=[], num_blocks=2,
            block_tables=torch.tensor([[0], [1]], dtype=torch.int32),
            slot_mapping=torch.tensor([[1], [2]], dtype=torch.int32),
            kv_seq_len=torch.tensor([2, 3], dtype=torch.int32),
            q_seq_len=torch.ones(2, dtype=torch.int32),
            num_tokens=2, mask=None, index_rope_positions=positions,
        )
        proposer = Glm52MTPProposer(Mock(), Mock(global_vocab_size=16))
        proposer.include_seed_in_output = True
        runner = Glm52MTPGraphRunner(proposer, device_id=0)
        with patch.object(runner, "_capture", return_value=(Mock(), Mock())):
            runner._capture_graph_unit(
                first_batch_info=info, input_ids=ids, positions=positions,
                target_hidden_states=hidden, token_indices_to_sample=sample_idx,
                num_spec_steps=2, next_batch_infos=(info,), return_step_logits=False,
                bind_direct=True, tune_serving_capture=False, draft_output_buffer=packed,
            )
        self.assertEqual(packed[0].tolist(), [3, 5])
        self.assertEqual(packed[1:].tolist(), [[0, 0], [0, 0]])

    def test_padded_draft_replay_uses_megakernel_session_and_rejects_invalid_shapes(self):
        from sglang.srt.model_executor.runner.shape_key import ShapeKey

        backend = _new_backend()
        backend.npu_binding = NS(role="nextn")
        backend._decode_runner = NS(raw_bs=1)
        key = ShapeKey(size=2)
        unit = Mock()
        batch = NS(batch_size=2, _npu_mk_draft_graph=(backend, key, unit))
        with (
            patch.object(graph.NPUCudaGraphBackend, "replay", return_value="native") as native,
            patch.object(backend, "_replay_fused_draft", return_value="mk") as fused,
        ):
            self.assertEqual(backend.replay(key, batch), "mk")
        native.assert_not_called()
        fused.assert_called_once_with(
            key, batch, unit, raw_batch_size=1, padded_batch_size=2
        )
        self.assertFalse(hasattr(batch, "_npu_mk_draft_graph"))

        # Mismatched padded batch_size or out-of-range raw_bs falls back to native.
        for raw_bs, batch_size in ((3, 2), (0, 2), (1, 1)):
            backend._decode_runner = NS(raw_bs=raw_bs)
            bad = NS(batch_size=batch_size, _npu_mk_draft_graph=(backend, key, unit))
            with (
                patch.object(graph.NPUCudaGraphBackend, "replay", return_value="native") as native,
                patch.object(backend, "_replay_fused_draft") as fused,
            ):
                self.assertEqual(backend.replay(key, bad), "native")
            native.assert_called_once_with(key, bad)
            fused.assert_not_called()
            self.assertFalse(hasattr(bad, "_npu_mk_draft_graph"))

    def test_padded_target_replay_forwards_padded_batch_size_and_rejects_ragged(self):
        from sglang.srt.model_executor.runner.shape_key import ShapeKey
        from sgl_npu_mega.integration.binding import TargetRoute

        backend = _new_backend()
        unit = Mock()
        key = ShapeKey(size=4)
        backend._sessions = {key: unit}
        backend._short_sessions = {}
        backend.npu_binding = NS(
            role="target",
            target_route=Mock(return_value=TargetRoute.GENERIC),
        )
        backend._decode_runner = NS(bs=4, ragged_verify_mode=False)
        batch = NS(batch_size=3)
        with (
            patch.object(graph.NPUCudaGraphBackend, "replay", return_value="native") as native,
            patch.object(backend, "_replay_target", return_value="mk") as replay_target,
        ):
            self.assertEqual(backend.replay(key, batch), "mk")
        native.assert_not_called()
        replay_target.assert_called_once_with(
            key, batch, unit, variant=TargetRoute.GENERIC, padded_batch_size=4
        )

        # Ragged verify mode or live batch > padded bucket falls back to native.
        for runner_ns, live_bs in (
            (NS(bs=4, ragged_verify_mode=True), 3),
            (NS(bs=4, ragged_verify_mode=False), 5),
        ):
            backend._decode_runner = runner_ns
            backend.npu_binding.target_route = Mock(
                side_effect=lambda _b, *, generic_ready, short_ready: (
                    TargetRoute.GENERIC if generic_ready else TargetRoute.HOST
                )
            )
            bad = NS(batch_size=live_bs)
            with (
                patch.object(graph.NPUCudaGraphBackend, "replay", return_value="native") as native,
                patch.object(backend, "_replay_target") as replay_target,
            ):
                self.assertEqual(backend.replay(key, bad), "native")
            native.assert_called_once_with(key, bad)
            replay_target.assert_not_called()

    def test_prepare_replay_skips_load_batch_and_reuses_one_target_vote(self):
        from sglang.srt.model_executor.runner.shape_key import ShapeKey
        from sgl_npu_mega.integration.binding import TargetRoute

        backend = _new_backend()
        backend._strategy = None
        backend._sessions = {}
        backend._short_sessions = {}
        backend._prepared_target_replay = None
        key = ShapeKey(size=4)
        unit = Mock()
        backend._sessions = {key: unit}
        route = Mock(return_value=TargetRoute.GENERIC)
        backend.npu_binding = NS(role="target", target_route=route)
        runner = NS(
            bs=1,
            raw_bs=0,
            raw_num_token=0,
            capture_bs=[1, 2, 4, 8],
            captured_req_width=6,
            ragged_verify_mode=False,
            require_mlp_tp_gather=False,
            deepep_adapter=NS(replay=Mock()),
            model_runner=NS(pp_size=1, hisparse_coordinator=None),
            _pad_to_bucket=lambda raw, buckets: next(b for b in buckets if b >= raw),
            _capture_graph_size=lambda *, bs, num_tokens: bs,
            _resolve_attention_variant=lambda batch, bs: None,
            _resolve_lora_variant=lambda batch: None,
            _make_graph_key=lambda size, variant_label=None, attention_variant=None: ShapeKey(
                size=size, variant_label=variant_label, attention_variant=attention_variant
            ),
            _with_logits_variant=lambda shape, logits: shape,
            _resolve_logits_variant=lambda batch, padded=False: None,
            _replay_pads_rows=lambda **kwargs: False,
            _replay_graph_key=None,
        )
        backend._decode_runner = runner
        mode = NS(is_decode=lambda: False, is_target_verify=lambda: True)
        batch = NS(batch_size=3, forward_mode=mode, ragged_verify_layout=None)

        with patch.object(graph.NPUCudaGraphBackend, "prepare_replay", return_value=False) as stock:
            self.assertTrue(backend.prepare_replay(batch))
        stock.assert_not_called()
        self.assertEqual(runner.raw_bs, 3)
        self.assertEqual(runner.bs, 4)
        self.assertEqual(runner.raw_num_token, 18)
        self.assertEqual(runner._replay_graph_key, key)
        runner.deepep_adapter.replay.assert_called_once_with()
        route.assert_called_once()

        with (
            patch.object(graph.NPUCudaGraphBackend, "replay", return_value="native") as native,
            patch.object(backend, "_replay_target", return_value="mk") as replay_target,
        ):
            self.assertEqual(backend.replay(key, batch), "mk")
        native.assert_not_called()
        replay_target.assert_called_once_with(
            key, batch, unit, variant=TargetRoute.GENERIC, padded_batch_size=4
        )
        self.assertEqual(route.call_count, 1)

        # A declined route leaves load_batch in charge and does not cache a replay.
        route.return_value = TargetRoute.HOST
        with patch.object(graph.NPUCudaGraphBackend, "prepare_replay", return_value=False) as stock:
            self.assertFalse(backend.prepare_replay(batch))
        stock.assert_called_once_with(batch)
        self.assertIsNone(backend._prepared_target_replay)

        # Ragged verify and a non-target role stay on the stock path.
        runner.ragged_verify_mode = True
        route.return_value = TargetRoute.GENERIC
        with patch.object(graph.NPUCudaGraphBackend, "prepare_replay", return_value=False) as stock:
            self.assertFalse(backend.prepare_replay(batch))
        stock.assert_called_once_with(batch)
        runner.ragged_verify_mode = False
        backend.npu_binding = NS(role="nextn", target_route=route)
        with patch.object(graph.NPUCudaGraphBackend, "prepare_replay", return_value=False) as stock:
            self.assertFalse(backend.prepare_replay(batch))
        stock.assert_called_once_with(batch)

    def test_shared_logits_staging_does_not_overwrite_overlapping_shapes(self):
        backend = _new_backend()
        backend._output_copies = {}
        scratch = torch.ones(8, 4)
        large = backend._copy_output((8, "logits"), scratch)
        small = backend._copy_output((1, "logits"), scratch[:1].fill_(2))
        other = backend._copy_output((8, "logits"), scratch.fill_(3))
        self.assertTrue(torch.all(large == 1))
        self.assertTrue(torch.all(small == 2))
        self.assertTrue(torch.all(other == 3))

    def test_output_copies_reuse_two_generations_without_aliasing_session(self):
        backend = _new_backend()
        backend._output_copies = {}
        source = torch.tensor([1, 2])
        first = backend._copy_output("logits", source)
        source.add_(2)
        second = backend._copy_output("logits", source)
        self.assertEqual(first.tolist(), [1, 2])
        self.assertEqual(second.tolist(), [3, 4])
        source.add_(2)
        third = backend._copy_output("logits", source)
        self.assertEqual(third.data_ptr(), first.data_ptr())
        self.assertNotEqual(second.data_ptr(), third.data_ptr())
        self.assertNotEqual(source.data_ptr(), third.data_ptr())
        self.assertEqual(second.tolist(), [3, 4])
        self.assertEqual(third.tolist(), [5, 6])

    def test_bind_captured_update_copies_into_capture_buffers(self):
        from types import SimpleNamespace as NS

        from sgl_npu_mega.models.glm52.model_args import bind_captured_update

        pool = torch.zeros(2, 4)
        bound = NS(
            kv_seq_len=torch.zeros(1, dtype=torch.int32),
            block_tables=torch.zeros(1, 4, dtype=torch.int32),
            k_cache=[pool],
        )
        ids = torch.zeros(2, dtype=torch.int64)
        positions = torch.zeros(2, dtype=torch.int64)
        update = bind_captured_update(bound, ids, positions)
        update(
            NS(
                kv_seq_len=torch.tensor([3], dtype=torch.int32),
                block_tables=torch.tensor([[1, 2, 3, 4]], dtype=torch.int32),
                k_cache=[pool],
            ),
            torch.tensor([7, 8]),
            torch.tensor([9, 10]),
        )
        self.assertEqual(ids.tolist(), [7, 8])
        self.assertEqual(positions.tolist(), [9, 10])
        self.assertEqual(bound.kv_seq_len.tolist(), [3])
        self.assertEqual(bound.block_tables.tolist(), [[1, 2, 3, 4]])
        with self.assertRaises(RuntimeError):
            update(
                NS(
                    kv_seq_len=bound.kv_seq_len,
                    block_tables=bound.block_tables,
                    k_cache=[torch.zeros(2, 4)],
                ),
                ids,
                positions,
            )

    def test_stock_target_capture_uses_the_batch_for_each_shape(self):
        backend = _new_backend()
        existing_hook = Mock()
        hooks = [existing_hook]
        runner = backend._decode_runner = NS(model_runner=NS(capture_head_hooks=hooks))
        backend.npu_binding = Mock(role="target")
        backend._device_module = Mock()
        backend._sessions = {}
        backend._short_sessions = {}
        def capture_mk(key, batch, *, short=False):
            self.assertIn(key, backend._graphs)
            self.assertEqual(hooks, [existing_hook])

        backend._capture_session = Mock(side_effect=capture_mk)

        def capture_native(key, forward_fn, capture_inputs, post_warmup_hook):
            self.assertIsNone(capture_inputs)
            for _ in range(3):  # Two warmups followed by native capture.
                forward_fn()
            backend._graphs[key] = object()

        def deliver_batch(batch):
            for hook in hooks:
                hook(runner, batch)

        with patch.object(
            graph.NPUCudaGraphBackend, "capture_one", side_effect=capture_native
        ) as native:
            for key, route in (
                (1, TargetRoute.GENERIC),
                (2, TargetRoute.HOST),
                (4, TargetRoute.SHORT),
            ):
                batch = NS(batch_size=key)
                backend.npu_binding.target_route.return_value = route
                backend.capture_one(key, lambda: deliver_batch(batch))
                self.assertEqual(hooks, [existing_hook])
                self.assertIn(key, backend._graphs)
                self.assertIs(backend.npu_binding.target_route.call_args.args[0], batch)
                expected = [] if route == TargetRoute.HOST else [call(key, batch)]
                if route == TargetRoute.SHORT:
                    expected.insert(0, call(key, batch, short=True))
                self.assertEqual(backend._capture_session.call_args_list, expected)
                backend._capture_session.reset_mock()

            with self.assertRaisesRegex(RuntimeError, "native capture failed"):
                backend.capture_one(
                    8, Mock(side_effect=RuntimeError("native capture failed"))
                )
            self.assertEqual(hooks, [existing_hook])
            backend._capture_session.assert_not_called()
            self.assertNotIn(8, backend._graphs)
            self.assertEqual(native.call_count, 4)

    def test_backend_uses_only_the_model_graph_interface(self):
        backend = _new_backend()
        self._set_target_runner(backend)
        backend._device_module = Mock()
        backend._sessions = {}
        backend._short_sessions = {}
        scratch = torch.arange(128, 256)
        allocator = Mock(page_size=128)
        allocator.alloc.return_value = scratch
        backend._decode_runner.model_runner.token_to_kv_pool_allocator = allocator
        bridge = Mock(
            spec=ModelBridge
        )
        bridge.supports_batch_layout.return_value = True
        bridge.can_use_short_context.return_value = False
        backend.npu_binding = Binding(
            "target", "stepwise", 7, bridge, constraints=GLM52,
        )
        backend.npu_binding.runtime = object()
        backend.npu_binding.hit = Mock()
        mode = NS(is_decode=lambda: True, is_target_verify=lambda: False)
        batch = NS(
            batch_size=1, forward_mode=mode, input_ids=torch.tensor([1]),
            positions=torch.tensor([0]), out_cache_loc=torch.tensor([129]),
            seq_lens_cpu=[1], sampling_info=NS(is_all_greedy=True), return_logprob=False,
        )
        shape_key = ShapeKey(1)
        unit = Mock()
        order = Mock()
        order.attach_mock(unit.runtime.warmup_static, "warmup")
        order.attach_mock(backend._device_module.synchronize, "synchronize")
        order.attach_mock(allocator.free, "free")

        @contextmanager
        def prepare_batch(batch, *, mode, steps, borrow_kv):
            with borrow_kv(batch.batch_size, 1) as pages:
                self.assertIsNotNone(pages)
                yield batch

        bridge.stage_capture_batch.side_effect = prepare_batch
        builder = Mock(return_value=unit)
        bridge.make_capture_recorder.return_value = builder
        bridge.replay.return_value = "model output"

        with (
            patch.object(graph.NPUCudaGraphBackend, "capture_one"),
            patch.object(graph, "get_forward_context"),
            patch.object(graph, "forward_context", return_value=nullcontext()),
            patch.object(backend, "_capture_unit", side_effect=lambda build, role: build()),
            patch.object(graph.NPUCudaGraphBackend, "replay", return_value="native") as native,
        ):
            backend.capture_one(shape_key, Mock(), batch)
            self.assertEqual(
                order.mock_calls, [call.warmup(), call.synchronize(), call.free(scratch)]
            )
            self.assertIs(backend._sessions[shape_key], unit)
            bridge.make_capture_recorder.assert_called_once()
            builder.assert_called_once_with()
            self.assertEqual(backend.replay(shape_key, batch), "model output")
            self.assertEqual(backend.replay(ShapeKey(2), batch), "native")
            bridge.replay.assert_called_once()
            self.assertIs(bridge.replay.call_args.args[0], unit)
            native.assert_called_once()

    def test_target_is_warmed_before_publication_and_replay_never_builds(self):
        for verify in (False, True):
            with self.subTest(verify=verify):
                self._check_target_capture_and_replay(verify)

    def _check_target_capture_and_replay(self, verify):
        backend = _new_backend()
        stock = self._set_target_runner(backend)
        backend._device_module = Mock()
        backend._tp_group = Mock()
        backend._sessions = {}
        backend._short_sessions = {}
        backend._graphs = {}
        backend._outputs = {}
        npu_binding = backend.npu_binding = Mock(
            role="target", steps=7, bridge=_capture_bridge()
        )
        npu_binding.target_route.return_value = TargetRoute.GENERIC
        mode = NS(is_target_verify=lambda: verify, is_decode=lambda: not verify)
        width = 8 if verify else 1
        batch = NS(
            batch_size=1,
            forward_mode=mode,
            input_ids=torch.arange(width),
            positions=torch.arange(width),
            out_cache_loc=torch.arange(width),
            req_pool_indices=torch.tensor([0]),
            input_embeds=None,
        )
        info = NS(block_tables=torch.ones(1, 128))
        build_inputs = Mock(
            return_value=NS(info=info, ids=batch.input_ids, positions=batch.positions)
        )
        if verify:
            npu_binding.bridge.build_target_verify = build_inputs
        else:
            npu_binding.bridge.build = build_inputs
        unit = Mock(outputs=(torch.ones(width, 2), torch.ones(width, 3)))
        unit.runtime.warmup_static.side_effect = lambda: self.assertEqual(
            backend._sessions, {}
        )
        npu_binding.runtime.capture_target_graph.return_value = [unit]
        forward = Mock()
        shape_key = object()

        def keep_npu_graph(key, *args, **kwargs):
            backend._graphs[key] = Mock(name="npu")

        with (
            patch.object(
                graph.NPUCudaGraphBackend, "capture_one", side_effect=keep_npu_graph
            ) as native,
            patch.object(graph, "get_forward_context"),
            patch.object(graph, "forward_context", return_value=nullcontext()),
            patch(
                "sgl_npu_mega.integration.policy.open_native_capture",
                side_effect=lambda: nullcontext(NS(rejected=False, segments=tuple)),
            ),
            patch.object(graph.NPUCudaGraphBackend, "replay", return_value="npu") as npu,
        ):
            backend.capture_one(shape_key, forward, batch)
            native.assert_called_once()
            self.assertIn(shape_key, backend._graphs)
            unit.replay.assert_not_called()
            unit.runtime.warmup_static.assert_called_once()
            npu_binding.target_route.return_value = TargetRoute.HOST
            self.assertEqual(backend.replay(shape_key, batch), "npu")
            unit.replay.assert_not_called()
            npu_binding.target_route.return_value = TargetRoute.GENERIC
            first = backend.replay(shape_key, batch)
            second = backend.replay(shape_key, batch)
            stock.assert_not_called()
            unit.outputs[0].zero_()
            self.assertEqual(first.next_token_logits.sum().item(), width * 2)
            if verify:
                self.assertNotEqual(
                    first.hidden_states.data_ptr(), second.hidden_states.data_ptr()
                )
            else:
                self.assertIsNone(first.hidden_states)
            self.assertEqual(npu.call_count, 1)
            unit.replay.side_effect = RuntimeError("replay failed")
            with self.assertRaisesRegex(RuntimeError, "replay failed"):
                backend.replay(shape_key, batch)
            unit.replay.side_effect = None
            unit.update.side_effect = RuntimeError("address changed")
            with self.assertRaisesRegex(RuntimeError, "address changed"):
                backend.replay(shape_key, batch)
            self.assertEqual(npu.call_count, 1)
            npu_binding.runtime.capture_target_graph.assert_called_once()

    def test_verify_switches_between_megakernel_variants_before_replay(self):
        backend = _new_backend()
        self._set_target_runner(backend)
        backend._device_module = Mock()
        backend._sessions = {}
        backend._short_sessions = {}
        bridge = _capture_bridge()
        bridge.short_verify = True
        bridge.supports_batch_layout = Mock(return_value=True)
        npu_binding = backend.npu_binding = Binding(
            "target", "stepwise", 7, bridge, constraints=GLM52,
        )
        npu_binding.hit = Mock()
        npu_binding.runtime = Mock()
        batch = NS(
            batch_size=1,
            forward_mode=NS(is_target_verify=lambda: True, is_decode=lambda: False),
            seq_lens_cpu=[2039],
            input_ids=torch.arange(8),
            positions=torch.arange(8),
            out_cache_loc=torch.arange(8),
            req_pool_indices=torch.tensor([0]),
            sampling_info=NS(is_all_greedy=True),
            return_logprob=False,
        )
        generic_info = NS(block_tables=torch.ones(1, 128))
        short_info = NS(block_tables=torch.ones(1, 128))

        def prepare(batch, ids, positions, *, short=False):
            return NS(
                info=short_info if short else generic_info, ids=ids, positions=positions
            )

        bridge.build_target_verify = Mock(side_effect=prepare)
        generic = Mock(outputs=(torch.ones(8, 2), torch.ones(8, 3)))
        short = Mock(outputs=(torch.zeros(8, 2), torch.zeros(8, 3)))
        npu_binding.runtime.capture_target_graph.side_effect = [[short], [generic]]
        from sglang.srt.model_executor.runner.shape_key import ShapeKey

        key = ShapeKey(size=1)
        identity_vote = Mock(side_effect=lambda route: route)

        with (
            patch.object(graph, "agree_target_route", identity_vote),
            patch.object(graph.NPUCudaGraphBackend, "capture_one") as capture,
            patch.object(graph.NPUCudaGraphBackend, "replay", return_value="host") as host,
            patch.object(graph, "get_forward_context"),
            patch.object(graph, "forward_context", return_value=nullcontext()),
            patch.object(
                backend, "_capture_unit", side_effect=lambda build, role: build()
            ),
        ):
            backend.capture_one(key, Mock(), batch)
            capture.assert_called_once()
            generic.replay.assert_not_called()
            short.replay.assert_not_called()
            generic.runtime.warmup_static.assert_called_once()
            short.runtime.warmup_static.assert_called_once()

            backend._decode_runner.bs = 2
            self.assertEqual(backend.replay(key, batch), "host")
            host.assert_called_once_with(key, batch)
            generic.update.assert_not_called()
            short.update.assert_not_called()
            host.reset_mock()
            backend._decode_runner.bs = 1

            self.assertEqual(backend.replay(key, batch).next_token_logits.sum().item(), 0)
            short.update.assert_called_once_with(
                short_info, batch.input_ids, batch.positions
            )
            short.replay.assert_called_once()
            generic.replay.assert_not_called()

            batch.seq_lens_cpu = [2041]
            self.assertEqual(backend.replay(key, batch).next_token_logits.sum().item(), 16)
            generic.update.assert_called_once_with(
                generic_info, batch.input_ids, batch.positions
            )
            generic.replay.assert_called_once()
            host.assert_not_called()

            batch.seq_lens_cpu = [2039]
            # A peer declining the short graph removes it from every rank.
            # The generic graph stays available and needs no per-step vote.
            with patch.object(graph, "all_admit", return_value=False), patch.object(
                backend, "_capture_unit", return_value=None,
            ):
                backend._capture_session(key, batch, short=True)
            self.assertNotIn(key, backend._short_sessions)
            backend.replay(key, batch)
            identity_vote.assert_called_once()
            self.assertEqual(generic.replay.call_count, 2)
            short.replay.assert_called_once()

            generic.update.side_effect = RuntimeError("address changed")
            with self.assertRaisesRegex(RuntimeError, "address changed"):
                backend.replay(key, batch)
            host.assert_not_called()

    def test_serving_config_names_every_failed_gate(self):
        cfg = _accepted_cfg()
        self.assertEqual(serving_config_failures(cfg, constraints=GLM52), [])
        for size in (1, 2, 3, 4):
            cfg.max_running_requests = size
            self.assertEqual(serving_config_failures(cfg, constraints=GLM52), [])
        cfg.max_running_requests = 4
        cfg.tp_size = 2
        cfg.enable_lora = True
        cfg.speculative_algorithm = "EAGLE"
        cfg.speculative_eagle_topk = 2
        cfg.speculative_num_steps = 1
        cfg.speculative_num_draft_tokens = 1
        text = "; ".join(serving_config_failures(cfg, constraints=GLM52))
        for piece in (
            "tp_size=2",
            "enable_lora is enabled",
            "algorithm='EAGLE'",
        ):
            self.assertIn(piece, text)

    def test_prepare_logs_and_reraises_the_original_error(self):
        from sgl_npu_mega.models.glm52 import spec

        for role, prepare in (
            ("target", spec.prepare_target),
            ("nextn", spec.prepare_nextn),
        ):
            with self.subTest(role=role):
                error = RuntimeError("binding failed")
                with (
                    patch.object(spec, "open_role", side_effect=error),
                    self.assertLogs(spec.__name__, level="ERROR") as logged,
                    self.assertRaises(RuntimeError) as raised,
                ):
                    prepare(object(), object())

                self.assertIs(raised.exception, error)
                (record,) = logged.records
                self.assertEqual(
                    record.getMessage(), f"[sgl_npu_mega] prepare_{role} failed"
                )
                self.assertIs(record.exc_info[1], error)
                self.assertIsNotNone(record.exc_info[2])

    def test_prepare_records_why_it_declined(self):
        from sgl_npu_mega.models.glm52.spec import prepare_target

        self.addCleanup(draft_mode.cache_clear)
        runner = NS(physical_slots=False)
        cfg = _accepted_cfg()
        cfg.cuda_graph_config.decode.backend = "disabled"
        with patch.dict(os.environ, {}, clear=True):
            draft_mode.cache_clear()
            declined = prepare_target(runner, cfg)
        self.assertFalse(declined.expected)
        self.assertIn("decode.backend='disabled'", declined.reason)
        self.assertIn("request ids are virtual", declined.reason)
        self.assertFalse(hasattr(prepare_target, "decline_reason"))

    def test_missing_graph_config_uses_the_host_full_default(self):
        from sgl_npu_mega.models.glm52.spec import prepare_target

        self.addCleanup(draft_mode.cache_clear)
        runner = NS(physical_slots=False)
        cfg = _accepted_cfg()
        cfg.cuda_graph_config = None
        with patch.dict(os.environ, {}, clear=True):
            draft_mode.cache_clear()
            declined = prepare_target(runner, cfg)
        self.assertFalse(declined.expected)
        self.assertNotIn("decode.backend", declined.reason)
        self.assertIn("request ids are virtual", declined.reason)

    def test_memory_saver_declines_all_mk_roles_before_accept(self):
        from sglang.kernels.plugin_kernels.npu.spec import Decline
        from sgl_npu_mega.integration import binding
        from sgl_npu_mega.models.glm52 import spec

        runner = NS(physical_slots=True, model=object(), token_to_kv_pool=object())
        cfg = _accepted_cfg()
        cfg.speculative_num_steps = 7
        bridge = object()
        for prepare, mode, memory_saver, should_decline in (
            (spec.prepare_target, "stepwise", True, True),
            (spec.prepare_nextn, "fused", True, True),
            (spec.prepare_nextn, "stepwise", True, True),
            (spec.prepare_target, "stepwise", False, False),
            (spec.prepare_nextn, "stepwise", False, False),
            (spec.prepare_nextn, "fused", False, False),
        ):
            cfg.enable_memory_saver = memory_saver
            with (
                self.subTest(
                    prepare=prepare.__name__, mode=mode, memory_saver=memory_saver
                ),
                patch.dict(os.environ, {}, clear=True),
                patch.object(binding, "draft_mode", return_value=mode),
                patch.object(binding, "mk_draft_enabled", return_value=True),
                patch.object(spec, "accept", return_value=([], bridge)) as accept,
            ):
                outcome = prepare(runner, cfg)
                if should_decline:
                    self.assertIsInstance(outcome, Decline)
                    self.assertTrue(outcome.expected)
                    self.assertIn("--enable-memory-saver", outcome.reason)
                    accept.assert_not_called()
                else:
                    self.assertIsInstance(outcome, Binding)
                    self.assertIs(outcome.bridge, bridge)
                    accept.assert_called_once()

    def test_native_draft_decline_is_expected(self):
        from sgl_npu_mega.integration.policy import mk_draft_enabled
        from sgl_npu_mega.models.glm52.spec import prepare_nextn

        self.addCleanup(draft_mode.cache_clear)
        self.addCleanup(mk_draft_enabled.cache_clear)
        runner = NS(physical_slots=True)
        cfg = _accepted_cfg()
        with patch.dict(
            os.environ,
            {"SGLANG_NPU_MK_DRAFT_DECODE": "0", "SGLANG_NPU_FUSE_DRAFT_DECODE": "0"},
            clear=True,
        ):
            draft_mode.cache_clear()
            mk_draft_enabled.cache_clear()
            declined = prepare_nextn(runner, cfg)
        self.assertTrue(declined.expected)
        self.assertIn("MK does not run the draft model", declined.reason)


def _accepted_cfg():
    """An admitted GLM-5.2 configuration with the host's full graph backend."""
    return serving_args(
        max_running_requests=1,
        cuda_graph_config=NS(decode=NS(backend="full")),
    )


if __name__ == "__main__":
    unittest.main()
