import unittest
import json
import os
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest import mock

try:  # NPU-only dependencies: the CPU unit gate must skip, not fail
    import bladert  # noqa: F401
    import torch_npu  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires bladert, torch_npu: {exc}") from exc

from sgl_npu_mega.integration import graph_registry, profile_follow
from sgl_npu_mega.integration.graph_registry import record_graph


class _Result:
    def __init__(self, success):
        self.success = success


class ProfileFollowTests(unittest.TestCase):
    def setUp(self):
        profile_follow.reset_for_tests()
        graph_registry.reset_for_tests()
        self._saved = {
            name: os.environ.get(name)
            for name in (
                "MK_PROFILE_FOLLOW_SGLANG",
                "SGLANG_PROFILE_V2",
                "ENABLE_PROFILE",
                "ENABLE_PROFILE_AICORE",
                "PROFILE_FILTER_LEVEL",
                "MEGA_PROFILE_OUTPUT_DIR",
                "MEGA_PROFILE_HOST_OUTPUT_DIR",
                "MK_PROFILE_MAX_STEPS",
                "MK_PROFILE_WINDOW_ID",
                "MK_PROFILE_DIR",
            )
        }
        for name in self._saved:
            os.environ.pop(name, None)

    def tearDown(self):
        profile_follow.reset_for_tests()
        graph_registry.reset_for_tests()
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def test_follow_defaults_on_and_explicit_off_disables_it(self):
        self.assertTrue(profile_follow.follow_enabled())
        os.environ["MK_PROFILE_FOLLOW_SGLANG"] = "0"
        self.assertFalse(profile_follow.follow_enabled())
        os.environ["MK_PROFILE_FOLLOW_SGLANG"] = "maybe"
        self.assertFalse(profile_follow.follow_enabled())

    def test_v2_is_not_the_default(self):
        self.assertFalse(profile_follow.profile_v2_enabled())
        os.environ["SGLANG_PROFILE_V2"] = "1"
        self.assertTrue(profile_follow.profile_v2_enabled())

    def test_dump_host_profile_loads__bladert(self):
        native = ModuleType("bladert.graph.native")
        native.load_pybind_module = mock.Mock()
        runtime = ModuleType("_bladert")
        runtime.dump_host_profile = mock.Mock(return_value=3)

        with mock.patch.dict(sys.modules, {
            "bladert.graph.native": native,
            "_bladert": runtime,
        }):
            self.assertEqual(profile_follow._dump_host_profile(), 3)

        native.load_pybind_module.assert_called_once_with("_bladert")
        runtime.dump_host_profile.assert_called_once_with()

    def test_successful_cpu_gpu_start_opens_and_stop_restores(self):
        os.environ["ENABLE_PROFILE"] = "OFF"
        os.environ["ENABLE_PROFILE_AICORE"] = "OFF"
        profile_follow._capture_snapshot()
        with tempfile.TemporaryDirectory() as root:
            capture_dir = (
                profile_follow.Path(root) /
                f"A5-10_{os.getpid()}_20261201000000000_ascend_pt"
            )
            manager = SimpleNamespace(
                profile_in_progress=True,
                torch_profiler_output_dir=root,
                torch_profiler=SimpleNamespace(
                    prof_if=SimpleNamespace(prof_path=str(capture_dir))
                ),
            )
            self.assertTrue(profile_follow.open_window(_Result(True), manager))
            self.assertEqual(os.environ["ENABLE_PROFILE"], "ON")
            self.assertEqual(os.environ["ENABLE_PROFILE_AICORE"], "ON")
            bladert_dir = capture_dir / "bladert"
            self.assertEqual(os.environ["MEGA_PROFILE_OUTPUT_DIR"], str(bladert_dir))
            self.assertEqual(
                os.environ["MEGA_PROFILE_HOST_OUTPUT_DIR"], str(bladert_dir / "host")
            )
            self.assertEqual(os.environ["MK_PROFILE_MAX_STEPS"], "2")
            self.assertIn("MK_PROFILE_WINDOW_ID", os.environ)
            self.assertEqual(os.environ["PROFILE_FILTER_LEVEL"], "0")
            self.assertFalse(profile_follow.open_window(_Result(True), manager))
            running_status = json.loads(
                (bladert_dir / "bladert_status.json").read_text(encoding="utf-8")
            )
            self.assertEqual(running_status["state"], "running")
            self.assertEqual(running_status["pid"], os.getpid())

            manager.profile_in_progress = False
            trace_path = capture_dir / "bladert" / "bladert_trace_view.json.gz"
            trace_path.write_bytes(b"trace")
            with mock.patch.object(profile_follow, "_dump_host_profile", return_value=0), mock.patch.object(
                profile_follow, "_convert_profile", return_value=str(trace_path)
            ):
                written = profile_follow.close_window(_Result(True), manager, stage=None)
            self.assertEqual(written, str(trace_path))
            status = json.loads(
                (bladert_dir / "bladert_status.json").read_text(encoding="utf-8")
            )
            self.assertEqual(status["state"], "succeeded")
            self.assertEqual(status["trace_path"], str(trace_path))
            self.assertEqual(status["trace_size_bytes"], len(b"trace"))
            self.assertIsNone(status["error"])
            self.assertEqual(status["counts"]["captures"], 0)
            self.assertFalse(list(bladert_dir.glob(".bladert_status-*.tmp")))
        self.assertEqual(os.environ["ENABLE_PROFILE"], "OFF")
        self.assertEqual(os.environ["ENABLE_PROFILE_AICORE"], "OFF")
        self.assertNotIn("MEGA_PROFILE_OUTPUT_DIR", os.environ)
        self.assertNotIn("MK_PROFILE_MAX_STEPS", os.environ)
        self.assertNotIn("MK_PROFILE_WINDOW_ID", os.environ)
        self.assertNotIn("PROFILE_FILTER_LEVEL", os.environ)

    def test_failed_conversion_writes_failed_status_and_still_restores_env(self):
        with tempfile.TemporaryDirectory() as root:
            capture_dir = profile_follow.Path(root) / "capture_ascend_pt"
            manager = SimpleNamespace(
                profile_in_progress=True,
                torch_profiler_output_dir=root,
                torch_profiler=SimpleNamespace(
                    prof_if=SimpleNamespace(prof_path=str(capture_dir))
                ),
            )
            result = _Result(True)
            self.assertTrue(profile_follow.open_window(result, manager))
            bladert_dir = capture_dir / "bladert"
            manager.profile_in_progress = False
            with mock.patch.object(profile_follow, "_dump_host_profile", return_value=0), mock.patch.object(
                profile_follow, "_convert_profile", side_effect=RuntimeError("boom")
            ):
                self.assertIsNone(profile_follow.close_window(result, manager))
            status = json.loads(
                (bladert_dir / "bladert_status.json").read_text(encoding="utf-8")
            )
            self.assertEqual(status["state"], "failed")
            self.assertIn("conversion failed", status["error"])
            self.assertTrue(result.success)
            self.assertFalse(manager.profile_in_progress)
            self.assertNotIn("MEGA_PROFILE_OUTPUT_DIR", os.environ)
            self.assertFalse(profile_follow._window_open)
            self.assertFalse(list(bladert_dir.glob(".bladert_status-*.tmp")))

    def test_incomplete_profile_sources_are_marked_partial_without_failing_stop(self):
        cases = [
            ("export", 0, "device profile export failed"),
            ("host", -1, "host flush failed"),
        ]
        for name, dump_status, expected_error in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as root:
                capture_dir = profile_follow.Path(root) / f"{name}_ascend_pt"
                manager = SimpleNamespace(
                    profile_in_progress=True,
                    torch_profiler_output_dir=root,
                    torch_profiler=SimpleNamespace(
                        prof_if=SimpleNamespace(prof_path=str(capture_dir))
                    ),
                )
                result = _Result(True)
                self.assertTrue(profile_follow.open_window(result, manager))
                bladert_dir = capture_dir / "bladert"
                if name == "export":
                    (bladert_dir / "bladert_export_errors.jsonl").write_text(
                        '{"result":-1,"error":"AICore profile overflow"}\n',
                        encoding="utf-8",
                    )
                trace_path = bladert_dir / "bladert_trace_view.json.gz"
                trace_path.write_bytes(b"partial")
                manager.profile_in_progress = False
                with mock.patch.object(
                    profile_follow, "_dump_host_profile", return_value=dump_status
                ), mock.patch.object(
                    profile_follow, "_convert_profile", return_value=str(trace_path)
                ):
                    self.assertEqual(
                        profile_follow.close_window(result, manager), str(trace_path)
                    )
                status = json.loads(
                    (bladert_dir / "bladert_status.json").read_text(encoding="utf-8")
                )
                self.assertEqual(status["state"], "partial")
                self.assertIn(expected_error, status["error"])
                self.assertTrue(result.success)
                self.assertNotIn("MEGA_PROFILE_OUTPUT_DIR", os.environ)

    def test_failed_start_and_unrecognized_activity_do_not_write_env(self):
        profile_follow._capture_snapshot()
        manager = SimpleNamespace(
            profile_in_progress=False,
            torch_profiler_output_dir="/tmp/torch-prof",
        )
        self.assertFalse(profile_follow.open_window(_Result(True), manager))
        self.assertFalse(profile_follow.open_window(_Result(False), manager))
        self.assertNotIn("ENABLE_PROFILE", os.environ)

    def test_step_budget_accepts_only_uint64_decimal(self):
        valid = [
            (None, "2"),
            ("0", "0"),
            ("03", "3"),
            (" 4 ", "4"),
            (str((1 << 64) - 1), str((1 << 64) - 1)),
        ]
        for raw, expected in valid:
            with self.subTest(raw=raw):
                if raw is None:
                    os.environ.pop("MK_PROFILE_MAX_STEPS", None)
                else:
                    os.environ["MK_PROFILE_MAX_STEPS"] = raw
                self.assertEqual(profile_follow._profile_step_budget(), expected)

    def test_invalid_step_budget_rejects_only_mk_follow_window(self):
        invalid = ["", "-1", "+1", "2x", "abc", str(1 << 64)]
        for raw in invalid:
            with self.subTest(raw=raw):
                profile_follow.reset_for_tests()
                os.environ["MK_PROFILE_MAX_STEPS"] = raw
                result = _Result(True)
                manager = SimpleNamespace(profile_in_progress=True)
                with self.assertLogs(
                    "sgl_npu_mega.integration.profile_follow", level="ERROR"
                ) as captured:
                    self.assertFalse(profile_follow.open_window(result, manager))
                self.assertTrue(result.success)
                self.assertTrue(manager.profile_in_progress)
                self.assertFalse(profile_follow._window_open)
                self.assertEqual(os.environ["MK_PROFILE_MAX_STEPS"], raw)
                for name in profile_follow._WRITTEN:
                    if name != "MK_PROFILE_MAX_STEPS":
                        self.assertNotIn(name, os.environ)
                self.assertIn("SGLang profiling and serving continue", captured.output[0])

    def test_stage_name_is_part_of_the_trace_file(self):
        stage = SimpleNamespace(name="EXTEND")
        bladert_dir = f"/tmp/torch-prof/A5-10_{os.getpid()}_20261201000000000_ascend_pt/bladert"
        path = profile_follow.trace_path(bladert_dir, stage)
        self.assertIn("bladert_trace_view_EXTEND.json.gz", path)
        plain = profile_follow.trace_path(bladert_dir, None)
        self.assertTrue(plain.endswith("bladert_trace_view.json.gz"))

    def test_capture_dir_falls_back_without_profiler(self):
        import tempfile

        with tempfile.TemporaryDirectory() as root:
            manager = SimpleNamespace(
                profile_in_progress=True,
                torch_profiler_output_dir=root,
            )
            self.assertEqual(
                profile_follow._capture_dir(manager),
                profile_follow.Path(root) / f"bladert_{os.getpid()}",
            )

    def test_fallback_capture_directory_is_unique_per_window(self):
        with tempfile.TemporaryDirectory() as root:
            manager = SimpleNamespace(
                profile_in_progress=True,
                torch_profiler_output_dir=root,
            )
            first = profile_follow._capture_dir(manager, "window-a")
            second = profile_follow._capture_dir(manager, "window-b")
            self.assertNotEqual(first, second)
            self.assertIn("window-a", first.name)
            self.assertIn("window-b", second.name)

    def test_close_finally_restores_environment_after_unexpected_error(self):
        with tempfile.TemporaryDirectory() as root:
            capture_dir = profile_follow.Path(root) / "capture_ascend_pt"
            manager = SimpleNamespace(
                profile_in_progress=True,
                torch_profiler_output_dir=root,
                torch_profiler=SimpleNamespace(
                    prof_if=SimpleNamespace(prof_path=str(capture_dir))
                ),
            )
            self.assertTrue(profile_follow.open_window(_Result(True), manager))
            manager.profile_in_progress = False
            with mock.patch.object(
                profile_follow, "trace_path", side_effect=RuntimeError("unexpected")
            ):
                with self.assertRaisesRegex(RuntimeError, "unexpected"):
                    profile_follow.close_window(_Result(True), manager)
            self.assertFalse(profile_follow._window_open)
            self.assertNotIn("MEGA_PROFILE_OUTPUT_DIR", os.environ)
            self.assertNotIn("MK_PROFILE_WINDOW_ID", os.environ)

    def test_install_is_idempotent_after_success(self):
        profile_follow._installed = True
        with mock.patch.object(
            profile_follow, "follow_enabled", side_effect=AssertionError("called")
        ):
            self.assertTrue(profile_follow.install_profile_follow())

    def test_legacy_dag_dump_copy_does_not_stage_registry_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = profile_follow.Path(tmp) / "source"
            output = profile_follow.Path(tmp) / "output"
            source.mkdir()
            output.mkdir()
            os.environ["MK_PROFILE_DIR"] = str(source)
            for name in ("dag_nodes_target.txt", "dag_nodes_draft.txt"):
                (source / name).write_text("# MODEL=TARGET\n")
            pid = os.getpid()
            (source / f"graph_registry_{pid}.jsonl").write_text("{}\n")
            (source / f"graph_ops_target_2_{pid}_1.txt").write_text("matmul\n")
            profile_follow._copy_dag_nodes(str(output))
            self.assertTrue((output / "dag_nodes_target.txt").is_file())
            self.assertTrue((output / "dag_nodes_draft.txt").is_file())
            self.assertFalse(list(output.glob("graph_registry_*.jsonl")))
            self.assertFalse(list(output.glob("graph_ops_*.txt")))

    def test_stop_flushes_in_memory_graph_registry(self):
        record_graph(
            ["gather", "matmul"],
            model_label="TARGET",
            graph_id=1,
            tp_rank=0,
            device_id=0,
            shape={"num_tokens": 8},
        )
        with tempfile.TemporaryDirectory() as root:
            capture_dir = profile_follow.Path(root) / "capture_ascend_pt"
            manager = SimpleNamespace(
                profile_in_progress=True,
                torch_profiler_output_dir=root,
                torch_profiler=SimpleNamespace(
                    prof_if=SimpleNamespace(prof_path=str(capture_dir))
                ),
            )
            self.assertTrue(profile_follow.open_window(_Result(True), manager))
            bladert_dir = capture_dir / "bladert"
            trace_path = bladert_dir / "bladert_trace_view.json.gz"
            trace_path.write_bytes(b"trace")
            manager.profile_in_progress = False
            with mock.patch.object(
                profile_follow, "_dump_host_profile", return_value=0
            ), mock.patch.object(
                profile_follow, "_convert_profile", return_value=str(trace_path)
            ):
                self.assertEqual(
                    profile_follow.close_window(_Result(True), manager), str(trace_path)
                )
            registry = bladert_dir / f"graph_registry_{os.getpid()}.jsonl"
            records = [json.loads(line) for line in registry.read_text().splitlines()]
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["graph_id"], 1)
            self.assertEqual(records[0]["shape"]["num_tokens"], 8)
            ops = (bladert_dir / records[0]["op_names_file"]).read_text().splitlines()
            self.assertEqual(ops, ["gather", "matmul"])

    def test_failed_stop_profile_still_restores_env_and_closes_window(self):
        with tempfile.TemporaryDirectory() as root:
            capture_dir = profile_follow.Path(root) / "capture_ascend_pt"
            manager = SimpleNamespace(
                profile_in_progress=True,
                torch_profiler_output_dir=root,
                torch_profiler=SimpleNamespace(
                    prof_if=SimpleNamespace(prof_path=str(capture_dir))
                ),
            )
            self.assertTrue(profile_follow.open_window(_Result(True), manager))
            manager.profile_in_progress = False
            self.assertIsNone(profile_follow.close_window(_Result(False), manager))
            self.assertFalse(profile_follow._window_open)
            self.assertNotIn("MEGA_PROFILE_OUTPUT_DIR", os.environ)
            self.assertNotIn("MK_PROFILE_WINDOW_ID", os.environ)
            status = json.loads(
                (capture_dir / "bladert" / "bladert_status.json").read_text(encoding="utf-8")
            )
            self.assertEqual(status["state"], "failed")
            self.assertEqual(status["error"], "sglang profile stop failed")

    def test_around_stop_restores_env_on_exception_and_increments_window_id(self):
        with tempfile.TemporaryDirectory() as root:
            stale = profile_follow.Path(root) / f"host_{os.getpid()}_20200101_ascend_pt"
            stale.mkdir()
            old_ts = 1_600_000_000.0
            os.utime(stale, (old_ts, old_ts))
            manager = SimpleNamespace(
                profile_in_progress=True,
                profile_id="same-id",
                torch_profiler_output_dir=root,
            )
            self.assertTrue(profile_follow.open_window(_Result(True), manager))
            first_id = os.environ["MK_PROFILE_WINDOW_ID"]
            first_out = profile_follow.Path(os.environ["MEGA_PROFILE_OUTPUT_DIR"])
            # Must not reuse stale *_ascend_pt directory from an older window.
            self.assertNotEqual(first_out.parent, stale)

            def failing_stop(_mgr, stage=None):
                raise RuntimeError("stop crashed")

            with self.assertRaisesRegex(RuntimeError, "stop crashed"):
                profile_follow._around_stop(failing_stop, manager)
            self.assertFalse(profile_follow._window_open)
            self.assertNotIn("ENABLE_PROFILE", os.environ)
            status = json.loads((first_out / "bladert_status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["state"], "failed")

            # Re-opening with identical profile_id must allocate a distinct window_id.
            self.assertTrue(profile_follow.open_window(_Result(True), manager))
            second_id = os.environ["MK_PROFILE_WINDOW_ID"]
            self.assertNotEqual(first_id, second_id)


if __name__ == "__main__":
    unittest.main()
