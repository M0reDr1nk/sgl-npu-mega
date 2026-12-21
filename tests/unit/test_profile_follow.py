"""Pure-CPU unit tests for integration.profile_follow and integration.graph_registry."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest import mock

from sgl_npu_mega.integration import graph_registry, profile_follow
from sgl_npu_mega.integration.graph_registry import GRAPH_HISTORY_LIMIT, flush_graph_registry, record_graph


class _Result:
    def __init__(self, success):
        self.success = success


def _fake_bladert_constants(operator_home_mock):
    bladert = ModuleType("bladert")
    graph = ModuleType("bladert.graph")
    consts = ModuleType("bladert.graph.constants")
    consts.operator_home = operator_home_mock
    graph.constants = consts
    bladert.graph = graph
    return {"bladert": bladert, "bladert.graph": graph, "bladert.graph.constants": consts}


class GraphRegistryTests(unittest.TestCase):
    def setUp(self):
        graph_registry.reset_for_tests()
        self.addCleanup(graph_registry.reset_for_tests)

    def test_profile_dir_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"MK_PROFILE_DIR": tmp}):
                self.assertEqual(graph_registry.profile_dir(), Path(tmp))
            with mock.patch.dict(os.environ, {"MK_PROFILE_DIR": ""}), mock.patch.dict(
                sys.modules, _fake_bladert_constants(mock.Mock(return_value=Path(tmp)))
            ):
                self.assertEqual(graph_registry.profile_dir(), Path(tmp) / "tools" / "profile")
            with mock.patch.dict(os.environ, {"MK_PROFILE_DIR": ""}), mock.patch.dict(
                sys.modules, _fake_bladert_constants(mock.Mock(side_effect=RuntimeError("no payload")))
            ), mock.patch.object(graph_registry.Path, "cwd", return_value=Path(tmp)):
                self.assertEqual(graph_registry.profile_dir(), Path(tmp) / "tools" / "profile")

    def test_record_replace_bound_flush_and_error_isolation(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"MK_PROFILE_DIR": tmp}):
            record_graph(["gather", NS(op_name="matmul")], model_label="TARGET", graph_id=2, tp_rank=3, device_id=4, shape={"num_tokens": 8})
            self.assertEqual(list(Path(tmp).iterdir()), [])
            record_graph(["gather", "rms_norm"], model_label="TARGET", graph_id=2, tp_rank=3, device_id=4, shape={"num_tokens": 16})
            record_graph(["gather"], model_label="DRAFT", graph_id=3, tp_rank=3, device_id=4)
            written = flush_graph_registry(tmp)
            records = [json.loads(l) for l in (Path(tmp) / f"graph_registry_{os.getpid()}.jsonl").read_text().splitlines()]
            self.assertEqual((len(written), [r["model"] for r in records], [r["graph_id"] for r in records]), (2, ["target", "draft"], [2, 3]))
            self.assertEqual(records[0]["shape"]["num_tokens"], 16)
            self.assertEqual((Path(tmp) / records[0]["op_names_file"]).read_text().splitlines(), ["gather", "rms_norm"])

        graph_registry.reset_for_tests()
        for gid in range(GRAPH_HISTORY_LIMIT + 5):
            record_graph(["gather"], model_label="TARGET", graph_id=gid, tp_rank=0, device_id=0)
        with tempfile.TemporaryDirectory() as tmp:
            flush_graph_registry(tmp)
            records = [json.loads(l) for l in (Path(tmp) / f"graph_registry_{os.getpid()}.jsonl").read_text().splitlines()]
            self.assertEqual((len(records), records[0]["graph_id"]), (GRAPH_HISTORY_LIMIT, 5))

            blocked = Path(tmp) / "file"
            blocked.write_text("x")
            with mock.patch("sys.stderr.write") as stderr:
                self.assertEqual(flush_graph_registry(blocked), [])
                record_graph([NS()], model_label="TARGET", graph_id=9, tp_rank=0, device_id=0)
            self.assertIn("WARNING", "".join(c.args[0] for c in stderr.call_args_list))


class ProfileFollowTests(unittest.TestCase):
    _ENV_KEYS = (
        "MK_PROFILE_FOLLOW_SGLANG", "SGLANG_PROFILE_V2", "ENABLE_PROFILE", "ENABLE_PROFILE_AICORE",
        "PROFILE_FILTER_LEVEL", "MEGA_PROFILE_OUTPUT_DIR", "MEGA_PROFILE_HOST_OUTPUT_DIR",
        "MK_PROFILE_MAX_STEPS", "MK_PROFILE_WINDOW_ID", "MK_PROFILE_DIR",
    )

    def setUp(self):
        profile_follow.reset_for_tests()
        graph_registry.reset_for_tests()
        self._saved = {k: os.environ.pop(k, None) for k in self._ENV_KEYS}

    def tearDown(self):
        profile_follow.reset_for_tests()
        graph_registry.reset_for_tests()
        for k, v in self._saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    def _manager(self, root, name="capture_ascend_pt"):
        capture_dir = Path(root) / name
        return capture_dir, NS(
            profile_in_progress=True, torch_profiler_output_dir=root,
            torch_profiler=NS(prof_if=NS(prof_path=str(capture_dir))),
        )

    def test_flags_step_budget_trace_path_and_idempotent_install(self):
        self.assertTrue(profile_follow.follow_enabled())
        self.assertFalse(profile_follow.profile_v2_enabled())
        os.environ.update(MK_PROFILE_FOLLOW_SGLANG="0", SGLANG_PROFILE_V2="1")
        self.assertEqual((profile_follow.follow_enabled(), profile_follow.profile_v2_enabled()), (False, True))
        os.environ["MK_PROFILE_FOLLOW_SGLANG"] = "maybe"
        self.assertFalse(profile_follow.follow_enabled())

        # Valid uint64 decimal step budgets vs invalid values (which leave env untouched).
        for raw in ("0", "2", str((1 << 64) - 1)):
            os.environ["MK_PROFILE_MAX_STEPS"] = raw
            self.assertEqual(profile_follow._profile_step_budget(), raw)
        for bad in ("-1", "abc", str(1 << 64)):
            os.environ["MK_PROFILE_MAX_STEPS"] = bad
            res, mgr = _Result(True), NS(profile_in_progress=True)
            with self.assertLogs("sgl_npu_mega.integration.profile_follow", level="ERROR"):
                self.assertFalse(profile_follow.open_window(res, mgr))
            self.assertTrue(res.success and not profile_follow._window_open)
            self.assertNotIn("ENABLE_PROFILE", os.environ)

        self.assertIn("bladert_trace_view_EXTEND.json.gz", profile_follow.trace_path("/tmp/b", NS(name="EXTEND")))
        self.assertTrue(profile_follow.trace_path("/tmp/b", None).endswith("bladert_trace_view.json.gz"))

        # _dump_host_profile loads _bladert; install is idempotent.
        native, runtime = ModuleType("bladert.graph.native"), ModuleType("_bladert")
        native.load_pybind_module, runtime.dump_host_profile = mock.Mock(), mock.Mock(return_value=3)
        with mock.patch.dict(sys.modules, {"bladert.graph.native": native, "_bladert": runtime}):
            self.assertEqual(profile_follow._dump_host_profile(), 3)
        native.load_pybind_module.assert_called_once_with("_bladert")

        profile_follow._installed = True
        with mock.patch.object(profile_follow, "follow_enabled", side_effect=AssertionError("called")):
            self.assertTrue(profile_follow.install_profile_follow())

    def test_window_lifecycle_flushes_registry_and_restores_env(self):
        os.environ.update(ENABLE_PROFILE="OFF", ENABLE_PROFILE_AICORE="OFF")
        profile_follow._capture_snapshot()
        record_graph(["gather", "matmul"], model_label="TARGET", graph_id=1, tp_rank=0, device_id=0, shape={"num_tokens": 8})
        with tempfile.TemporaryDirectory() as root:
            cap_dir, mgr = self._manager(root)
            self.assertTrue(profile_follow.open_window(_Result(True), mgr))
            self.assertFalse(profile_follow.open_window(_Result(True), mgr))
            bladert_dir = cap_dir / "bladert"
            self.assertEqual((os.environ["ENABLE_PROFILE"], os.environ["MK_PROFILE_MAX_STEPS"]), ("ON", "2"))
            self.assertEqual(json.loads((bladert_dir / "bladert_status.json").read_text())["state"], "running")

            mgr.profile_in_progress = False
            trace = bladert_dir / "bladert_trace_view.json.gz"
            trace.write_bytes(b"trace")
            with mock.patch.object(profile_follow, "_dump_host_profile", return_value=0), mock.patch.object(
                profile_follow, "_convert_profile", return_value=str(trace)
            ):
                self.assertEqual(profile_follow.close_window(_Result(True), mgr), str(trace))
            status = json.loads((bladert_dir / "bladert_status.json").read_text())
            self.assertEqual((status["state"], status["trace_size_bytes"], status["error"]), ("succeeded", 5, None))
            reg = [json.loads(l) for l in (bladert_dir / f"graph_registry_{os.getpid()}.jsonl").read_text().splitlines()]
            self.assertEqual((len(reg), reg[0]["graph_id"], reg[0]["shape"]["num_tokens"]), (1, 1, 8))
        self.assertEqual((os.environ["ENABLE_PROFILE"], os.environ["ENABLE_PROFILE_AICORE"]), ("OFF", "OFF"))
        self.assertNotIn("MEGA_PROFILE_OUTPUT_DIR", os.environ)

    def test_partial_failed_exception_stop_and_fallback_capture_dir(self):
        for name, dump_rc, exp_err in (("export", 0, "device profile export failed"), ("host", -1, "host flush failed")):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as root:
                cap_dir, mgr = self._manager(root, f"{name}_ascend_pt")
                self.assertTrue(profile_follow.open_window(_Result(True), mgr))
                bdir = cap_dir / "bladert"
                if name == "export":
                    (bdir / "bladert_export_errors.jsonl").write_text('{"result":-1,"error":"overflow"}\n')
                trace = bdir / "bladert_trace_view.json.gz"
                trace.write_bytes(b"partial")
                mgr.profile_in_progress = False
                with mock.patch.object(profile_follow, "_dump_host_profile", return_value=dump_rc), mock.patch.object(
                    profile_follow, "_convert_profile", return_value=str(trace)
                ):
                    self.assertEqual(profile_follow.close_window(_Result(True), mgr), str(trace))
                st = json.loads((bdir / "bladert_status.json").read_text())
                self.assertEqual(st["state"], "partial")
                self.assertIn(exp_err, st["error"])

        # Conversion failure, stop failure, and _around_stop crash all restore env cleanly.
        with tempfile.TemporaryDirectory() as root:
            cap_dir, mgr = self._manager(root)
            self.assertTrue(profile_follow.open_window(_Result(True), mgr))
            mgr.profile_in_progress = False
            with mock.patch.object(profile_follow, "_dump_host_profile", return_value=0), mock.patch.object(
                profile_follow, "_convert_profile", side_effect=RuntimeError("boom")
            ):
                self.assertIsNone(profile_follow.close_window(_Result(True), mgr))
            self.assertEqual(json.loads((cap_dir / "bladert" / "bladert_status.json").read_text())["state"], "failed")
            self.assertFalse(profile_follow._window_open)

            # Fallback capture dir skips stale *_ascend_pt and allocates distinct window IDs.
            stale = Path(root) / f"host_{os.getpid()}_20200101_ascend_pt"
            stale.mkdir()
            os.utime(stale, (1_600_000_000.0, 1_600_000_000.0))
            fb_mgr = NS(profile_in_progress=True, profile_id="same-id", torch_profiler_output_dir=root)
            self.assertTrue(profile_follow.open_window(_Result(True), fb_mgr))
            first_id = os.environ["MK_PROFILE_WINDOW_ID"]
            self.assertNotEqual(Path(os.environ["MEGA_PROFILE_OUTPUT_DIR"]).parent, stale)
            with self.assertRaisesRegex(RuntimeError, "stop crashed"):
                profile_follow._around_stop(lambda _m, stage=None: (_ for _ in ()).throw(RuntimeError("stop crashed")), fb_mgr)
            self.assertFalse(profile_follow._window_open)
            self.assertNotIn("ENABLE_PROFILE", os.environ)
            self.assertTrue(profile_follow.open_window(_Result(True), fb_mgr))
            self.assertNotEqual(os.environ["MK_PROFILE_WINDOW_ID"], first_id)

        # Legacy DAG dump copy ignores registry files.
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "src", Path(tmp) / "out"
            src.mkdir()
            out.mkdir()
            os.environ["MK_PROFILE_DIR"] = str(src)
            (src / "dag_nodes_target.txt").write_text("# MODEL=TARGET\n")
            (src / f"graph_registry_{os.getpid()}.jsonl").write_text("{}\n")
            profile_follow._copy_dag_nodes(str(out))
            self.assertTrue((out / "dag_nodes_target.txt").is_file())
            self.assertFalse(list(out.glob("graph_registry_*.jsonl")))


if __name__ == "__main__":
    unittest.main()
