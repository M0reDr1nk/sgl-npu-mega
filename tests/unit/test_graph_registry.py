import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:  # NPU-only dependencies: the CPU unit gate must skip, not fail
    import bladert  # noqa: F401
    import torch_npu  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires bladert, torch_npu: {exc}") from exc

from sgl_npu_mega.integration import graph_registry
from sgl_npu_mega.integration.graph_registry import (
    GRAPH_HISTORY_LIMIT,
    flush_graph_registry,
    record_graph,
)


class GraphRegistryTests(unittest.TestCase):
    def setUp(self):
        graph_registry.reset_for_tests()

    def tearDown(self):
        graph_registry.reset_for_tests()

    def test_profile_dir_prefers_the_environment(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            os.environ, {"MK_PROFILE_DIR": tmp}
        ):
            self.assertEqual(graph_registry.profile_dir(), Path(tmp))

    def test_profile_dir_falls_back_to_operator_home(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            os.environ, {"MK_PROFILE_DIR": ""}
        ), mock.patch(
            "bladert.graph.constants.operator_home", return_value=Path(tmp)
        ):
            self.assertEqual(
                graph_registry.profile_dir(), Path(tmp) / "tools" / "profile"
            )

    def test_profile_dir_falls_back_to_cwd(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            os.environ, {"MK_PROFILE_DIR": ""}
        ), mock.patch(
            "bladert.graph.constants.operator_home",
            side_effect=RuntimeError("no payload"),
        ), mock.patch.object(graph_registry.Path, "cwd", return_value=Path(tmp)):
            self.assertEqual(
                graph_registry.profile_dir(), Path(tmp) / "tools" / "profile"
            )

    def test_record_graph_does_not_touch_the_filesystem(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            os.environ, {"MK_PROFILE_DIR": tmp}
        ):
            record_graph(
                ["gather", SimpleNamespace(op_name="matmul")],
                model_label="TARGET",
                graph_id=2,
                tp_rank=3,
                device_id=4,
                shape={"num_tokens": 8},
            )
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_flush_writes_one_record_per_graph_with_operator_tables(self):
        record_graph(
            ["gather", SimpleNamespace(op_name="matmul")],
            model_label="TARGET",
            graph_id=2,
            tp_rank=3,
            device_id=4,
            shape={"num_tokens": 8},
        )
        record_graph(
            ["gather", "rms_norm"],
            model_label="DRAFT",
            graph_id=3,
            tp_rank=3,
            device_id=4,
            shape={"num_tokens": 8},
        )
        with tempfile.TemporaryDirectory() as tmp:
            written = flush_graph_registry(tmp)
            registry = Path(tmp) / f"graph_registry_{os.getpid()}.jsonl"
            records = [json.loads(line) for line in registry.read_text().splitlines()]
            self.assertEqual(len(written), 2)
            self.assertEqual([record["model"] for record in records], ["target", "draft"])
            self.assertEqual([record["graph_id"] for record in records], [2, 3])
            self.assertEqual([record["op_count"] for record in records], [2, 2])
            self.assertNotIn("op_names", records[0])
            for record in records:
                self.assertEqual(record["pid"], os.getpid())
                self.assertEqual(record["tp_rank"], 3)
                self.assertEqual(record["device_id"], 4)
                self.assertTrue((Path(tmp) / record["op_names_file"]).is_file())
            first = (Path(tmp) / records[0]["op_names_file"]).read_text().splitlines()
            second = (Path(tmp) / records[1]["op_names_file"]).read_text().splitlines()
            self.assertEqual(first, ["gather", "matmul"])
            self.assertEqual(second, ["gather", "rms_norm"])

    def test_rebuilt_graph_replaces_its_record(self):
        for shape, names in ((8, ["gather"]), (16, ["gather", "rms_norm"])):
            record_graph(
                names,
                model_label="TARGET",
                graph_id=2,
                tp_rank=0,
                device_id=0,
                shape={"num_tokens": shape},
            )
        with tempfile.TemporaryDirectory() as tmp:
            flush_graph_registry(tmp)
            registry = Path(tmp) / f"graph_registry_{os.getpid()}.jsonl"
            records = [json.loads(line) for line in registry.read_text().splitlines()]
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["shape"]["num_tokens"], 16)
            ops = (Path(tmp) / records[0]["op_names_file"]).read_text().splitlines()
            self.assertEqual(ops, ["gather", "rms_norm"])

    def test_history_is_bounded(self):
        for graph_id in range(GRAPH_HISTORY_LIMIT + 5):
            record_graph(
                ["gather"],
                model_label="TARGET",
                graph_id=graph_id,
                tp_rank=0,
                device_id=0,
            )
        with tempfile.TemporaryDirectory() as tmp:
            flush_graph_registry(tmp)
            registry = Path(tmp) / f"graph_registry_{os.getpid()}.jsonl"
            records = [json.loads(line) for line in registry.read_text().splitlines()]
            self.assertEqual(len(records), GRAPH_HISTORY_LIMIT)
            self.assertEqual(records[0]["graph_id"], 5)

    def test_flush_failure_does_not_escape(self):
        record_graph(
            ["gather"], model_label="TARGET", graph_id=2, tp_rank=0, device_id=0
        )
        with tempfile.TemporaryDirectory() as tmp:
            blocked = Path(tmp) / "not-a-directory"
            blocked.write_text("file")
            with mock.patch("sys.stderr.write") as stderr:
                self.assertEqual(flush_graph_registry(blocked), [])
            self.assertIn("WARNING", "".join(call.args[0] for call in stderr.call_args_list))

    def test_record_graph_failure_does_not_escape(self):
        with mock.patch("sys.stderr.write") as stderr:
            record_graph(
                [SimpleNamespace()],
                model_label="TARGET",
                graph_id=2,
                tp_rank=0,
                device_id=0,
            )
        self.assertIn("WARNING", "".join(call.args[0] for call in stderr.call_args_list))


if __name__ == "__main__":
    unittest.main()
