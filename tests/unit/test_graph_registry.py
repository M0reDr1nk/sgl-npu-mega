import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from sgl_npu_mega.models.glm52.profile_metadata import record_graph


class GraphRegistryTests(unittest.TestCase):
    def test_rebuilds_append_and_keep_distinct_operator_tables(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            os.environ, {"MK_PROFILE_DIR": tmp}
        ), mock.patch("builtins.print"):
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
                model_label="TARGET",
                graph_id=2,
                tp_rank=3,
                device_id=4,
                shape={"num_tokens": 16},
            )
            registry = Path(tmp) / f"graph_registry_{os.getpid()}.jsonl"
            records = [json.loads(line) for line in registry.read_text().splitlines()]
            self.assertEqual(len(records), 2)
            self.assertEqual([record["shape"]["num_tokens"] for record in records], [8, 16])
            self.assertNotEqual(records[0]["op_names_file"], records[1]["op_names_file"])
            for record in records:
                self.assertEqual(record["pid"], os.getpid())
                self.assertEqual(record["tp_rank"], 3)
                self.assertEqual(record["device_id"], 4)
                self.assertEqual(record["graph_id"], 2)
                self.assertEqual(record["op_count"], 2)
                self.assertTrue((Path(tmp) / record["op_names_file"]).is_file())
            first = (Path(tmp) / records[0]["op_names_file"]).read_text().splitlines()
            second = (Path(tmp) / records[1]["op_names_file"]).read_text().splitlines()
            self.assertEqual(first, ["gather", "matmul"])
            self.assertEqual(second, ["gather", "rms_norm"])

    def test_registration_failure_does_not_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            blocked = Path(tmp) / "not-a-directory"
            blocked.write_text("file")
            with mock.patch.dict(os.environ, {"MK_PROFILE_DIR": str(blocked)}):
                with mock.patch("sys.stderr.write") as stderr:
                    record_graph(
                        [], model_label="DRAFT", graph_id=3, tp_rank=0, device_id=0
                    )
            self.assertIn("WARNING", "".join(call.args[0] for call in stderr.call_args_list))


if __name__ == "__main__":
    unittest.main()
