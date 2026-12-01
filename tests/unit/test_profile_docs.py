from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]


class ProfileDocsTests(unittest.TestCase):
    def test_operational_docs_match_current_profile_contract(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        design = (ROOT / "docs/dfx_profile_log_design.md").read_text(encoding="utf-8")
        self.assertIn("bladert_status.json", readme)
        self.assertIn("`partial`", readme)
        self.assertIn("MK_PROFILE_STRICT", readme)
        self.assertNotIn("同时把 stdout 重定向到该文件", readme)
        self.assertIn("bladert/bladert_trace_view[_<stage>].json.gz", design)
        self.assertNotIn("mk/trace/*.trace.json.gz", design)
        self.assertNotIn("NPUTraceHandler.stop_capture` 会在进程内", design)


if __name__ == "__main__":
    unittest.main()
