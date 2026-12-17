from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]


class ProfileDocsTests(unittest.TestCase):
    """Guard the profile docs against drifting from the current contract.

    Only positive checks: the README index must keep linking the usage doc, and
    both language versions must still name the status file, the ``partial``
    state, the strict switch and the current trace file name.
    """

    def test_flash_graph_and_audit_contracts_in_both_languages(self):
        for suffix in ("", ".zh"):
            for page, terms in (
                ("graph_backend_mixed_graph", ("torch.npu.NPUGraph", "StaticSession", "GraphUnit", "FATAL", "DECLINE", "READY")),
                ("debug", ("MK_AUDIT_DIR", "host", "blockrt", "shared_kv")),
                ("envs_list", ("SGLANG_NPU_MK_STAGE_PREWARM", "SGLANG_NPU_MK_SESSION_WARMUP_COUNT", "GLM-5.3-Flash")),
            ):
                document = (ROOT / f"docs/{page}{suffix}.md").read_text(encoding="utf-8")
                for term in terms:
                    self.assertIn(term, document)

    def test_operational_docs_match_current_profile_contract(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        profile = (ROOT / "docs/profile_usage.md").read_text(encoding="utf-8")
        design = (ROOT / "docs/profile_and_logging_design.md").read_text(encoding="utf-8")
        self.assertIn("[docs/profile_usage.md](docs/profile_usage.md)", readme)
        self.assertIn("bladert_status.json", profile)
        self.assertIn("`partial`", profile)
        self.assertIn("MK_PROFILE_STRICT", profile)
        self.assertIn("bladert/bladert_trace_view[_<stage>].json.gz", design)

    def test_chinese_docs_match_the_same_contract(self):
        readme = (ROOT / "README.zh.md").read_text(encoding="utf-8")
        profile = (ROOT / "docs/profile_usage.zh.md").read_text(encoding="utf-8")
        design = (ROOT / "docs/profile_and_logging_design.zh.md").read_text(encoding="utf-8")
        self.assertIn("[docs/profile_usage.md](docs/profile_usage.zh.md)", readme)
        self.assertIn("bladert_status.json", profile)
        self.assertIn("`partial`", profile)
        self.assertIn("MK_PROFILE_STRICT", profile)
        self.assertIn("bladert/bladert_trace_view[_<stage>].json.gz", design)


if __name__ == "__main__":
    unittest.main()
