import json
from pathlib import Path

import pytest

from benchlib.config import load_config


@pytest.fixture
def write_yaml(tmp_path):
    def _write(name: str, text: str) -> Path:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    return _write


@pytest.fixture
def aisbench_tree(tmp_path):
    root = tmp_path / "20260101_000000" / "performances" / "sglang-perf"
    root.mkdir(parents=True)
    (root / "synthetic.csv").write_text(
        "Performance Parameters,Stage,Average,Min,Max,Median,P75,P90,P99,N\n"
        "E2EL,service,1000,800,1200,1000,1050,1100,1200,4\n"
        "TTFT,service,200,180,220,200,205,210,220,4\n"
        "TPOT,service,20,18,22,20,21,21,22,4\n"
        "ITL,service,25,23,27,25,26,26,27,4\n"
        "OutputTokenThroughput,service,40,38,42,40,41,41,42,4\n",
        encoding="utf-8",
    )
    (root / "synthetic.json").write_text(
        json.dumps(
            {
                "Total Input Tokens": {"service": 16384},
                "Total Generated Tokens": {"service": 1024},
                "Success Requests": {"service": 4},
                "Failed Requests": {"service": 0},
                "Output Token Throughput": {"service": 40.0},
            }
        ),
        encoding="utf-8",
    )
    rows = [
        {
            "output_tokens": 100,
            "extra_details_data": {
                "spec_tokens_details": {
                    "spec_verify_ct": 10,
                    "spec_num_correct_drafts": 4,
                    "spec_num_proposed_drafts": 28,
                }
            },
        },
        {
            "output_tokens": 50,
            "extra_details_data": {
                "spec_tokens_details": [
                    {
                        "spec_verify_ct": 5,
                        "spec_num_correct_drafts": 2,
                        "spec_num_proposed_drafts": 12,
                    }
                ]
            },
        },
        {"output_tokens": 10, "extra_details_data": {}},
    ]
    (root / "synthetic_details.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    return tmp_path


@pytest.fixture
def mini_config(tmp_path):
    config = tmp_path / "run.yml"
    config.write_text(
        """
include:
  - configs/defaults.yml
model:
  path: /tmp/bench-model
  served_name: test-model
  tokenizer: /tmp/tokenizer
server:
  host: 127.0.0.1
  port: 18000
run:
  id: mini
  suites: [perf, quality]
  perf_scope: npu_external
  modes: [sglang_spec, mega_spec_fused_draft]
  matrix:
    - {steps: 7, concurrency: 1, context_length: 16384, mem: 0.75, isl: [512, 16384], osl: [128]}
  requests: 2
quality:
  enabled: true
  evaluator: ais_bench
  limit: 8
""",
        encoding="utf-8",
    )
    return config
