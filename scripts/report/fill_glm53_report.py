#!/usr/bin/env python3
"""Fill report/glm53-megakernel-test-report.md from report/glm53_state/.

The state is written by scripts/report/run_glm53_report.sh. A cell is left
empty when the point has not run, written as ``pending`` when the run exists but
the point has no result, and as ``failed`` when the point ran without metrics.

Usage:
    python3 scripts/report/fill_glm53_report.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / "report" / "glm53_state"
REPORT = ROOT / "report" / "glm53-megakernel-test-report.md"
BENCH = ROOT / "benchmark"

BASE_MODE = "sglang_spec"
CAND_MODE = "mega_spec_fused_draft"

# Both sections hold one table per MTP step count.
QUALITY_MTP_STEPS = (3, 5, 7)
PERF_MTP_STEPS = (3, 5, 7)
BATCH_SIZES = (1, 2, 4, 8)
# The accuracy run uses GSM8K prompts, so all of its points share one context.
QUALITY_CTX = 16384
# (ISL, OSL) of the performance rows.
PERF_IO = ((1024, 1024), (4096, 2048), (16384, 1024))
# The context length per batch size; BS 8 ran out of memory at 262144.
PERF_CTX = {1: 262144, 2: 262144, 4: 262144, 8: 65536}

GATE_ROWS = [
    (
        "Wheel build, install and clean-environment validation",
        "`bash scripts/ci/ci.sh build`",
        "build",
    ),
    (
        "CPU unit gate (`tests/unit` + `benchmark/benchlib/tests`)",
        "`python3 scripts/ci/unit_tests.py`",
        "unit",
    ),
    (
        "Lint, errors only",
        "`pylint --rcfile=.pylintrc --disable=all --enable=E --disable=import-error "
        "sgl_npu_mega scripts/ci/unit_tests.py scripts/ci/scope.py tests/e2e`",
        "lint",
    ),
]

DEVICE_ROWS = [
    (
        "Native operators, all five `test_native_*.py`: MK replay against SDK eager outputs, "
        "committed again after the inputs change",
        "`bash scripts/ci/ci.sh operators`",
        "operators",
    ),
    (
        "Server smoke: one completion and `Ascend MK dispatch=` in the log",
        "`MODEL=<ckpt> python3 -m pytest tests/e2e/test_glm53_server.py -v`",
        "e2e",
    ),
    (
        "Host contract, strict: the plugin surface and the host modules that carry the NPU hooks",
        "`SGLANG_NPU_MEGA_HOST_CONTRACT=1 python3 -m pytest tests/unit/test_sglang_contract.py -v`",
        "host_contract",
    ),
]


def load_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def state(name: str) -> dict:
    data = load_json(STATE / f"{name}.json")
    return data if isinstance(data, dict) else {}


def num(value, digits: int = 2) -> str:
    if value is None:
        return "pending"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def replace(text: str, name: str, body: str) -> str:
    begin, end = f"<!-- BEGIN:{name} -->", f"<!-- END:{name} -->"
    if begin not in text or end not in text:
        raise SystemExit(f"marker {name} not found in {REPORT}")
    head, rest = text.split(begin, 1)
    _, tail = rest.split(end, 1)
    # A blank line after BEGIN and before END keeps the body out of the comment
    # block in renderers that only end an HTML block at a blank line.
    return f"{head}{begin}\n\n{body.rstrip()}\n\n{end}{tail}"


GATE_HEADER = ["Check", "Command", "Result"]
DEVICE_HEADER = ["Case", "Command", "Result"]
QUALITY_HEADER = [
    "BS",
    "Accuracy `sglang_spec`",
    "Accuracy `mega_spec_fused_draft`",
    "McNemar p",
    "Accept length `sglang_spec`",
    "Accept length `mega_spec_fused_draft`",
    "Steady TPOT ms `sglang_spec`",
    "Steady TPOT ms `mega_spec_fused_draft`",
    "Steady TPS `sglang_spec`",
    "Steady TPS `mega_spec_fused_draft`",
    "TPOT p50 ms `sglang_spec`",
    "TPOT p50 ms `mega_spec_fused_draft`",
    "TPOT p99 ms `sglang_spec`",
    "TPOT p99 ms `mega_spec_fused_draft`",
    "TTFT ms `sglang_spec`",
    "TTFT ms `mega_spec_fused_draft`",
    "Decode TPS `sglang_spec`",
    "Decode TPS `mega_spec_fused_draft`",
]
PERF_HEADER = [
    "BS",
    "ISL/OSL",
    "Accept length `sglang_spec`",
    "Accept length `mega_spec_fused_draft`",
    "TPOT ms `sglang_spec`",
    "TPOT ms `mega_spec_fused_draft`",
    "Steady TPOT ms `sglang_spec`",
    "Steady TPOT ms `mega_spec_fused_draft`",
    "Decode TPS `sglang_spec`",
    "Decode TPS `mega_spec_fused_draft`",
    "Steady TPS `sglang_spec`",
    "Steady TPS `mega_spec_fused_draft`",
]


def row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def table(header: list[str], rows: list[list[str]]) -> str:
    """Render one table, header and separator included.

    The BEGIN/END markers in the report wrap the whole table. A comment line
    between the separator and the data rows ends the table in Markdown, so the
    header and the separator are written here, inside the markers, and every
    row is checked against the header's column count.
    """
    lines = [row(header), row(["---"] * len(header))]
    for cells in rows:
        if len(cells) != len(header):
            raise SystemExit(f"row has {len(cells)} cells, header has {len(header)}: {cells}")
        lines.append(row(cells))
    return "\n".join(lines)


def gate_rows() -> list[list[str]]:
    data = state("gate")
    rows = []
    for label, command, key in GATE_ROWS:
        entry = data.get(key) or {}
        rows.append([label, command, entry.get("summary", "")])
    return rows


def device_rows() -> list[list[str]]:
    rows = []
    for label, command, key in DEVICE_ROWS:
        entry = state(key)
        rows.append([label, command, entry.get("summary", "")])
    return rows


def quality_point(run_dir: str | None, point_id: str):
    if not run_dir:
        return None
    return load_json(Path(run_dir) / "quality" / point_id / "quality.json")


def accuracy(document) -> str:
    if document is None:
        return "pending"
    if document.get("status") != "ok":
        return "failed"
    metrics = document.get("metrics") or {}
    accuracy = metrics.get("accuracy")
    correct, total = metrics.get("correct"), metrics.get("total")
    if accuracy is None:
        return "failed"
    if correct is not None and total:
        return f"{float(accuracy):.2f} ({correct}/{total})"
    return f"{float(accuracy):.2f}"


def mcnemar(base, cand) -> str:
    if base is None or cand is None:
        return "pending"
    if base.get("status") != "ok" or cand.get("status") != "ok":
        return "failed"
    try:
        sys.path.insert(0, str(BENCH))
        from benchlib.compare import pair_quality
    except Exception as exc:  # pragma: no cover - depends on the environment
        return f"n/a ({exc.__class__.__name__})"
    value = pair_quality(base, cand).get("mcnemar_p")
    if value is None:
        return "n/a"
    return f"{float(value):.3g}"


def quality_metric(document, name: str, key: str = "avg", digits: int = 2) -> str:
    if document is None:
        return "pending"
    if document.get("status") != "ok":
        return "failed"
    performance = document.get("performance")
    if not isinstance(performance, dict):
        return "failed"
    block_value = performance.get(name)
    if not isinstance(block_value, dict):
        return "failed"
    return num(block_value.get(key), digits)


def quality_sglang_run_dir(steps: int) -> str | None:
    """Run directory that holds the sglang_spec column of one MTP table."""
    runs = state("quality_sglang").get("runs") or {}
    return runs.get(str(steps))


def quality_rows(steps: int) -> list[list[str]]:
    """The rows of one MTP table: one row per batch size."""
    run_dir = state("quality").get("run_dir")
    base_dir = quality_sglang_run_dir(steps) or run_dir
    rows = []
    for bs in BATCH_SIZES:
        if not run_dir and not base_dir:
            rows.append([str(bs)] + [""] * (len(QUALITY_HEADER) - 1))
            continue
        point_id = f"quality__{BASE_MODE}__mtp{steps}__ctx{QUALITY_CTX}__bs{bs}"
        base = quality_point(base_dir, point_id) or quality_point(run_dir, point_id)
        cand = quality_point(run_dir, f"quality__{CAND_MODE}__mtp{steps}__ctx{QUALITY_CTX}__bs{bs}")
        cells = [str(bs), accuracy(base), accuracy(cand), mcnemar(base, cand)]
        for document in (base, cand):
            cells.append(quality_metric(document, "accept_length"))
        for document in (base, cand):
            cells.append(quality_metric(document, "steady_decode_tpot_ms", key="p50"))
        for document in (base, cand):
            cells.append(quality_metric(document, "steady_decode_tok_s_user", key="p50", digits=1))
        for document in (base, cand):
            cells.append(quality_metric(document, "decode_tpot_ms", key="p50"))
        for document in (base, cand):
            cells.append(quality_metric(document, "decode_tpot_ms", key="p99"))
        for document in (base, cand):
            cells.append(quality_metric(document, "ttft_ms"))
        for document in (base, cand):
            cells.append(quality_metric(document, "decode_tok_s_user", key="p50", digits=1))
        rows.append(cells)
    return rows


def perf_point(run_dir: str | None, point_id: str):
    if not run_dir:
        return None
    return load_json(Path(run_dir) / "points" / point_id / "metrics.json")


def perf_metric(document, name: str, key: str = "avg", digits: int = 2) -> str:
    if document is None:
        return "pending"
    if document.get("status") != "ok":
        return "failed"
    metrics = document.get("metrics") or {}
    value = metrics.get(name)
    if isinstance(value, dict):
        return num(value.get(key), digits)
    return num(value, digits)


def _perf_value(document, name: str, key: str = "avg") -> float | None:
    if document is None or document.get("status") != "ok":
        return None
    metrics = document.get("metrics") or {}
    value = metrics.get(name)
    if isinstance(value, dict):
        value = value.get(key)
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def sglang_run_dir(steps: int) -> str | None:
    """Run directory that holds the sglang_spec columns of one MTP table."""
    runs = state("perf_sglang").get("runs") or {}
    return runs.get(str(steps))


def perf_rows(steps: int) -> list[list[str]]:
    """The rows of one MTP table: batch size by input/output length."""
    run_dir = state("perf").get("run_dir")
    base_dir = sglang_run_dir(steps) or run_dir
    rows = []
    for bs in BATCH_SIZES:
        ctx = PERF_CTX[bs]
        for isl, osl in PERF_IO:
            if not base_dir and not run_dir:
                rows.append([str(bs), f"{isl}/{osl}"] + [""] * (len(PERF_HEADER) - 2))
                continue
            point_id = f"perf__{BASE_MODE}__mtp{steps}__ctx{ctx}__bs{bs}__isl{isl}_osl{osl}"
            base = perf_point(base_dir, point_id) or perf_point(run_dir, point_id)
            cand = perf_point(
                run_dir, f"perf__{CAND_MODE}__mtp{steps}__ctx{ctx}__bs{bs}__isl{isl}_osl{osl}"
            )
            base_acc = _perf_value(base, "accept_length")
            steady_tpots = []
            steady_tpss = []
            for document in (base, cand):
                if document is None:
                    steady_tpots.append("pending")
                    steady_tpss.append("pending")
                elif document.get("status") != "ok":
                    steady_tpots.append("failed")
                    steady_tpss.append("failed")
                else:
                    itl_p50 = _perf_value(document, "chunk_itl_ms", key="p50")
                    acc = base_acc or _perf_value(document, "accept_length")
                    if itl_p50 and acc and acc > 0:
                        stpot = itl_p50 / acc
                        steady_tpots.append(num(stpot, 2))
                        steady_tpss.append(num(1000.0 / stpot, 1))
                    else:
                        steady_tpots.append("failed")
                        steady_tpss.append("failed")
            cells = [str(bs), f"{isl}/{osl}"]
            for document in (base, cand):
                cells.append(perf_metric(document, "accept_length"))
            for document in (base, cand):
                cells.append(perf_metric(document, "decode_tpot_ms"))
            cells.extend(steady_tpots)
            for document in (base, cand):
                cells.append(perf_metric(document, "decode_tok_s_user", digits=1))
            cells.extend(steady_tpss)
            rows.append(cells)
    return rows


def package_version(name: str) -> str:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:  # pragma: no cover - depends on the environment
        return ""


def hardware() -> str:
    try:
        out = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, check=False)
    except OSError:
        return ""
    if out.returncode != 0:
        return ""
    names = re.findall(r"\|\s*\d+\s*\|\s*(Ascend\w+)\s*\|", out.stdout)
    if not names:
        return ""
    return f"{names[0]} x {len(names)}"


def code_under_test() -> str:
    """The sha the benchmark servers recorded when they started, not HEAD.

    The report is committed after the runs, so HEAD is the report commit; the
    servers record the tree they actually served. With no quality or perf run
    recorded there is no such sha, and none is printed.
    """
    for name in ("quality", "perf"):
        run_dir = state(name).get("run_dir")
        if not run_dir:
            continue
        for server in sorted((Path(run_dir) / "servers").glob("*/server.json")):
            data = load_json(server) or {}
            sha = (data.get("git") or {}).get("sgl_npu_mega")
            if sha:
                return str(sha)
    return ""


def header_lines() -> list[str]:
    finished = [
        value
        for value in (
            state(name).get("finished_at")
            for name in ("gate", "operators", "e2e", "quality", "perf")
        )
        if value
    ]
    date = max(finished)[:10] if finished else time.strftime("%Y-%m-%d")
    stack = []
    sha = code_under_test()
    if sha:
        stack.append(f"`sgl-npu-mega@{sha}`")
    for package in ("sglang", "bladert", "sgl-npu-mega"):
        found = package_version(package)
        if found:
            stack.append(f"`{package} {found}`")
    device = hardware()
    parts = [part for part in (device, ", ".join(stack)) if part]
    model = "GLM-5.3 W4A8 (modelslim), KV cache fp8_e4m3, page size 128"
    return [
        f"- Date: {date} (UTC)",
        f"- Hardware / stack: {'; '.join(parts)}",
        f"- Model: {model}",
        "- Sampling: greedy (temperature=0, top_k=1), prompt seed=42",
    ]


def main() -> int:
    if not REPORT.exists():
        raise SystemExit(f"report not found: {REPORT}")
    text = REPORT.read_text(encoding="utf-8")
    sections = {
        "gate": table(GATE_HEADER, gate_rows()),
        "device": table(DEVICE_HEADER, device_rows()),
    }
    # A curated header records the stack and the sglang_spec note; keep it.
    header_block = ""
    if "<!-- BEGIN:header -->" in text and "<!-- END:header -->" in text:
        header_block = text.split("<!-- BEGIN:header -->", 1)[1].split(
            "<!-- END:header -->", 1
        )[0]
    if "SGLANG_ENABLE_OVERLAP_PLAN_STREAM" not in header_block:
        sections["header"] = "\n".join(header_lines())
    for steps in QUALITY_MTP_STEPS:
        sections[f"quality-mtp{steps}"] = table(QUALITY_HEADER, quality_rows(steps))
    for steps in PERF_MTP_STEPS:
        sections[f"perf-mtp{steps}"] = table(PERF_HEADER, perf_rows(steps))
    for name, body in sections.items():
        text = replace(text, name, body)
    REPORT.write_text(text, encoding="utf-8")
    gate = state("gate")
    gate_summary = "; ".join(
        f"{key}: {(gate.get(key) or {}).get('summary', '')}"
        for key in ("build", "unit", "lint")
        if key in gate
    )
    for name, summary in (
        ("gate", gate_summary),
        ("operators", state("operators").get("summary", "")),
        ("e2e", state("e2e").get("summary", "")),
        ("host_contract", state("host_contract").get("summary", "")),
        ("quality", state("quality").get("summary", "")),
        ("perf", state("perf").get("summary", "")),
    ):
        print(f"{name:13s} {summary or 'not run'}")
    print(f"filled {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
