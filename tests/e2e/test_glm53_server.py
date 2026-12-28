"""Server-level smoke: launch SGLang with the plugin and check that the
MegaKernel backend actually serves the request.

Skipped unless a checkpoint is available and bladert / torch_npu / sglang import.
Run it on a device host with the CANN environment sourced:

    source /usr/local/Ascend/cann-9.2.0/set_env.sh
    MODEL=/path/to/GLM python3 -m pytest tests/e2e/test_glm53_server.py -v

Environment:
    MODEL               checkpoint directory (required)
    E2E_MODE            launch.sh mode (default: mega_spec_fused_draft)
    E2E_READY_TIMEOUT   seconds to wait for the server (default: 3600)
    E2E_MAX_TOKENS      generated tokens (default: 32)
"""

import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

try:  # host + NPU-only dependencies: this test never runs on a CPU gate
    import bladert  # noqa: F401
    import torch_npu  # noqa: F401
    import sglang  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires sglang, bladert, torch_npu: {exc}") from exc

ROOT = Path(__file__).resolve().parents[2]
NON_HOST_DISPATCH_RE = re.compile(r"Ascend MK dispatch=(?!host_)[a-z_]+")
TARGET_REPLAY_RE = re.compile(
    r"Ascend MK dispatch=replay_target_(?:verify|decode)(?:_short)?"
)
DRAFT_REPLAY_BY_MODE = {
    "mega_spec_fused_draft": re.compile(r"Ascend MK dispatch=replay_draft_decode\b"),
    "mega_spec_no_fuse_draft": re.compile(
        r"Ascend MK dispatch=replay_draft_decode_step\b"
    ),
}
HOST = "127.0.0.1"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        return sock.getsockname()[1]


def http_json(url: str, payload: dict | None = None, timeout: float = 120.0) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode())


class ServerSmokeTests(unittest.TestCase):
    server: subprocess.Popen | None = None
    log_path: Path | None = None
    port: int = 0

    @classmethod
    def setUpClass(cls):
        model = os.environ.get("MODEL")
        if not model:
            raise unittest.SkipTest("MODEL is not set; the e2e smoke needs a checkpoint")
        cls.port = free_port()
        cls.log_path = Path(tempfile.mkdtemp(prefix="e2e-smoke-")) / "server.log"
        env = dict(os.environ, MODEL=model, HOST=HOST, PORT=str(cls.port))
        mode = os.environ.get("E2E_MODE", "mega_spec_fused_draft")
        launch = ROOT / "scripts" / "launch.sh"
        # bladert must be configured before serving: eval "$(python -m bladert.env)".
        script = (
            f'eval "$("{sys.executable}" -m bladert.env)" && '
            f"exec bash {shlex.quote(str(launch))} {shlex.quote(mode)}"
        )
        cls.log_file = cls.log_path.open("w", encoding="utf-8")
        cls.server = subprocess.Popen(
            ["bash", "-c", script],
            cwd=ROOT, env=env, stdout=cls.log_file, stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    @classmethod
    def tearDownClass(cls):
        if cls.server is not None and cls.server.poll() is None:
            os.killpg(os.getpgid(cls.server.pid), signal.SIGTERM)
            try:
                cls.server.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(cls.server.pid), signal.SIGKILL)
        if getattr(cls, "log_file", None):
            cls.log_file.close()

    def log_tail(self, lines: int = 40) -> str:
        if self.log_path is None or not self.log_path.exists():
            return "(no server log)"
        return "\n".join(self.log_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-lines:])

    def test_server_answers_and_megakernel_served_it(self):
        deadline = time.time() + float(os.environ.get("E2E_READY_TIMEOUT", "3600"))
        base = f"http://{HOST}:{self.port}"
        models = None
        while time.time() < deadline:
            if self.server is not None and self.server.poll() is not None:
                self.fail(f"server exited with {self.server.returncode}\n{self.log_tail()}")
            try:
                models = http_json(f"{base}/v1/models", timeout=10)
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
                time.sleep(10)
        self.assertIsNotNone(models, f"server did not become ready\n{self.log_tail()}")

        model_id = models["data"][0]["id"]
        answer = http_json(
            f"{base}/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Reply with the single word: ok"}],
                "max_tokens": int(os.environ.get("E2E_MAX_TOKENS", "32")),
                "temperature": 0,
            },
        )
        content = answer["choices"][0]["message"]["content"]
        self.assertTrue(content.strip(), "the server returned an empty completion")

        log = self.log_path.read_text(encoding="utf-8", errors="ignore")
        self.assertTrue(
            NON_HOST_DISPATCH_RE.search(log) and TARGET_REPLAY_RE.search(log),
            "no non-host MK target replay line in the server log; the plugin did not "
            f"serve the request\n{self.log_tail()}",
        )
        mode = os.environ.get("E2E_MODE", "mega_spec_fused_draft")
        draft_re = DRAFT_REPLAY_BY_MODE.get(mode)
        if draft_re is not None:
            self.assertTrue(
                draft_re.search(log),
                f"no '{draft_re.pattern}' line in the server log for mode={mode}\n"
                f"{self.log_tail()}",
            )
        self.assertNotIn("Traceback (most recent call last)", log, self.log_tail())


if __name__ == "__main__":
    sys.exit(unittest.main())
