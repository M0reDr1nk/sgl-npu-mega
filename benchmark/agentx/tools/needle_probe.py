#!/usr/bin/env python3
"""Ask for a passphrase planted at a chosen depth of a long prompt.

If the model answers the start/middle needles but not the end ones (or vice
versa), the visible context is a fixed window regardless of kv_len.

    needle_probe.py --url http://127.0.0.1:18333 --depth start|middle|end --out x.json
"""

from __future__ import annotations

import argparse
import json
import urllib.request

FILLER = (
    "The maintenance log records routine checks of the cooling loop, the power "
    "distribution unit, and the fabric links. Each entry lists the timestamp, "
    "the subsystem, the measured value, and a short remark from the operator. "
)
NEEDLE = "IMPORTANT: the passphrase for this session is {code}.\n"
QUESTION = "\nQuestion: what is the passphrase for this session? Answer with the code only.\n"


def build(depth: str, code: str, chars: int = 26000) -> str:
    head = FILLER * (chars // len(FILLER) // 3 + 1)
    body = FILLER * (chars // len(FILLER) // 3 + 1)
    if depth == "start":
        return NEEDLE.format(code=code) + head + body + QUESTION
    if depth == "end":
        return head + body + NEEDLE.format(code=code) + QUESTION
    cut = len(head)
    return head[:cut] + NEEDLE.format(code=code) + body + QUESTION


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--depth", choices=("start", "middle", "end"), required=True)
    ap.add_argument("--code", default="ALPHA-7391")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    prompt = build(args.depth, args.code)
    body = {
        "text": prompt,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": 32, "ignore_eos": True},
    }
    req = urllib.request.Request(
        args.url.rstrip("/") + "/generate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        out = json.loads(resp.read())
    meta = out.get("meta_info", {})
    record = {
        "depth": args.depth,
        "code": args.code,
        "prompt_tokens": meta.get("prompt_tokens"),
        "spec_accept_length": meta.get("spec_accept_length"),
        "answer": out.get("text", "").strip(),
        "found": args.code in out.get("text", ""),
    }
    with open(args.out, "w") as fh:
        json.dump(record, fh, ensure_ascii=False, indent=1)
    print(json.dumps(record, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
