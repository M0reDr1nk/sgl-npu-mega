#!/usr/bin/env python3
"""Greedy /generate probe with a long prompt, for cross-mode exactness checks.

Sends the same token sequence to two servers and records the output text, so a
token-level diff shows whether the target's decode path matches the reference.

    long_probe.py --url http://127.0.0.1:18333 --tokens 8000 --out x.json
"""

from __future__ import annotations

import argparse
import json
import urllib.request

PARAGRAPH = (
    "Speculative decoding pairs a small draft model with a large target model. "
    "The draft proposes several tokens, the target verifies them in a single "
    "forward pass, and the accepted prefix becomes the output. The acceptance "
    "length measures how many proposed tokens the target agrees with, so it is "
    "the natural signal for whether a re-implemented attention path reproduces "
    "the reference numerics. A collapse to one token per step means the target "
    "logits no longer agree with the draft, even when the generated text still "
    "reads fluently. "
)


def post(url: str, payload: dict, timeout: float = 600.0) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--tokens", type=int, default=8000)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    prompt = PARAGRAPH * (args.tokens // 40 + 4)
    body = {
        "text": prompt,
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": args.max_new_tokens,
            "ignore_eos": True,
        },
    }
    out = post(args.url.rstrip("/") + "/generate", body)
    meta = out.get("meta_info", {})
    record = {
        "prompt_tokens": meta.get("prompt_tokens"),
        "completion_tokens": meta.get("completion_tokens"),
        "spec_accept_length": meta.get("spec_accept_length"),
        "text": out.get("text", ""),
    }
    with open(args.out, "w") as fh:
        json.dump(record, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in record.items() if k != "text"}, ensure_ascii=False))
    print(record["text"][:120].replace("\n", " "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
