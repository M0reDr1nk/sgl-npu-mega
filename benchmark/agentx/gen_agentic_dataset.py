#!/usr/bin/env python3
"""Generate an agentx-shaped multi-turn dataset that fits a 16k context server.

The real AgentX corpora replay Claude Code sessions whose prompts reach tens
to hundreds of thousands of tokens, so they cannot run against a
`--context-length 16384` deployment. This generator keeps the *shape* that
matters for a megakernel comparison: a long prefill per turn, a short decode,
many turns, and think time between turns.

    gen_agentic_dataset.py --out data/agentic_16k.jsonl

Then:
    aiperf profile --endpoint-type chat --streaming \
        --custom-dataset-type multi_turn --input-file data/agentic_16k.jsonl ...
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

WORDS = (
    "service handler request token buffer cache kernel tensor layer window "
    "schedule profile runtime weight expert router decode prefill block page "
    "context stream frame graph node edge latency throughput memory compute "
    "vector matrix scale quantize verify accept draft target anchor commit"
).split()

TASKS = (
    "Read the file and summarize the control flow.",
    "Find the off-by-one in the pagination helper and propose a patch.",
    "Explain why the decode step regressed after the last change.",
    "Write a unit test that reproduces the failure deterministically.",
    "Rename the public symbols and update every call site.",
    "Draft the release note for this change set.",
    "Check the diff for error handling gaps.",
    "Answer the reviewer's question with evidence from the code.",
)


def filler(rng: random.Random, tokens: int) -> str:
    # Roughly one token per word for this vocabulary.
    return " ".join(rng.choice(WORDS) for _ in range(tokens))


def make_session(idx: int, args) -> dict:
    rng = random.Random(args.seed + idx)
    turns = []
    for turn in range(args.turns):
        task = TASKS[turn % len(TASKS)]
        tool_result = filler(rng, args.turn_tokens)
        text = (
            f"Turn {turn + 1}. {task}\n\n"
            f"Tool output:\n{tool_result}\n\n"
            "Continue with the next step and keep the answer short."
        )
        delay = 0 if turn == 0 else args.think_ms
        turns.append({"text": text, "delay": delay})
    total = args.turns * (args.turn_tokens + 40)
    print(f"session {idx}: {args.turns} turns, ~{total} prompt tokens by the end",
          file=__import__("sys").stderr)
    return {"session_id": f"agentic_{idx:03d}", "turns": turns}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sessions", type=int, default=4)
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--turn-tokens", type=int, default=1200,
                    help="approximate prompt growth per turn")
    ap.add_argument("--think-ms", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    context = args.turns * (args.turn_tokens + 40)
    if context > 15500:
        raise SystemExit(
            f"final context ~{context} tokens does not fit 16k; "
            "lower --turns or --turn-tokens")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as fh:
        for idx in range(args.sessions):
            fh.write(json.dumps(make_session(idx, args), ensure_ascii=False) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
