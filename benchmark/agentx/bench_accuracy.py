#!/usr/bin/env python3
"""Replay a fixed prompt set greedily and record exactly what the server produced.

The output is later diffed by compare_accuracy.py. Greedy (temperature 0) is
the only sampling the fused draft mode supports, and it makes runs comparable
across launch modes: a token flip points at a numeric difference, not at
sampler randomness.

    bench_accuracy.py --url http://127.0.0.1:18333 --tag sglang_spec \
        --prompts prompts/accuracy_prompts.jsonl --out results/x/accuracy.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def post_json(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def get_json(url: str, timeout: float) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.load(resp)


def logprob_pairs(raw) -> tuple[list[float], list[int]]:
    """SGLang returns [(logprob, token_id[, text]), ...] in meta_info."""
    vals, ids = [], []
    for item in raw or []:
        if isinstance(item, dict):
            vals.append(float(item["logprob"]))
            ids.append(int(item["token_id"]))
        else:
            vals.append(float(item[0]))
            ids.append(int(item[1]))
    return vals, ids


def run_generate(base: str, prompt: str, args) -> dict:
    body = {
        "text": prompt,
        "sampling_params": {
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "max_new_tokens": args.max_new_tokens,
            "ignore_eos": args.ignore_eos,
            "skip_special_tokens": False,
        },
        "return_logprob": True,
        "logprob_start_len": 0 if args.capture_prompt_logprobs else -1,
        "top_logprobs_num": 0,
        "stream": False,
    }
    out = post_json(base + "/generate", body, args.timeout)
    meta = out.get("meta_info", {})
    out_lp, out_ids = logprob_pairs(meta.get("output_token_logprobs"))
    in_lp, in_ids = logprob_pairs(meta.get("input_token_logprobs"))
    return {
        "output_ids": out.get("output_ids") or out_ids,
        "output_text": out.get("text"),
        "prompt_token_ids": out.get("prompt_token_ids"),
        "output_logprobs": out_lp,
        "input_logprobs": in_lp if args.capture_prompt_logprobs else None,
        "meta": {
            k: meta.get(k)
            for k in (
                "prompt_tokens",
                "completion_tokens",
                "spec_accept_length",
                "spec_accept_rate",
                "spec_verify_ct",
                "spec_num_correct_drafts",
                "spec_num_proposed_drafts",
                "e2e_latency",
            )
        },
    }


def run_chat(base: str, prompt: str, model: str, args) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "max_tokens": args.max_new_tokens,
        "ignore_eos": args.ignore_eos,
        "logprobs": True,
        "top_logprobs": 0,
        "stream": False,
        "return_spec_tokens_details": True,
        "return_output_ids_in_sglext": True,
    }
    out = post_json(base + "/v1/chat/completions", body, args.timeout)
    choice = out["choices"][0]
    sglext = out.get("sglext") or {}
    ids = (sglext.get("output_ids") or [[]])[0]
    lp = []
    content = choice.get("logprobs") or {}
    for item in content.get("content") or []:
        if item.get("logprob") is not None:
            lp.append(float(item["logprob"]))
    usage = out.get("usage") or {}
    return {
        "output_ids": ids,
        "output_text": choice["message"].get("content"),
        "prompt_token_ids": (sglext.get("input_ids") or [None])[0],
        "output_logprobs": lp,
        "input_logprobs": None,
        "meta": {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            **(sglext.get("spec_tokens_details") or {}),
        },
    }


def read_prompts(path: Path) -> list[dict]:
    rows = []
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{lineno}: {exc}") from exc
        text = row.get("text") or row.get("prompt")
        if not text:
            raise SystemExit(f"{path}:{lineno}: missing 'text'")
        rows.append({"id": row.get("id", f"p{lineno:02d}"), "text": text})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:18333")
    ap.add_argument("--model", default="", help="served model name (chat only)")
    ap.add_argument("--prompts", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tag", default="", help="run label, usually the launch mode")
    ap.add_argument("--endpoint", choices=("generate", "chat"), default="generate")
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--repeat", type=int, default=1,
                    help="repeat each prompt; >1 measures run-to-run stability")
    ap.add_argument("--ignore-eos", action="store_true",
                    help="force exactly max-new-tokens tokens")
    ap.add_argument("--capture-prompt-logprobs", action="store_true",
                    help="also record every prompt token logprob (prefill control)")
    ap.add_argument("--warmup", type=int, default=1,
                    help="throwaway requests before the recorded ones")
    ap.add_argument("--timeout", type=float, default=3600.0)
    args = ap.parse_args()

    base = args.url.rstrip("/")
    prompts = read_prompts(args.prompts)
    if not prompts:
        raise SystemExit("no prompts loaded")

    server = {"url": base, "endpoint": args.endpoint}
    try:
        server["models"] = get_json(base + "/v1/models", 30)
    except (urllib.error.URLError, OSError) as exc:
        print(f"warning: /v1/models unavailable: {exc}", file=sys.stderr)

    run = run_generate if args.endpoint == "generate" else (
        lambda b, p, a: run_chat(b, p, args.model, a))
    for _ in range(max(0, args.warmup)):
        run(base, "Reply with the single word: warmup.", args)

    results = []
    for prompt in prompts:
        for rep in range(args.repeat):
            t0 = time.monotonic()
            try:
                rec = run(base, prompt["text"], args)
                rec["error"] = None
            except Exception as exc:  # noqa: BLE001 - recorded per prompt
                rec = {"output_ids": [], "output_text": None, "meta": {},
                       "output_logprobs": [], "input_logprobs": None,
                       "error": repr(exc)}
            rec["wall_s"] = round(time.monotonic() - t0, 3)
            rec["id"] = prompt["id"]
            rec["rep"] = rep
            rec["prompt_sha256"] = hashlib.sha256(
                prompt["text"].encode()).hexdigest()[:16]
            rec["prompt_chars"] = len(prompt["text"])
            results.append(rec)
            status = "ERR" if rec["error"] else f"{len(rec['output_ids'])} tok"
            print(f"[{args.tag or 'run'}] {prompt['id']}#{rep}: {status} "
                  f"{rec['wall_s']}s", file=sys.stderr)

    first = [r for r in results if r["rep"] == 0 and not r["error"]]
    summary = {"requests": len(results),
               "failed": sum(1 for r in results if r["error"])}
    if first:
        summary["mean_wall_s"] = round(sum(r["wall_s"] for r in first) / len(first), 3)
        lengths = [len(r["output_ids"]) for r in first]
        summary["mean_output_tokens"] = round(sum(lengths) / len(lengths), 1)
        acc = [r["meta"].get("spec_accept_length") for r in first
               if r["meta"].get("spec_accept_length") is not None]
        if acc:
            summary["mean_spec_accept_length"] = round(sum(acc) / len(acc), 4)
            summary["spec_requests"] = len(acc)
        rate = [r["meta"].get("spec_accept_rate") for r in first
                if r["meta"].get("spec_accept_rate") is not None]
        if rate:
            summary["mean_spec_accept_rate"] = round(sum(rate) / len(rate), 4)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "tag": args.tag,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "settings": {
            "max_new_tokens": args.max_new_tokens,
            "ignore_eos": args.ignore_eos,
            "repeat": args.repeat,
            "temperature": 0.0,
            "endpoint": args.endpoint,
            "capture_prompt_logprobs": args.capture_prompt_logprobs,
        },
        "server": server,
        "summary": summary,
        "results": results,
    }
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    tmp.replace(args.out)
    print(json.dumps(summary, indent=2))
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
