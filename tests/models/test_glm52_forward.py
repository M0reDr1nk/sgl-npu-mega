"""GLM5.2 forward test with EP and TP support.

Single-process (TP=1):
    python tests/models/test_glm52_forward.py

Multi-process TP2 (run in separate terminals):
    python tests/models/test_glm52_forward.py --tp_size 2 --rank 0 --device_id 0
    python tests/models/test_glm52_forward.py --tp_size 2 --rank 1 --device_id 1

CI entry (from the repository root):
    bash scripts/ci/run_glm52.sh tp=2 deviceid=0,1
"""

import argparse
import os
from pathlib import Path
import sys
import torch
import torch_npu
import torch.distributed as dist
from sgl_npu_mega.models.glm52.glm5_2 import Glm52MegaKernel
from sgl_npu_mega.models.glm52.weight_loader import load_glm5_2_weights
from sgl_npu_mega.models.glm52.model_args import ModelArgsGLM5, ForwardBatchInfo
from blade.graph.compile.shmem import init_shmem
from sgl_npu_mega.models.glm52.parallel import ParallelTopology
from blade.graph.compile.scheduling import SCHEDULING_MODE
import numpy as np
import time
import json
import logging
import os
import statistics

# Same name as scripts/launch.sh. MODEL_PATH is accepted as a fallback.
MODEL_PATH = os.environ.get("MODEL") or os.environ.get("MODEL_PATH") or ""
NUM_TOKENS = 8
ROPE_HEAD_DIM = 64
BLOCK_NUM = 128
BLOCK_SIZE = 128
BLOCK_DTILE = 656

def main():
    parser = argparse.ArgumentParser(description="GLM5.2 forward test")
    parser.add_argument("--model-path", default=MODEL_PATH, help="GLM5.2 checkpoint directory")
    parser.add_argument("--tp_size", type=int, default=1, help="Tensor parallelism degree")
    parser.add_argument("--ep_size", type=int, default=1, help="Expert parallelism degree")
    parser.add_argument("--rank", type=int, default=0, help="Global process rank")
    parser.add_argument("--device_id", type=int, default=3,
                        help="NPU device ID (default: 3; EP launcher supplies each rank explicitly)")
    parser.add_argument("--num_layers", type=int, default=15,
                        help="Number of transformer layers to build")
    parser.add_argument("--iterations", type=int, default=100,
                        help="Number of forward iterations")
    parser.add_argument("--batch-size", type=int, default=NUM_TOKENS,
                        help="Number of input tokens in the synthetic execution batch")
    parser.add_argument(
        "--batch-sizes", type=str, default="",
        help="Comma-separated batch sizes to run sequentially in one process/model cache",
    )
    parser.add_argument("--print_output", action="store_true",
                        help="Print the full output tensor after each iteration")
    parser.add_argument(
        "--weights",
        choices=("synthetic", "real"),
        default="real",
        help=("synthetic skips checkpoint I/O for fast execution smoke tests; "
              "real loads MODEL_PATH for numerical validation"),
    )
    parser.add_argument("--dump", action="store_true", help="Dump layer outputs")
    parser.add_argument(
        "--report-memory", action="store_true",
        help="Report NPU allocated/reserved/peak memory and capture reuse stats",
    )
    parser.add_argument(
        "--check-output", action="store_true",
        help="Check final logits for NaN/Inf outside the timed forward loop",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help="Save final CPU logits for each layer count, batch size and rank",
    )
    parser.add_argument(
        "--reference-dir", type=Path,
        help="Compare final logits with saved outputs (rtol=0.02, atol=0.05)",
    )
    parser.add_argument("--benchmark", action="store_true",
                        help="Measure warmed steady-state latency without per-iteration logging")
    parser.add_argument("--warmup-iterations", type=int, default=5,
                        help="Untimed forward iterations before benchmark measurement")
    parser.add_argument("--benchmark-output", type=Path,
                        help="Write benchmark JSON (TP adds a rank suffix); implies --benchmark")
    args = parser.parse_args()
    if args.weights == "real":
        if not args.model_path:
            parser.error(
                "real weights require --model-path, or the MODEL / MODEL_PATH environment variable"
            )
        if not os.path.isdir(args.model_path):
            parser.error(f"model path does not exist: {args.model_path}")
    args.benchmark = args.benchmark or args.benchmark_output is not None
    if args.benchmark:
        if args.iterations < 1 or args.warmup_iterations < 1:
            parser.error("Benchmark requires positive iterations and warmup iterations")
        if os.environ.get("ENABLE_PROFILE", "OFF").upper() in ("ON", "1", "TRUE", "YES"):
            parser.error("Benchmark requires ENABLE_PROFILE=OFF")
        if args.print_output or args.report_memory:
            parser.error("Benchmark cannot print tensors or collect per-iteration memory reports")
        logging.getLogger("blade.graph.cache.model").setLevel(logging.WARNING)
    if (args.check_output or args.output_dir or args.reference_dir) and args.iterations < 1:
        parser.error("Output validation requires at least one forward iteration")

    dump_enable = args.dump

    topology = ParallelTopology(ep_size=args.ep_size, tp_size=args.tp_size, world_rank=args.rank)
    tp_size, tp_rank = topology.tp_size, topology.tp_rank
    ep_size, ep_rank = topology.ep_size, topology.ep_rank
    rank, world_size = topology.world_rank, topology.world_size
    elastic_launch = "TORCHELASTIC_RUN_ID" in os.environ or "TORCHELASTIC_USE_AGENT_STORE" in os.environ
    if elastic_launch and (rank, world_size) != (int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])):
        raise ValueError("EP/TP topology differs from torchrun rank/world size")

    # ── Device setup ─────────────────────────────────────────────────────
    num_devices = torch.npu.device_count()
    device_id = args.device_id if args.device_id is not None else rank % num_devices
    device = torch.device(f"npu:{device_id}")
    torch.npu.set_device(device)
    print(f"[rank {rank}/{world_size}] ep={ep_rank}/{ep_size} tp={tp_rank}/{tp_size} device=npu:{device_id} num_devices={num_devices}", flush=True)

    # ── Distributed init ─────────────────────────────────────────────────
    dist.init_process_group(
        backend="hccl",
        init_method="env://" if elastic_launch else "tcp://127.0.0.1:8874",
        rank=rank,
        world_size=world_size,
    )
    init_shmem(rank, world_size)

    # ── Load weights (TP2 splits weights by rank) ───────────────────────
    modle_args = ModelArgsGLM5()
    modle_args.num_hidden_layers = args.num_layers
    modle_args.ep_size = ep_size
    num_layers = modle_args.num_hidden_layers
    print(
        f"[rank {rank}] num_layers={args.num_layers} iterations={args.iterations}",
        flush=True,
    )

    if args.weights == "real":
        print(f"[rank {rank}] loading real weights from {args.model_path}", flush=True)
        glm52_weight = load_glm5_2_weights(
            args.model_path,
            model_args=modle_args,
            device=str(device),
            tp_size=tp_size,
            tp_rank=tp_rank,
            ep_size=ep_size,
            ep_rank=ep_rank,
        )
    else:
        print(
            f"[rank {rank}] using uninitialized synthetic weights "
            "(execution validation only)",
            flush=True,
        )
        glm52_weight = None

    # ── Create model ─────────────────────────────────────────────────────
    glm5_mega = Glm52MegaKernel(
        modle_args, glm52_weight, tp_size=tp_size, tp_rank=tp_rank,
        ep_size=ep_size, ep_rank=ep_rank,
    )

    batch_sizes = (
        [int(value) for value in args.batch_sizes.split(",") if value.strip()]
        if args.batch_sizes else [args.batch_size]
    )
    if not batch_sizes or any(value <= 0 for value in batch_sizes):
        raise ValueError("batch sizes must be positive integers")

    # Persistent model state is shared by every cached BS graph, matching the
    # service path. Only request-shaped tensors are recreated per batch size.
    shared_k_cache = [
        torch.zeros((BLOCK_NUM, BLOCK_SIZE, 1, BLOCK_DTILE), dtype=torch.float8_e4m3fn).npu()
        for _ in range(num_layers)
    ]
    shared_v_cache = [
        torch.zeros((BLOCK_NUM, BLOCK_SIZE, 1, BLOCK_DTILE), dtype=torch.float8_e4m3fn).npu()
        for _ in range(num_layers)
    ]
    shared_index_k_buffer = [
        torch.zeros(BLOCK_NUM * BLOCK_SIZE, 128, dtype=torch.float8_e4m3fn).npu()
        for _ in range(num_layers)
    ]
    shared_index_k_scale_buffer = [
        torch.ones(BLOCK_NUM * BLOCK_SIZE, 1, dtype=torch.float32).npu()
        for _ in range(num_layers)
    ]

    def build_request(num_tokens):
        """为单个 batch size 创建请求级张量，并发布到 ForwardBatchInfo 类
        命名空间上。
        """
        input_ids = torch.full((num_tokens,), 1, dtype=torch.int32).npu()
        positions = torch.arange(num_tokens, dtype=torch.int64).npu()
        forward_batch_info = ForwardBatchInfo
        forward_batch_info.attention_output_overrides = None
        forward_batch_info.mlp_input_overrides = None
        forward_batch_info.gate_up_output_overrides = None
        forward_batch_info.swiglu_output_overrides = None
        # Deterministic execution fixture: identity RoPE and a zero KV prefix.
        forward_batch_info.mla_cos_cache = torch.ones(
            (num_tokens, ROPE_HEAD_DIM), dtype=torch.bfloat16).npu()
        forward_batch_info.mla_sin_cache = torch.zeros(
            (num_tokens, ROPE_HEAD_DIM), dtype=torch.bfloat16).npu()
        forward_batch_info.k_cache = shared_k_cache
        forward_batch_info.v_cache = shared_v_cache
        forward_batch_info.slot_mapping = torch.arange(
            4, 4 + num_tokens, dtype=torch.int64).reshape(num_tokens, 1).npu()
        forward_batch_info.index_cos_sin_cache = torch.cat((
            torch.ones((num_tokens, 32), dtype=torch.bfloat16),
            torch.zeros((num_tokens, 32), dtype=torch.bfloat16),
        ), dim=-1).npu()
        forward_batch_info.index_rope_positions = torch.arange(
            num_tokens, dtype=torch.int64).npu()
        forward_batch_info.q_seq_len = torch.tensor(
            [num_tokens], dtype=torch.int32).npu()
        forward_batch_info.kv_seq_len = torch.tensor(
            [4 + num_tokens], dtype=torch.int32).npu()
        block_table = np.full((1, BLOCK_NUM), -1, dtype=np.int32)
        block_table[0, 0] = 0
        forward_batch_info.block_tables = torch.from_numpy(block_table).npu()
        forward_batch_info.index_k_buffer = shared_index_k_buffer
        forward_batch_info.index_k_scale_buffer = shared_index_k_scale_buffer
        return forward_batch_info, input_ids, positions

    benchmark_results = []
    for num_tokens in batch_sizes:
        forward_batch_info, input_ids, positions = build_request(num_tokens)

        if SCHEDULING_MODE == "static":
            # All TP ranks replay the same graph sequence during calibration.
            # Valid test inputs are bound before sampling; serving uses prewarm.
            built, _ = glm5_mega.build_graph_for(forward_batch_info, input_ids, positions)
            dist.barrier()
            # build_graph_for returns list[GraphUnit]. Static calibration lives
            # on each captured Session (GraphUnit.runtime).
            graphs = [unit.runtime for unit in built] if isinstance(built, list) else [built]
            tuning = [graph._warmup_static() for graph in graphs]
            dist.barrier()
            print(f"[rank {rank}] BS {num_tokens} static warmup: {tuning}", flush=True)

        print(f"[rank {rank}] batch_size={num_tokens} {input_ids.shape=}", flush=True)
        if args.benchmark:
            # Capture, compilation, AICPU initialization and static calibration
            # must finish before measuring either scheduling mode.
            for _ in range(args.warmup_iterations):
                output = glm5_mega.forward(forward_batch_info, input_ids, positions, None, None)
                torch.npu.synchronize()
            torch.npu.synchronize()
            dist.barrier()
            torch.npu.synchronize()
            begin_event = torch.npu.Event(enable_timing=True)
            end_event = torch.npu.Event(enable_timing=True)
        if args.report_memory:
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats(device)
            memory_before = {
                "allocated": torch.npu.memory_allocated(device),
                "reserved": torch.npu.memory_reserved(device),
            }

        iteration_times = []
        host_times, device_times = [], []
        for i in range(args.iterations):
            if not args.benchmark:
                print(f"[rank {rank}] BS {num_tokens} iteration {i + 1}/{args.iterations} begin", flush=True)
            torch.npu.synchronize()
            if args.benchmark:
                begin_event.record()
            start = time.perf_counter_ns()
            output = glm5_mega.forward(
                forward_batch_info, input_ids, positions, None, None,
            )
            submitted = time.perf_counter_ns()
            if args.benchmark:
                end_event.record()
                end_event.synchronize()
                finished = time.perf_counter_ns()
                host_times.append((submitted - start) / 1_000_000)
                device_times.append(begin_event.elapsed_time(end_event))
            else:
                torch.npu.synchronize()
                finished = time.perf_counter_ns()
            elapsed_ms = (finished - start) / 1_000_000
            iteration_times.append(elapsed_ms)
            cumulative_avg_ms = sum(iteration_times) / len(iteration_times)
            if not args.benchmark:
                print(
                    f"[rank {rank}] BS {num_tokens} iteration {i + 1}/{args.iterations} end, "
                    f"spend time: {elapsed_ms:.2f} ms, "
                    f"cumulative avg over {len(iteration_times)} iters: {cumulative_avg_ms:.2f} ms",
                    flush=True,
                )
                print(f"[rank {rank}] {output.shape=}", flush=True)
            if args.print_output:
                print(f"[rank {rank}] {output=}", flush=True)
            if args.report_memory:
                graph = getattr(glm5_mega, "_last_graph", None)
                after_allocated = torch.npu.memory_allocated(device)
                after_reserved = torch.npu.memory_reserved(device)
                report = {
                    "rank": rank,
                    "device": device_id,
                    "batch_size": num_tokens,
                    "iteration": i + 1,
                    "resident_graphs": len(glm5_mega.model_cache),
                    "before_allocated": memory_before["allocated"],
                    "before_reserved": memory_before["reserved"],
                    "after_allocated": after_allocated,
                    "after_reserved": after_reserved,
                    "graph_allocated_delta": after_allocated - memory_before["allocated"],
                    "graph_reserved_delta": after_reserved - memory_before["reserved"],
                    "peak_allocated": torch.npu.max_memory_allocated(device),
                    "peak_reserved": torch.npu.max_memory_reserved(device),
                }
                if graph is not None:
                    report.update(graph.capture_memory_stats)
                print(f"[MEMORY_REUSE] {json.dumps(report, sort_keys=True)}", flush=True)

        if args.check_output or args.output_dir or args.reference_dir:
            checked = output.detach().cpu()
            if not torch.isfinite(checked).all().item():
                raise AssertionError(f"GLM output contains NaN/Inf: BS={num_tokens}, rank={rank}")
            output_name = f"layers{num_layers}-bs{num_tokens}-rank{rank}.pt"
            if args.reference_dir:
                reference = torch.load(args.reference_dir / output_name, weights_only=True)
                torch.testing.assert_close(checked, reference, rtol=0.02, atol=0.05)
                print(f"[rank {rank}] BS {num_tokens} output matches reference", flush=True)
            if args.output_dir:
                args.output_dir.mkdir(parents=True, exist_ok=True)
                torch.save(checked, args.output_dir / output_name)
            print(f"[rank {rank}] BS {num_tokens} output validation passed", flush=True)

        if iteration_times:
            total_ms = sum(iteration_times)
            avg_ms = total_ms / len(iteration_times)
            min_ms = min(iteration_times)
            max_ms = max(iteration_times)
            # Skip the first iteration (warmup/graph-capture) for a stable
            # steady-state average when there is more than one iteration.
            steady_times = (iteration_times if args.benchmark else
                            iteration_times[1:] if len(iteration_times) > 1 else iteration_times)
            steady_avg_ms = sum(steady_times) / len(steady_times)
            print(
                f"[rank {rank}] BS {num_tokens} SUMMARY "
                f"iters={len(iteration_times)} total={total_ms:.2f} ms "
                f"avg={avg_ms:.2f} ms min={min_ms:.2f} ms max={max_ms:.2f} ms "
                f"steady_avg{'(skip first)' if not args.benchmark else ''}={steady_avg_ms:.2f} ms",
                flush=True,
            )
        if args.benchmark:
            def summarize(samples):
                return {"median_ms": statistics.median(samples),
                        "p95_ms": float(np.percentile(samples, 95)),
                        "min_ms": min(samples), "max_ms": max(samples),
                        "samples_ms": samples}
            result = {"mode": SCHEDULING_MODE, "fusion": SCHEDULING_MODE == "dynamic",
                      "rank": rank, "device_id": device_id, "tp_size": tp_size,
                      "layers": num_layers, "batch_size": num_tokens,
                      "weights": args.weights, "model_path": args.model_path,
                      "warmup_iterations": args.warmup_iterations, "iterations": args.iterations,
                      "end_to_end": summarize(iteration_times),
                      "host_submission": summarize(host_times), "device_events": summarize(device_times)}
            benchmark_results.append(result)
            print(f"[BENCHMARK] {json.dumps({k: v for k, v in result.items() if k not in ('end_to_end', 'host_submission', 'device_events')})} "
                  f"e2e_median_ms={result['end_to_end']['median_ms']:.6f} "
                  f"e2e_p95_ms={result['end_to_end']['p95_ms']:.6f} "
                  f"device_median_ms={result['device_events']['median_ms']:.6f} "
                  f"host_median_ms={result['host_submission']['median_ms']:.6f}", flush=True)

    if args.benchmark_output:
        output_path = args.benchmark_output
        if tp_size > 1:
            output_path = output_path.with_name(f"{output_path.stem}.rank{rank}{output_path.suffix}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(benchmark_results, indent=2) + "\n")

    if dump_enable:
        glm5_mega.dump_layer_outputs("./mk_dump")


if __name__ == "__main__":
    sys.exit(main())
