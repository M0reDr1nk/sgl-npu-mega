"""GLM5.2 MTP smoke test with TP support.

Single-process (TP=1):
    python tests/models/test_glm52_mtp.py

Multi-process (one process per device):
    torchrun --nproc_per_node=2 tests/models/test_glm52_mtp.py
"""

import argparse
import sys
import torch
import torch_npu
import torch.distributed as dist

from glm52_fixture import initialize_synthetic_weights
from sgl_npu_mega.models.glm52.model_args import ModelArgsGLM5, ForwardBatchInfo
from sgl_npu_mega.models.glm52.glm5_2_mtp import (
    Glm52MTPModel,
    Glm52MTPProposer,
)
from sgl_npu_mega.models.glm52.glm5_2_model import Embedding
from dataclasses import replace
from sgl_npu_mega.models.glm52.glm5_2_mtp_graph import Glm52MTPGraphRunner
NUM_TOKENS = 1
ROPE_HEAD_DIM = 64
BLOCK_NUM = 128
BLOCK_SIZE = 128
BLOCK_DTILE = 656

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="GLM5.2 forward test")
    parser.add_argument("--tp_size", type=int, default=1, help="Tensor parallelism degree")
    parser.add_argument("--rank", type=int, default=0, help="Rank within TP group")
    parser.add_argument("--device_id", type=int, default=3,
                        help="NPU device ID (defaults to rank %% available_devices)")
    parser.add_argument("--num-spec-steps", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=20000,
                        help="Number of forward iterations")
    parser.add_argument(
        "--weights",
        choices=("synthetic", "real"),
        default="synthetic",
        help=("synthetic constructs module parameters and does not read a checkpoint. "
              "This smoke has no checkpoint loader."),
    )
    args = parser.parse_args()
    if args.weights != "synthetic":
        parser.error("MTP smoke constructs weights in process; pass --weights synthetic")

    tp_size = args.tp_size
    rank = args.rank

    # ── Device setup ─────────────────────────────────────────────────────
    num_devices = torch.npu.device_count()
    device_id = args.device_id if args.device_id is not None else rank % num_devices
    device = torch.device(f"npu:{device_id}")
    torch.npu.set_device(device)
    print(
        f"[rank {rank}/{tp_size}] device=npu:{device_id}  num_devices={num_devices}  "
        "weights=synthetic (constructed, no checkpoint)",
        flush=True,
    )

    # ── Distributed init ─────────────────────────────────────────────────
    dist.init_process_group(
        backend="hccl",
        init_method="tcp://127.0.0.1:43435",
        rank=rank,
        world_size=tp_size,
    )

    modle_args = ModelArgsGLM5()
    mtp_layers = modle_args.num_nextn_predict_layers

    # ── Create model ─────────────────────────────────────────────────────
    with torch.device(torch.npu.current_stream().device):
        mtp_model = Glm52MTPModel(modle_args, tp_size, rank)
        embed_tokens = Embedding(modle_args.vocab_size, modle_args.hidden_size)
        initialize_synthetic_weights(embed_tokens)
        initialize_synthetic_weights(mtp_model)
        for layer in mtp_model.layers:
            layer.mtp_block.self_attn.preprocess_weights()
        proposer = Glm52MTPProposer(mtp_model, embed_tokens)
        mtp_graph_runner = Glm52MTPGraphRunner(
            proposer,
            device_id=torch.npu.current_device(),
            num_experts=modle_args.n_routed_experts,
        )

    # ── Fixed-address smoke-test inputs ──────────────────────────────────
    input_ids = torch.full((NUM_TOKENS,), 1, dtype=torch.int32, device=device)
    positions = torch.arange(NUM_TOKENS, dtype=torch.int64, device=device)
    token_indices_to_sample = torch.tensor(
        [NUM_TOKENS - 1], dtype=torch.int64, device=device
    )
    target_hidden_states = torch.full(
        (NUM_TOKENS, modle_args.hidden_size),
        0.02,
        dtype=torch.bfloat16,
        device=device,
    )

    # Draft cache layers are local, independently of checkpoint layer names.
    first_batch_info = ForwardBatchInfo(
        mla_cos_cache=torch.ones(
            (NUM_TOKENS, ROPE_HEAD_DIM), dtype=torch.bfloat16, device=device
        ),
        mla_sin_cache=torch.zeros(
            (NUM_TOKENS, ROPE_HEAD_DIM), dtype=torch.bfloat16, device=device
        ),
        k_cache=[
            torch.zeros(
                (BLOCK_NUM, BLOCK_SIZE, 1, BLOCK_DTILE),
                dtype=torch.float8_e4m3fn,
                device=device,
            )
            for _ in range(mtp_layers)
        ],
        v_cache=[],
        slot_mapping=torch.tensor([[4]], dtype=torch.int64, device=device),
        index_cos_sin_cache=torch.cat(
            (
                torch.ones((args.num_spec_steps, 32), dtype=torch.bfloat16, device=device),
                torch.zeros((args.num_spec_steps, 32), dtype=torch.bfloat16, device=device),
            ),
            dim=1,
        ),
        q_seq_len=torch.tensor([NUM_TOKENS], dtype=torch.int32, device=device),
        kv_seq_len=torch.tensor([4 + NUM_TOKENS], dtype=torch.int32, device=device),
        block_tables=torch.tensor(
            [[0] + [-1] * (BLOCK_NUM - 1)], dtype=torch.int32, device=device
        ),
        index_k_buffer=[
            torch.zeros(
                (BLOCK_NUM * BLOCK_SIZE, 128),
                dtype=torch.float8_e4m3fn,
                device=device,
            )
            for _ in range(mtp_layers)
        ],
        index_k_scale_buffer=[
            torch.zeros(
                (BLOCK_NUM * BLOCK_SIZE, 1), dtype=torch.float32, device=device
            )
            for _ in range(mtp_layers)
        ],
        num_blocks=BLOCK_NUM,
        sin_cos_cache=None,
        num_tokens=NUM_TOKENS,
        mask=None,
        index_rope_positions=positions,
        packed_rope_split_half=True,
    )
    next_batch_infos = [
        replace(
            first_batch_info,
            slot_mapping=torch.tensor([[4 + step]], dtype=torch.int64, device=device),
            kv_seq_len=torch.tensor([5 + step], dtype=torch.int32, device=device),
            q_seq_len=torch.tensor([1], dtype=torch.int32, device=device),
            num_tokens=1,
            index_rope_positions=torch.tensor([step], dtype=torch.int64, device=device),
        )
        for step in range(1, args.num_spec_steps)
    ]

    # Nothing is cached any more: record this shape once and replay its Session.
    step_inputs = dict(
        first_batch_info=first_batch_info,
        input_ids=input_ids,
        positions=positions,
        target_hidden_states=target_hidden_states,
        token_indices_to_sample=token_indices_to_sample,
        num_spec_steps=args.num_spec_steps,
        next_batch_infos=next_batch_infos,
    )
    unit = mtp_graph_runner.record_suffix(**step_inputs)
    replay_inputs = {
        name: value for name, value in step_inputs.items() if name != "num_spec_steps"
    }

    for i in range(args.iterations):
        unit.update(**replay_inputs)
        unit.replay()
        output = unit.outputs
        torch.npu.synchronize()
        tokens = output.token_ids.cpu()
        if not ((tokens >= 0) & (tokens < modle_args.vocab_size)).all().item():
            raise AssertionError(f"Draft token IDs are outside the vocabulary: {tokens.tolist()}")
        if not torch.isfinite(output.final_hidden_states.cpu()).all().item():
            raise AssertionError("Draft returned non-finite hidden states")
        print(f"[rank {rank}] replay {i + 1}: {tokens.tolist()}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
