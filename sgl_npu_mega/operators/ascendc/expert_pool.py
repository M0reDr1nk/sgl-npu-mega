"""Native A5 children for the expert-pool bias and row selection."""

import fcntl
from functools import lru_cache
import hashlib
from pathlib import Path
import subprocess
import tempfile

import torch


TOP_K = 8
EXPERTS = 256
EXPERT_TILE = 32


@lru_cache(maxsize=64)
def compile_children(cann, rows):
    from bladert.graph.compile.cache_paths import CACHE_ROOT

    source = Path(__file__).parent / "src" / "expert_pool" / "expert_pool.cpp"
    tool_dir = cann / "tools/bisheng_compiler/bin"
    compiler = tool_dir / "ccec"
    sdk = cann / "compiler/tikcpp/tikcfw"
    includes = [
        sdk, sdk / "impl", sdk / "interface", sdk / "lib", sdk / "tiling",
        cann / "include", cann / "aarch64-linux/include",
    ]
    limits = {
        "POOL_ROWS": rows,
        "SELECT_BLOCKS": min(8, rows),
        "POOL_TOP_K": TOP_K,
        "POOL_EXPERTS": EXPERTS,
        "POOL_EXPERT_TILE": EXPERT_TILE,
    }
    entries = (f"mk_expert_pool_bias_r{rows}", f"mk_expert_pool_select_r{rows}")
    code = source.read_bytes()
    tool = compiler.stat()
    metadata = (str(cann), tool.st_size, tool.st_mtime_ns, limits)
    key = hashlib.sha256(code + Path(__file__).read_bytes() + repr(metadata).encode()).hexdigest()
    root = CACHE_ROOT / "expert_pool" / key
    root.mkdir(parents=True, exist_ok=True)
    binary = root / "pool.bin"
    with (root / "compile.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not binary.is_file():
            with tempfile.TemporaryDirectory(prefix="build-", dir=root) as work:
                work = Path(work)
                specialized = work / source.name
                specialized.write_text(
                    code.decode().replace("mk_expert_pool_bias", entries[0])
                    .replace("mk_expert_pool_select", entries[1])
                )
                obj = work / "pool.o"
                staged = work / binary.name
                subprocess.run([
                    str(compiler), "-O2", "-xcce", "-std=c++17", "-c", "--cce-aicore-only",
                    "--cce-aicore-arch=dav-c310-vec", "--cce-auto-sync=off", "-D__AIV__",
                    *[f"-I{path}" for path in includes],
                    *[f"-D{name}={value}" for name, value in limits.items()],
                    str(specialized), "-o", str(obj),
                ], check=True, capture_output=True, text=True, timeout=90)
                subprocess.run([
                    str(tool_dir / "ld.lld"), "-m", "aicorelinux", "-Ttext=0", "-static",
                    "--no-undefined", str(obj), "-o", str(staged),
                ], check=True, capture_output=True, text=True, timeout=90)
                staged.replace(binary)
    return binary, entries


def _record(capture, inputs, outputs, rows, *, select):
    from bladert.graph.capture.node import OpNode
    from bladert.graph.capture.registry import UnsupportedNativeCapture
    from bladert.graph.compile.native_child import native_kernel_bundle
    from bladert.graph.ops.tiled import _toolkit

    try:
        artifact, entries = compile_children(_toolkit(), rows)
    except (OSError, KeyError, subprocess.SubprocessError) as error:
        detail = getattr(error, "stderr", None) or str(error)
        raise UnsupportedNativeCapture(f"A5 expert-pool compilation failed: {detail}") from error

    if select:
        names = ("native_weights", "native_ids", "restricted_weights", "restricted_ids", "votes", "bias")
        output_names = ("weights", "ids")
        blocks = min(8, rows)
        label, entry = "ExpertPoolSelect", entries[1]
    else:
        names = ("expert_ids", "votes", "bias")
        output_names = ("masked_bias",)
        blocks = EXPERTS // EXPERT_TILE
        label, entry = "ExpertPoolBias", entries[0]
    plan = {
        "version": 1,
        "inputs": list(names),
        "repeat": blocks,
        "outputs": [
            dict(name=name, dtype=str(tensor.dtype).removeprefix("torch."),
                 shape=tuple(tensor.shape), sizes=tuple(tensor.shape))
            for name, tensor in zip(output_names, outputs, strict=True)
        ],
    }
    bundle = native_kernel_bundle(artifact, {
        "abi": 4,
        "tile_plan": plan,
        "kernel": dict(name=entry, kernel_type="vector", blocks=blocks, workspace_sizes=()),
    })
    return capture.record(OpNode.from_capture(label, list(inputs), list(outputs), bundle))


def pool_bias(expert_ids, votes, bias):
    from bladert.graph.capture import current_capture

    capture = current_capture()
    if capture is not None:
        return _record(
            capture, (expert_ids, votes, bias), (torch.empty_like(bias),),
            expert_ids.shape[0], select=False,
        )
    active = torch.arange(TOP_K, device=votes.device) < votes[:, None]
    counts = torch.zeros_like(bias, dtype=torch.int32)
    counts.scatter_add_(0, expert_ids.flatten().long(), active.flatten().int())
    return bias.masked_fill(counts == 0, float("-inf"))


def select_restricted(native_weights, native_ids, restricted_weights, restricted_ids, votes, masked_bias):
    from bladert.graph.capture import current_capture

    capture = current_capture()
    if capture is not None:
        return _record(
            capture, (native_weights, native_ids, restricted_weights, restricted_ids, votes, masked_bias),
            (torch.empty_like(native_weights), torch.empty_like(native_ids)),
            native_ids.shape[0], select=True,
        )
    enough_experts = (masked_bias != float("-inf")).sum() >= TOP_K
    restricted = ((votes >= 0) & (votes < TOP_K) & enough_experts)[:, None]
    return (
        torch.where(restricted, restricted_weights, native_weights),
        torch.where(restricted, restricted_ids, native_ids),
    )
