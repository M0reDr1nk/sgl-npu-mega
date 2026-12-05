"""Stable small-batch expert routing for static A5 capture."""
import fcntl
from functools import lru_cache
import hashlib
import logging
from pathlib import Path
import subprocess
import tempfile

import torch

ENTRY = "mk_direct_moe_route"
LABEL = "DirectMoeRoute"
logger = logging.getLogger(__name__)


def compile_route(cann, source, output, rows, width, topk, experts, blocks):
    compiler = cann / "tools/bisheng_compiler/bin"
    sdk = cann / "compiler/tikcpp/tikcfw"
    includes = [sdk, sdk / "impl", sdk / "interface", sdk / "lib", sdk / "tiling",
                cann / "include", cann / "aarch64-linux/include"]
    dimensions = dict(ROUTE_ROWS=rows, ROUTE_WIDTH=width, ROUTE_TOPK=topk,
                      ROUTE_EXPERTS=experts, ROUTE_LANES=blocks)
    entry = f"{ENTRY}_r{rows}_k{width}_t{topk}_e{experts}_v{blocks}"
    compiled_source = output.with_suffix(".cpp")
    compiled_source.write_text(source.read_text().replace(ENTRY, entry))
    object_path = output.with_suffix(".o")
    subprocess.run([str(compiler / "ccec"), "-O2", "-xcce", "-std=c++17", "-c",
                    "--cce-aicore-only", "--cce-aicore-arch=dav-c310-vec", "--cce-auto-sync=off",
                    "-D__AIV__", *[f"-I{path}" for path in includes],
                    *[f"-D{name}={n}" for name, n in dimensions.items()],
                    str(compiled_source), "-o", str(object_path)],
                   check=True, capture_output=True, timeout=90)
    subprocess.run([str(compiler / "ld.lld"), "-m", "aicorelinux", "-Ttext=0", "-static",
                    "--no-undefined", str(object_path), "-o", str(output)],
                   check=True, capture_output=True, timeout=90)
    return entry


def record_route(capture, quant, scale, experts_for_tokens, experts, artifact, entry, blocks):
    import torch
    from blade.graph.capture.node import OpNode
    from blade.graph.compile.native_child import native_kernel_bundle

    width = quant.shape[1]
    routes = experts_for_tokens.numel()
    specs = [
        ("expanded_x", "float8_e4m3fn", (routes, width), torch.float8_e4m3fn),
        ("expanded_scale", "uint8", (routes, width // 64, 2), torch.uint8),
        ("expanded_row_idx", "int32", (routes,), torch.int32),
        ("expert_counts", "int64", (experts,), torch.int64),
    ]
    if scale.dtype != torch.uint8:
        scale = scale.view(torch.uint8)
    outputs = [torch.empty(shape, dtype=dtype, device=quant.device) for _, _, shape, dtype in specs]
    plan = {
        "version": 1, "inputs": ["x", "scale", "expert_idx"], "repeat": blocks,
        "outputs": [dict(name=name, dtype=dtype, shape=shape, sizes=shape)
                    for name, dtype, shape, _ in specs],
    }
    bundle = native_kernel_bundle(artifact, {
        "abi": 4, "tile_plan": plan,
        "kernel": dict(name=entry, kernel_type="vector", blocks=blocks, workspace_sizes=()),
    })
    node = OpNode.from_capture(LABEL, [quant, scale, experts_for_tokens], outputs, bundle)
    expanded, expanded_scale, inverse, counts = capture.record(node)
    capture.retain_output(inverse)
    return expanded, inverse, counts, expanded_scale.view(torch.float8_e8m0fnu)

@lru_cache(maxsize=64)
def _compiled_route(cann, rows, width, topk, experts, blocks):
    from blade.graph.compile.cache_paths import CACHE_ROOT

    source = Path(__file__).with_suffix(".cpp")
    try:
        compiler = cann / "tools/bisheng_compiler/bin/ccec"
        version = (cann / "opp/version.info").read_bytes()
        compiler_stat = compiler.stat()
        inputs = (rows, width, topk, experts, blocks,
                  compiler_stat.st_size, compiler_stat.st_mtime_ns)
        key = hashlib.sha256(
            source.read_bytes() + Path(__file__).read_bytes() + version + repr(inputs).encode()
        ).hexdigest()
        root = CACHE_ROOT / "direct_moe_route" / key
        root.mkdir(parents=True, exist_ok=True)
        binary = root / "route.bin"
        entry = f"{ENTRY}_r{rows}_k{width}_t{topk}_e{experts}_v{blocks}"
        with (root / "compile.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not binary.is_file():
                with tempfile.TemporaryDirectory(prefix="build-", dir=root) as work:
                    staged = Path(work) / binary.name
                    compiled_entry = compile_route(
                        cann, source, staged, rows, width, topk, experts, blocks
                    )
                    if compiled_entry != entry:
                        raise ValueError("Unexpected direct MoE entry")
                    staged.replace(binary)
        return binary, entry
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        logger.warning("Direct A5 MoE routing build failed: %s", error)
        return None


def try_direct_route(hidden, expert_ids, experts, capture):
    if (capture is None or not capture._release_intermediate_storage
            or hidden.device.type != "npu" or hidden.dtype != torch.bfloat16
            or not hidden.is_contiguous() or hidden.ndim != 2
            or expert_ids.dtype != torch.int32 or expert_ids.ndim != 2
            or not expert_ids.is_contiguous() or expert_ids.device != hidden.device
            or expert_ids.shape[0] != hidden.shape[0]):
        return None
    rows, width = hidden.shape
    topk = expert_ids.shape[1]
    # Direct ranking is quadratic in the number of routes. Each row copy
    # and expert count tile must meet the AIV DMA alignment.
    routes = rows * topk
    if (not 0 < routes <= 128 or routes % 8 or width % 1024
            or not experts or experts % 4):
        return None

    from blade.graph.compile.native_collectives import _vector_core_count
    from blade.graph.ops.tiled import _toolkit
    import torch_npu

    blocks = _vector_core_count(hidden.device.index)
    compiled = _compiled_route(_toolkit(), rows, width, topk, experts, blocks)
    if compiled is None:
        return None
    artifact, entry = compiled
    # The routed SDK path rounds the MX exponent up. The shared expert
    # independently uses the standard OCP scale and keeps that behavior.
    quant, scale = torch_npu.npu_dynamic_mx_quant(
        hidden, dst_type=torch.float8_e4m3fn, scale_alg=1,
    )
    return record_route(capture, quant, scale, expert_ids, experts, artifact, entry, blocks)
