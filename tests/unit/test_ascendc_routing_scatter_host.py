"""Bitwise CPU simulation of the production MoE routing and DSA scatter loops."""

import ctypes
import importlib.util
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sgl_npu_mega.models.glm53_flash import glm53_flash_session as session

ASCENDC = Path(__file__).resolve().parents[2] / "sgl_npu_mega/operators/ascendc"


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    compiler = shlex.split(os.environ.get("CXX", "c++"), posix=os.name != "nt")
    if not shutil.which(compiler[0]):
        pytest.skip("Set CXX to a C++17 compiler to run the AscendC host simulation")
    root = ASCENDC / "src"
    sources = Path(__file__).resolve().with_name("ascendc_host")
    library = tmp_path_factory.mktemp("ascendc") / ("host.dll" if os.name == "nt" else "host.so")
    flags = [] if os.name == "nt" else ["-fPIC"]
    includes = [sources, *(root / op / "register/op_kernel" for op in ("moe_init_routing", "dsa_masked_scatter"))]
    subprocess.run([*compiler, "-std=c++17", "-O2", "-shared", *flags, *(f"-I{p}" for p in includes),
                    str(sources / "routing_scatter.cpp"), "-o", str(library)], check=True)
    host_lib = ctypes.CDLL(str(library))
    args = (ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32))
    host_lib.route.argtypes = args
    host_lib.scatter.argtypes = (*args, ctypes.c_uint16)
    host_lib.route.restype = host_lib.scatter.restype = None
    return host_lib


def _pointers(*tensors):
    return (ctypes.c_uint64 * len(tensors))(*(tensor.data_ptr() for tensor in tensors))


def test_masked_scatter_capture_alias_orders_a_later_cache_reader(monkeypatch):
    ops = SimpleNamespace(AscendCOp=object, CaptureResult=SimpleNamespace, KernelType=SimpleNamespace(AscendC_VEC=1),
                          OpType=SimpleNamespace(register=str), register=lambda *a, **kw: lambda cls: cls)
    package = "sgl_npu_mega.operators.ascendc"
    spec = importlib.util.spec_from_file_location(f"{package}.dsa_masked_scatter", ASCENDC / "dsa_masked_scatter.py")
    wrapper = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as modules:
        modules.setitem(sys.modules, "bladert.graph.ops", ops)
        modules.setitem(sys.modules, f"{package}._payload", SimpleNamespace(ASCENDC_OPS=None))
        spec.loader.exec_module(wrapper)
    op = wrapper.DsaMaskedScatterOp()
    table = torch.zeros((2, 16, 512), dtype=torch.bfloat16)[1].detach()
    inputs = table, torch.arange(4, dtype=torch.int32), torch.ones(4, dtype=torch.uint8), torch.ones_like(table[:4])
    captured = op.capture(*inputs, protect_zero=True)
    captured.native_tensor_lists, captured.native_compile, captured.op_name = (), None, op.kernel
    written, = captured.outputs
    assert written is not table and written.data_ptr() == table.data_ptr()
    assert written.storage_offset() == table.storage_offset()
    out = torch.empty(1, dtype=torch.int32)
    read = SimpleNamespace(inputs=[written], outputs=[out], native_tensor_lists=(), native_compile=None, op_name="PoolKeyIndexer")
    monkeypatch.setitem(sys.modules, "bladert.graph.capture", SimpleNamespace(UnsupportedNativeCapture=ValueError))
    session._check_recorded_dependencies([captured, read], inputs, (out,), (table,))
    lib = torch.library.Library("dsa_capture_test", "FRAGMENT")
    lib.define(op.schema)
    lib.impl(op.kernel, lambda *args: op.capture(*args).outputs[0], "CPU")
    with session._RejectUnrecordedEffects(inputs):
        assert torch.ops.dsa_capture_test.dsa_masked_scatter(*inputs, True).data_ptr() == table.data_ptr()
    assert not table.count_nonzero()


@pytest.mark.parametrize("dtype,index_dtype", [(torch.bfloat16, torch.int64), (torch.float32, torch.int32)])
@pytest.mark.parametrize("pattern", ["all_zero", "all_one", "mixed", "slot_zero", "duplicate", "invalid"])
def test_masked_scatter_bytes(host, dtype, index_dtype, pattern):
    rows = torch.tensor([1, 0, 6, 4, 9, 3, 10, 8], dtype=index_dtype)
    mask = torch.ones(8, dtype=torch.uint8 if index_dtype == torch.int32 else torch.bool)
    protect_zero = pattern in ("slot_zero", "mixed")
    if pattern == "all_zero":
        mask.zero_()
        rows.fill_(-987654)
    elif pattern == "mixed":
        mask[1::2] = 0
        rows[1] = torch.iinfo(index_dtype).max
    elif pattern == "duplicate":
        rows[[0, 2, 4, 6]] = 4
        mask[6] = 0
    elif pattern == "invalid":
        rows[0] = -1
        rows[-1] = torch.iinfo(index_dtype).max

    shape = (12, 512) if dtype == torch.bfloat16 else (12,)
    generator = torch.Generator().manual_seed(120)
    table = torch.randint(0, 256, (*shape, dtype.itemsize), dtype=torch.uint8, generator=generator).view(dtype).squeeze(-1)
    values = torch.randint(0, 256, (8, *shape[1:], dtype.itemsize), dtype=torch.uint8, generator=generator).view(dtype).squeeze(-1)
    expected = table.clone()
    for i, slot in enumerate(rows.tolist()):
        if mask[i] and int(protect_zero) <= slot < len(table):
            expected[slot].copy_(values[i])
    tiling = (ctypes.c_uint32 * 5)(len(rows), len(table), table.numel() // len(table) * table.element_size(),
                                  rows.element_size(), protect_zero)
    host.scatter(_pointers(table, rows, mask, values, table), tiling, 4)
    assert torch.equal(table.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("rows,topk,blocks,shared", [
    (1, 8, 64, 1), (4, 8, 56, 1), (6, 8, 64, 1), (12, 8, 64, 1), (24, 8, 64, 1),
    (48, 8, 56, 1), (64, 8, 64, 1), (24, 8, 61, 1), (16, 4, 7, 0), (21, 8, 7, 1),
])
def test_route_matches_expert_counts_inverse_and_mx_bytes(host, rows, topk, blocks, shared):
    experts, width = (288, 4096) if shared else (256, 6144)
    routes, scale_width = rows * topk, width // 32
    generator = torch.Generator().manual_seed(rows)
    x = torch.randint(0, 256, (rows, width), dtype=torch.uint8, generator=generator)
    scale = torch.randint(0, 256, (rows, scale_width // 2, 2), dtype=torch.uint8, generator=generator)
    ids = torch.randint(experts, (rows, topk), dtype=torch.int32, generator=generator)
    ids[:, 0] = 1
    ids[:, -1] = 0
    order = ids.flatten().argsort(stable=True)
    by_token = order // topk
    expanded = torch.empty((routes, width), dtype=x.dtype)
    scales = torch.empty((routes, *scale.shape[1:]), dtype=scale.dtype)
    inverse = torch.full((routes,), -1, dtype=torch.int32)
    counts = torch.full((experts,), -1, dtype=torch.int64)
    tiling = (ctypes.c_uint32 * 9)(rows, width, topk, experts, routes, blocks, scale_width, 4, shared)
    host.route(_pointers(x, scale, ids, expanded, scales, inverse, counts), tiling)
    assert torch.equal(expanded, x[by_token])
    assert torch.equal(scales, scale[by_token])
    assert torch.equal(inverse.long()[order], torch.arange(routes))
    assert torch.equal(counts, ids.flatten().bincount(minlength=experts))
