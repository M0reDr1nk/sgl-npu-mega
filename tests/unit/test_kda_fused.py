"""CPU cross-checks for the capture-only GLM-5.3-Flash Verify AIV kernel."""

import ctypes
import importlib.util
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from sgl_npu_mega.models.glm53_flash import (
    glm53_flash_cache as cache,
    glm53_flash_session as session,
    glm53_flash_target_metadata as target_metadata,
)

ASCENDC = Path(__file__).resolve().parents[2] / "sgl_npu_mega/operators/ascendc"
KERNEL = ASCENDC / "src/kda_conv_recurrent_onorm/register/op_kernel"


@pytest.fixture(scope="module")
def simulate(tmp_path_factory):
    compiler = shlex.split(os.environ.get("CXX", "c++"), posix=os.name != "nt")
    if not shutil.which(compiler[0]):
        pytest.skip("Set CXX to a C++17 compiler to run the AscendC host simulation")
    library = tmp_path_factory.mktemp("kda") / ("host.dll" if os.name == "nt" else "host.so")
    flags = [] if os.name == "nt" else ["-fPIC"]
    subprocess.run([*compiler, "-std=c++17", "-O2", "-shared", *flags, "-I", str(KERNEL),
                    str(Path(__file__).with_name("kda_host.cpp")), "-o", str(library)], check=True)
    host = ctypes.CDLL(str(library))
    for run in (host.simulate, host.simulate_direct):
        run.argtypes = (ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32))
        run.restype = None

    def invoke(inputs, source=()):
        out = torch.full_like(inputs[2], torch.nan)
        conv, state = inputs[-2:]
        batch = inputs[8].numel()
        params = (batch, len(out) // batch, len(conv), len(state), inputs[1].dtype == torch.float32)
        if source:
            params = (*params, len(source[0]))
        tiling = (ctypes.c_uint32 * len(params))(*params)
        tensors = (*inputs, *source, out, conv, state)
        pointers = (ctypes.c_uint64 * len(tensors))(*(x.data_ptr() for x in tensors))
        (host.simulate_direct if source else host.simulate)(pointers, tiling)
        return out

    return invoke


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _case(batch, width, beta_dtype, padded):
    rng = torch.Generator().manual_seed(1024 * batch + width)
    tokens = batch * width
    working = torch.arange(batch).roll(2)
    scratch = torch.arange(batch).flip(0)
    if padded:
        pad = 1 if batch <= 4 else 2
        working[1:1 + pad] = -1
        scratch[-pad:] = -1
    plan = cache.KdaVerifyMetadataPlan(working, batch, width, batch, batch)
    if batch == 1:
        meta = plan(working, scratch.clamp_min(0), plan.query_start)
        plan.refresh_single(meta, working, scratch, plan.query_start)
        assert meta.bounds.tolist() == [0, 0 if padded else width]
    else:
        meta = plan(working, scratch, plan.query_start)
    counts = torch.tensor([1, 2, 4, 6, 0, 10, 8, -2])
    meta.accepted.copy_(counts[torch.arange(batch) % len(counts)])
    state = torch.full((tokens, 8, 128, 128), 0.12345)
    temporal = torch.randn(batch, 8, 128, 128, generator=rng) * 0.04
    target_metadata.preseed_kda_states(
        NS(kda=meta, batch_size=batch, kda_preseed_pairs=[(temporal, state)]), disjoint_padding=True,
    )
    assert torch.equal(state[meta.indices[::width][meta.valid]], temporal[working[meta.valid]])

    def raw(*shape):
        # Binary fractions make the tap sum exact even on non-FMA CPU builds.
        return (torch.randint(-16, 17, shape, generator=rng) / 32).bfloat16()

    qkv, weight = raw(tokens, 3072), raw(4, 3072)
    weight[:, :128] = 0  # zero query and zero output exercise both epsilons
    weight[:, 1024:1152] = 0
    weight[:, 1152:1280] *= 2 ** -10  # small but nonzero key
    return (
        qkv, torch.randn(tokens, 8, generator=rng).to(beta_dtype), raw(tokens, 8, 128), raw(tokens, 8, 128),
        weight, raw(128) + 1, torch.linspace(-2, 2, 8), torch.linspace(-1, 1, 1024),
        meta.conv_slots, meta.accepted, meta.bounds, meta.indices, meta.invalid,
        raw(batch, width + 2, 3072), state,
    )


def _reference(inputs):
    x, beta, gate, g, taps, norm, log_a, bias, slots, accepted, bounds, indices, invalid, conv, pool = inputs
    conv, pool = conv.clone(), pool.clone()
    batch, width = len(slots), len(x) // len(slots)
    out = torch.zeros_like(gate)
    native = torch.zeros_like(out)
    for row in range(batch):
        slot, start = slots[row], int((accepted[row] - 1).clamp(0, width - 1))
        if invalid[row] or slot < 0 or bounds[row] == bounds[row + 1]:
            continue
        base = row * width
        raw = torch.cat((conv[slot, start:start + 3], x[base:base + width]))
        conv[slot].copy_(raw[1:])
        values = (raw.float().unfold(0, 4, 1) * taps.float().T).sum(-1)
        q, k, v = torch.nn.functional.silu(values).bfloat16().float().view(width, 3, 8, 128).unbind(1)
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-12) * 128 ** -0.5
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-12)
        state = pool[indices[base]].clone()
        for t in range(width):
            i = base + t
            decay = torch.exp(-5 * torch.sigmoid(log_a.exp()[:, None] * (gate[i].float() + bias.view(8, 128))))
            # Follow Native Verify's operation order independently of the AIV
            # kernel, which folds decay and beta into the key vectors.
            state = state * decay[:, None]
            pred = torch.einsum("hvk,hk->hv", state, k[t])
            delta = (v[t] - pred) * beta[i].float().sigmoid()[:, None]
            state = state + delta[:, :, None] * k[t][:, None]
            pool[indices[i]].copy_(state)
            # Accumulate the reference projection in double to avoid rounding a dot
            # product onto a BF16 midpoint. The recurrent state stays FP32.
            y = (state.double() @ q[t].double().unsqueeze(-1)).squeeze(-1).bfloat16().float()
            rms = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-5) * norm.float()
            out[i] = rms * g[i].float().sigmoid()
            native[i] = rms.bfloat16() * g[i].sigmoid()
    return out, conv, pool, native


@pytest.mark.parametrize("direct", [False, True])
def test_verify_small_qk_preserves_native_state_and_projection(simulate, direct):
    # A single active channel separates K normalization (snapshot) from Q
    # normalization (projection). Zero state makes the first decay irrelevant.
    inputs = _case(1, 6, torch.float32, False)
    x, beta, _, gate, taps, norm = inputs[:6]
    conv, state = inputs[-2:]
    for tensor in (x, beta, gate, taps, conv, state):
        tensor.zero_()
    norm.fill_(1)
    taps[-1].fill_(1)
    x[0, 0] = x[0, 1024] = 2 ** -12
    x[0, 2048] = 1
    source = (state[:1].clone(), torch.zeros(1, dtype=torch.long)) if direct else ()
    actual = simulate(inputs, source)

    qk, value = torch.nn.functional.silu(torch.tensor([2 ** -12, 1.0])).bfloat16().float()
    unit = qk * torch.rsqrt(qk.square() + 1e-12)
    snapshot = value * 0.5 * unit
    projection = (snapshot * unit * 128 ** -0.5).bfloat16().float()
    expected = 0.5 * projection * torch.rsqrt(projection.square() / 128 + 1e-5)
    torch.testing.assert_close(state[0, 0, 0, 0], snapshot, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(actual[0, 0, 0].float(), expected, rtol=0.009, atol=1e-4)
    assert torch.isfinite(actual).all()
    assert actual.count_nonzero() == 1


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("width", [4, 6, 8])
@pytest.mark.parametrize("padded,beta_dtype", [(True, torch.float32), (False, torch.float32), (False, torch.bfloat16)])
def test_chain(simulate, batch, width, padded, beta_dtype):
    inputs = _case(batch, width, beta_dtype, padded)
    if batch == 1:
        inputs[9].fill_(width)  # Exercise the last legal history window before replaying with one accepted token.
    expected, history, snapshots, native = _reference(inputs)
    actual = simulate(inputs)
    conv, pool = inputs[-2:]
    assert torch.equal(conv, history)
    torch.testing.assert_close(pool, snapshots, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.009, atol=1e-4)
    # Native rounds RMS and sigmoid separately. Bound the gap to that path too.
    torch.testing.assert_close(actual.float(), native.float(), rtol=0.02, atol=1e-4)
    if padded:
        mask = inputs[12].repeat_interleave(width)
        assert not actual[mask].count_nonzero()
        assert torch.equal(pool[inputs[11][mask]], snapshots[inputs[11][mask]])
    # Reuse each possible accepted prefix as the initial state of a replay.
    indices = inputs[11].view(batch, width).long()
    pick = indices[torch.arange(batch), torch.arange(batch) % width]
    pool[indices[:, 0]] = pool[pick].clone()
    inputs[9].copy_(torch.arange(batch) % width + 1)
    expected, history, snapshots, _ = _reference(inputs)
    actual = simulate(inputs)
    assert torch.equal(conv, history)
    torch.testing.assert_close(pool, snapshots, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.009, atol=1e-4)


@pytest.mark.parametrize("batch,width,beta_dtype,padded", [
    (1, 6, torch.float32, False), (4, 4, torch.bfloat16, True),
    (4, 6, torch.float32, True), (8, 8, torch.bfloat16, True), (16, 6, torch.float32, True),
])
def test_direct_state_matches_preseed_across_replays(simulate, batch, width, beta_dtype, padded):
    legacy = _case(batch, width, beta_dtype, padded)
    oneshot = (*legacy[:-2], legacy[-2].clone(), legacy[-1].clone())
    slots = torch.arange(batch) + 2
    dest = legacy[11][::width].long()
    valid = ~legacy[12]
    temporal = torch.zeros((batch + 3, *legacy[-1].shape[1:]))
    temporal[slots[valid]] = legacy[-1][dest[valid]]
    # Padding may have an invalid source and must leave its scratch untouched.
    slots[~valid] = -1
    seed = NS(batch_size=batch, kda=NS(valid=valid, source=slots.clamp_min(0), dest=dest),
              kda_preseed_pairs=((temporal, legacy[-1]),))
    for round_id in range(3):
        # Poison each active scratch initial slot to rule out accidental scratch loads.
        oneshot[-1][dest[valid]] = float("nan")
        target_metadata.preseed_kda_states(seed, disjoint_padding=True)
        expected = simulate(legacy)
        actual = simulate(oneshot, (temporal, slots))
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(oneshot[-2].view(torch.uint8), legacy[-2].view(torch.uint8))
        assert torch.equal(oneshot[-1].view(torch.uint8), legacy[-1].view(torch.uint8))
        # Commit the accepted snapshot to the persistent slot before the next replay.
        # A negative step leaves the persistent slot unchanged.
        last_step = (torch.arange(batch) + round_id) % (width + 1) - 1
        commit = valid & (last_step >= 0)
        index = legacy[11].view(batch, width)[torch.arange(batch)[commit], last_step[commit]]
        temporal[slots[commit]] = legacy[-1][index.long()]
        legacy[9].copy_(last_step + 1)


@pytest.mark.parametrize("source", [-1, 1])
def test_direct_state_rejects_invalid_source(simulate, source):
    inputs = _case(1, 6, torch.bfloat16, False)
    history, snapshots = (tensor.clone() for tensor in inputs[-2:])
    assert not simulate(inputs, (snapshots[:1], torch.tensor([source]))).count_nonzero()
    assert torch.equal(inputs[-2], history)
    assert torch.equal(inputs[-1], snapshots)


@pytest.mark.parametrize("field,index,value", [(8, 0, 1), (11, 0, -1), (11, -1, 6)])
def test_single_request_rejects_out_of_range_slots(simulate, field, index, value):
    inputs = _case(1, 6, torch.float32, False)
    inputs[field][index] = value
    history, snapshots = (tensor.clone() for tensor in inputs[-2:])
    assert not simulate(inputs).count_nonzero()
    assert torch.equal(inputs[-2], history)
    assert torch.equal(inputs[-1], snapshots)


def test_independent_guards_and_permuted_snapshots(simulate):
    inputs = _case(8, 6, torch.float32, False)
    slots, _, bounds, indices, invalid, conv, pool = inputs[8:]
    slots[0] = -1
    invalid[1] = True
    bounds[-1] = bounds[-2]
    # Snapshot zero remains the preseed. Do not infer later slots by addition.
    destinations = indices.view(8, 6)[:, 1:]
    destinations.copy_(destinations.flip(1))
    expected, history, snapshots, _ = _reference(inputs)
    actual = simulate(inputs)
    assert not actual.view(8, 6, 8, 128)[[0, 1, 7]].count_nonzero()
    assert torch.equal(conv, history)
    torch.testing.assert_close(pool, snapshots, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.009, atol=1e-4)


@pytest.fixture
def wrapper_module():
    ops = NS(AscendCOp=object, CaptureResult=NS, KernelType=NS(AscendC_VEC=1),
             OpType=NS(register=str), register=lambda *a, **kw: lambda cls: cls)
    stubs = {"bladert.graph.ops": ops, "bladert.graph.capture": NS(UnsupportedNativeCapture=ValueError),
             "sgl_npu_mega.operators.ascendc._payload": NS(ASCENDC_OPS=None)}
    spec = importlib.util.spec_from_file_location("sgl_npu_mega.operators.ascendc.kda_conv_recurrent_onorm",
                                                 ASCENDC / "kda_conv_recurrent_onorm.py")
    wrapper = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(wrapper)
        yield wrapper


@pytest.mark.parametrize("batch,width", [(1, 6), (2, 8), (3, 6), (4, 6), (4, 8), (6, 6), (8, 6), (16, 8)])
def test_wrapper_geometry(wrapper_module, batch, width):
    args = _case(batch, width, torch.bfloat16, False)
    assert wrapper_module._supported(args)


def test_capture_contract(wrapper_module):
    args = _case(8, 4, torch.bfloat16, False)
    assert wrapper_module._supported(args)
    assert not wrapper_module._supported((*args[:8], args[8][:0], *args[9:]))
    assert not wrapper_module._supported((args[0].T.contiguous().T, *args[1:]))
    assert not wrapper_module._supported((args[0], args[1].half(), *args[2:]))
    assert not wrapper_module._available()
    op = wrapper_module.KdaConvRecurrentOnormOp()
    node = op.capture(*args)
    node.native_tensor_lists, node.native_compile, node.op_name = (), None, op.kernel
    assert all(a is b for a, b in zip(node.inputs, args, strict=True))
    session._check_recorded_dependencies([node], args, node.outputs[:1], args[-2:])
    for i in range(len(args)):
        with pytest.raises(ValueError, match="no recorded producer"):
            session._check_recorded_dependencies([node], args[:i] + args[i+1:], [], args[-2:])
    for i in (1, 2):
        broken = NS(**vars(node))
        broken.outputs = node.outputs[:i] + node.outputs[i+1:]
        with pytest.raises(ValueError, match="required cache write"):
            session._check_recorded_dependencies([broken], args, [], args[-2:])


def test_direct_capture_borrows_committed_state_and_keeps_scratch_writes(wrapper_module):
    args = _case(1, 6, torch.bfloat16, False)
    temporal = torch.empty((4, 8, 128, 128), dtype=torch.float32)
    slots = torch.tensor([3])
    op = wrapper_module.KdaConvRecurrentOnormDirectOp()
    captured = op.capture(*args, temporal, slots)
    captured.native_tensor_lists, captured.native_compile, captured.op_name = (), None, op.kernel
    assert captured.inputs[15] is temporal and captured.inputs[16] is slots
    session._check_recorded_dependencies([captured], (*args, temporal, slots), captured.outputs[:1], args[-2:])
    with pytest.raises(ValueError, match="required cache write"):
        session._check_recorded_dependencies([captured], (*args, temporal, slots), [], (temporal,))


def test_preseed_launch_gate_covers_warmup_and_legacy_reentry():
    binding = NS(batch_size=4, kda_preseed_required=False, kda_preseed_pairs=[])
    with patch.object(target_metadata, "_preseed_kda_states_eager") as eager:
        target_metadata.preseed_kda_states(binding, warmup=True)
        target_metadata.preseed_kda_states(binding, disjoint_padding=True)
        eager.assert_not_called()
        binding.kda_preseed_required = True
        target_metadata.preseed_kda_states(binding, disjoint_padding=True)
        eager.assert_called_once_with(binding, disjoint_padding=True)


def test_blade_cache_descriptors(wrapper_module):
    # Session::buildOpGraph excludes output descriptors from its initial graph
    # tensors. Even a view of an input resolves back to that same descriptor.
    def descriptor(tensor):
        while tensor._base is not None:
            tensor = tensor._base
        return id(tensor)

    args = _case(8, 6, torch.float32, False)
    # Use nonzero offsets as in a per-layer slice of a shared cache allocation.
    pools = tuple(torch.empty((2, *x.shape), dtype=x.dtype)[1].detach() for x in args[-2:])
    node = wrapper_module.KdaConvRecurrentOnormOp().capture(*args[:-2], *pools)
    outputs = {descriptor(t) for t in node.outputs}
    roots = {descriptor(t) for t in node.inputs} - outputs
    assert len(roots) == 15 and len(outputs) == 3
    for source, ref in zip(pools, node.outputs[1:], strict=True):
        assert source.data_ptr() == ref.data_ptr()
        assert source.shape == ref.shape and source.stride() == ref.stride()
        assert session._cache_write_region(source) == session._cache_write_region(ref)


def test_dispatch_does_not_mutate_during_capture(wrapper_module):
    # Exercise the real Torch schema under the same guard used by StaticSession.
    op = wrapper_module.KdaConvRecurrentOnormOp()
    args = _case(8, 4, torch.bfloat16, False)
    lib = torch.library.Library("kda_capture_test", "FRAGMENT")
    lib.define(op.schema)
    lib.impl(op.kernel, lambda *xs: tuple(op.capture(*xs).outputs), "CPU")
    with session._RejectUnrecordedEffects(args):
        _, conv, state = torch.ops.kda_capture_test.kda_conv_recurrent_onorm(*args)
    assert conv.data_ptr() == args[-2].data_ptr() and state.data_ptr() == args[-1].data_ptr()
