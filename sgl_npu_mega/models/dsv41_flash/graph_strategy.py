"""DeepSeek-V4.1-Flash whole-graph BladeRT capture & replay strategy for SGLang.

Intercepts SGLang's native ``DeepseekV4ForCausalLM`` / ``DeepseekV4ForCausalLMDSpark``
forward pass during ``capture_one()`` via TorchDispatchMode, substituting registered
Ascend950 native and custom AscendC/SuperKernel operators while keeping safe host
fallback and native ACLGraph fallback intact.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
from collections import Counter
from time import perf_counter
from typing import Any

import torch
import torch.distributed as dist

from sgl_npu_mega.models.glm53_flash.glm53_flash_session import (
    FlashGraphStrategy,
    publish_session,
    run_static_tuning,
)

logger = logging.getLogger(__name__)

_NOOP_ALLOC_OPS = frozenset((
    "aten::empty.memory_format",
    "aten::empty_strided",
    "aten::empty_like",
    "aten::new_empty",
    "aten::new_empty_strided",
    "aten::record_stream",
    "npu::get_npu_format",
))


def _iter_npu_tensors(obj):
    if isinstance(obj, torch.Tensor):
        if obj.device.type == "npu":
            yield obj
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            yield from _iter_npu_tensors(item)
    elif isinstance(obj, dict):
        for item in obj.values():
            yield from _iter_npu_tensors(item)
    elif hasattr(obj, "__dict__"):
        for item in obj.__dict__.values():
            if isinstance(item, torch.Tensor) and item.device.type == "npu":
                yield item


def _tensor_brief(obj) -> str:
    parts = []
    for t in _iter_npu_tensors(obj):
        parts.append(f"{tuple(t.shape)}:{str(t.dtype).removeprefix('torch.')}")
        if len(parts) >= 4:
            parts.append("...")
            break
    return ", ".join(parts)


def load_dsv41_native_ops() -> dict:
    """Load DSv4.1 superkernel registry (strict 2-superkernel architecture by default)."""
    from sgl_npu_mega.operators.ascendc import (  # noqa: F401
        dsv41_attn_pre_sk as _dsv41_attn_pre_sk,
        dsv41_moe_layer_sk as _dsv41_moe_layer_sk,
    )
    if os.environ.get("MK_DSV41_SUPERKERNEL_ONLY", "1") == "1":
        return {}
    from sgl_npu_mega.operators.native import TORCH_CAPTURE
    from sgl_npu_mega.operators import ascendc as _ascendc  # noqa: F401
    ops = dict(TORCH_CAPTURE)
    for drop_name in ("aten::abs", "aten::mul.Scalar"):
        ops.pop(drop_name, None)
    return ops


def _make_dsv41_capture_cls(native_ops: dict):
    from bladert.graph.capture.aux_mode import CaptureAux, _SCALAR, _select_tiled_variant
    from bladert.graph.capture.dag import MegaCapture
    from bladert.graph.capture.registry import (
        UnsupportedNativeCapture,
        _capture_ctx,
        _get_capture_context,
    )
    from bladert.graph.ops.exported_capture import capture_auto_coarse, capture_exported

    class _Dsv41CaptureAux(CaptureAux):
        def __init__(self, ops_map: dict, stats: dict):
            super().__init__(ops_map)
            if os.environ.get("MK_DSV41_SUPERKERNEL_ONLY", "1") == "1":
                self._auto_coarse = False
            self._stats = stats
            self._in_host_exec = False

        def _zero_int_outputs(self, obj) -> None:
            # Recorded native/auto_coarse ops return uninitialized torch.empty tensors.
            # Zero integer index outputs during recording so any downstream host-fallback
            # op (e.g. moe_init_routing / scatter) does not page-fault on garbage indices.
            self._in_host_exec = True
            try:
                for t in _iter_npu_tensors(obj):
                    if t.dtype in (torch.int32, torch.int64, torch.int16):
                        t.zero_()
            finally:
                self._in_host_exec = False

        def __torch_dispatch__(self, function, types, args=(), kwargs=None):
            del types
            kwargs = kwargs or {}
            capture = _get_capture_context()
            if capture is None or self._in_host_exec:
                return function(*args, **kwargs)

            name = function.name()
            if function is _SCALAR:
                result = function(*args, **kwargs)
                capture.note_scalar_read()
                return result

            # 1. Registered Ascend950 native + DSv4.1 custom AscendC/SK operators.
            operator = self._native_ops.get(name)
            if (
                operator is not None
                and name in ("aten::linear", "aten::matmul", "aten::mm", "aten::mm.dtype")
                and len(args) >= 2
                and isinstance(args[1], torch.Tensor)
                and args[1].ndim == 2
                and 512 in tuple(args[1].shape)
            ):
                operator = None
            if operator is not None:
                try:
                    variant = _select_tiled_variant(operator, function, args, kwargs)
                    if not isinstance(variant, list):
                        res = variant.capture_torch(capture, function, args, kwargs)
                        if res is not NotImplemented:
                            self._stats["native"][name] += 1
                            self._zero_int_outputs(res)
                            return res
                    elif variant and all(getattr(c, "torch_attributes", ()) is None for c in variant):
                        res = capture_exported(variant, capture, function, args, kwargs)
                        if res is not NotImplemented:
                            self._stats["native"][name] += 1
                            self._zero_int_outputs(res)
                            return res
                        raise UnsupportedNativeCapture(f"{name}: no matching SDK-exported contract")
                    else:
                        failures = []
                        for candidate in variant:
                            try:
                                if getattr(candidate, "torch_attributes", ()) is None:
                                    res = capture_exported([candidate], capture, function, args, kwargs)
                                else:
                                    res = candidate.capture_torch(capture, function, args, kwargs)
                                if res is not NotImplemented:
                                    self._stats["native"][name] += 1
                                    self._zero_int_outputs(res)
                                    return res
                            except UnsupportedNativeCapture as exc:
                                failures.append(str(exc))
                        raise UnsupportedNativeCapture("; ".join(failures) or "no matching variant")
                except UnsupportedNativeCapture as exc:
                    if name not in self._stats["native_miss"]:
                        self._stats["native_miss"][name] = f"{exc} | in=({_tensor_brief(args)})"

            # 2. BladeRT auto-coarse capture for unregistered aten::/npu:: ops.
            # Skip auto-coarse for 512-dim BF16 linear/matmul (no compiled MatMulV3 tile contract).
            if self._auto_coarse and not (
                name in ("aten::linear", "aten::matmul", "aten::mm", "aten::mm.dtype")
                and len(args) >= 2
                and isinstance(args[1], torch.Tensor)
                and args[1].ndim == 2
                and 512 in tuple(args[1].shape)
            ):
                try:
                    res = capture_auto_coarse(capture, function, args, kwargs)
                    if res is not NotImplemented:
                        self._stats["auto_coarse"][name] += 1
                        self._zero_int_outputs(res)
                        return res
                except Exception as exc:
                    if name not in self._stats["coarse_miss"]:
                        self._stats["coarse_miss"][name] = str(exc)

            # 3. Pure view / empty-alloc ops run directly without segment splits.
            schema = function._schema
            is_view = (not schema.is_mutable) and any(r.alias_info is not None for r in schema.returns)
            if name in _NOOP_ALLOC_OPS:
                self._in_host_exec = True
                try:
                    return function(*args, **kwargs)
                finally:
                    self._in_host_exec = False
            if is_view:
                in_storages = {t.untyped_storage().data_ptr() for t in _iter_npu_tensors((args, kwargs))}
                self._in_host_exec = True
                try:
                    out = function(*args, **kwargs)
                finally:
                    self._in_host_exec = False
                out_npu = list(_iter_npu_tensors(out))
                if not out_npu or all(t.untyped_storage().data_ptr() in in_storages for t in out_npu):
                    return out
                for t in _iter_npu_tensors((args, kwargs)):
                    try:
                        capture.retain_output(t)
                    except RuntimeError:
                        pass
                saved_args, saved_kwargs = args, kwargs

                def _replay_cond_alias(_fn=function, _a=saved_args, _kw=saved_kwargs, _dsts=out_npu):
                    res = _fn(*_a, **_kw)
                    for dst, src in zip(_dsts, _iter_npu_tensors(res)):
                        if dst.data_ptr() != src.data_ptr():
                            dst.copy_(src)

                _replay_cond_alias._op_name = name
                _replay_cond_alias._dsts = out_npu
                capture.add_host(_replay_cond_alias)
                self._stats["host"][name] += 1
                return out

            has_npu_in = any(True for _ in _iter_npu_tensors((args, kwargs)))
            self._in_host_exec = True
            try:
                out = function(*args, **kwargs)
            finally:
                self._in_host_exec = False
            has_npu_out = any(True for _ in _iter_npu_tensors(out))
            if not has_npu_in and not has_npu_out:
                return out

            # 4. Safe fallback to host replay closure so nothing is silently dropped.
            for t in _iter_npu_tensors((args, kwargs)):
                try:
                    capture.retain_output(t)
                except RuntimeError:
                    pass
            fixed_outs = list(_iter_npu_tensors(out))
            saved_args, saved_kwargs = args, kwargs

            def _replay_host(_fn=function, _a=saved_args, _kw=saved_kwargs, _dsts=fixed_outs):
                res = _fn(*_a, **_kw)
                if _dsts:
                    for dst, src in zip(_dsts, _iter_npu_tensors(res)):
                        if dst.data_ptr() != src.data_ptr():
                            dst.copy_(src)

            _replay_host._op_name = name
            _replay_host._dsts = fixed_outs
            _replay_host._is_comm = name in (
                "sglang::inplace_all_reduce",
                "sglang::all_reduce",
                "c10d::allreduce_",
            )
            capture.add_host(_replay_host)
            self._stats["host"][name] += 1
            if name not in self._stats["host_sample"]:
                self._stats["host_sample"][name] = f"in=({_tensor_brief(args)}) -> out=({_tensor_brief(out)})"
            return out

    class _Dsv41MegaCapture(MegaCapture):
        def __init__(self) -> None:
            super().__init__(native_ops=native_ops)
            # Keep intermediate storages live across capture so cross-segment host
            # fallbacks and retained model outputs never hit released-storage errors.
            self._release_intermediate_storage = False
            self.dsv41_stats = {
                "native": Counter(),
                "auto_coarse": Counter(),
                "host": Counter(),
                "native_miss": {},
                "coarse_miss": {},
                "host_sample": {},
            }
            self._dsv41_aux = None
            self._dsv41_tok = None

        def __enter__(self):
            self._dsv41_tok = _capture_ctx.set(self)
            self._dsv41_aux = _Dsv41CaptureAux(self._native_ops, self.dsv41_stats)
            self._dsv41_aux.__enter__()
            self._orig_triton_run = None
            try:
                import triton.runtime.jit as _tj

                orig_run = _tj.JITFunction.run
                self._orig_triton_run = (_tj.JITFunction, orig_run)
                cap_ref = self
                aux_ref = self._dsv41_aux
                st_ref = self.dsv41_stats

                def _patched_triton_run(self_jit, *args, grid, warmup, **kwargs):
                    prev_in = aux_ref._in_host_exec
                    aux_ref._in_host_exec = True
                    try:
                        res = orig_run(self_jit, *args, grid=grid, warmup=warmup, **kwargs)
                    finally:
                        aux_ref._in_host_exec = prev_in
                    if not warmup and not prev_in:
                        for t in _iter_npu_tensors((args, kwargs)):
                            try:
                                cap_ref.retain_output(t)
                            except RuntimeError:
                                pass
                        tname = f"triton::{getattr(self_jit, '__name__', 'jit')}"

                        def _replay_triton(_jit=self_jit, _a=args, _g=grid, _kw=kwargs):
                            orig_run(_jit, *_a, grid=_g, warmup=False, **_kw)

                        _replay_triton._op_name = tname
                        _replay_triton._is_comm = False
                        cap_ref.add_host(_replay_triton)
                        st_ref["host"][tname] += 1
                        if tname not in st_ref["host_sample"]:
                            st_ref["host_sample"][tname] = f"in=({_tensor_brief(args)})"
                    return res

                _tj.JITFunction.run = _patched_triton_run
            except Exception:  # noqa: BLE001
                pass

            # Capture CANNBot-DSL / AICPU operators in sgl_kernel_npu (e.g.
            # mixed_quant_sparse_flash_mla_dsl, quant_lightning_indexer_dsl,
            # indexer_prologue_k_dsl and their AICPU metadata schedulers), which
            # launch via ctypes/cannbotdsl bypassing TorchDispatchMode.
            self._orig_sgl_impls = None
            try:
                from sgl_kernel_npu.operators.utils import registry as _sgl_reg

                saved_impls: dict[Any, Any] = {}
                cap_ref = self
                aux_ref = self._dsv41_aux
                st_ref = self.dsv41_stats

                def _make_dsl_wrapper(op_name: str, orig_fn: Any):
                    dname = f"dsl::{op_name}"

                    def _wrapped_dsl(*args, **kwargs):
                        if aux_ref._in_host_exec:
                            return orig_fn(*args, **kwargs)
                        aux_ref._in_host_exec = True
                        try:
                            out = orig_fn(*args, **kwargs)
                        finally:
                            aux_ref._in_host_exec = False
                        for t in _iter_npu_tensors((args, kwargs)):
                            try:
                                cap_ref.retain_output(t)
                            except RuntimeError:
                                pass
                        fixed_outs = list(_iter_npu_tensors(out))
                        for t in fixed_outs:
                            try:
                                cap_ref.retain_output(t)
                            except RuntimeError:
                                pass
                        saved_args, saved_kwargs = args, kwargs

                        def _replay_dsl(_fn=orig_fn, _a=saved_args, _kw=saved_kwargs, _dsts=fixed_outs):
                            res = _fn(*_a, **_kw)
                            if _dsts:
                                for dst, src in zip(_dsts, _iter_npu_tensors(res)):
                                    if dst.numel() > 0 and dst.data_ptr() != src.data_ptr():
                                        dst.copy_(src)

                        _replay_dsl._op_name = dname
                        _replay_dsl._dsts = fixed_outs
                        _replay_dsl._is_comm = False
                        cap_ref.add_host(_replay_dsl)
                        st_ref["host"][dname] += 1
                        if dname not in st_ref["host_sample"]:
                            st_ref["host_sample"][dname] = (
                                f"in=({_tensor_brief((args, kwargs))}) -> out=({_tensor_brief(out)})"
                            )
                        return out

                    return _wrapped_dsl

                for key, fn in list(_sgl_reg._IMPLS.items()):
                    op_name, impl_name = key
                    if (
                        op_name.endswith("_dsl")
                        or impl_name in ("cannbot_dsl", "aicpu")
                        or getattr(fn, "__name__", "") == "_cannbot_dsl_impl"
                    ):
                        saved_impls[key] = fn
                        _sgl_reg._IMPLS[key] = _make_dsl_wrapper(op_name, fn)
                if saved_impls:
                    self._orig_sgl_impls = (_sgl_reg, saved_impls)
            except Exception:  # noqa: BLE001
                pass
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            try:
                if self._orig_sgl_impls is not None:
                    _sgl_reg, saved_impls = self._orig_sgl_impls
                    _sgl_reg._IMPLS.update(saved_impls)
                    self._orig_sgl_impls = None
            finally:
                try:
                    if self._orig_triton_run is not None:
                        jit_cls, orig_run = self._orig_triton_run
                        jit_cls.run = orig_run
                        self._orig_triton_run = None
                finally:
                    try:
                        if self._dsv41_aux is not None:
                            self._dsv41_aux.__exit__(exc_type, exc_val, exc_tb)
                    finally:
                        if self._dsv41_tok is not None:
                            _capture_ctx.reset(self._dsv41_tok)
            return False

    return _Dsv41MegaCapture


class Dsv41FixedUnit:
    """Segmented ACLGraph + BladeRT SuperKernel replay wrapper.

    Extracts `(runtimes, hosts)` from BladeRT's `capture_units` output and captures
    each contiguous host-op segment (Attention + glue between MoE superkernels) into
    its own `torch.npu.NPUGraph`, eliminating 1,300+ per-step Python host closures
    while keeping BladeRT `rt.run()` outside `NPUGraph` (avoids 107024).
    """

    def __init__(self, units, captured_out, summary: str, probe_outs: list[Any] | None = None):
        self.units = list(units) if isinstance(units, (list, tuple)) else [units]
        self.captured_out = captured_out
        self.summary = summary
        self._probe_outs = probe_outs or []
        self.runtime = getattr(self.units[0], "runtime", None) if self.units else None
        self._runtimes: list[Any] | None = None
        self._host_groups: list[list[Any]] | None = None
        # Each group is split into a sequence of ("graph", NPUGraph) | ("eager", [fn, ...])
        self._seg_plans: list[list[tuple[str, Any]]] | None = None
        self._cap_stream: Any = None
        self._replay_count = 0
        self._init_segmented_plan()

    def _init_segmented_plan(self) -> None:
        if len(self.units) != 1:
            return
        u = self.units[0]
        replay_fn = getattr(u, "_replay", None) or getattr(u, "replay", None)
        defaults = getattr(replay_fn, "__defaults__", None)
        if not defaults or len(defaults) < 2:
            return
        runtimes, hosts = defaults[0], defaults[1]
        if not isinstance(runtimes, (list, tuple)) or not isinstance(hosts, (list, tuple)):
            return
        n_rt = len(runtimes)
        groups: list[list[Any]] = [[] for _ in range(n_rt + 1)]
        for at, fn in hosts:
            idx = int(at)
            if 0 <= idx <= n_rt:
                groups[idx].append(fn)
            else:
                groups[n_rt].append(fn)
        self._runtimes = list(runtimes)
        self._host_groups = groups
        self._seg_plans = [[("eager", g)] if g else [] for g in groups]

    def _capture_group(self, idx: int, fns: list[Any], pool: Any, cap_stream: Any) -> tuple[list[tuple[str, Any]], int, int, str | None]:
        """Split a host group around HCCL comm ops and capture pure-compute sub-runs into NPUGraph."""
        if not fns or idx == 0:
            for fn in fns:
                fn()
            return ([("eager", fns)] if fns else []), 0, 0, None

        # Partition fns into alternating pure-compute runs and single comm ops
        chunks: list[tuple[bool, list[Any]]] = []
        cur: list[Any] = []
        for fn in fns:
            if getattr(fn, "_is_comm", False):
                if cur:
                    chunks.append((True, cur))
                    cur = []
                chunks.append((False, [fn]))
            else:
                cur.append(fn)
        if cur:
            chunks.append((True, cur))

        plan: list[tuple[str, Any]] = []
        ok_cnt = 0
        fail_cnt = 0
        first_err: str | None = None
        cur_stream = torch.npu.current_stream()
        for is_compute, sub_fns in chunks:
            if not is_compute or len(sub_fns) < 2:
                for fn in sub_fns:
                    fn()
                plan.append(("eager", sub_fns))
                continue
            cap_stream.wait_stream(cur_stream)
            g = torch.npu.NPUGraph()
            try:
                with torch.npu.graph(
                    g, pool=pool, stream=cap_stream, capture_error_mode="relaxed"
                ):
                    for fn in sub_fns:
                        fn()
                with torch.npu.stream(cap_stream):
                    g.replay()
                cur_stream.wait_stream(cap_stream)
                plan.append(("graph", g))
                ok_cnt += 1
            except Exception as exc:  # noqa: BLE001
                if first_err is None:
                    first_err = f"seg={idx}: {exc}"
                fail_cnt += 1
                cur_stream.wait_stream(cap_stream)
                for fn in sub_fns:
                    fn()
                plan.append(("eager", sub_fns))
        return plan, ok_cnt, fail_cnt, first_err

    def _capture_host_graphs(self) -> None:
        assert self._runtimes is not None and self._host_groups is not None and self._seg_plans is not None
        ok_cnt = 0
        fail_cnt = 0
        first_err: str | None = None
        pool = torch.npu.graph_pool_handle()
        cap_stream = torch.npu.Stream()
        self._cap_stream = cap_stream
        for idx, rt in enumerate(self._runtimes):
            plan, ok, fail, err = self._capture_group(idx, self._host_groups[idx], pool, cap_stream)
            self._seg_plans[idx] = plan
            ok_cnt += ok
            fail_cnt += fail
            if first_err is None and err is not None:
                first_err = err
            rt.run()
        tail_idx = len(self._runtimes)
        plan, ok, fail, err = self._capture_group(tail_idx, self._host_groups[tail_idx], pool, cap_stream)
        self._seg_plans[tail_idx] = plan
        ok_cnt += ok
        fail_cnt += fail
        if first_err is None and err is not None:
            first_err = err
        if not dist.is_initialized() or dist.get_rank() == 0:
            logger.info(
                "[sgl_npu_mega][dsv41] Segmented NPUGraph captured (comm-split): %d ok, %d eager-fallback (runtimes=%d, seg0=eager)%s",
                ok_cnt,
                fail_cnt,
                len(self._runtimes),
                f" | first_err={first_err}" if first_err else "",
            )

    def replay(self):
        with torch.inference_mode():
            if os.environ.get("MK_DSV41_USE_ORIG_REPLAY", "0") == "1":
                self._replay_count += 1
                _is_r0 = (not dist.is_initialized()) or dist.get_rank() == 0
                _log_step = _is_r0 and (self._replay_count <= 10 or self._replay_count % 10 == 0)
                _t0 = perf_counter() if _log_step else 0.0
                if self._replay_count <= 10 and _is_r0:
                    logger.info("[sgl_npu_mega][dsv41] ENTER orig_replay #%d", self._replay_count)
                out = None
                for u in self.units:
                    out = u.replay() if hasattr(u, "replay") else u.run()
                if _log_step:
                    _out_brief = ""
                    if self._replay_count == 2:
                        torch.npu.synchronize()
                        if self._probe_outs:
                            _p0 = self._probe_outs[0]
                            _pN = self._probe_outs[-1]
                            _out_brief += f" L0={float(_p0.abs().max().item()):.3f} L{len(self._probe_outs)-1}={float(_pN.abs().max().item()):.3f}"
                        for _t in _iter_npu_tensors(self.captured_out if out is None else out):
                            if _t.is_floating_point() and _t.numel() > 0:
                                _out_brief += f" logits_finite={bool(torch.isfinite(_t).all().item())} logits_absmax={float(_t.abs().max().item()):.3f}"
                                break
                    logger.info(
                        "[sgl_npu_mega][dsv41] EXIT orig_replay #%d wall=%.2f ms%s",
                        self._replay_count,
                        (perf_counter() - _t0) * 1000.0,
                        _out_brief,
                    )
                return self.captured_out if out is None else out
            if self._runtimes is not None and self._seg_plans is not None:
                self._replay_count += 1
                _is_r0 = (not dist.is_initialized()) or dist.get_rank() == 0
                _log_step = _is_r0 and (self._replay_count <= 15 or self._replay_count % 10 == 0)
                _t0 = perf_counter() if _log_step else 0.0
                if self._replay_count <= 15 and _is_r0:
                    logger.info("[sgl_npu_mega][dsv41] ENTER replay #%d", self._replay_count)
                # Replay #1 warms up all ACLNN kernels; Replay #2 captures comm-split NPUGraphs.
                if self._replay_count == 2 and os.environ.get("MK_DSV41_SEG_NPUGRAPH", "1") == "1":
                    self._capture_host_graphs()
                    return self.captured_out
                cur_stream = torch.npu.current_stream()
                cap_stream = self._cap_stream
                _sync_stride = int(os.environ.get("MK_DSV41_LAYER_SYNC_STRIDE", "0"))
                _sync_around_rt = os.environ.get("MK_DSV41_SYNC_AROUND_RT", "1") == "1"
                if _sync_around_rt:
                    torch.npu.synchronize()
                for idx, rt in enumerate(self._runtimes):
                    for kind, item in self._seg_plans[idx]:
                        if kind == "graph" and cap_stream is not None:
                            cap_stream.wait_stream(cur_stream)
                            with torch.npu.stream(cap_stream):
                                item.replay()
                            cur_stream.wait_stream(cap_stream)
                        else:
                            for fn in item:
                                fn()
                    if _sync_around_rt:
                        torch.npu.synchronize()
                    rt.run()
                    if _sync_around_rt or (_sync_stride > 0 and ((idx + 1) % _sync_stride == 0 or idx == len(self._runtimes) - 1)):
                        torch.npu.synchronize()
                for kind, item in self._seg_plans[len(self._runtimes)]:
                    if kind == "graph" and cap_stream is not None:
                        cap_stream.wait_stream(cur_stream)
                        with torch.npu.stream(cap_stream):
                            item.replay()
                        cur_stream.wait_stream(cap_stream)
                    else:
                        for fn in item:
                            fn()
                if _log_step:
                    torch.npu.synchronize()
                    _out_brief = ""
                    if self._replay_count == 1 and self._probe_outs:
                        _vals = [
                            f"L{i}(in={float(pin.abs().max().item()):.2f},out={float(pout.abs().max().item()):.2f})"
                            for i, (pin, pout) in enumerate(self._probe_outs[:6])
                        ]
                        _vals.append(
                            f"L{len(self._probe_outs)-1}(in={float(self._probe_outs[-1][0].abs().max().item()):.2f},out={float(self._probe_outs[-1][1].abs().max().item()):.2f})"
                        )
                        logger.info("[sgl_npu_mega][dsv41] replay #1 probe: %s", " ".join(_vals))
                    elif self._probe_outs:
                        _p0 = self._probe_outs[0][1]
                        _pN = self._probe_outs[-1][1]
                        _out_brief += f" L0={float(_p0.abs().max().item()):.3f} L{len(self._probe_outs)-1}={float(_pN.abs().max().item()):.3f}"
                    for _t in _iter_npu_tensors(self.captured_out):
                        if _t.is_floating_point() and _t.numel() > 0:
                            _out_brief += f" logits={tuple(_t.shape)} finite={bool(torch.isfinite(_t).all().item())} absmax={float(_t.abs().max().item()):.3f}"
                            break
                    logger.info(
                        "[sgl_npu_mega][dsv41] EXIT replay #%d wall=%.2f ms (seg_npugraph=%s)%s",
                        self._replay_count,
                        (perf_counter() - _t0) * 1000.0,
                        self._cap_stream is not None,
                        _out_brief,
                    )
                return self.captured_out

            out = None
            for u in self.units:
                out = u.replay() if hasattr(u, "replay") else u.run()
            return self.captured_out if out is None else out

    def close(self) -> None:
        self._seg_plans = None
        self._cap_stream = None
        for u in self.units:
            if hasattr(u, "close"):
                u.close()


def _tpot41_greedy_verify_allowed(
    forward_batch: Any, verify_epilogue: Any = None, max_greedy_bs: int = 1
) -> bool:
    """Fail-closed guard for greedy-only TPOT41 Target graph replay (bs <= max_greedy_bs)."""
    bs = int(getattr(forward_batch, "batch_size", 1))
    if not (
        forward_batch.forward_mode.is_target_verify()
        and 1 <= bs <= max_greedy_bs
    ):
        return True
    if getattr(forward_batch, "return_logprob", False):
        return False
    si = getattr(forward_batch, "sampling_info", None)
    facts = getattr(si, "facts", None) if si is not None else None
    if (
        facts is None
        or not getattr(facts, "all_greedy", False)
        or getattr(facts, "edits_logits", False)
    ):
        return False
    st = getattr(verify_epilogue, "_static_step_state", None)
    if st is not None and not st[1]:
        return False
    return True


class Dsv41FlashGraphStrategy(FlashGraphStrategy):
    """Whole-graph BladeRT capture and replay strategy for DeepSeek-V4.1-Flash."""

    handles_draft_replay = True

    def __init__(self, npu_binding, *, draft: bool = False):
        self._npu_binding = npu_binding
        self._draft = draft
        self._owned_keys = set()
        self._native_ops = None
        self._use_tpot41 = os.environ.get("MK_DSV41_TPOT41", "1") == "1"
        self._torch_profile = os.environ.get("MK_TPOT41_TORCH_PROFILE", "0") == "1"
        self._profile_replay = os.environ.get("MK_TPOT41_PROFILE_REPLAY", "0") == "1"
        self._hit_key = "dsv41_tpot41_draft" if draft else "dsv41_tpot41_target"
        self._fast_hit_logged = False

    def _get_native_ops(self) -> dict:
        if self._native_ops is None:
            self._native_ops = load_dsv41_native_ops()
        return self._native_ops

    def capture_one(self, backend, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None):
        if os.environ.get("MK_DSV41_TPOT41", "1") == "1":
            role = "draft" if self._draft else "target"
            rank = dist.get_rank() if dist.is_initialized() else 0
            if not self._draft:
                from .tpot41_runtime import Tpot41TargetRuntime

                runner = getattr(backend, "_decode_runner", None)
                model_runner = getattr(runner, "model_runner", None)
                model = getattr(model_runner, "model", None)
                model_path = getattr(
                    getattr(model_runner, "model_config", None), "model_path", None
                )
                if model is not None and model_path is not None:
                    target_rt = Tpot41TargetRuntime.attach(model, model_path)
                    attn_be = getattr(runner, "attn_backend", None) or getattr(
                        model_runner, "attn_backend", None
                    )
                    target_rt.attach_attn_backend(attn_be)
                    verify_epilogue = None
                    for hook in getattr(model_runner, "capture_tail_hooks", ()):
                        hobj = getattr(hook, "__self__", None)
                        if type(hobj).__name__ == "DsparkVerifyEpilogue":
                            verify_epilogue = hobj
                            target_rt.attach_draft_seed_from_epilogue(hobj, model_path)
                            target_rt.attach_verify_epilogue(hobj)
                        for cell in getattr(hook, "__closure__", None) or ():
                            try:
                                cobj = cell.cell_contents
                            except ValueError:
                                continue
                            if type(cobj).__name__ == "DsparkVerifyEpilogue":
                                verify_epilogue = cobj
                                target_rt.attach_draft_seed_from_epilogue(cobj, model_path)
                                target_rt.attach_verify_epilogue(cobj)
                    if (
                        getattr(target_rt, "_greedy_verify_epilogue_hooked", False)
                        and runner is not None
                        and not getattr(runner, "_tpot41_greedy_guard_hooked", False)
                    ):
                        orig_can_run = runner.can_run_graph
                        max_gbs = 8 if getattr(target_rt, "vocab_top1_mb_fn", None) is not None else 1

                        def _tpot41_greedy_can_run(forward_batch):
                            if not _tpot41_greedy_verify_allowed(
                                forward_batch, verify_epilogue, max_greedy_bs=max_gbs
                            ):
                                return False
                            return orig_can_run(forward_batch)

                        runner.can_run_graph = _tpot41_greedy_can_run
                        runner._tpot41_greedy_guard_hooked = True
            elif os.environ.get("MK_TPOT41_DRAFT", "0") == "1":
                from .tpot41_runtime import Tpot41DraftRuntime

                runner = getattr(backend, "_decode_runner", None)
                model_runner = getattr(runner, "model_runner", None)
                model = getattr(model_runner, "model", None)
                model_path = getattr(
                    getattr(model_runner, "model_config", None), "model_path", None
                )
                if model is not None and model_path is not None:
                    draft_rt = Tpot41DraftRuntime.attach(model, model_path)
                    draft_attn_be = (
                        getattr(runner, "attn_backend", None)
                        or getattr(model_runner, "draft_attn_backend", None)
                        or getattr(model_runner, "attn_backend", None)
                    )
                    draft_rt.attach_attn_backend(draft_attn_be)
                    for hook in getattr(model_runner, "capture_tail_hooks", ()):
                        for cell in getattr(hook, "__closure__", None) or ():
                            try:
                                obj = cell.cell_contents
                            except ValueError:
                                continue
                            if type(obj).__name__ == "DsparkDraftSampler":
                                draft_rt.attach_draft_sampler(obj)
                    if os.environ.get("MK_TPOT41_DEBUG_DRAFT", "0") == "1" and runner is not None:
                        runner.can_run_graph = lambda *a, **kw: False
                        if rank == 0:
                            print("[sgl_npu_mega][tpot41] DEBUG_DRAFT=1: disabled Draft graph replay (eager mode)", flush=True)
            started = perf_counter()
            if rank == 0:
                print(
                    f"[sgl_npu_mega][dsv41][tpot41] Starting native NPUGraph capture role={role} shape={shape_key} ...",
                    flush=True,
                )
            backend.capture_native(
                shape_key, forward_fn, capture_inputs, post_warmup_hook
            )
            if rank == 0:
                print(
                    f"[sgl_npu_mega][dsv41][tpot41] Captured native NPUGraph role={role} shape={shape_key} in {perf_counter() - started:.2f}s",
                    flush=True,
                )
            return

        from bladert.graph.compile.graph_unit import capture_units
        from bladert.graph.compile.scheduling import moe_callback_options
        from sgl_npu_mega.integration.routing import all_admit

        # Always keep native ACLGraph fallback intact.
        backend.capture_native(shape_key, forward_fn, capture_inputs, post_warmup_hook)

        role = "draft" if self._draft else "target"
        rank = dist.get_rank() if dist.is_initialized() else 0
        device_id = torch.npu.current_device()
        started = perf_counter()
        unit = None
        fatal_error = None

        try:
            native_ops = self._get_native_ops()
            capture_cls = _make_dsv41_capture_cls(native_ops)
            captured_out: list[Any] = [None]
            stats_holder: list[dict] = [{}]
            node_counts: list[int] = [0]
            seg_counts: list[int] = [0]

            probe_outs: list[Any] = []

            def _record(cap) -> None:
                from .layer_hooks import dsv41_superkernel_hooks

                stats_holder[0] = cap.dsv41_stats
                cap._dsv41_probe_outs = probe_outs
                with dsv41_superkernel_hooks(cap, cap.dsv41_stats):
                    out = forward_fn()
                captured_out[0] = out
                for t in _iter_npu_tensors(out):
                    try:
                        cap.retain_output(t)
                    except RuntimeError:
                        pass

            def _build(cap):
                seg_counts[0] += 1
                node_counts[0] += len(cap._nodes)
                if os.environ.get("MK_ENABLE_INTERMEDIATE_SHARE", "0") != "1":
                    cap._share_replay_local_intermediates = False
                return cap.build(device_id=device_id, **moe_callback_options(0))

            proc_cfg = mp.current_process()._config
            was_daemon = proc_cfg.get("daemon", False)
            proc_cfg["daemon"] = False
            try:
                units = capture_units(
                    _record,
                    _build,
                    outputs=lambda: captured_out[0],
                    capture_cls=capture_cls,
                )
            finally:
                proc_cfg["daemon"] = was_daemon
            if post_warmup_hook is not None:
                post_warmup_hook()
            torch.npu.synchronize()

            st = stats_holder[0]
            summary = (
                f"role={role} seg={seg_counts[0]} nodes={node_counts[0]} "
                f"native={sum(st.get('native', {}).values())} "
                f"ac={sum(st.get('auto_coarse', {}).values())} "
                f"host={sum(st.get('host', {}).values())}"
            )
            unit = Dsv41FixedUnit(units, captured_out[0], summary, probe_outs=probe_outs)
            if rank == 0:
                logger.info(
                    "[sgl_npu_mega][dsv41] Captured shape=%s in %.2fs (%s) | top_native=%s | top_ac=%s | top_host=%s",
                    shape_key,
                    perf_counter() - started,
                    summary,
                    st.get("native", Counter()).most_common(10),
                    st.get("auto_coarse", Counter()).most_common(10),
                    st.get("host", Counter()).most_common(10),
                )
                if st.get("native_miss"):
                    logger.info("[sgl_npu_mega][dsv41] native_miss=%s", st["native_miss"])
                if st.get("host_sample"):
                    logger.info("[sgl_npu_mega][dsv41] host_sample=%s", st["host_sample"])
        except Exception as exc:  # noqa: BLE001
            fatal_error = exc
            logger.warning(
                "[sgl_npu_mega][dsv41] Capture failed role=%s shape=%s rank=%d: %s",
                role, shape_key, rank, exc, exc_info=True,
            )

        admitted = all_admit(fatal_error is None and unit is not None)
        if admitted:
            with publish_session(
                backend, shape_key, unit, self._owned_keys, unit.close, all_admit
            ):
                if unit.runtime is not None:
                    run_static_tuning(
                        shape_key, unit.runtime, enabled=False,
                        post_warmup_hook=post_warmup_hook, tag=f"DSV41-{role}",
                    )
        elif unit is not None:
            unit.close()

    def can_run(self, backend, forward_batch, shape_key):
        if self._draft and os.environ.get("MK_TPOT41_DEBUG_DRAFT", "0") == "1":
            return False
        return backend.can_run_native(forward_batch, shape_key)

    def replay(self, backend, shape_key, static_forward_batch, **kwargs):
        if self._use_tpot41:
            if not self._torch_profile and not self._profile_replay:
                if not self._fast_hit_logged:
                    self._fast_hit_logged = True
                    self._npu_binding.hit(self._hit_key, shape=shape_key)
                graphs = getattr(backend, "_graphs", None)
                if graphs is not None:
                    g = graphs.get(shape_key)
                    if g is not None:
                        g.replay()
                        return backend._outputs[shape_key]
            self._npu_binding.hit(self._hit_key, shape=shape_key)
            tprof_stop = False
            rank = dist.get_rank() if dist.is_initialized() else 0
            cur_bs = int(getattr(static_forward_batch, "batch_size", 0))
            tprof_bs = int(os.environ.get("MK_TPOT41_TORCH_PROFILE_BS", "8"))
            if self._torch_profile and not self._draft and (tprof_bs <= 0 or cur_bs == tprof_bs):
                pcnt = getattr(self, "_tpot41_tprof_cnt", 0) + 1
                self._tpot41_tprof_cnt = pcnt
                if pcnt == 30:
                    torch.npu.synchronize()
                    if dist.is_initialized():
                        dist.barrier()
                    if rank == 0:
                        try:
                            import torch_npu

                            prof_dir = os.environ.get("MK_TPOT41_PROF_DIR", "/tmp/tpot41_prof")
                            exp_cfg = torch_npu.profiler._ExperimentalConfig(
                                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                                export_type=[torch_npu.profiler.ExportType.Text],
                            )
                            prof = torch_npu.profiler.profile(
                                activities=[
                                    torch_npu.profiler.ProfilerActivity.CPU,
                                    torch_npu.profiler.ProfilerActivity.NPU,
                                ],
                                experimental_config=exp_cfg,
                                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(prof_dir),
                            )
                            prof.start()
                            self._tpot41_tprof = prof
                        except Exception as exc:  # noqa: BLE001
                            print(f"[sgl_npu_mega][tpot41] profiler start failed: {exc}", flush=True)
                    if dist.is_initialized():
                        dist.barrier()
                elif pcnt == 34:
                    tprof_stop = True

            if self._profile_replay:
                cnts = getattr(self, "_tpot41_prof_cnts", None)
                if cnts is None:
                    cnts = {}
                    self._tpot41_prof_cnts = cnts
                cnt = cnts.get(shape_key, 0) + 1
                cnts[shape_key] = cnt
                if 15 <= cnt <= 35:
                    if rank == 0:
                        evs_map = getattr(self, "_tpot41_prof_evs_map", None)
                        if evs_map is None:
                            evs_map = {}
                            self._tpot41_prof_evs_map = evs_map
                        evs = evs_map.setdefault(shape_key, [])
                        e0 = torch.npu.Event(enable_timing=True)
                        e1 = torch.npu.Event(enable_timing=True)
                        e0.record()
                        out = backend.replay_native(shape_key, static_forward_batch, **kwargs)
                        e1.record()
                        evs.append((e0, e1))
                    else:
                        out = backend.replay_native(shape_key, static_forward_batch, **kwargs)
                    if cnt == 35:
                        torch.npu.synchronize()
                        if dist.is_initialized():
                            dist.barrier()
                        if rank == 0:
                            ms = [a.elapsed_time(b) for a, b in evs]
                            role = "draft" if self._draft else "target"
                            bs_sz = getattr(shape_key, "size", shape_key)
                            print(
                                f"[sgl_npu_mega][tpot41][prof] role={role} bs={bs_sz} n={len(ms)} "
                                f"avg={sum(ms)/len(ms):.3f}ms min={min(ms):.3f}ms max={max(ms):.3f}ms",
                                flush=True,
                            )
                            evs.clear()
                        if dist.is_initialized():
                            dist.barrier()
                    if tprof_stop:
                        torch.npu.synchronize()
                        if dist.is_initialized():
                            dist.barrier()
                        if rank == 0 and getattr(self, "_tpot41_tprof", None) is not None:
                            try:
                                self._tpot41_tprof.stop()
                                self._tpot41_tprof = None
                                print("[sgl_npu_mega][tpot41] Saved torch_npu profiler trace!", flush=True)
                            except Exception as exc:  # noqa: BLE001
                                print(f"[sgl_npu_mega][tpot41] profiler stop failed: {exc}", flush=True)
                        if dist.is_initialized():
                            dist.barrier()
                    return out
            out = backend.replay_native(shape_key, static_forward_batch, **kwargs)
            if tprof_stop:
                torch.npu.synchronize()
                if dist.is_initialized():
                    dist.barrier()
                if rank == 0 and getattr(self, "_tpot41_tprof", None) is not None:
                    try:
                        self._tpot41_tprof.stop()
                        self._tpot41_tprof = None
                        print("[sgl_npu_mega][tpot41] Saved torch_npu profiler trace!", flush=True)
                    except Exception as exc:  # noqa: BLE001
                        print(f"[sgl_npu_mega][tpot41] profiler stop failed: {exc}", flush=True)
                if dist.is_initialized():
                    dist.barrier()
            return out
        unit = backend._sessions.get(shape_key)
        if unit is None:
            self._npu_binding.hit("host_fallback", shape=shape_key)
            return backend.replay_native(shape_key, static_forward_batch, **kwargs)
        self._npu_binding.hit("dsv41_mk_replay", shape=shape_key)
        return unit.replay()

    def cleanup(self, backend):
        self.close_sessions(
            backend, backend._sessions, lambda u: u.close(), owned_keys=self._owned_keys
        )
