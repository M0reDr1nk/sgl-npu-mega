# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# BladeRT is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Share the A5 SDK communication domains across Blade graph sessions."""

from __future__ import annotations

import ctypes
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from bladert.graph.compile.cache_paths import CACHE_ROOT

import logging
from pathlib import Path
import sys
from threading import RLock
from typing import NamedTuple
import weakref

import torch
import torch.distributed as dist
import torch_npu

from ..native.toolkit import _vector_core_count
from .build import build_p2p_twoshot, build_sdk_hccl
from bladert.graph.compile.native_resources import child_vector_resources
from bladert.graph.compile.tiled_arguments import tensor_layout
from bladert.graph.ops.tiled import _toolkit

logger = logging.getLogger(__name__)
_LOCK = RLock()
_FAILED_SERVICES = []


# Config values and the SDK query enum are different namespaces.
_AIV_EXPANSION = 3
_CCU_SCHED_EXPANSION = 6
_AIV_QUERY_MODE = 1
_AIV_REDUCTIONS = {
    b'AivAllReduceSoleMeshOneShot': 'oneshot',
    b'AivAllReduceSoleMeshTwoShot': 'twoshot',
}
_MIB = 1024 * 1024
_MAX_TRANSFER_BYTES = 256 * _MIB
_CCU_BUFFER_TIERS_MIB = (32, 64, 128, 200, 256)
# Each ping-pong slot spans 2 MiB and flags stride 64 cores. Check per-core UB separately.
_P2P_MAX_BYTES = 1280 * 1024
_P2P_MAX_UB_BYTES = 248 * 1024
_P2P_BUFFER_BYTES = 6 * _MIB
_P2P_MAX_BLOCKS = 64
# Disjoint P2P Direct-Push TwoShot channel: 9 MiB symmetric buffer with static 32 KiB/core slots
# supporting up to min(2 MiB, blocks * 32 KiB) BF16 payloads across up to 64 active AIV cores and 8 ranks.
_P2P_TWOSHOT_MAX_CORE_BYTES = 32 * 1024
_P2P_TWOSHOT_MAX_BYTES = 2 * _MIB
_P2P_TWOSHOT_BUFFER_BYTES = 9 * _MIB
_P2P_TWOSHOT_MAX_BLOCKS = 64
_PROVIDERS = weakref.WeakKeyDictionary()
_GRAPH_OWNER = ContextVar("collective_graph_owner", default=None)
_REUSE_ONLY = ContextVar('native_collectives_reuse_only', default=False)
_P2P_FIXED_LANES = ContextVar('native_p2p_fixed_lanes', default=False)
_P2P_MAX_BYTES_OVERRIDE = ContextVar('native_p2p_max_bytes', default=None)
_P2P_TWOSHOT_MAX_BYTES_OVERRIDE = ContextVar('native_p2p_twoshot_max_bytes', default=0)


class P2PGraphOwner:
    """Track shared providers once per backend, across all captured buckets."""

    def __init__(self, cpu_group=None):
        self.cpu_group = cpu_group
        self.providers = {}
        self._released = False

    @contextmanager
    def capture(self):
        self._released = False
        token = _GRAPH_OWNER.set(self)
        try:
            yield
        finally:
            _GRAPH_OWNER.reset(token)

    def release(self, *, local_ready=True):
        """Agree on teardown before entering any provider-specific collective."""
        with _LOCK:
            if self._released:
                return
            if self.cpu_group is not None and dist.is_initialized():
                status = (local_ready, len(self.providers))
                peers = [None] * dist.get_world_size(self.cpu_group)
                dist.all_gather_object(peers, status, group=self.cpu_group)
                if local_ready and any(peer != status for peer in peers):
                    raise RuntimeError("A TP rank has pending graph teardown, retaining P2P channels")
            if not local_ready:
                return
            for provider in tuple(self.providers):
                provider.release_graph_owner(self)
                del self.providers[provider]
            self._released = True


def current_p2p_policy():
    """Return the active context's P2P OneShot/TwoShot policy snapshot for TP preflight agreement."""
    return (
        _P2P_MAX_BYTES_OVERRIDE.get(),
        _P2P_TWOSHOT_MAX_BYTES_OVERRIDE.get(),
        _P2P_FIXED_LANES.get(),
    )


@contextmanager
def override_p2p_max_bytes(max_bytes, *, p2p_twoshot_max_bytes=0):
    """Temporarily override BF16 P2P OneShot and optional TwoShot payload ceilings."""
    token = _P2P_MAX_BYTES_OVERRIDE.set(max_bytes)
    ts_token = _P2P_TWOSHOT_MAX_BYTES_OVERRIDE.set(int(p2p_twoshot_max_bytes))
    try:
        yield
    finally:
        _P2P_TWOSHOT_MAX_BYTES_OVERRIDE.reset(ts_token)
        _P2P_MAX_BYTES_OVERRIDE.reset(token)


@contextmanager
def use_prepared_collectives(*, p2p_fixed_lanes=False, p2p_max_bytes=None, p2p_twoshot_max_bytes=None):
    """Disallow communicator initialization inside a rank-local capture."""
    fixed = _P2P_FIXED_LANES.set(p2p_fixed_lanes)
    limit = _P2P_MAX_BYTES_OVERRIDE.set(p2p_max_bytes) if p2p_max_bytes is not None else None
    ts_limit = _P2P_TWOSHOT_MAX_BYTES_OVERRIDE.set(int(p2p_twoshot_max_bytes)) if p2p_twoshot_max_bytes is not None else None
    token = _REUSE_ONLY.set(True)
    try:
        yield
    finally:
        _REUSE_ONLY.reset(token)
        if ts_limit is not None:
            _P2P_TWOSHOT_MAX_BYTES_OVERRIDE.reset(ts_limit)
        if limit is not None:
            _P2P_MAX_BYTES_OVERRIDE.reset(limit)
        _P2P_FIXED_LANES.reset(fixed)


def _select_ccu_buffer_mib(transfer_bytes: int) -> int:
    for tier_mib in _CCU_BUFFER_TIERS_MIB:
        if transfer_bytes <= tier_mib * _MIB:
            return tier_mib
    raise NotImplementedError('Unsupported tensor for SDK AllGather')


class CollectiveKernel(NamedTuple):
    """Compiled SDK collective kernel descriptor ready for Blade OpNode capture."""

    entry: str
    artifact: Path
    blocks: int
    resources: object
    domain: object
    inputs: list
    input_names: list[str]
    outputs: list[tuple[str, tuple[int, ...], torch.dtype]]
    workspace: tuple[int, ...] = ()
    sync_all: bool = False
    service: object = None
    fixed_vector_lanes: bool = False


class _ServiceOwner:
    def __init__(self, library, group, comm, tiling, device):
        self.library, self.group, self.device = library, group, device
        self.state = ctypes.c_void_p()
        result = library.mk_sdk_service_create(comm, tiling, len(tiling), ctypes.byref(self.state))
        if result:
            raise RuntimeError(f'SDK communication service creation failed: {result}')

    @property
    def callbacks(self):
        functions = (self.library.mk_sdk_service_begin, self.library.mk_sdk_service_end,
                     self.library.mk_sdk_service_fail)
        return (self.state.value, *(ctypes.cast(fn, ctypes.c_void_p).value for fn in functions))

    def __del__(self):
        if sys.is_finalizing():
            return
        state = getattr(self, 'state', None)
        if state and state.value:
            self.state = ctypes.c_void_p()
            try:
                with torch.npu.device(self.device):
                    result = self.library.mk_sdk_service_destroy(state)
                    if result:
                        _FAILED_SERVICES.append(self)
                        logger.error('SDK service retained after failed close (%s); worker must exit', result)
            except Exception:
                _FAILED_SERVICES.append(self)
                logger.exception('Releasing SDK communication service')


class _Domain:
    def __init__(self, library, artifact, group, dtype, device, buffer_mib=32):
        self.group, self.dtype, self.device, self.buffer_mib = group, dtype, device, buffer_mib
        backend = group._get_backend(torch.device('npu', device))
        comm = backend.get_hccl_comm(device)
        tiling = ctypes.create_string_buffer(library.mk_sdk_hccl_tiling_bytes())
        context, stage = ctypes.c_void_p(), ctypes.c_int()
        stream = torch_npu._C._npu_getCurrentRawStream(device)
        result = library.mk_sdk_hccl_prepare_tiling(comm, stream, dtype == torch.bfloat16,
            tiling, len(tiling), ctypes.byref(context), ctypes.byref(stage))
        if result or not context.value:
            raise RuntimeError(f'SDK communication context failed: stage={stage.value}, error={result}')
        self.owner = _ServiceOwner(library, group, comm, tiling, device)
        self.context = torch.tensor([context.value], dtype=torch.int64, device=f'npu:{device}')
        self.tiling = torch.tensor(list(tiling.raw), dtype=torch.uint8, device=self.context.device)
        self.identity = context.value
        name = str(dtype).removeprefix('torch.')
        entry = f'mk_sdk_allgather_{name}'
        self.artifact = artifact
        self.entry = entry
        self.facts = child_vector_resources(artifact, entry, 0)
        self.counts = {}


def _library(path):
    library = ctypes.CDLL(str(path))
    library.mk_sdk_hccl_tiling_bytes.restype = ctypes.c_size_t
    library.mk_sdk_hccl_query_mode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    library.mk_sdk_hccl_prepare_tiling.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int)]
    library.mk_sdk_service_create.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                            ctypes.POINTER(ctypes.c_void_p)]
    library.mk_sdk_service_destroy.argtypes = [ctypes.c_void_p]
    library.mk_sdk_service_destroy.restype = ctypes.c_int
    library.mk_sdk_prepare_allreduce.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_bool,
        ctypes.c_uint32, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64)]
    library.aclrtMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    library.aclrtFree.argtypes = [ctypes.c_void_p]
    library.mk_p2p_get_bare_tgid.argtypes = [ctypes.POINTER(ctypes.c_int32)]
    library.mk_p2p_malloc.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p)]
    library.mk_p2p_free.argtypes = [ctypes.c_void_p]
    library.mk_p2p_memset.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32]
    library.mk_p2p_export.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_char_p, ctypes.c_uint64]
    library.mk_p2p_set_import_pids.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint64]
    library.mk_p2p_enable_peer.argtypes = [ctypes.c_int32]
    library.mk_p2p_import.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    library.mk_p2p_close.argtypes = [ctypes.c_char_p]
    for phase in ('begin', 'end', 'fail'):
        getattr(library, 'mk_sdk_service_' + phase).argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    return library


def _control_group(group):
    """Reuse the host TP control plane only for exactly the same rank order."""
    if group is not dist.group.WORLD:
        return group
    try:
        from sglang.srt.runtime_context import get_parallel
        cpu = get_parallel().tp_group.cpu_group
    except (ImportError, AttributeError, RuntimeError):
        return group
    if (cpu is not None and dist.get_backend(cpu) == "gloo"
            and dist.get_process_group_ranks(cpu) == dist.get_process_group_ranks(group)):
        return cpu
    return group


class NativeCollectives:
    """Share SDK domains per ProcessGroup; graphs and compilers retain their owners."""
    def __init__(self, reference_group, *, agree=None):
        # A peer can fail to load the SDK before entering the first device collective.
        try:
            self._reference_group = weakref.ref(reference_group)
            self.world = dist.get_world_size(reference_group)
            self.device = torch.npu.current_device()
            self._root = build_sdk_hccl(CACHE_ROOT, _toolkit())
            self._library = _library(self._root / 'host.so')
        except Exception:
            if agree is not None:
                agree("failed")
            raise
        if agree is not None and not agree("new"):
            raise NotImplementedError("TP ranks disagree on collective initialization")
        # P2P exchanges only host metadata. Warming WORLD or querying its
        # communicator here would allocate an otherwise unused HCCL domain.
        # The AIV and CCU paths initialize their own expansion-specific groups.
        self.aiv_allreduce = None
        logger.info('MK SDK collectives: ranks=%d, artifacts=%s', self.world, self._root)
        self.domains = {}
        self._aiv_group = None
        self._aiv_parameters = {}
        self._p2p_state = None  # False when unavailable, or dict once initialized
        self._p2p_metas = {}
        self._p2p_domain = object()
        self._p2p_twoshot_state = None  # Physically disjoint TwoShot channel
        self._p2p_twoshot_metas = {}
        self._p2p_twoshot_domain = object()
        self._leaked_p2p_channels = []
        self._graph_owners = set()

    @property
    def reference_group(self):
        return self._reference_group()

    def _new_group(self, reference_group, expansion, buffer_size):
        options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
        options.hccl_config = {'hccl_op_expansion_mode': expansion, 'hccl_buffer_size': buffer_size}
        group = dist.new_group(ranks=dist.get_process_group_ranks(reference_group),
                               backend='hccl', pg_options=options, use_local_synchronization=True)
        try:
            warmup = torch.zeros(1, dtype=torch.float32, device=f'npu:{self.device}')
            dist.all_reduce(warmup, group=group)
            torch.npu.synchronize()
        except Exception:
            dist.destroy_process_group(group)
            raise
        return group

    def _find_domain(self, dtype, transfer_bytes):
        for (dom_dtype, dom_mib), domain in sorted(self.domains.items(), key=lambda kv: kv[0][1]):
            if dom_dtype == dtype and transfer_bytes <= dom_mib * _MIB:
                return domain
        return None

    def _domain(self, dtype, reference_group, transfer_bytes, buffer_mib=None):
        with _LOCK:
            existing = self._find_domain(dtype, transfer_bytes)
            if existing is not None:
                return existing
            if _REUSE_ONLY.get():
                raise NotImplementedError('A5 AllGather communication domain was not prepared')
            selected_mib = buffer_mib if buffer_mib is not None else _select_ccu_buffer_mib(transfer_bytes)
            group = self._new_group(reference_group, _CCU_SCHED_EXPANSION, selected_mib)
            try:
                name = str(dtype).removeprefix('torch.')
                domain = _Domain(
                    self._library, self._root / f'{name}.bin', group, dtype, self.device,
                    buffer_mib=selected_mib,
                )
            except Exception:
                dist.destroy_process_group(group)
                raise
            self.domains[(dtype, selected_mib)] = domain
            return domain

    def _agree_domain_tier(self, group, dtype, eligible, transfer_bytes, device) -> int:
        local_tier = 0
        if eligible and transfer_bytes <= _MAX_TRANSFER_BYTES:
            local_tier = _select_ccu_buffer_mib(transfer_bytes)
        ref_fn = getattr(self, "_reference_group", None)
        is_ref = ref_fn is None or group is ref_fn()
        if (self._find_domain(dtype, transfer_bytes) is None and not _REUSE_ONLY.get() and is_ref
                and dist.is_initialized() and isinstance(group, dist.ProcessGroup)):
            state = torch.tensor(
                [1 if local_tier > 0 else 0, -local_tier],
                dtype=torch.int64,
                device=device,
            )
            dist.all_reduce(state, op=dist.ReduceOp.MIN, group=group)
            if int(state[0].item()) <= 0:
                raise NotImplementedError('Unsupported tensor for SDK AllGather')
            return -int(state[1].item())
        if local_tier <= 0:
            raise NotImplementedError('Unsupported tensor for SDK AllGather')
        return local_tier

    @classmethod
    def supports_group(cls, group):
        if (not torch.npu.get_device_name().startswith('Ascend950')
                or dist.get_world_size(group) not in (2, 4, 8)):
            return False
        backend = group._get_backend(torch.device('npu', torch.npu.current_device()))
        return (type(backend) is torch_npu._C._distributed_c10d.ProcessGroupHCCL
                and hasattr(backend, 'get_hccl_comm'))

    @classmethod
    def create(cls, group, *, agree=None):
        """Optionally coordinate local SDK readiness before the first HCCL warmup."""
        if _REUSE_ONLY.get():
            with _LOCK:
                return _PROVIDERS.get(group, {}).get(torch.npu.current_device())
        if not cls.supports_group(group):
            if agree is not None:
                agree("unsupported")
            return None
        with _LOCK:
            # CCU contexts belong to the process group and survive graph eviction.
            providers = _PROVIDERS.setdefault(group, {})
            device = torch.npu.current_device()
            if device not in providers:
                providers[device] = cls(group) if agree is None else cls(group, agree=agree)
            elif agree is not None:
                # A cached domain skips TP setup. All ranks must skip the same collectives.
                cached = providers[device]
                if not agree(("cached", cached._aiv_group is not None, sorted(map(str, cached.domains)),
                              type(cached._p2p_state).__name__, type(cached._p2p_twoshot_state).__name__)):
                    return None
            return providers[device]

    def _eligible(self, tensor, group):
        return (group is self.reference_group and type(tensor) is torch.Tensor
                and not torch.is_grad_enabled() and not tensor.requires_grad
                and not tensor.is_conj() and not tensor.is_neg()
                and tensor.device.type == 'npu' and tensor.device.index == self.device
                and tensor.dtype in (torch.bfloat16, torch.float32) and tensor.is_contiguous() and tensor.numel() > 0
                and tensor.numel() * tensor.element_size() <= _MAX_TRANSFER_BYTES
                and tensor_layout(tensor) == 'ND')

    def _cleanup_p2p(self, local_ptr=None, imported_keys=()) -> None:
        lib = getattr(self, '_library', None)
        if lib is None:
            return
        npu_mod = getattr(torch, 'npu', None)
        is_init = getattr(npu_mod, 'is_initialized', None)
        ctx = (
            npu_mod.device(self.device)
            if npu_mod is not None and callable(is_init) and is_init()
            else nullcontext()
        )
        with ctx:
            for key in imported_keys:
                try:
                    lib.mk_p2p_close(key)
                except Exception:
                    pass
            if local_ptr is not None and getattr(local_ptr, 'value', None):
                try:
                    lib.mk_p2p_free(local_ptr)
                except Exception:
                    pass

    def close(self) -> None:
        # Destructors cannot issue TP collectives. Managed graphs release both channels earlier.
        for attr, metas in (('_p2p_state', '_p2p_metas'), ('_p2p_twoshot_state', '_p2p_twoshot_metas')):
            state = getattr(self, attr, None)
            if isinstance(state, dict):
                setattr(self, attr, False)
                getattr(self, metas, {}).clear()
                self._cleanup_p2p(state.get('local_ptr'), state.get('imported_keys', ()))

    def __del__(self) -> None:
        if sys.is_finalizing():
            return
        try:
            self.close()
        except Exception:
            pass

    def _resolve_twoshot_artifact(self):
        return build_p2p_twoshot(CACHE_ROOT, _toolkit())

    def _record_leaked_p2p(self, state_attr, state):
        leaked = getattr(self, '_leaked_p2p_channels', None)
        if leaked is None:
            leaked = []
            self._leaked_p2p_channels = leaked
        leaked.append((state_attr, state))
        logger.error('[sgl_npu_mega] Retaining P2P channel %s after incomplete release', state_attr)

    def _close_p2p_imports(self, state):
        remaining = []
        for key in state.get('imported_keys') or ():
            try:
                rc = self._library.mk_p2p_close(key)
                if rc == 0:
                    continue
                logger.error('[sgl_npu_mega] mk_p2p_close failed (rc=%s)', rc)
            except Exception:
                logger.exception('[sgl_npu_mega] mk_p2p_close raised')
            remaining.append(key)
        state['imported_keys'] = remaining
        return not remaining

    def _free_p2p_export(self, state):
        ptr = state.get('local_ptr')
        if not getattr(ptr, 'value', None):
            return True
        try:
            rc = self._library.mk_p2p_free(ptr)
        except Exception:
            logger.exception('[sgl_npu_mega] mk_p2p_free raised')
            return False
        if rc != 0:
            logger.error('[sgl_npu_mega] mk_p2p_free failed (rc=%s)', rc)
            return False
        state['local_ptr'] = ctypes.c_void_p()
        return True

    def _release_p2p_channel(self, state, group=None):
        """Close imported peer mappings, coordinate TP agreement, and free exported memory only if all ranks closed."""
        if not isinstance(state, dict):
            return True
        sync_group = group if group is not None else self.reference_group
        with torch._C._DisableTorchDispatch(), torch.npu.device(self.device):
            close_ok = self._close_p2p_imports(state)
            if sync_group is not None and dist.is_initialized():
                sync_group = _control_group(sync_group)
                close_oks = [None] * self.world
                dist.all_gather_object(close_oks, close_ok, group=sync_group)
                all_closed = all(close_oks)
                free_ok = all_closed and self._free_p2p_export(state)
                if not all_closed:
                    logger.error('[sgl_npu_mega] Skipping mk_p2p_free after TP close failure')
                free_oks = [None] * self.world
                dist.all_gather_object(free_oks, free_ok, group=sync_group)
                return all_closed and all(free_oks)
            if getattr(state.get('local_ptr'), 'value', None):
                logger.warning('[sgl_npu_mega] Skipping mk_p2p_free without active TP coordination')
                return False
        return close_ok

    def _retain_graph_owner(self):
        # A kernel requested outside a managed capture has no known stop point.
        owner = _GRAPH_OWNER.get()
        self._graph_owners.add(owner)
        if owner is not None:
            owner.providers[self] = None

    def release_graph_owner(self, owner):
        """Agree on quiescence and channel order before unmapping any peer."""
        with _LOCK:
            group = self.reference_group
            if group is None or not dist.is_initialized():
                self._graph_owners.discard(owner)
                return
            group = _control_group(group)
            quiescent = not self._graph_owners.difference((owner,))
            error = None
            if quiescent:
                try:
                    with torch.npu.device(self.device):
                        torch.npu.synchronize()
                except Exception as exc:
                    # Still enter the peer vote. Keep the owner registered for retry.
                    error, quiescent = exc, None
            status = (
                quiescent,
                isinstance(self._p2p_state, dict),
                isinstance(self._p2p_twoshot_state, dict),
            )
            peers = [None] * self.world
            dist.all_gather_object(peers, status, group=group)
            if any(peer[0] is None for peer in peers):
                raise RuntimeError("A TP rank failed to synchronize, retaining P2P channels") from error
            self._graph_owners.discard(owner)
            if quiescent and all(peer == status for peer in peers):
                self.close_p2p_channels(group)

    def close_p2p_channels(self, group=None):
        """Idempotently release OneShot and TwoShot P2P symmetric memory after replays finish."""
        with _LOCK:
            for attr, meta_attr in (('_p2p_state', '_p2p_metas'), ('_p2p_twoshot_state', '_p2p_twoshot_metas')):
                state = getattr(self, attr, None)
                if isinstance(state, dict):
                    # Detach and disable before releasing so partial failures can never reuse stale pointers.
                    setattr(self, attr, False)
                    getattr(self, meta_attr, {}).clear()
                    released = False
                    try:
                        released = self._release_p2p_channel(state, group=group)
                    except Exception:
                        logger.exception('[sgl_npu_mega] Unexpected P2P release failure for %s', attr)
                    finally:
                        if released:
                            setattr(self, attr, None)
                        else:
                            self._record_leaked_p2p(attr, state)

    def _init_p2p_channel(self, group, *, state_attr, artifact_resolver, entry, buffer_bytes, label):
        current = getattr(self, state_attr, False)
        if current is False:
            return None
        if current is not None:
            return current
        if _REUSE_ONLY.get():
            return None
        lib = self._library
        group = _control_group(group)
        rank = dist.get_rank(group)
        local_ptr = ctypes.c_void_p()
        imported_keys = []
        metadata = None
        artifact = None

        # Phase 1: complete all local checks, resource parsing, allocation and IPC export before collective exchange.
        local_ok = False
        my_key = b''
        bare = ctypes.c_int32()
        try:
            artifact = artifact_resolver()
            if artifact is None or not artifact.is_file() or not hasattr(lib, 'mk_p2p_malloc'):
                raise RuntimeError('P2P binary or IPC symbols unavailable')
            metadata = child_vector_resources(artifact, entry, 0)
            with torch._C._DisableTorchDispatch(), torch.npu.device(self.device):
                if lib.mk_p2p_malloc(buffer_bytes, ctypes.byref(local_ptr)) != 0:
                    raise RuntimeError('mk_p2p_malloc failed')
                if lib.mk_p2p_memset(local_ptr, buffer_bytes, 0) != 0:
                    raise RuntimeError('mk_p2p_memset failed')
                key_buf = ctypes.create_string_buffer(65)
                if lib.mk_p2p_export(local_ptr, buffer_bytes, key_buf, 65) != 0:
                    raise RuntimeError('mk_p2p_export failed')
                if lib.mk_p2p_get_bare_tgid(ctypes.byref(bare)) != 0:
                    raise RuntimeError('mk_p2p_get_bare_tgid failed')
                my_key = key_buf.value
            local_ok = True
        except Exception as exc:
            logger.info('[sgl_npu_mega] MK %s phase-1 local init failed on rank=%d: %s', label, rank, exc)

        def _exchange(local):
            peers = [None] * self.world
            try:
                dist.all_gather_object(peers, local, group=group)
            except Exception as exc:
                logger.info('MK %s setup exchange failed, falling back to SDK: %s', label, exc)
                return None
            return peers

        def _coordinated_abort(sync_before_free: bool, *, exchange_failed=False):
            state = {'imported_keys': imported_keys, 'local_ptr': local_ptr}
            try:
                with torch._C._DisableTorchDispatch(), torch.npu.device(self.device):
                    can_free = self._close_p2p_imports(state)
                    if sync_before_free:
                        # A broken control group cannot confirm that peers unmapped our export.
                        close_oks = None if exchange_failed else _exchange(can_free)
                        can_free = close_oks is not None and all(close_oks)
                    if can_free:
                        self._free_p2p_export(state)
                    elif local_ptr.value:
                        logger.error('[sgl_npu_mega] Skipping mk_p2p_free during abort after TP close failure')
            finally:
                setattr(self, state_attr, False)
                if state['imported_keys'] or state['local_ptr'].value:
                    self._record_leaked_p2p(state_attr, state)
            return None

        # Phase 1 agreement: exchange export descriptors only if every rank succeeded locally.
        all_info = _exchange((local_ok, bare.value, int(self.device), my_key))
        if all_info is None or not all(item is not None and item[0] for item in all_info):
            logger.info('[sgl_npu_mega] MK %s unavailable on at least one rank; all ranks falling back to SDK', label)
            return _coordinated_abort(sync_before_free=False)

        # Phase 2: authorize peer PIDs and verify all ranks succeeded before any peer imports.
        pid_ok = False
        try:
            with torch._C._DisableTorchDispatch(), torch.npu.device(self.device):
                all_pids = (ctypes.c_int32 * self.world)(*[p for _, p, _, _ in all_info])
                if lib.mk_p2p_set_import_pids(my_key, all_pids, self.world) != 0:
                    raise RuntimeError('mk_p2p_set_import_pids failed')
            pid_ok = True
        except Exception as exc:
            logger.info('[sgl_npu_mega] MK %s phase-2 pid setup failed on rank=%d: %s', label, rank, exc)
        pid_oks = _exchange(pid_ok)
        if pid_oks is None or not all(pid_oks):
            logger.info('[sgl_npu_mega] MK %s phase-2 failed across TP; all ranks falling back to SDK', label)
            return _coordinated_abort(sync_before_free=False)

        # Phase 3: enable peer access and import all remote keys; abort coordinates close -> barrier -> free.
        import_ok = False
        peer_ptrs = []
        try:
            with torch._C._DisableTorchDispatch(), torch.npu.device(self.device):
                for r in range(self.world):
                    if r == rank:
                        peer_ptrs.append(local_ptr.value)
                    else:
                        _, _, peer_dev, peer_key = all_info[r]
                        rc_peer = lib.mk_p2p_enable_peer(peer_dev)
                        if rc_peer != 0:
                            logger.debug('[sgl_npu_mega] mk_p2p_enable_peer(dev=%d) returned %d (may already be enabled)', peer_dev, rc_peer)
                        ptr = ctypes.c_void_p()
                        if lib.mk_p2p_import(peer_key, ctypes.byref(ptr)) != 0:
                            raise RuntimeError(f'mk_p2p_import failed for peer {r} (enable_peer_rc={rc_peer})')
                        imported_keys.append(peer_key)
                        peer_ptrs.append(ptr.value)
            import_ok = True
        except Exception as exc:
            logger.info('[sgl_npu_mega] MK %s phase-3 peer import failed on rank=%d: %s', label, rank, exc)
        import_oks = _exchange(import_ok)
        if import_oks is None or not all(import_oks):
            logger.info('[sgl_npu_mega] MK %s phase-3 failed across TP; coordinating rollback to SDK', label)
            return _coordinated_abort(sync_before_free=True, exchange_failed=import_oks is None)

        # Phase 4: fallible steps are complete across all ranks; publish state atomically.
        state = {
            'rank': rank,
            'local_ptr': local_ptr,
            'peer_ptrs': peer_ptrs,
            'imported_keys': imported_keys,
            'artifact': artifact,
            'entry': entry,
            'resources': metadata,
        }
        setattr(self, state_attr, state)
        logger.info('[sgl_npu_mega] MK %s enabled: ranks=%d, rank=%d', label, self.world, rank)
        return state

    def _ensure_p2p(self, group):
        return self._init_p2p_channel(
            group,
            state_attr='_p2p_state',
            artifact_resolver=lambda: self._root / 'p2p_allreduce_bfloat16.bin',
            entry='mk_p2p_allreduce_bfloat16',
            buffer_bytes=_P2P_BUFFER_BYTES,
            label='P2P AllReduce',
        )

    def _ensure_p2p_twoshot(self, group):
        return self._init_p2p_channel(
            group,
            state_attr='_p2p_twoshot_state',
            artifact_resolver=self._resolve_twoshot_artifact,
            entry='mk_p2p_allreduce_push_twoshot_bfloat16',
            buffer_bytes=_P2P_TWOSHOT_BUFFER_BYTES,
            label='P2P Direct-Push TwoShot AllReduce',
        )

    def _p2p_kernel(self, state, metas, domain, source, blocks, *, fixed_vector_lanes):
        self._retain_graph_owner()
        meta_key = (source.numel(), blocks, source.device)
        meta = metas.get(meta_key)
        if meta is None:
            padded_peers = [*state['peer_ptrs'], *([0] * (8 - self.world))]
            meta = torch.tensor(
                [*padded_peers, state['rank'], source.numel(), blocks, self.world, 0, 0, 0, 0],
                dtype=torch.int64, device=source.device,
            )
            metas[meta_key] = meta
        return CollectiveKernel(
            entry=state['entry'], artifact=state['artifact'], blocks=blocks,
            resources=state['resources'], domain=domain,
            inputs=[meta, source], input_names=['meta', 'source'],
            outputs=[('sum', source.shape, source.dtype)], sync_all=False,
            fixed_vector_lanes=fixed_vector_lanes,
        )

    def _p2p_oneshot_ub_fits(self, numel, blocks):
        # Mirror p2p_allreduce.cpp.in: flags, eight poll slots, BF16 peers and two FP32 chunks.
        total_vec = numel // 16
        # All launched cores must advance their ping-pong epochs together.
        if blocks <= 0 or total_vec < blocks:
            return False
        max_chunk = ((total_vec + blocks - 1) // blocks) * 16
        ub_bytes = 64 + 8 * 64 + (2 * self.world + 8) * max_chunk
        return ub_bytes <= _P2P_MAX_UB_BYTES

    def prepare_all_reduce(self, source, group):
        if not self._eligible(source, group):
            raise NotImplementedError('A5 static AllReduce requires a supported tensor and HCCL AIV policy')
        blocks = _vector_core_count(self.device)
        payload_bytes = source.numel() * source.element_size()
        p2p_limit = _P2P_MAX_BYTES_OVERRIDE.get()
        p2p_blocks = min(blocks, _P2P_MAX_BLOCKS) if p2p_limit is None else blocks
        effective_p2p_max = _P2P_MAX_BYTES if p2p_limit is None else min(_P2P_MAX_BYTES, int(p2p_limit))
        if (source.dtype == torch.bfloat16 and source.numel() % 16 == 0
                and payload_bytes <= effective_p2p_max
                and p2p_blocks <= _P2P_MAX_BLOCKS
                and self._p2p_oneshot_ub_fits(source.numel(), p2p_blocks)):
            with _LOCK:
                p2p = self._ensure_p2p(group)
                if p2p is not None:
                    return self._p2p_kernel(
                        p2p, self._p2p_metas, self._p2p_domain, source, p2p_blocks,
                        fixed_vector_lanes=_P2P_FIXED_LANES.get(),
                    )
        twoshot_limit = _P2P_TWOSHOT_MAX_BYTES_OVERRIDE.get()
        effective_twoshot_max = (
            min(int(twoshot_limit), _P2P_TWOSHOT_MAX_BYTES, blocks * _P2P_TWOSHOT_MAX_CORE_BYTES)
            if twoshot_limit > 0 else 0
        )
        rank_stride = _P2P_TWOSHOT_MAX_CORE_BYTES // self.world if self.world > 0 else 0
        if (effective_twoshot_max > 0
                and source.dtype == torch.bfloat16
                and 2 <= self.world <= 8
                and 0 < blocks <= _P2P_TWOSHOT_MAX_BLOCKS
                and payload_bytes > effective_p2p_max
                and payload_bytes <= effective_twoshot_max
                and source.numel() % (blocks * self.world * 16) == 0
                and (payload_bytes // (blocks * self.world)) <= rank_stride):
            with _LOCK:
                ts = self._ensure_p2p_twoshot(group)
                if ts is not None:
                    # TwoShot relies on fixed lane placement across replays in its disjoint domain.
                    return self._p2p_kernel(
                        ts, self._p2p_twoshot_metas, self._p2p_twoshot_domain, source, blocks,
                        fixed_vector_lanes=True,
                    )
        if self.aiv_allreduce is False:
            raise NotImplementedError('A5 static AllReduce requires a supported tensor and HCCL AIV policy')
        # Keep all lanes resident for SDK synchronization; only the data work
        # uses fewer lanes for medium TP8 BF16 messages.
        compute_blocks = 32 if (blocks == 64 and self.world == 8 and source.dtype == torch.bfloat16
                                and 48 * 1024 <= payload_bytes <= 384 * 1024) else blocks
        key = (source.dtype, source.numel(), blocks, compute_blocks)
        with _LOCK, torch.npu.device(source.device):
            if key in self._aiv_parameters:
                descriptor, entry, blocks, artifact, metadata, aiv_group = self._aiv_parameters[key]
                return CollectiveKernel(
                    entry=entry, artifact=artifact, blocks=blocks, resources=metadata, domain=aiv_group,
                    inputs=[descriptor, source], input_names=['context', 'source'],
                    outputs=[('sum', source.shape, source.dtype)], sync_all=True,
                )
            if self.aiv_allreduce is False:
                raise NotImplementedError('A5 static AllReduce requires HCCL AIV expansion on _aiv_group')
            if _REUSE_ONLY.get():
                raise NotImplementedError('A5 AllReduce tensor parameters were not prepared')
            if self._aiv_group is None:
                # Lite and ordinary HCCL replay have separate flag sequences.
                aiv_group = self._new_group(group, _AIV_EXPANSION, 32)
                try:
                    aiv_comm = aiv_group._get_backend(source.device).get_hccl_comm(self.device)
                    mode = ctypes.c_int(-1)
                    result = self._library.mk_sdk_hccl_query_mode(aiv_comm, ctypes.byref(mode))
                except Exception:
                    dist.destroy_process_group(aiv_group)
                    raise
                if result != 0 or mode.value != _AIV_QUERY_MODE:
                    dist.destroy_process_group(aiv_group)
                    self.aiv_allreduce = False
                    logger.info('MK SDK AIV AllReduce disabled: ranks=%d, aiv_mode=%d, query_result=%d',
                                self.world, mode.value, result)
                    raise NotImplementedError('A5 static AllReduce requires HCCL AIV expansion on _aiv_group')
                self._aiv_group = aiv_group
                self.aiv_allreduce = True
                logger.info('MK SDK AIV AllReduce enabled: ranks=%d, aiv_mode=%d',
                            self.world, mode.value)
            comm = self._aiv_group._get_backend(source.device).get_hccl_comm(self.device)
            context, size = ctypes.c_void_p(), ctypes.c_uint64()
            algorithm = ctypes.create_string_buffer(256)
            library = self._library
            try:
                result = library.mk_sdk_prepare_allreduce(comm, key[1], key[0] == torch.bfloat16,
                    compute_blocks, algorithm, ctypes.byref(context), ctypes.byref(size))
                if result or not context.value or not size.value:
                    raise RuntimeError(f'SDK AllReduce preparation failed: error={result}, algorithm={algorithm.value!r}')
                scheme = _AIV_REDUCTIONS.get(algorithm.value)
                suffix = f'{scheme}_{str(source.dtype).removeprefix("torch.")}'
                artifact = self._root / f'allreduce_{suffix}.bin'
                if scheme is None or not artifact.is_file():
                    raise NotImplementedError(f'Missing SDK AllReduce device object for {algorithm.value!r}, {source.dtype}')
                descriptor = torch.empty(size.value, dtype=torch.uint8, device=source.device)
                # aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_DEVICE
                result = library.aclrtMemcpy(descriptor.data_ptr(), size.value, context, size.value, 3)
                if result:
                    raise RuntimeError(f'Copying the SDK AllReduce parameters failed: {result}')
            finally:
                if context.value and (result := library.aclrtFree(context)):
                    logger.error('Releasing SDK AllReduce parameters failed (%s)', result)
            entry = f'mk_sdk_allreduce_{suffix}'
            metadata = child_vector_resources(artifact, entry, 0)
            self._aiv_parameters[key] = descriptor, entry, blocks, artifact, metadata, self._aiv_group
            return CollectiveKernel(
                entry=entry, artifact=artifact, blocks=blocks, resources=metadata, domain=self._aiv_group,
                inputs=[descriptor, source], input_names=['context', 'source'],
                outputs=[('sum', source.shape, source.dtype)], sync_all=True,
            )

    def prepare_all_gather(self, source, group):
        eligible = self._eligible(source, group)
        size = source.numel() if hasattr(source, "numel") else 0
        elem_size = source.element_size() if hasattr(source, "element_size") else 0
        transfer_bytes = self.world * size * elem_size
        tier_mib = self._agree_domain_tier(
            group, source.dtype, eligible, transfer_bytes, source.device,
        )
        domain = self._domain(source.dtype, group, transfer_bytes, buffer_mib=tier_mib)
        with _LOCK:
            if size not in domain.counts:
                if _REUSE_ONLY.get():
                    raise NotImplementedError('A5 AllGather tensor count was not prepared')
                domain.counts[size] = torch.tensor([size], dtype=torch.int64, device=source.device)
                logger.info("MK CCU AllGather dtype=%s ranks=%d bytes=%d buffer_mib=%d",
                            source.dtype, self.world, transfer_bytes, domain.buffer_mib)
            count = domain.counts[size]
        return CollectiveKernel(
            entry=domain.entry, artifact=domain.artifact, blocks=1, resources=domain.facts, domain=domain,
            inputs=[source, domain.context, domain.tiling, count],
            input_names=['source', 'context', 'tiling', 'count'],
            outputs=[
                ('gathered', (self.world * source.shape[0], *source.shape[1:]), source.dtype),
                ('status', (4,), torch.int32),
            ],
            workspace=(1,), service=domain.owner,
        )
