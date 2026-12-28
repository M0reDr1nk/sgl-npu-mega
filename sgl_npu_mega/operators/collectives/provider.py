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
from contextlib import nullcontext
from bladert.graph.compile.cache_paths import CACHE_ROOT

from functools import lru_cache
import logging
from pathlib import Path
import sys
from threading import RLock
from typing import NamedTuple
import weakref

import torch
import torch.distributed as dist
import torch_npu

from .build import build_sdk_hccl
from bladert.graph.compile.native_resources import child_vector_resources
from bladert.graph.compile.tiled_arguments import tensor_layout
from bladert.graph.ops.tiled import _toolkit

logger = logging.getLogger(__name__)
_LOCK = RLock()
_FAILED_SERVICES = []


@lru_cache(maxsize=None)
def _vector_core_count(device):
    acl = ctypes.CDLL('libascendcl.so')
    count = ctypes.c_int64()
    if acl.aclrtGetDeviceInfo(device, 201, ctypes.byref(count)) or count.value <= 0:
        raise RuntimeError(f'Cannot query AIV core count for NPU {device}')
    return count.value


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
# Keep payload <= 1.25 MB so 64-core single-pass UB (24 * chunk) stays <= 240 KB (< 256 KB),
# while each ping-pong slot is 2 MB inside the 6 MB symmetric buffer.
_P2P_MAX_BYTES = 1280 * 1024
_P2P_BUFFER_BYTES = 6 * _MIB
_PROVIDERS = weakref.WeakKeyDictionary()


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


def _hccl_comm_handle(group, device) -> int:
    """Return the integer HCCL communicator handle for ``device``."""
    if isinstance(device, int):
        npu_dev, dev_idx = torch.device('npu', device), device
    else:
        npu_dev = device
        dev_idx = getattr(device, 'index', None)
        if dev_idx is None:
            dev_idx = torch.npu.current_device()
    comm = group._get_backend(npu_dev).get_hccl_comm(dev_idx)
    if not isinstance(comm, int) or isinstance(comm, bool):
        raise NotImplementedError(
            f'ProcessGroupHCCL.get_hccl_comm({dev_idx}) returned {type(comm).__name__}, expected int'
        )
    return comm


def _agree_across_ranks(group, local_error: str | None) -> list[str | None]:
    """Exchange per-rank setup errors so one failing rank never hangs peers."""
    if not dist.is_initialized() or not isinstance(group, dist.ProcessGroup):
        return [local_error]
    ctrl = _control_group(group)
    world = dist.get_world_size(ctrl)
    if world <= 1:
        return [local_error]
    outcomes = [None] * world
    dist.all_gather_object(outcomes, local_error, group=ctrl)
    return outcomes


class _Domain:
    def __init__(self, library, artifact, group, dtype, device, buffer_mib=32):
        self.group, self.dtype, self.device, self.buffer_mib = group, dtype, device, buffer_mib
        comm = _hccl_comm_handle(group, device)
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
    def __init__(self, reference_group):
        self._reference_group = weakref.ref(reference_group)
        self.world = dist.get_world_size(reference_group)
        self.device = torch.npu.current_device()
        self._root = build_sdk_hccl(CACHE_ROOT, _toolkit())
        self._library = _library(self._root / 'host.so')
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
            selected_mib = buffer_mib if buffer_mib is not None else _select_ccu_buffer_mib(transfer_bytes)
            group = self._new_group(reference_group, _CCU_SCHED_EXPANSION, selected_mib)
            domain = None
            local_err = None
            try:
                name = str(dtype).removeprefix('torch.')
                domain = _Domain(
                    self._library, self._root / f'{name}.bin', group, dtype, self.device,
                    buffer_mib=selected_mib,
                )
            except Exception as exc:  # pylint: disable=broad-exception-caught
                local_err = f'{type(exc).__name__}: {exc}'
            outcomes = _agree_across_ranks(reference_group, local_err)
            if any(err is not None for err in outcomes):
                domain = None
                dist.destroy_process_group(group)
                raise NotImplementedError(
                    f'SDK CCU AllGather domain initialization failed across ranks: {outcomes}'
                )
            self.domains[(dtype, selected_mib)] = domain
            return domain

    def _agree_domain_tier(self, group, dtype, eligible, transfer_bytes, device) -> int:
        local_tier = 0
        if eligible and transfer_bytes <= _MAX_TRANSFER_BYTES:
            local_tier = _select_ccu_buffer_mib(transfer_bytes)
        ref_fn = getattr(self, "_reference_group", None)
        is_ref = ref_fn is None or group is ref_fn()
        if (self._find_domain(dtype, transfer_bytes) is None and is_ref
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
    def create(cls, group):
        if (not torch.npu.get_device_name().startswith('Ascend950')
                or dist.get_world_size(group) not in (2, 4, 8)):
            return None
        backend = group._get_backend(torch.device('npu', torch.npu.current_device()))
        if (type(backend) is not torch_npu._C._distributed_c10d.ProcessGroupHCCL
                or not hasattr(backend, 'get_hccl_comm')):
            return None
        with _LOCK:
            # CCU contexts belong to the process group and survive graph eviction.
            # 通信域随进程组复用，图缓存淘汰时无需重新分配 CCU 资源。
            providers = _PROVIDERS.setdefault(group, {})
            device = torch.npu.current_device()
            if device not in providers:
                providers[device] = cls(group)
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
        state = getattr(self, '_p2p_state', None)
        if isinstance(state, dict):
            self._p2p_state = False
            if hasattr(self, '_p2p_metas'):
                self._p2p_metas.clear()
            self._cleanup_p2p(state.get('local_ptr'), state.get('imported_keys', ()))

    def __del__(self) -> None:
        if sys.is_finalizing():
            return
        try:
            self.close()
        except Exception:
            pass

    def _ensure_p2p(self, group):
        if not hasattr(self, '_p2p_state') or self._p2p_state is False:
            return None
        if self._p2p_state is not None:
            return self._p2p_state
        artifact = self._root / 'p2p_allreduce_bfloat16.bin'
        if not artifact.is_file() or not hasattr(self._library, 'mk_p2p_malloc'):
            self._p2p_state = False
            return None
        lib = self._library
        group = _control_group(group)
        rank = dist.get_rank(group)
        entry = 'mk_p2p_allreduce_bfloat16'
        local_ptr = ctypes.c_void_p()
        imported_keys = []
        local_info = None
        local_err = None
        metadata = None
        try:
            with torch._C._DisableTorchDispatch(), torch.npu.device(self.device):
                try:
                    metadata = child_vector_resources(artifact, entry, 0)
                    if lib.mk_p2p_malloc(_P2P_BUFFER_BYTES, ctypes.byref(local_ptr)) != 0:
                        raise RuntimeError('mk_p2p_malloc failed')
                    if lib.mk_p2p_memset(local_ptr, _P2P_BUFFER_BYTES, 0) != 0:
                        raise RuntimeError('mk_p2p_memset failed')
                    key_buf = ctypes.create_string_buffer(65)
                    if lib.mk_p2p_export(local_ptr, _P2P_BUFFER_BYTES, key_buf, 65) != 0:
                        raise RuntimeError('mk_p2p_export failed')
                    bare = ctypes.c_int32()
                    if lib.mk_p2p_get_bare_tgid(ctypes.byref(bare)) != 0:
                        raise RuntimeError('mk_p2p_get_bare_tgid failed')
                    local_info = (bare.value, int(self.device), key_buf.value)
                except Exception as exc:
                    local_err = f'{type(exc).__name__}: {exc}'

                # Every rank participates in the exchange so a single-rank failure never hangs peers.
                all_info = [None] * self.world
                dist.all_gather_object(all_info, local_info, group=group)
                if any(item is None for item in all_info):
                    logger.info('MK P2P AllReduce unavailable on at least one rank, falling back to SDK (%s)', local_err or 'peer init failed')
                    self._cleanup_p2p(local_ptr, imported_keys)
                    self._p2p_state = False
                    return None

                my_key = local_info[2]
                all_pids = (ctypes.c_int32 * self.world)(*[p for p, _, _ in all_info])
                set_ok = True
                try:
                    if lib.mk_p2p_set_import_pids(my_key, all_pids, self.world) != 0:
                        raise RuntimeError('mk_p2p_set_import_pids failed')
                except Exception as exc:
                    set_ok = False
                    local_err = f'{type(exc).__name__}: {exc}'
                all_set_ok = [False] * self.world
                dist.all_gather_object(all_set_ok, set_ok, group=group)
                if not all(all_set_ok):
                    logger.info('MK P2P AllReduce set_import_pids failed, falling back to SDK (%s)', local_err or 'peer failed')
                    self._cleanup_p2p(local_ptr, imported_keys)
                    self._p2p_state = False
                    return None

                peer_ptrs = []
                import_ok = True
                try:
                    for r in range(self.world):
                        if r == rank:
                            peer_ptrs.append(local_ptr.value)
                        else:
                            _, peer_dev, peer_key = all_info[r]
                            peer_rc = lib.mk_p2p_enable_peer(peer_dev)
                            if peer_rc != 0:
                                raise RuntimeError(
                                    f'mk_p2p_enable_peer failed for peer {r} (dev={peer_dev}, rc={peer_rc})'
                                )
                            ptr = ctypes.c_void_p()
                            if lib.mk_p2p_import(peer_key, ctypes.byref(ptr)) != 0:
                                raise RuntimeError(f'mk_p2p_import failed for peer {r}')
                            imported_keys.append(peer_key)
                            peer_ptrs.append(ptr.value)
                except Exception as exc:
                    import_ok = False
                    local_err = f'{type(exc).__name__}: {exc}'
                all_import_ok = [False] * self.world
                dist.all_gather_object(all_import_ok, import_ok, group=group)
                if not all(all_import_ok):
                    logger.info('MK P2P AllReduce import failed, falling back to SDK (%s)', local_err or 'peer failed')
                    self._cleanup_p2p(local_ptr, imported_keys)
                    self._p2p_state = False
                    return None
        except Exception as exc:
            logger.info('MK P2P AllReduce setup failed unexpectedly, falling back to SDK (%s: %s)', type(exc).__name__, exc)
            self._cleanup_p2p(local_ptr, imported_keys)
            self._p2p_state = False
            return None

        self._p2p_state = {
            'rank': rank,
            'local_ptr': local_ptr,
            'peer_ptrs': peer_ptrs,
            'imported_keys': imported_keys,
            'artifact': artifact,
            'entry': entry,
            'resources': metadata,
        }
        logger.info('MK P2P AllReduce enabled: ranks=%d, rank=%d', self.world, rank)
        return self._p2p_state

    def prepare_all_reduce(self, source, group):
        if not self._eligible(source, group):
            raise NotImplementedError('A5 static AllReduce requires a supported tensor and HCCL AIV policy')
        blocks = _vector_core_count(self.device)
        payload_bytes = source.numel() * source.element_size()
        p2p_blocks = min(blocks, 64)
        total_vec = source.numel() // 16
        p2p_chunk = ((total_vec + p2p_blocks - 1) // p2p_blocks) * 16 if p2p_blocks else 0
        p2p_ub_bytes = 576 + (2 * self.world + 8) * p2p_chunk
        # Require all p2p_blocks cores active (total_vec >= p2p_blocks) so every core
        # advances its ping-pong epoch in lockstep across consecutive P2P launches.
        if (source.dtype == torch.bfloat16 and source.numel() % 16 == 0
                and payload_bytes <= _P2P_MAX_BYTES
                and p2p_blocks > 0 and total_vec >= p2p_blocks
                and p2p_ub_bytes <= 248 * 1024):
            with _LOCK:
                p2p = self._ensure_p2p(group)
                if p2p is not None:
                    meta_key = (source.numel(), p2p_blocks, source.device)
                    meta = self._p2p_metas.get(meta_key)
                    if meta is None:
                        padded_peers = [*p2p['peer_ptrs'], *([0] * (8 - self.world))]
                        meta = torch.tensor(
                            [*padded_peers, p2p['rank'], source.numel(), p2p_blocks, self.world, 0, 0, 0, 0],
                            dtype=torch.int64, device=source.device,
                        )
                        self._p2p_metas[meta_key] = meta
                    return CollectiveKernel(
                        entry=p2p['entry'], artifact=p2p['artifact'], blocks=p2p_blocks,
                        resources=p2p['resources'], domain=self._p2p_domain,
                        inputs=[meta, source], input_names=['meta', 'source'],
                        outputs=[('sum', source.shape, source.dtype)], sync_all=False,
                    )
        if self.aiv_allreduce is False:
            raise NotImplementedError('A5 static AllReduce requires a supported tensor and HCCL AIV policy')
        # Keep all lanes resident for SDK synchronization; only the data work
        # uses fewer lanes for medium TP8 BF16 messages.
        # SDK 同步仍全核驻留，仅为中等大小的 TP8 BF16 消息减少计算核数。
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
            if self._aiv_group is None:
                # Lite and ordinary HCCL replay have separate flag sequences.
                # Lite 和普通 HCCL 调用分别使用各自的通信状态。
                aiv_group = self._new_group(group, _AIV_EXPANSION, 32)
                mode = ctypes.c_int(-1)
                result = -1
                local_err = None
                try:
                    aiv_comm = _hccl_comm_handle(aiv_group, source.device)
                    result = self._library.mk_sdk_hccl_query_mode(aiv_comm, ctypes.byref(mode))
                    if result != 0 or mode.value != _AIV_QUERY_MODE:
                        local_err = f'aiv_mode={mode.value}, query_result={result}'
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    local_err = f'{type(exc).__name__}: {exc}'
                outcomes = _agree_across_ranks(group, local_err)
                if any(err is not None for err in outcomes):
                    dist.destroy_process_group(aiv_group)
                    self.aiv_allreduce = False
                    logger.info('MK SDK AIV AllReduce disabled: ranks=%d, outcomes=%s',
                                self.world, outcomes)
                    raise NotImplementedError('A5 static AllReduce requires HCCL AIV expansion on _aiv_group')
                self._aiv_group = aiv_group
                self.aiv_allreduce = True
                logger.info('MK SDK AIV AllReduce enabled: ranks=%d, aiv_mode=%d',
                            self.world, mode.value)
            comm = _hccl_comm_handle(self._aiv_group, source.device)
            context, size = ctypes.c_void_p(), ctypes.c_uint64()
            algorithm = ctypes.create_string_buffer(256)
            library = self._library
            descriptor = entry = artifact = metadata = None
            local_err = None
            try:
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
                    entry = f'mk_sdk_allreduce_{suffix}'
                    metadata = child_vector_resources(artifact, entry, 0)
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    local_err = f'{type(exc).__name__}: {exc}'
            finally:
                if context.value and (result := library.aclrtFree(context)):
                    logger.error('Releasing SDK AllReduce parameters failed (%s)', result)
            outcomes = _agree_across_ranks(group, local_err)
            if any(err is not None for err in outcomes):
                raise NotImplementedError(f'SDK AIV AllReduce preparation failed across ranks: {outcomes}')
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
