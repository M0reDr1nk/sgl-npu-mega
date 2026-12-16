"""Host-specialized A5 BF16 PoolKeyIndexer CANN contract (with AIV1 flag-drain overlay)."""

from functools import cache
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import shutil
import uuid

from sgl_npu_mega._env import env_flag

from ._helpers import a5_op, derive_op
from .toolkit import active_toolkit_root

logger = logging.getLogger(__name__)


_PKI_ARCH35_REL = (
    "opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/"
    "pool_key_indexer/op_kernel/arch35/pool_key_indexer_kernel_arch35.h"
)
_PKI_FRONTEND_REL = "opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/dynamic/pool_key_indexer.py"
_PKI_SRC_DIR_REL = "opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/pool_key_indexer"
_PKI_COMMON_DIR_REL = "opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/common"
_PKI_CONFIG_GLOB = "opp/built-in/op_impl/ai_core/tbe/config/ascend950/*-ops-info*.json"
_PKI_VENDOR_NS = "mk_pki_flag_drain_impl"

# In CANN 9.2.0 and 9.2.1, PoolKeyIndexerKernel::ProcessMain() emits
# CROSS_VC_EVENT + {0, 1} from both AIV0 and AIV1 (AIV1 maps to
# +AIV0_AIV1_OFFSET on the AIC side, i.e., flags 16/17), but the AIC exit
# path only drains AIV0 flags {0, 1} and omits AIV1 flags {16, 17}.
# In a persistent-kernel graph, this leaves stale cross-core flag credits on
# the first usedCoreNum cores (cores 0..2 for short sequences), allowing
# subsequent SparseFlashAttention / MegaMhc / MhcPreSinkhorn ops on those
# cores to pass cross-core sync barriers prematurely and causing
# non-deterministic accuracy corruption or NaNs.
_PKI_LEAK_BLOCK = (
    "    if ASCEND_IS_AIC {\n"
    "        matmulService.FreeEventID();\n"
    "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(PkiCommon::ConstInfo::CROSS_VC_EVENT + 0);\n"
    "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(PkiCommon::ConstInfo::CROSS_VC_EVENT + 1);\n"
    "    }"
)
_PKI_FIXED_BLOCK = (
    "    if ASCEND_IS_AIC {\n"
    "        matmulService.FreeEventID();\n"
    "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(PkiCommon::ConstInfo::CROSS_VC_EVENT + 0);\n"
    "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(PkiCommon::ConstInfo::CROSS_VC_EVENT + 1);\n"
    "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(\n"
    "            PkiCommon::ConstInfo::CROSS_VC_EVENT + 0 + PkiCommon::ConstInfo::AIV0_AIV1_OFFSET);\n"
    "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(\n"
    "            PkiCommon::ConstInfo::CROSS_VC_EVENT + 1 + PkiCommon::ConstInfo::AIV0_AIV1_OFFSET);\n"
    "    }"
)
# CANN 9.2.0 uses an if ASCEND_IS_AIV { ... } else { ... } layout in the same exit block.
_PKI_LEAK_BLOCK_920 = (
    "    if ASCEND_IS_AIV {\n"
    "        vectorService.FreeEventID();\n"
    "    } else {\n"
    "        matmulService.FreeEventID();\n"
    "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(PkiCommon::ConstInfo::CROSS_VC_EVENT + 0);\n"
    "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(PkiCommon::ConstInfo::CROSS_VC_EVENT + 1);\n"
    "    }"
)
_PKI_FIXED_BLOCK_920 = (
    "    if ASCEND_IS_AIV {\n"
    "        vectorService.FreeEventID();\n"
    "    } else {\n"
    "        matmulService.FreeEventID();\n"
    "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(PkiCommon::ConstInfo::CROSS_VC_EVENT + 0);\n"
    "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(PkiCommon::ConstInfo::CROSS_VC_EVENT + 1);\n"
    "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(\n"
    "            PkiCommon::ConstInfo::CROSS_VC_EVENT + 0 + PkiCommon::ConstInfo::AIV0_AIV1_OFFSET);\n"
    "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(\n"
    "            PkiCommon::ConstInfo::CROSS_VC_EVENT + 1 + PkiCommon::ConstInfo::AIV0_AIV1_OFFSET);\n"
    "    }"
)
_PKI_PATCH_RULES = (
    (_PKI_LEAK_BLOCK, _PKI_FIXED_BLOCK),
    (_PKI_LEAK_BLOCK_920, _PKI_FIXED_BLOCK_920),
)


def _pki_flag_drain_enabled() -> bool:
    return env_flag("MK_PKI_FLAG_DRAIN", default=True, strict=True)


def _overlay_cache_base():
    try:
        from bladert.graph.compile.cache_paths import CACHE_ROOT
    except ImportError:
        root = os.getenv("MK_CACHE_DIR") or Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "megakernel"
        CACHE_ROOT = Path(root).expanduser().resolve()
    return CACHE_ROOT / "vendor_overlays"


def _find_builtin_pki_entry(cann: Path):
    for path in sorted(cann.glob(_PKI_CONFIG_GLOB)):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and "PoolKeyIndexer" in data:
            return data["PoolKeyIndexer"]
    return None


def _pki_overlay_plan(cann):
    header = cann / _PKI_ARCH35_REL
    frontend = cann / _PKI_FRONTEND_REL
    src_dir = cann / _PKI_SRC_DIR_REL
    common_dir = cann / _PKI_COMMON_DIR_REL
    if not (header.is_file() and frontend.is_file() and src_dir.is_dir() and common_dir.is_dir()):
        return None
    try:
        header_text = header.read_text(encoding="utf-8", errors="surrogateescape")
    except OSError:
        return None
    matched_rule = None
    for leak_block, fixed_block in _PKI_PATCH_RULES:
        if header_text.count(leak_block) == 1:
            matched_rule = (leak_block, fixed_block)
            break
    if matched_rule is None:
        logger.info("[sgl_npu_mega] PoolKeyIndexer built-in OPP has no AIV1 flag-drain leak; using standard built-in OPP")
        return None
    entry = _find_builtin_pki_entry(cann)
    if entry is None:
        return None

    fixed_header = header_text.replace(matched_rule[0], matched_rule[1], 1)
    return frontend, src_dir, common_dir, entry, fixed_header


def pki_flag_drain_required(cann: Path) -> bool:
    """Whether capture would select the PKI overlay for this installation."""
    return _pki_flag_drain_enabled() and _pki_overlay_plan(cann) is not None


@cache
def _builtin_pki_flag_drain_vendor_opp():
    """Detect the built-in CANN PoolKeyIndexer cross-core flag leak and stage a 2-line overlay fix.

    Returns None to fall back directly to the standard built-in OPP when the
    installed CANN is unaffected (e.g., already fixed upstream) or when
    ``MK_PKI_FLAG_DRAIN=0`` is explicitly set.
    """
    if not _pki_flag_drain_enabled():
        logger.info("[sgl_npu_mega] PoolKeyIndexer AIV1 flag-drain overlay disabled by MK_PKI_FLAG_DRAIN=0")
        return None
    root = active_toolkit_root()
    if not root or not (cann := Path(root).resolve()).is_dir():
        return None
    plan = _pki_overlay_plan(cann)
    if plan is None:
        return None
    frontend, src_dir, common_dir, entry, fixed_header = plan
    hasher = sha256()
    for part in (
        str(cann),
        _PKI_VENDOR_NS,
        json.dumps(entry, sort_keys=True, separators=(",", ":")),
        fixed_header,
    ):
        hasher.update(part.encode("utf-8", errors="surrogateescape"))
        hasher.update(b"\0")
    hasher.update(frontend.read_bytes())
    hasher.update(b"\0")
    for path in sorted(src_dir.rglob("*")):
        if path.is_file():
            rel = path.relative_to(src_dir).as_posix()
            hasher.update(rel.encode("utf-8", errors="surrogateescape"))
            hasher.update(b"\0")
            hasher.update(path.read_bytes())
            hasher.update(b"\0")
    digest = hasher.hexdigest()[:16]
    base = _overlay_cache_base()
    target = base / f"pki_flag_drain_{digest}"
    kernel_sub = Path("op_impl/ai_core/tbe") / _PKI_VENDOR_NS / "ascendc/pool_key_indexer"
    ready_marker = target / ".ready"

    if not (ready_marker.is_file() and (target / kernel_sub).is_dir()):
        base.mkdir(parents=True, exist_ok=True)
        staging = base / f".tmp_pki_{digest}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        try:
            tbe = staging / "op_impl/ai_core/tbe"
            cfg_dir = tbe / "config/ascend950"
            ns_dir = tbe / _PKI_VENDOR_NS
            dyn_dir = ns_dir / "dynamic"
            asc_dir = ns_dir / "ascendc"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            dyn_dir.mkdir(parents=True, exist_ok=True)
            asc_dir.mkdir(parents=True, exist_ok=True)
            (ns_dir / "__init__.py").write_text("", encoding="utf-8")
            (dyn_dir / "__init__.py").write_text("", encoding="utf-8")
            (cfg_dir / "aic-ascend950-ops-info.json").write_text(
                json.dumps({"PoolKeyIndexer": entry}, indent=2), encoding="utf-8",
            )
            shutil.copy2(frontend, dyn_dir / "pool_key_indexer.py")
            shutil.copytree(src_dir, asc_dir / "pool_key_indexer")
            (asc_dir / "pool_key_indexer/op_kernel/arch35/pool_key_indexer_kernel_arch35.h").write_text(
                fixed_header, encoding="utf-8", errors="surrogateescape",
            )
            os.symlink(common_dir, asc_dir / "common")
            (staging / ".ready").write_text("ok\n", encoding="utf-8")
            try:
                os.replace(staging, target)
            except OSError:
                # Another rank completed the atomic replace first; reuse target once ready.
                if not ready_marker.is_file():
                    raise
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

    tracked = tuple(
        path.relative_to(target).as_posix()
        for path in sorted((target / kernel_sub).rglob("*"))
        if path.is_file()
    )
    return (target, _PKI_VENDOR_NS, tracked)


@cache
def pool_key_indexer(query_count, request_count):
    sdk = _PKI_ARCH35_REL
    vendor_opp = _builtin_pki_flag_drain_vendor_opp()
    contract = {
        "inputs": [
            ["query", "bfloat16", (query_count, 32, 128)],
            ["pool_key", "bfloat16", ("pool_pages", 128, 1, 128)],
            ["weights", "bfloat16", (query_count, 32)],
            ["pool_tail_k", "int64", (request_count,)],
            ["actual_seq_q", "int64", (request_count,)],
            ["actual_seq_k", "int64", (request_count,)],
            ["block_table", "int32", (request_count, "page_slots")],
        ],
        "outputs": [
            ["sparse_indices", "int32", (query_count, 2051)],
            ["sparse_values", "float32", (0,)],
        ],
        "tiling_input_values": {
            "pool_tail_k": (1,) * (request_count - 1) + (0,),
            "actual_seq_q": tuple(range(query_count - request_count + 1, query_count + 1)),
            "actual_seq_k": (8,) * (request_count - 1) + (1,),
        },
        # SGLang allocates a dense five-dimensional cache and borrows a layer slice.
        "input_storage_formats": {"pool_key": ("ND", "NCHW", "NCDHW")},
        "allow_sync_all": True,
        "workspace_count": 1,
        "fixed_attributes": {"key_stride0": 16384, "k_descale_stride0": -1},
        "omitted_optional_inputs": ("q_descale", "k_descale"),
        "empty_sdk_slots": ("sparse_values",),
        "empty_torch_outputs": (1,),
        "required_sdk_source": {
            sdk: ("actualSeqLengthsGmQ.SetGlobalBuffer", "actualSeqLengthsGmKv.SetGlobalBuffer",
                  "actualSeqLengthsGmKv.GetValue"),
        },
    }
    torch_attrs = ("topk", "pool_size", "layout_q", "layout_k", "mask_mode", "quant_mode", "return_value")
    # In CANN 9.2.0, the PoolKeyIndexer MIX kernel does not emit a global SyncAll (sync_all=False);
    # in CANN 9.2.1, it emits SyncAll (sync_all=True).
    base = a5_op("PoolKeyIndexer", contract, coarse={"mix": "*"}, torch_attributes=torch_attrs, vendor_opp=vendor_opp)
    return derive_op(base, variants=(({}, derive_op(base, {"allow_sync_all": False})),))
