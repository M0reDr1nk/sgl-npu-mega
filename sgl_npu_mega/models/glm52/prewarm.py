"""Graph prewarm for the GLM-5.2 MegaKernel SGLang serving path.

``Glm52MegaKernel.forward()`` builds graphs lazily: the first request of a
new batch shape pays the full capture + compile + session-build cost
(seconds). Under SGLang continuous batching the decode/verify shapes change
with concurrency, so lazy building causes random multi-second stalls in
serving traffic.

This module removes them: right after the first real forward builds its
graph, ``Glm52MegaKernel._maybe_lazy_prewarm`` creates a
:class:`Glm52GraphPrewarmer` with that request's ``ForwardBatchInfo`` as the
template and pre-builds the shapes listed in ``MK_PREWARM_BATCH_SIZES``
through the exact same ``build_graph_for()`` path a real first-forward
takes, so later forwards of those shapes are pure cache hits.

Per-request shape convention (SGLang semantics, the only one supported):
request-level fields (q_seq_len / kv_seq_len / block_tables, dim0 == number
of requests) are synthesized with ``bs_N = N / tokens_per_request``, where
``tokens_per_request`` is derived from the template (``N0 /
q_seq_len.shape[0]``): NEXTN verify -> draft_token_num (e.g. 8), decode ->
1. With speculative decoding the target only runs TARGET_VERIFY, so the
prewarm list must cover the verify num_tokens space (bs 1..16, draft 8 ->
"8,16,...,128"); sizes not divisible by tokens_per_request are skipped.

Address-binding contract (why staging buffers exist): a cached graph bakes
in the ``data_ptr()`` of every External tensor at capture time, and a hit
replays against those addresses while ignoring the caller's fresh tensors.
A prewarmed graph was captured against synthesized tensors, so the
prewarmer owns them ("staging buffers") and copies the caller's per-step
inputs into them on every hit (``sync_inputs``; skipped when data_ptr
already matches). Persistent tensors (KV pools, rope tables, indexer
buffers) are never copied — they are referenced from the template and their
addresses are verified on every hit; a swapped pool raises instead of
silently replaying against stale addresses.

Usage (env-driven, no caller changes needed)::

    export MK_PREWARM_BATCH_SIZES=8,16,...,128   # verify num_tokens space
    export MK_PREWARM_MIN_FREE_MB=4096           # optional memory guard
"""

from __future__ import annotations

import dataclasses
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import torch

from sgl_npu_mega.models.glm52.model_args import ForwardBatchInfo
from blockrt.runtime.model_cache import GraphCacheKey, compute_graph_cache_key

__all__ = [
    "PrewarmEntry",
    "PrewarmReport",
    "Glm52GraphPrewarmer",
    "parse_batch_size_spec",
]


# ──────────────────────────────────────────────────────────────────────────
# ForwardBatchInfo field classification (SGLang convention, static lists)
# ──────────────────────────────────────────────────────────────────────────
# The category of a field decides (a) how prewarm synthesizes it for a new
# shape and (b) how sync_inputs refreshes it on a hit:
#
# token      — per-token request data, dim0 == num_tokens. Fresh [N, ...]
#              staging per shape; content copied on every hit.
# request    — per-request metadata, dim0 == request count. Staging shape
#              [bs_N, ...] with bs_N = N / tokens_per_request.
# persistent — process-lifetime shared pools/tables. Referenced from the
#              template (never copied), address-snapshotted and verified
#              on every hit.
#
# Template geometry (dim0 vs n0/bs0) is only consulted for unknown fields
# not covered by the lists below.

_TOKEN_SCALED_FIELDS = frozenset({
    "mla_cos_cache",          # [num_tokens, rope_head_dim] bf16
    "mla_sin_cache",          # [num_tokens, rope_head_dim] bf16
    "slot_mapping",           # [num_tokens, 1] i64 — KV write slots
    "index_rope_positions",   # [num_tokens] i64 (aliases positions in handoff)
})

_REQUEST_FIELDS = frozenset({
    "q_seq_len",              # [bs] i32, per-request query length
    "kv_seq_len",             # [bs] i32, per-request cumulative KV length
    "block_tables",           # [bs, BLOCK_NUM] i32 page table
})

# Ignored fields: forced to None on the synthesized fbi, never staged,
# copied, or verified.
# mask — blockrt's GLM model never reads it (sparse FAI uses a causal flag),
# so it never enters the captured graph; in the SGLang verify flow it is the
# speculative custom_mask, a flat 1-D bool tensor whose length tracks the
# spec metadata (bs=1 -> 892, bs=2 -> 1784) and cannot be derived from
# (N, bs_N). Setting it to None means a future model that starts consuming
# mask fails loudly at capture instead of silently binding a stale address.
_IGNORED_FIELDS = frozenset({
    "mask",
})

_PERSISTENT_FIELDS = frozenset({
    "sin_cos_cache",          # rope table [max_pos, dim]
    "index_cos_sin_cache",    # full indexer rope table [max_pos, 64]
                              # (handoff._indexer_rope_cache module buffer)
    "k_cache",                # list[Tensor] — paged KV pool (per layer)
    "v_cache",                # list[Tensor]
    "index_k_buffer",         # list[Tensor] — DSA indexer K pool
    "index_k_scale_buffer",   # list[Tensor]
})

_OVERRIDE_FIELDS = frozenset({
    "attention_output_overrides",
    "mlp_input_overrides",
    "gate_up_output_overrides",
    "swiglu_output_overrides",
    "decoder_input_overrides",
    "decoder_residual_overrides",
    "moe_router_logits_overrides",
    "moe_topk_ids_overrides",
    "moe_topk_weights_overrides",
    "moe_routed_output_overrides",
    "moe_shared_output_overrides",
    "moe_shared_gate_up_output_overrides",
    "moe_shared_swiglu_output_overrides",
})


def _classify_tensor_field(name: str, dim0: int, n0: int, bs0: int) -> str:
    """Classify one tensor field (pure function, offline-testable).

    Whitelists win (field semantics are static under the SGLang
    convention). Unknown fields fall back to template geometry:

    * unambiguous (n0 != bs0, e.g. verify template n0=8/bs0=1):
      dim0==n0 -> token; dim0==bs0 -> request; else persistent;
    * ambiguous (n0 == bs0, e.g. a decode-triggered BS=1 template):
      dim0 != n0 -> persistent; else token — prefer a loud shape-mismatch
      error at sync time over silently reading stale data as persistent.

    Returns ``"token"`` / ``"request"`` / ``"persistent"``. The caller warns
    when an unknown field hits the geometry fallback.
    """
    if name in _PERSISTENT_FIELDS:
        return "persistent"
    if name in _TOKEN_SCALED_FIELDS:
        return "token"
    if name in _REQUEST_FIELDS:
        return "request"
    # ── unknown field: template-geometry fallback ──
    if n0 != bs0:
        if dim0 == n0:
            return "token"
        if dim0 == bs0:
            return "request"
        return "persistent"
    if dim0 != n0:
        return "persistent"
    return "token"


def _ptr_snapshot(t: Any) -> Any:
    """Comparable address fingerprint of a tensor / list of tensors.

    Lists (k_cache etc.) become tuples of data_ptr() so a single ``!=``
    detects replacement of any per-layer pool.
    """
    if isinstance(t, (list, tuple)):
        return tuple(x.data_ptr() for x in t if isinstance(x, torch.Tensor))
    if isinstance(t, torch.Tensor):
        return t.data_ptr()
    return None


def _copy_into(dst: torch.Tensor, src: torch.Tensor, name: str) -> bool:
    """Copy ``src`` into staging buffer ``dst`` (same-device D2D, cur stream).

    Returns True when a copy was issued, False when skipped because the
    caller already writes into ``dst`` in place (same data_ptr). Raises on
    shape/dtype mismatch: the graph was captured against ``dst``'s layout,
    so a mismatch means the request does not fit this graph and must not be
    silently mis-executed.
    """
    if not isinstance(src, torch.Tensor):
        raise TypeError(
            f"[prewarm] sync '{name}': expected torch.Tensor, got {type(src)}"
        )
    if src.data_ptr() == dst.data_ptr():
        # Caller already writes into the staging buffer in place.
        return False
    if tuple(src.shape) != tuple(dst.shape) or src.dtype != dst.dtype:
        raise RuntimeError(
            f"[prewarm] sync '{name}': incoming shape={tuple(src.shape)} "
            f"dtype={src.dtype} does not match the prewarmed graph binding "
            f"shape={tuple(dst.shape)} dtype={dst.dtype}. The cached graph "
            f"reads this buffer at a fixed address/layout; refusing to run "
            f"with mismatched inputs."
        )
    # non_blocking D2D on the current stream: ordered before graph.run()
    # (same stream), so no explicit synchronization is needed.
    dst.copy_(src, non_blocking=True)
    return True


def parse_batch_size_spec(spec: str) -> List[int]:
    """Parse a batch-size spec: ``"1-10"``, ``"1,2,4,8"``, or ``"1-3,8"``.

    Returns a sorted, deduplicated list of positive ints.
    """
    sizes: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, _, hi_s = part.partition("-")
            lo, hi = int(lo_s), int(hi_s)
            if lo <= 0 or hi < lo:
                raise ValueError(f"invalid batch-size range '{part}' in spec '{spec}'")
            sizes.extend(range(lo, hi + 1))
        else:
            value = int(part)
            if value <= 0:
                raise ValueError(f"invalid batch size {value} in spec '{spec}'")
            sizes.append(value)
    if not sizes:
        raise ValueError(f"empty batch-size spec '{spec}'")
    return sorted(set(sizes))


# ──────────────────────────────────────────────────────────────────────────
# Cache-entry / report data structures
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class PrewarmEntry:
    """Bookkeeping for one prewarmed batch shape.

    Attributes
    ----------
    key : GraphCacheKey
        Cache key the graph was inserted under (identical to what a real
        forward of this shape computes — see ``_synthesize``).
    num_tokens : int
        The shape's num_tokens (N).
    staging : dict[str, Tensor]
        Request-level buffers owned by the prewarmer. The cached graph is
        bound to *these* addresses; ``sync_inputs`` refreshes their content
        each step. The two non-fbi request tensors live under the reserved
        names ``"input_ids"`` / ``"positions"``.
    persistent_addrs : dict[str, Any]
        ``_ptr_snapshot`` of every persistent field, verified on each hit —
        a mismatch means the caller replaced a pool the graph is hard-bound
        to (stale-address hazard), so we raise.
    persistent_refs : list
        Strong references to the template's persistent tensors (KV pools
        etc.) so they cannot be garbage-collected while any prewarmed graph
        lives.
    """

    key: GraphCacheKey
    num_tokens: int
    staging: Dict[str, torch.Tensor]
    persistent_addrs: Dict[str, Any]
    persistent_refs: List[Any] = field(default_factory=list)


@dataclass
class PrewarmReport:
    """Outcome of one :meth:`Glm52GraphPrewarmer.prewarm` call."""

    requested: List[int] = field(default_factory=list)
    built: List[int] = field(default_factory=list)       # freshly captured
    skipped: List[int] = field(default_factory=list)     # already cached / invalid
    failed: List[Tuple[int, str]] = field(default_factory=list)  # (bs, error)
    per_shape_seconds: Dict[int, float] = field(default_factory=dict)
    # bs -> GraphCacheKey.hash() of the built graph, so a test can assert a
    # later forward() computes the identical key (hit verification).
    key_hashes: Dict[int, int] = field(default_factory=dict)
    warm_run_seconds: float = 0.0
    static_tuning: Dict[int, Any] = field(default_factory=dict)
    # Torch-allocator-visible delta only. The dominant resident cost (C++
    # BufferManager device allocations, runtime graph contexts) is not
    # tracked by torch.npu.memory_allocated — use npu-smi for the full
    # footprint.
    mem_delta_bytes: int = 0

    def summary(self) -> str:
        failed = [f"{n}({err})" for n, err in self.failed]
        return (
            f"requested={self.requested} built={self.built} "
            f"skipped={self.skipped} failed={failed or 'none'} "
            f"per_shape_s={ {n: round(s, 2) for n, s in self.per_shape_seconds.items()} } "
            f"warm_run_s={self.warm_run_seconds:.2f} "
            f"torch_mem_delta_MB={self.mem_delta_bytes / (1024 * 1024):.1f}"
        )


# ──────────────────────────────────────────────────────────────────────────
# Prewarmer
# ──────────────────────────────────────────────────────────────────────────

class Glm52GraphPrewarmer:
    """Pre-build and manage per-shape graphs for ``Glm52MegaKernel``.

    SGLang integration only (per-request convention); created by
    ``Glm52MegaKernel._maybe_lazy_prewarm`` after the first real forward.

    Parameters
    ----------
    model : Glm52MegaKernel
        Model whose ``model_cache`` / ``build_graph_for`` are used. Beyond
        the public cache API and the idempotent ``_prepare_runtime_weights``
        the prewarmer never touches model state.
    template_fbi : ForwardBatchInfo
        Batch info of the first real forward (a proper dataclass instance
        built by the SGLang handoff). Its persistent fields (KV pools, rope
        tables) must be the very objects later requests use. Fields are read
        via ``getattr``.
    template_num_tokens : int
        Template num_tokens (N0). Together with ``q_seq_len.shape[0]``
        (= request count bs0) it yields tokens_per_request = N0 / bs0:
        NEXTN verify template -> 8, decode template -> 1.
    input_ids_dtype / positions_dtype : torch.dtype
        Dtypes of the two non-fbi request tensors (gather_v2 indices i32,
        rope positions i64).
    """

    def __init__(
        self,
        model: Any,
        template_fbi: Any,
        template_num_tokens: int,
        *,
        input_ids_dtype: torch.dtype = torch.int32,
        positions_dtype: torch.dtype = torch.int64,
    ) -> None:
        self._model = model
        self._template = template_fbi
        self._template_num_tokens = int(template_num_tokens)
        self._input_ids_dtype = input_ids_dtype
        self._positions_dtype = positions_dtype
        self._device = torch.device(f"npu:{model.device_id}")
        # ── template geometry: bs0 (request count) and tokens_per_request ──
        # In the SGLang handoff q_seq_len's dim0 always equals the request
        # count (decode [bs], verify [bs]) — the most reliable bs0 source.
        qsl = getattr(template_fbi, "q_seq_len", None)
        self._template_bs = (
            int(qsl.shape[0])
            if isinstance(qsl, torch.Tensor) and qsl.dim() >= 1 else 1
        )
        self._tokens_per_request = max(
            1, self._template_num_tokens // self._template_bs)
        # Warn-once set for unknown-field classification.
        self._warned_fields: set = set()
        # key_hash -> PrewarmEntry. Keyed by hash (not num_tokens) because
        # that is all forward() has at hit time.
        self._entries: Dict[int, PrewarmEntry] = {}

    @property
    def tokens_per_request(self) -> int:
        """Tokens per request derived from the template (verify=8, decode=1)."""
        return self._tokens_per_request

    def _requests_for(self, n: int) -> int:
        """Request count bs_N = N / tokens_per_request for target shape N.

        Raises ValueError when N is not divisible — such a shape cannot
        exist under the per-request convention (prewarm() filters these
        upfront; this is the last line of defense).
        """
        tpr = self._tokens_per_request
        if tpr <= 0 or n % tpr != 0:
            raise ValueError(
                f"num_tokens={n} is not divisible by tokens_per_request="
                f"{tpr}; not a valid per-request shape"
            )
        return n // tpr

    # ── input synthesis ────────────────────────────────────────────────────

    def _template_field_names(self) -> List[str]:
        """All public, non-callable attribute names visible on the template.

        Covers dataclass fields *and* ad-hoc attributes (callers may use the
        ForwardBatchInfo class itself as a mutable namespace, where fields
        only exist once assigned).
        """
        names = set()
        if dataclasses.is_dataclass(self._template):
            names.update(f.name for f in dataclasses.fields(self._template))
        for name in dir(self._template):
            if name.startswith("_"):
                continue
            value = getattr(self._template, name, None)
            if callable(value):
                continue
            names.add(name)
        return sorted(names)

    def _synthesize(
        self, num_tokens: int
    ) -> Tuple[Any, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor],
               Dict[str, Any], List[Any]]:
        """Build all capture inputs for one target shape.

        Returns ``(fbi, input_ids, positions, staging, persistent_addrs,
        persistent_refs)``. ``fbi`` is a *fresh object* (the template is
        never mutated): request fields bound to staging buffers, persistent
        fields referencing the template objects, overrides/ignored fields
        set to None.
        """
        n = int(num_tokens)

        # Bypass __init__: ForwardBatchInfo has required fields the template
        # may legitimately lack. Copying "exactly what the template has"
        # keeps the captured graph's view of fbi identical to a real
        # forward's.
        fbi = ForwardBatchInfo.__new__(ForwardBatchInfo)
        for name in self._template_field_names():
            # Only replicate attributes the template actually HAS: a field
            # never assigned must stay *absent* (not None) so hasattr()
            # checks inside model code see exactly what a real forward sees.
            if hasattr(self._template, name):
                setattr(fbi, name, getattr(self._template, name))

        staging: Dict[str, torch.Tensor] = {}
        persistent_addrs: Dict[str, Any] = {}
        persistent_refs: List[Any] = []

        # Request count for the target shape (prewarm() pre-filters
        # indivisible N; _requests_for re-checks).
        bs_n = self._requests_for(n)
        n0 = self._template_num_tokens
        bs0 = self._template_bs

        # ── non-fbi request tensors ──
        # Zeros (not empty): token id 0 / position 0 are always valid table
        # indices, so an optional warm run never reads garbage indices.
        staging["input_ids"] = torch.zeros(
            (n,), dtype=self._input_ids_dtype, device=self._device)
        staging["positions"] = torch.zeros(
            (n,), dtype=self._positions_dtype, device=self._device)

        # ── unified field walk: classify, then synthesize or reference ──
        for name in self._template_field_names():
            # Accuracy-debug overrides (clean topology) and ignored fields
            # (mask, see _IGNORED_FIELDS): force None, never staged/bound.
            if name in _OVERRIDE_FIELDS or name in _IGNORED_FIELDS:
                if hasattr(fbi, name):
                    setattr(fbi, name, None)
                continue
            if not hasattr(fbi, name):
                continue
            value = getattr(fbi, name)
            if value is None:
                continue

            # List fields (per-layer KV pools etc.) are always persistent.
            if isinstance(value, (list, tuple)):
                persistent_addrs[name] = _ptr_snapshot(value)
                persistent_refs.append(value)
                continue
            if not isinstance(value, torch.Tensor):
                continue  # scalar: keep template value (num_tokens handled below)
            if value.dim() == 0:
                # 0-dim scalar tensor: nothing to scale, treat as persistent.
                persistent_addrs[name] = _ptr_snapshot(value)
                persistent_refs.append(value)
                continue

            dim0 = int(value.shape[0])
            category = _classify_tensor_field(name, dim0, n0, bs0)

            # Warn once per unknown field so it gets whitelisted eventually.
            known = (name in _TOKEN_SCALED_FIELDS or name in _REQUEST_FIELDS
                     or name in _PERSISTENT_FIELDS)
            if not known and name not in self._warned_fields:
                self._warned_fields.add(name)
                print(
                    f"[PREWARM][WARN] unknown fbi tensor field '{name}' "
                    f"(dim0={dim0}) classified as '{category}' by template "
                    f"geometry (n0={n0}, bs0={bs0}). Add it to a whitelist "
                    f"in prewarm.py to silence this.",
                    flush=True,
                )

            if category == "token":
                # Per-token: dim0 scales to N, trailing dims from template.
                buf = torch.zeros(
                    (n, *value.shape[1:]), dtype=value.dtype,
                    device=value.device)
                staging[name] = buf
                setattr(fbi, name, buf)
            elif category == "request":
                # Per-request: dim0 = bs_N (e.g. verify N=16, tpr=8 -> [2]).
                buf = torch.zeros(
                    (bs_n, *value.shape[1:]), dtype=value.dtype,
                    device=value.device)
                staging[name] = buf
                setattr(fbi, name, buf)
            else:
                # Persistent: keep the template reference (already copied
                # onto fbi), snapshot addresses for per-hit verification.
                # Never copied — every prewarmed graph must bind the same
                # pools the real runs use.
                persistent_addrs[name] = _ptr_snapshot(value)
                persistent_refs.append(value)

        # block_tables warm-run content: mirror the template (row0->blk0,
        # rest -1) so an optional warm run exercises realistic paging.
        tmpl_bt = getattr(self._template, "block_tables", None)
        if isinstance(tmpl_bt, torch.Tensor) and "block_tables" in staging \
                and tmpl_bt.shape == staging["block_tables"].shape:
            staging["block_tables"].copy_(tmpl_bt)

        # ── scalar fields ──
        if hasattr(fbi, "num_tokens"):
            fbi.num_tokens = n
        # batch_size/seq_len scalars (ForwardBatchInfo has neither today;
        # kept for future/SGLang-extended fbi): must follow per-request
        # semantics, otherwise compute_graph_cache_key's bs/sl dimensions
        # diverge and the prewarmed key never matches a real forward.
        if hasattr(fbi, "batch_size"):
            fbi.batch_size = bs_n
        if hasattr(fbi, "seq_len"):
            fbi.seq_len = self._tokens_per_request

        return fbi, staging["input_ids"], staging["positions"], \
            staging, persistent_addrs, persistent_refs

    # ── main entry ─────────────────────────────────────────────────────────

    def prewarm(
        self,
        batch_sizes: List[int],
        *,
        warm_run: bool = False,
        pin: bool = True,
        min_free_mb: int = 0,
    ) -> PrewarmReport:
        """Capture + compile + cache one graph per size in ``batch_sizes``.

        Best-effort per shape: a failure is recorded in the report and that
        shape simply falls back to on-demand building at first forward.

        Parameters
        ----------
        warm_run : bool
            Replay each freshly built graph once to pre-upload the runtime
            device context (graphContexts[graphId]) and preload kernel
            binaries, so even the first timed iteration is steady-state.
            Static graphs also calibrate their fixed queues here; cached
            calibration is reused. Build-only prewarm never runs the graph.
            WARNING 1: with TP>1 the replay is collective (shmem
            all_reduce); ALL ranks must call prewarm(warm_run=True) with the
            SAME list in the SAME order.
            WARNING 2: the replay writes garbage into the KV slots pointed
            to by the staging slot_mapping (zeros => slot 0). Must stay OFF
            for serving.
        pin : bool
            Pin prewarmed keys in the ModelCache so later unrelated shapes
            can never FIFO-evict them.
        min_free_mb : int
            Memory guard (0 = off): before each shape, query device free
            memory (torch.npu.mem_get_info, which includes C++ aclrtMalloc
            usage unlike memory_allocated); stop prewarming below the
            threshold. Remaining shapes fall back to on-demand build.
        """
        report = PrewarmReport(requested=[int(b) for b in batch_sizes])
        cache = self._model.model_cache

        # One-time weight finalization (MLA derived weights + shared MoE
        # workspace). Idempotent; otherwise the first shape pays it inside
        # __capture anyway.
        self._model._prepare_runtime_weights()

        # Grow capacity BEFORE inserting so the prewarm loop itself never
        # triggers eviction (+4 leaves room for MTP/misc shapes).
        unique_sizes = sorted({int(b) for b in batch_sizes if int(b) > 0})
        cache.set_capacity(max(cache.capacity, len(self._entries) + len(unique_sizes) + 4))

        mem_before = torch.npu.memory_allocated()
        built_graphs: List[Tuple[int, Any]] = []

        for n in unique_sizes:
            # ── per-request representability filter ──
            # N must be a multiple of tokens_per_request (verify flow tpr=8
            # => only 8,16,24,... exist); others are skipped, not failed.
            if n % self._tokens_per_request != 0:
                report.skipped.append(n)
                print(
                    f"[PREWARM] bs={n} skipped (not divisible by "
                    f"tokens_per_request={self._tokens_per_request}, invalid "
                    f"per-request shape)",
                    flush=True,
                )
                continue
            # ── memory guard: stop when free memory runs low ──
            # Remaining sizes are "not attempted" (skipped semantics), not
            # failed — first forward builds them on demand.
            if min_free_mb > 0 and hasattr(torch.npu, "mem_get_info"):
                free_bytes, _total = torch.npu.mem_get_info()
                free_mb = free_bytes / (1024 * 1024)
                if free_mb < min_free_mb:
                    attempted = (set(report.built) | set(report.skipped)
                                 | {f[0] for f in report.failed})
                    remaining = [m for m in unique_sizes if m not in attempted]
                    print(
                        f"[PREWARM][WARN] device free {free_mb:.0f}MB < "
                        f"min_free_mb={min_free_mb}, stopping prewarm; "
                        f"remaining sizes fall back to on-demand build: "
                        f"{remaining}",
                        flush=True,
                    )
                    break
            t0 = time.perf_counter()
            try:
                fbi, input_ids, positions, staging, p_addrs, p_refs = \
                    self._synthesize(n)
                # Same key function forward() uses => keys align by
                # construction.
                key = compute_graph_cache_key(fbi, input_ids)
                if key in cache:
                    # A graph for this shape already exists (earlier prewarm
                    # or on-demand build). We cannot retrofit staging onto a
                    # graph bound to unknown addresses, so leave it
                    # unmanaged.
                    if warm_run and key.hash() in self._entries:
                        built_graphs.append((n, cache.get_graph(key)))
                    report.skipped.append(n)
                    print(f"[PREWARM] bs={n} skipped (already cached, "
                          f"key hash={key.hash()})", flush=True)
                    continue

                # The exact code path a real first-forward takes — this is
                # what makes prewarmed results bit-identical to on-demand
                # ones.
                graph, key = self._model.build_graph_for(fbi, input_ids, positions)
                key_hash = key.hash()

                self._entries[key_hash] = PrewarmEntry(
                    key=key,
                    num_tokens=n,
                    staging=staging,
                    persistent_addrs=p_addrs,
                    persistent_refs=p_refs,
                )
                if pin:
                    cache.pin(key_hash)

                elapsed = time.perf_counter() - t0
                report.built.append(n)
                report.per_shape_seconds[n] = elapsed
                report.key_hashes[n] = key_hash
                built_graphs.append((n, graph))
                print(f"[PREWARM] bs={n} built in {elapsed:.2f}s "
                      f"(key hash={key_hash})", flush=True)
            except Exception as exc:  # noqa: BLE001 — best-effort per shape
                report.failed.append((n, repr(exc)))
                print(f"[PREWARM][ERROR] bs={n} failed: {exc!r}", flush=True)
                traceback.print_exc()

        # ── optional warm replay ──
        if warm_run and built_graphs:
            _dist_barrier()  # keep ranks lockstep around collective replays
            t0 = time.perf_counter()
            for n, graph in built_graphs:
                # Staging content is already harmless (zeros / cloned
                # block_tables); just replay.
                if getattr(graph, "_static_scheduling", False):
                    report.static_tuning[n] = graph._warmup_static()
                else:
                    graph.run()
                torch.npu.synchronize()
                print(f"[PREWARM] bs={n} warm run done", flush=True)
            report.warm_run_seconds = time.perf_counter() - t0
            _dist_barrier()

        report.mem_delta_bytes = torch.npu.memory_allocated() - mem_before
        print(f"[PREWARM] {report.summary()}", flush=True)
        return report

    # ── hit-path support (called from Glm52MegaKernel.forward) ─────────────

    def sync_inputs(
        self,
        key_hash: int,
        forward_batch_info: Any,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> bool:
        """Refresh a prewarmed graph's bound buffers with this step's inputs.

        Returns False when ``key_hash`` is not prewarm-managed (on-demand
        graph — the caller's tensors are already the bound ones). Raises
        RuntimeError on persistent-address drift or request-tensor shape
        mismatch (see :func:`_copy_into`).
        """
        entry = self._entries.get(key_hash)
        if entry is None:
            return False

        # ① Verify persistent bindings FIRST: the graph hard-reads these
        #    addresses; a swapped pool would silently produce wrong results.
        for name, expected in entry.persistent_addrs.items():
            actual = _ptr_snapshot(getattr(forward_batch_info, name, None))
            if actual != expected:
                raise RuntimeError(
                    f"[prewarm] persistent tensor '{name}' address changed "
                    f"(bound={expected}, current={actual}). The cached graph "
                    f"is hard-bound to the addresses captured at prewarm time; "
                    f"call clear_graph_cache() and re-prewarm with the new "
                    f"pools."
                )

        # ② Copy request-level inputs into staging (skipped when the caller
        #    already writes in place). Current-stream D2D => ordered before
        #    graph.run() on the same stream.
        _copy_into(entry.staging["input_ids"], input_ids, "input_ids")
        _copy_into(entry.staging["positions"], positions, "positions")
        for name, dst in entry.staging.items():
            if name in ("input_ids", "positions"):
                continue
            src = getattr(forward_batch_info, name, None)
            if src is None:
                # Optional field the caller left unset: staging keeps the
                # previous step's content (matches the capture-time state
                # where the field was present-but-dummy).
                continue
            _copy_into(dst, src, name)
        return True

    # ── lifecycle ──────────────────────────────────────────────────────────

    def discard_entry(self, key_hash: int) -> None:
        """Drop one entry (invoked by the ModelCache eviction callback)."""
        entry = self._entries.pop(key_hash, None)
        if entry is not None:
            self._model.model_cache.unpin(key_hash)

    def clear_entries(self) -> None:
        """Drop all entries and unpin their keys (staging buffers freed)."""
        for key_hash in list(self._entries):
            self.discard_entry(key_hash)

    @property
    def entries(self) -> Dict[int, PrewarmEntry]:
        return self._entries


def _dist_barrier() -> None:
    """Best-effort torch.distributed barrier (no-op when uninitialized)."""
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
    except Exception:  # noqa: BLE001 — barrier is advisory only
        pass