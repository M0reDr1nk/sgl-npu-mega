"""Disk cache for TPOT41 packed target weights.

The sym-288 MoE pack and the PA attention pack are deterministic for a
checkpoint, TP rank, and pack layout. They do not depend on the request, so a
later server start can reload the packed tensors instead of converting them
again. Scratch buffers and kernel pointer tables are rebuilt every process.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch

PACK_CACHE_VERSION = 1
# One TP8 rank stores about 36 GiB of packed target weights. Keep a margin so
# eight ranks can land on the same filesystem.
_MIN_FREE_BYTES = 320 * 1024**3


def _checkpoint_fingerprint(model_path: Path) -> str:
    index = model_path / "model.safetensors.index.json"
    digest = hashlib.sha256()
    digest.update(str(model_path.resolve()).encode())
    if index.is_file():
        digest.update(index.read_bytes())
        stat = index.stat()
        digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()[:16]


def _free_bytes(path: Path) -> int:
    probe = path if path.exists() else path.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    stat = os.statvfs(probe)
    return int(stat.f_bavail * stat.f_frsize)


def _writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        return os.access(path, os.W_OK)
    except OSError:
        return False


def default_cache_base(model_path: str | Path) -> Path:
    """Pick a cache root with enough free space for the packed TP8 weights."""
    model_path = Path(model_path)
    candidates = [
        model_path.resolve().parent / ".tpot41_pack_cache",
        Path.home() / ".cache" / "tpot41_pack_cache",
        Path("/tmp/tpot41_pack_cache"),
    ]
    for candidate in candidates:
        if _writable_dir(candidate) and _free_bytes(candidate) >= _MIN_FREE_BYTES:
            return candidate
    for candidate in candidates:
        if _writable_dir(candidate):
            return candidate
    return Path("/tmp/tpot41_pack_cache")


class PackCache:
    """Per-rank cache of one target layer's packed weights."""

    def __init__(self, root: Path, manifest: dict[str, Any]):
        self.root = root
        self.manifest = manifest

    @classmethod
    def open(
        cls,
        model_path: str | Path,
        rank: int,
        *,
        world: int,
        flags: dict[str, Any],
    ) -> "PackCache | None":
        configured = os.environ.get("MK_TPOT41_PACK_CACHE", "")
        if configured in ("0", "off", "false"):
            return None
        model_path = Path(model_path)
        base = Path(configured) if configured else default_cache_base(model_path)
        fingerprint = _checkpoint_fingerprint(model_path)
        root = base / fingerprint / f"v{PACK_CACHE_VERSION}" / f"rank{rank}"
        manifest = {
            "version": PACK_CACHE_VERSION,
            "model": str(model_path.resolve()),
            "fingerprint": fingerprint,
            "rank": int(rank),
            "world": int(world),
            "flags": flags,
        }
        root.mkdir(parents=True, exist_ok=True)
        for stale in root.glob("*.tmp"):
            stale.unlink(missing_ok=True)
        manifest_path = root / "manifest.json"
        if manifest_path.is_file():
            try:
                saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                saved = None
            if saved != manifest:
                for stale in root.glob("layer*.pt"):
                    stale.unlink(missing_ok=True)
        _atomic_write_text(manifest_path, json.dumps(manifest, sort_keys=True))
        return cls(root, manifest)

    def layer_path(self, layer_id: int) -> Path:
        return self.root / f"layer{layer_id:02d}.pt"

    def load_layer(self, layer_id: int, device: torch.device) -> dict[str, torch.Tensor] | None:
        path = self.layer_path(layer_id)
        if not path.is_file():
            return None
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            return None
        if not isinstance(payload, dict) or not payload:
            return None
        loaded: dict[str, torch.Tensor] = {}
        for name, tensor in payload.items():
            if not isinstance(tensor, torch.Tensor):
                return None
            loaded[name] = tensor.to(device=device).contiguous()
        return loaded

    def save_layer(self, layer_id: int, tensors: dict[str, torch.Tensor]) -> None:
        path = self.layer_path(layer_id)
        tmp = path.with_suffix(".pt.tmp")
        cpu_payload = {
            name: tensor.detach().to("cpu").contiguous() for name, tensor in tensors.items()
        }
        torch.save(cpu_payload, tmp)
        tmp.replace(path)


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
