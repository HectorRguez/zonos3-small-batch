"""Disk cache for repacked NVFP4 expert weights (cuts load_lm_s from ~23s to ~3s)."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import inspect
import logging
import os
from pathlib import Path

import torch

log = logging.getLogger(__name__)

# Bump if the repacked blob layout or prepare_nvfp4_moe_weights contract changes
CACHE_LAYOUT_VERSION = "v2"
# Tensors of one layer in the checkpoint, in the argument order of the `prepare_*_weights` functions
EXPERT_TENSORS = ("w13.packed", "w13.block_scale", "w13.global_scale", "w2.packed", "w2.block_scale", "w2.global_scale")
REPACKED_TENSORS = ("blob", "gate_up_scale", "down_scale")


def read_experts(experts, layer: int) -> list[torch.Tensor]:
    """The six NVFP4 expert tensors of one layer of an open checkpoint file."""
    return [experts.read(f"l{layer}.{name}") for name in EXPERT_TENSORS]


def _kernel_signature(prepare_fn) -> str:
    """Hash prepare_nvfp4_moe_weights source so upstream layout changes invalidate old caches."""
    return hashlib.sha256(inspect.getsource(prepare_fn).encode("utf-8")).hexdigest()[:12]


def load_or_build_repacked_nvfp4(seg, moe_layers: list[int], experts_path: Path, cache_path: Path) -> None:
    """Fill `seg.layers[l].nvfp4` straight from the cache, or repack the checkpoint once and save it."""
    from zonos3 import safetensors
    from zonos3.kernels.nvfp4_moe import (
        HISTORY_EXPERTS,
        NEXT_WEIGHT_WORDS,
        nvfp4_moe_workspace,
        prepare_nvfp4_moe_weights,
    )
    from zonos3.lm import _load

    device = seg.device
    src_stat = experts_path.stat()
    kern_sig = _kernel_signature(prepare_nvfp4_moe_weights)
    sig = f"{CACHE_LAYOUT_VERSION}:{kern_sig}:{src_stat.st_size}:{int(src_stat.st_mtime)}:{len(moe_layers)}"
    workspace = nvfp4_moe_workspace(device)

    def _try_load_cached() -> bool:
        if not cache_path.is_file():
            return False
        try:
            with safetensors.open(cache_path) as f:
                if f.metadata.get("sig") != sig:
                    return False
                for l in moe_layers:
                    seg.layers[l].nvfp4 = {
                        **{name: _load(f, f"l{l}.{name}", device) for name in REPACKED_TENSORS},
                        "expert_history": torch.cat([
                            torch.full((HISTORY_EXPERTS,), -1, dtype=torch.int32, device=device),
                            torch.zeros(NEXT_WEIGHT_WORDS, dtype=torch.int32, device=device),
                        ]),
                        **workspace,
                    }
            return True
        except Exception as exc:
            log.warning("Ignoring unreadable/stale NVFP4 cache at %s: %s", cache_path, exc)
            return False

    if _try_load_cached():
        return

    # Cache miss: repack from raw checkpoint; serialize cache writes across workers on shared volumes.
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    lock_fd = None
    try:
        lock_fd = open(cache_path.with_suffix(".lock"), "wb")
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
        # Re-check after acquiring lock in case a sibling worker just populated the cache
        if _try_load_cached():
            return
    except OSError as exc:
        log.warning("Could not lock NVFP4 cache dir (%s); proceeding without cross-process lock", exc)
        if lock_fd is not None:
            lock_fd.close()
            lock_fd = None

    try:
        with safetensors.open(experts_path) as experts:
            for l in moe_layers:
                seg.layers[l].nvfp4 = prepare_nvfp4_moe_weights(
                    *read_experts(experts, l), device=device, interleaved_up_gate=True
                )
        # Write the cache under a per-process name; a failed write only costs the next boot a repack
        tmp = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.part")
        try:
            repacked = {f"l{l}.{name}": seg.layers[l].nvfp4[name] for l in moe_layers for name in REPACKED_TENSORS}
            safetensors.write(tmp, repacked, metadata={"sig": sig})
            os.replace(tmp, cache_path)
        except OSError as exc:
            log.warning("Failed to write NVFP4 cache at %s (continuing uncached): %s", cache_path, exc)
            for p in (tmp, Path(f"{tmp}.partial")):  # upstream write() fills "<name>.partial" first
                with contextlib.suppress(OSError):
                    p.unlink()
    finally:
        if lock_fd is not None:
            lock_fd.close()
