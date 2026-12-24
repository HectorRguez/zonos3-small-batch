"""Fast disk cache for repacked NVFP4 expert weights (cuts load_lm_s from ~23s -> ~3s)."""
from __future__ import annotations

import fcntl
import hashlib
import inspect
import json
import logging
import os
import time
from pathlib import Path

import torch

log = logging.getLogger(__name__)

# Bump if the repacked blob layout or prepare_nvfp4_moe_weights contract changes
CACHE_LAYOUT_VERSION = "v2"


def _kernel_signature(prepare_fn) -> str:
    """Hash prepare_nvfp4_moe_weights source so upstream layout changes invalidate old caches."""
    try:
        src = inspect.getsource(prepare_fn)
    except Exception:
        src = repr(prepare_fn)
    return hashlib.sha256(src.encode("utf-8")).hexdigest()[:12]


def load_or_build_repacked_nvfp4(
    lm,
    experts_path: Path,
    cache_path: Path,
    device: torch.device,
) -> float:
    """Load pre-packed NVFP4 blobs straight to GPU if cached, else repack once and save."""
    from zonos3 import safetensors
    from zonos3.kernels.nvfp4_moe import (
        HISTORY_EXPERTS,
        NEXT_WEIGHT_WORDS,
        nvfp4_moe_workspace,
        prepare_nvfp4_moe_weights,
        set_next_weight_prefetch,
    )
    from zonos3.kernels.nvfp4_moe_prefill import nvfp4_moe_prefill_workspace

    t0 = time.monotonic()
    seg = lm.first
    cfg = lm.cfg
    moe_layers = [l for l in range(seg.first, seg.last) if cfg.is_moe(l)]

    meta_path = cache_path.with_suffix(".json")
    src_stat = experts_path.stat()
    kern_sig = _kernel_signature(prepare_nvfp4_moe_weights)
    sig = f"{CACHE_LAYOUT_VERSION}:{kern_sig}:{src_stat.st_size}:{int(src_stat.st_mtime)}:{len(moe_layers)}"

    workspace = nvfp4_moe_workspace(device)
    nvfp4_moe_prefill_workspace(device)

    def _try_load_cached() -> bool:
        if not (cache_path.is_file() and meta_path.is_file()):
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("sig") != sig:
                return False
            with safetensors.open(cache_path) as f:
                if f.metadata.get("sig") != sig:
                    return False
                for l in moe_layers:
                    w = seg.layers[l]
                    b_info = f.info(f"l{l}.blob")
                    gs_info = f.info(f"l{l}.gate_up_scale")
                    ds_info = f.info(f"l{l}.down_scale")
                    blob = torch.empty(b_info.shape, dtype=b_info.dtype, device=device)
                    g_scale = torch.empty(gs_info.shape, dtype=gs_info.dtype, device=device)
                    d_scale = torch.empty(ds_info.shape, dtype=ds_info.dtype, device=device)
                    f.read_into(f"l{l}.blob", blob)
                    f.read_into(f"l{l}.gate_up_scale", g_scale)
                    f.read_into(f"l{l}.down_scale", d_scale)
                    w.nvfp4 = {
                        "blob": blob,
                        "gate_up_scale": g_scale,
                        "down_scale": d_scale,
                        "expert_history": torch.cat([
                            torch.full((HISTORY_EXPERTS,), -1, dtype=torch.int32, device=device),
                            torch.zeros(NEXT_WEIGHT_WORDS, dtype=torch.int32, device=device),
                        ]),
                        "accumulator": workspace["accumulator"],
                        "expert_scratch": workspace["expert_scratch"],
                        "counters": workspace["counters"],
                        "ctas": workspace["ctas"],
                    }
            for l in range(seg.first, seg.last - 1):
                if cfg.is_moe(l):
                    set_next_weight_prefetch(seg.layers[l].nvfp4, seg.layers[l + 1].mixer_in)
            return True
        except Exception as exc:
            log.warning("Ignoring unreadable/stale NVFP4 cache at %s: %s", cache_path, exc)
            return False

    if _try_load_cached():
        return time.monotonic() - t0

    # Cache miss: repack from raw checkpoint; serialize cache writes across workers on shared volumes.
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = cache_path.with_suffix(".lock")
    lock_fd = None
    try:
        lock_fd = open(lock_path, "wb")
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
        # Re-check after acquiring lock in case a sibling worker just populated the cache
        if _try_load_cached():
            return time.monotonic() - t0
    except OSError as exc:
        log.warning("Could not lock NVFP4 cache dir (%s); proceeding without cross-process lock", exc)
        if lock_fd is not None:
            lock_fd.close()
            lock_fd = None

    try:
        to_save: dict[str, torch.Tensor] = {}
        with safetensors.open(experts_path) as experts:
            for l in moe_layers:
                w = seg.layers[l]
                w.nvfp4 = prepare_nvfp4_moe_weights(
                    experts.read(f"l{l}.w13.packed"),
                    experts.read(f"l{l}.w13.block_scale"),
                    experts.read(f"l{l}.w13.global_scale"),
                    experts.read(f"l{l}.w2.packed"),
                    experts.read(f"l{l}.w2.block_scale"),
                    experts.read(f"l{l}.w2.global_scale"),
                    device=device,
                    interleaved_up_gate=True,
                )
                to_save[f"l{l}.blob"] = w.nvfp4["blob"].cpu()
                to_save[f"l{l}.gate_up_scale"] = w.nvfp4["gate_up_scale"].cpu()
                to_save[f"l{l}.down_scale"] = w.nvfp4["down_scale"].cpu()
        for l in range(seg.first, seg.last - 1):
            if cfg.is_moe(l):
                set_next_weight_prefetch(seg.layers[l].nvfp4, seg.layers[l + 1].mixer_in)

        # Write cache atomically with unique PID temp file; treat disk/IO errors as non-fatal
        pid = os.getpid()
        tmp = cache_path.with_name(f"{cache_path.name}.{pid}.part")
        meta_tmp = meta_path.with_name(f"{meta_path.name}.{pid}.part")
        try:
            safetensors.write(tmp, to_save, metadata={"sig": sig})
            os.replace(tmp, cache_path)
            meta_tmp.write_text(json.dumps({"sig": sig}), encoding="utf-8")
            os.replace(meta_tmp, meta_path)
        except OSError as exc:
            log.warning("Failed to write NVFP4 cache at %s (continuing uncached): %s", cache_path, exc)
            for p in (tmp, meta_tmp):
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
        finally:
            del to_save
    finally:
        if lock_fd is not None:
            try:
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
            finally:
                lock_fd.close()

    return time.monotonic() - t0
