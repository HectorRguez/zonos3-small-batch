"""Fast disk cache for repacked NVFP4 expert weights (cuts load_lm_s from ~23s -> ~3s)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch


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
    sig = f"{src_stat.st_size}:{int(src_stat.st_mtime)}:{len(moe_layers)}"

    workspace = nvfp4_moe_workspace(device)
    nvfp4_moe_prefill_workspace(device)

    if cache_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        if meta.get("sig") == sig:
            with safetensors.open(cache_path) as f:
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
            return time.monotonic() - t0

    # Cache miss: repack from raw checkpoint and write cache file for subsequent cold boots
    cache_path.parent.mkdir(parents=True, exist_ok=True)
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

    tmp = cache_path.with_suffix(".safetensors.part")
    safetensors.write(tmp, to_save, metadata={"sig": sig})
    os.replace(tmp, cache_path)
    meta_path.write_text(json.dumps({"sig": sig}))
    del to_save
    return time.monotonic() - t0
