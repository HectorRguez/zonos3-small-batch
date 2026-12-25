"""Physical TTS-only MoE expert pruning for Zyphra/ZONOS3-Small (NVFP4).

Removes non-TTS (Chat / ASR / dead) and coldest tail experts per layer while keeping the
original QAT NVFP4 quantization bit-exact on every retained expert:
  - `lm_experts_nvfp4.safetensors`: physically sliced to `[K_l, ...]` per layer `l=1..47`
  - `lm_dense.safetensors`: drops unused `head.text` (200.6 MiB), sets `l{l}.router_bias[pruned] = 1e9`
    (upstream `route` computes `logit - bias`, so pruned experts can never enter top-8 and softmax runs
    unbiased over the 8 selected live experts), and adds `l{l}.kept_experts` (`int32 [K_l]`) and
    `l{l}.expert_remap` (`int32 [256]`, mapping original expert ID -> compact index `0..K_l-1`, or `-1`).
  - `config.json`: preserves upstream `model`/`codec`/`dequantizer` fields and appends `"pruning"` metadata.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from .nvfp4_cache import EXPERT_TENSORS

PRUNING_FORMAT_VERSION = "mech_interp_tts_union_v1"
PRUNED_BIAS_VALUE = 1e9


def build_pruning_mask(
    importance: np.ndarray,
    target_avg_experts: int,
    *,
    min_per_layer: int = 64,
) -> np.ndarray:
    """Build a boolean `[L, E]` keep mask allocating variable `K_l` experts per layer.

    Reserves the top `min_per_layer` experts in every layer, then greedily assigns the remaining
    `L * (target_avg_experts - min_per_layer)` expert slots to the highest normalized-importance
    `(layer, expert)` pairs globally.
    """
    imp = np.asarray(importance, dtype=np.float64)
    if imp.ndim != 2:
        raise ValueError(f"Expected 2D importance [L, E], got shape {imp.shape}")
    n_layers, n_experts = imp.shape
    if not (1 <= min_per_layer <= target_avg_experts <= n_experts):
        raise ValueError(
            f"Invalid bounds: min_per_layer={min_per_layer}, target_avg_experts={target_avg_experts}, "
            f"n_experts={n_experts}"
        )

    # Normalize per layer so each layer competes on equal scale
    row_sums = np.maximum(imp.sum(axis=1, keepdims=True), 1e-12)
    scores = imp / row_sums

    keep = np.zeros((n_layers, n_experts), dtype=bool)
    for l in range(n_layers):
        top_min = np.argsort(-scores[l], kind="stable")[:min_per_layer]
        keep[l, top_min] = True
        scores[l, top_min] = -1.0

    rem = n_layers * (target_avg_experts - min_per_layer)
    if rem > 0:
        flat_order = np.argsort(-scores.reshape(-1), kind="stable")[:rem]
        keep.reshape(-1)[flat_order] = True

    return keep


def kept_and_remap_from_mask(keep_row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(kept_experts [K_l] int32, expert_remap [E] int32)` for one MoE layer."""
    row = np.asarray(keep_row, dtype=bool)
    kept = np.flatnonzero(row).astype(np.int32)
    remap = np.full(row.shape[0], -1, dtype=np.int32)
    remap[kept] = np.arange(kept.size, dtype=np.int32)
    return kept, remap


def _sha256_file(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _load_safetensors(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    from safetensors import safe_open

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        for k in f.keys():
            tensors[k] = f.get_tensor(k)
    return tensors, meta


def prune_nvfp4_checkpoint(
    src_artifact: str | Path,
    dst_root: str | Path,
    keep_mask: np.ndarray,
    *,
    calibration_summary: dict | None = None,
    include_full_decoder: bool = True,
) -> dict:
    """Physically slice a ZONOS3-Small NVFP4 artifact into a TTS-only pruned checkpoint under `dst_root/zonos3/`.

    Leaves every retained expert's NVFP4 packed codes, FP8 E4M3 block scales, and FP32 global scales
    bit-for-bit identical to the source checkpoint.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    src_dir = Path(src_artifact)
    dst_root_p = Path(dst_root)
    dst_dir = dst_root_p / "zonos3"
    dst_dir.mkdir(parents=True, exist_ok=True)

    cfg_meta = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    model_cfg = cfg_meta["model"]
    n_layers = int(model_cfg["n_layers"])
    moe_layers = list(range(int(model_cfg.get("moe_start_from_layer", 1)), n_layers))
    n_experts = int(model_cfg["moe_n_experts"])

    mask = np.asarray(keep_mask, dtype=bool)
    if mask.shape != (len(moe_layers), n_experts):
        raise ValueError(f"keep_mask shape {mask.shape} != expected {(len(moe_layers), n_experts)}")

    dense_tensors, dense_meta = _load_safetensors(src_dir / "lm_dense.safetensors")
    dense_tensors.pop("head.text", None)

    experts_per_layer: list[int] = []
    kept_map: dict[int, list[int]] = {}
    for li, l in enumerate(moe_layers):
        kept, remap = kept_and_remap_from_mask(mask[li])
        if kept.size < int(model_cfg.get("moe_router_topk", 8)):
            raise ValueError(f"Layer {l} keeps only {kept.size} experts (< top_k)")
        experts_per_layer.append(int(kept.size))
        kept_map[l] = kept.tolist()

        rb_key = f"l{l}.router_bias"
        rb = dense_tensors[rb_key].clone()
        rb[torch.from_numpy(~mask[li])] = PRUNED_BIAS_VALUE
        dense_tensors[rb_key] = rb
        dense_tensors[f"l{l}.kept_experts"] = torch.from_numpy(kept)
        dense_tensors[f"l{l}.expert_remap"] = torch.from_numpy(remap)

    dense_meta["pruning_format"] = PRUNING_FORMAT_VERSION
    dense_meta["tts_only"] = "true"
    save_file(dense_tensors, str(dst_dir / "lm_dense.safetensors"), metadata=dense_meta)
    del dense_tensors

    pruned_experts: dict[str, torch.Tensor] = {}
    with safe_open(str(src_dir / "lm_experts_nvfp4.safetensors"), framework="pt", device="cpu") as ef:
        exp_meta = dict(ef.metadata() or {})
        for li, l in enumerate(moe_layers):
            kept_t = torch.tensor(kept_map[l], dtype=torch.long)
            for suffix in EXPERT_TENSORS:
                key = f"l{l}.{suffix}"
                pruned_experts[key] = ef.get_tensor(key).index_select(0, kept_t)
    exp_meta["pruning_format"] = PRUNING_FORMAT_VERSION
    save_file(pruned_experts, str(dst_dir / "lm_experts_nvfp4.safetensors"), metadata=exp_meta)
    del pruned_experts

    # Copy auxiliary TTS-only files (skip codec_encoder.safetensors & teacher.safetensors)
    aux_files = ["tokenizer.json", "refcomp.safetensors", "wave_encoder.safetensors"]
    if include_full_decoder and (src_dir / "codec_decoder.safetensors").is_file():
        aux_files.append("codec_decoder.safetensors")
    for fname in aux_files:
        src_f = src_dir / fname
        if src_f.is_file():
            shutil.copy2(src_f, dst_dir / fname)

    total_kept = int(sum(experts_per_layer))
    total_orig = len(moe_layers) * n_experts
    disabled = ["text_chat", "asr", "audio_captioning", "raw_text", "codec_encoder", "teacher", "head_text"]
    if not include_full_decoder:
        disabled.append("codec_decoder_full")

    cfg_meta["experts"] = ["nvfp4"]
    cfg_meta["pruning"] = {
        "format": PRUNING_FORMAT_VERSION,
        "base_model": "Zyphra/ZONOS3-Small",
        "total_experts_original": total_orig,
        "total_experts_kept": total_kept,
        "pruned_fraction": round(1.0 - total_kept / total_orig, 6),
        "avg_experts_per_layer": round(total_kept / len(moe_layers), 2),
        "min_experts_per_layer": min(experts_per_layer),
        "max_experts_per_layer": max(experts_per_layer),
        "experts_per_layer": experts_per_layer,
        "router_bias_mask_value": PRUNED_BIAS_VALUE,
        "disabled_capabilities": disabled,
    }
    cfg_text = json.dumps(cfg_meta, indent=2) + "\n"
    (dst_dir / "config.json").write_text(cfg_text, encoding="utf-8")
    # Also write root config.json so Hugging Face Hub tracks downloads for this repository
    (dst_root_p / "config.json").write_text(cfg_text, encoding="utf-8")

    manifest = {}
    for p in sorted(dst_dir.iterdir()):
        if p.is_file() and p.name != "manifest.json":
            manifest[p.name] = {"bytes": p.stat().st_size, "sha256": _sha256_file(p)}
    (dst_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")

    pruning_manifest = {
        "pruning": cfg_meta["pruning"],
        "kept_experts_by_layer": {str(l): kept_map[l] for l in moe_layers},
        "files": manifest,
        "calibration": calibration_summary or {},
    }
    (dst_root_p / "pruning_manifest.json").write_text(
        json.dumps(pruning_manifest, indent=2) + "\n", encoding="utf-8"
    )
    return pruning_manifest


def verify_pruned_checkpoint(dst_root: str | Path) -> dict:
    """Verify tensor shapes, router bias masks and remap invariants (not the SHA-256 digests in manifest.json)."""
    from safetensors import safe_open

    dst_root_p = Path(dst_root)
    dst_dir = dst_root_p / "zonos3" if (dst_root_p / "zonos3").is_dir() else dst_root_p
    cfg = json.loads((dst_dir / "config.json").read_text(encoding="utf-8"))
    pr = cfg["pruning"]
    model_cfg = cfg["model"]
    moe_layers = list(range(int(model_cfg.get("moe_start_from_layer", 1)), int(model_cfg["n_layers"])))
    n_experts = int(model_cfg["moe_n_experts"])

    with safe_open(str(dst_dir / "lm_dense.safetensors"), framework="pt", device="cpu") as df, \
            safe_open(str(dst_dir / "lm_experts_nvfp4.safetensors"), framework="pt", device="cpu") as ef:
        assert "head.audio" in df.keys(), "Missing head.audio"
        assert "head.text" not in df.keys(), "head.text should be removed"
        total_kept = 0
        for li, l in enumerate(moe_layers):
            k_l = pr["experts_per_layer"][li]
            total_kept += k_l
            kept = df.get_tensor(f"l{l}.kept_experts")
            remap = df.get_tensor(f"l{l}.expert_remap")
            rb = df.get_tensor(f"l{l}.router_bias").float()
            assert kept.shape == (k_l,) and kept.dtype == torch.int32
            assert remap.shape == (n_experts,) and remap.dtype == torch.int32
            # Verify remap bijection & router_bias masking on all pruned indices
            live = remap >= 0
            assert int(live.sum().item()) == k_l
            assert torch.equal(torch.nonzero(live, as_tuple=False).squeeze(-1).to(torch.int32), kept)
            assert torch.equal(remap[kept.long()], torch.arange(k_l, dtype=torch.int32))
            assert bool((rb[~live] >= PRUNED_BIAS_VALUE * 0.5).all().item()), f"Layer {l} pruned bias not masked"
            for suffix in ("w13.packed", "w13.block_scale", "w13.global_scale", "w2.packed", "w2.block_scale", "w2.global_scale"):
                t = ef.get_tensor(f"l{l}.{suffix}")
                assert t.shape[0] == k_l, f"Layer {l} {suffix}: {t.shape[0]} != {k_l}"
        assert total_kept == pr["total_experts_kept"]

    return {
        "total_experts_kept": total_kept,
        "experts_bytes": (dst_dir / "lm_experts_nvfp4.safetensors").stat().st_size,
        "dense_bytes": (dst_dir / "lm_dense.safetensors").stat().st_size,
    }
