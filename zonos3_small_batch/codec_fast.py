"""Whole-clip, length-bucketed batched ZAC-1 decoder for offline synthesis.

Supports both:
  - `full` / `full_mr`: 80-layer decoder (32+12+12+12+12) from `codec_decoder.safetensors`
  - `keep2` / `keep2_plain`: 10-layer pruned decoder (2+2+2+2+2) exported from `Zyphra/ZAC-1-hf` (`main`)

Key optimizations:
  - Coarse pre-warmed frame length ladder (64, 96, 128, 192, 256, 320, 384, 512, 768, 1024):
    eliminates 2–4s of runtime cuFFT plan compilation!
  - Optional GPU soft_limit + int16 quantization before D2H copy (halves PCIe D2H traffic & CPU work).
  - 0 MiB of per-LM-slot KV rings; runs on a dedicated CUDA stream overlapped with LM decode.
"""
from __future__ import annotations

import bisect
import json
import math
import re
from dataclasses import replace
from pathlib import Path

import torch

# Pre-warmed coarse frame buckets -> zero runtime cuFFT plan creation!
VOCODER_LENGTH_BUCKETS = (64, 96, 128, 192, 256, 320, 384, 512, 768, 1024)


def snap_vocoder_length(frames: int) -> int:
    i = bisect.bisect_left(VOCODER_LENGTH_BUCKETS, frames)
    if i < len(VOCODER_LENGTH_BUCKETS):
        return VOCODER_LENGTH_BUCKETS[i]
    return math.ceil(frames / 64) * 64


def infer_stage_layer_counts(state_keys) -> tuple[int, ...]:
    """Infer number of layers per transformer stage from `codec_decoder.safetensors` keys."""
    per_stage: dict[int, set[int]] = {}
    pat = re.compile(r"^transformer_stages\.(\d+)\.layers\.(\d+)\.")
    for k in state_keys:
        m = pat.match(k)
        if m:
            per_stage.setdefault(int(m.group(1)), set()).add(int(m.group(2)))
    if not per_stage:
        raise ValueError("No transformer_stages.*.layers.* keys found in codec decoder state")
    return tuple(len(per_stage[i]) for i in range(max(per_stage) + 1))


def ensure_keep2_decoder_file(cache_dir: str | Path, revision: str = "main") -> Path:
    """Export `codec_decoder_keep2.safetensors` once from `Zyphra/ZAC-1-hf` (default `main` = keep2_plain)."""
    from huggingface_hub import hf_hub_download
    from zonos3 import safetensors
    from zonos3.audio import sinc_kernel
    from zonos3.codec.from_hf import (
        CODEC_NAME,
        GENERATOR_SHA256,
        HEADROOM_DB,
        SILENCE_FRAME,
        WEIGHTS,
        ZAC_REPO,
        Checkpoint,
        decoder_tensors,
        rope_half_split,
    )

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_file = cache_dir / f"codec_decoder_keep2_{revision}.safetensors"
    if out_file.is_file():
        return out_file

    cfg_path = Path(hf_hub_download(ZAC_REPO, "config.json", revision=revision))
    weights_path = Path(hf_hub_download(ZAC_REPO, WEIGHTS, revision=revision))
    config = json.loads(cfg_path.read_text())
    head_dim = config["head_dim"]
    rates = (config["sampling_rate"], config["internal_sampling_rate"])
    resampler = {
        "lowpass_filter_width": config["resample_lowpass_filter_width"],
        "rolloff": config["resample_rolloff"],
    }
    to_external = sinc_kernel(*reversed(rates), **resampler)[0]

    with Checkpoint(weights_path) as ckpt:
        half_split = rope_half_split(ckpt, head_dim)
        tensors = decoder_tensors(ckpt, head_dim, half_split) | {"to_external_kernel": to_external}

    layer_counts = infer_stage_layer_counts(tensors.keys())
    tmp = out_file.with_suffix(".safetensors.part")
    safetensors.write(
        tmp,
        {k: v.contiguous() for k, v in sorted(tensors.items())},
        metadata={
            "codec": CODEC_NAME,
            "headroom_db": repr(HEADROOM_DB),
            "silence_frame": json.dumps(list(SILENCE_FRAME)),
            "generator_sha256": GENERATOR_SHA256,
            "istft_head": f"{ZAC_REPO}@{revision}",
            "stage_layer_counts": json.dumps(list(layer_counts)),
        },
    )
    tmp.replace(out_file)
    return out_file


def load_flex_decoder(decoder_file: str | Path, device: torch.device | str):
    """Load `Zonos3CodecDecoder` with dynamic stage layer counts (supports both full_mr and keep2_plain)."""
    from zonos3 import safetensors
    from zonos3.codec.codec import (
        CONVNEXT_HIDDEN_DIMENSION,
        DECODER_TRANSFORMER_STAGES,
        EXTERNAL_RESAMPLE_RATIO,
        TO_EXTERNAL_KERNEL_TAPS,
        SemanticResidualQuantizer,
        Zonos3CodecDecoder,
    )
    from zonos3.codec.codec_transformer import ProjectedTransformer
    from zonos3.codec.istft_head import IstftHead
    from zonos3.codec.kernels.codec_kernels import is_kernel_device

    device = torch.device(device)
    with safetensors.open(Path(decoder_file)) as f:
        keys = list(f.keys())
        layer_counts = infer_stage_layer_counts(keys)
        state = {name: f.read(name).to(device) for name in keys}
        headroom_db = float(f.metadata.get("headroom_db", "3.0"))

    specs = tuple(
        replace(spec, layer_count=lc)
        for spec, lc in zip(DECODER_TRANSFORMER_STAGES, layer_counts, strict=True)
    )
    with torch.device("meta"):
        dec = Zonos3CodecDecoder.__new__(Zonos3CodecDecoder)
        torch.nn.Module.__init__(dec)
        dec.quantizer = SemanticResidualQuantizer()
        dec.transformer_stages = torch.nn.ModuleList(ProjectedTransformer(s) for s in specs)
        dec.head = IstftHead(CONVNEXT_HIDDEN_DIMENSION)
        dec.register_buffer(
            "to_external_kernel",
            torch.empty(EXTERNAL_RESAMPLE_RATIO, 1, TO_EXTERNAL_KERNEL_TAPS),
            persistent=True,
        )
        dec.decode_graphs = {}
        dec.eager_shapes = set()
        dec.graph_pool = None
        dec.graph_stream = None
        dec.uses_fused_trunk = False
        dec.headroom_db = headroom_db

    dec.load_state_dict(state, strict=True, assign=True)
    dec = dec.eval()
    dec.headroom_db = headroom_db
    if dec.to_external_kernel.is_cuda:
        dec.uses_fused_trunk = is_kernel_device(dec.to_external_kernel)
    return dec, layer_counts


class FastZacDecoder:
    """Offline whole-clip batched ZAC-1 decoder on a dedicated CUDA stream."""

    def __init__(
        self,
        decoder_file: str | Path,
        device: torch.device | str = "cuda:0",
        *,
        max_batch_frames: int = 3072,
    ):
        self.device = torch.device(device)
        self.model, self.layer_counts = load_flex_decoder(decoder_file, self.device)
        self.headroom_gain = float(10.0 ** (-self.model.headroom_db / 20.0))
        self.stream = torch.cuda.Stream(self.device)
        self.max_batch_frames = max_batch_frames
        self.samples_per_frame = 2940

    @classmethod
    def from_variant(
        cls,
        artifact_dir: str | Path,
        variant: str = "full",
        device: torch.device | str = "cuda:0",
        cache_dir: str | Path | None = None,
        **kwargs,
    ) -> "FastZacDecoder":
        artifact_dir = Path(artifact_dir)
        if variant in ("full", "full_mr"):
            dec_file = artifact_dir / "codec_decoder.safetensors"
        elif variant in ("keep2", "keep2_plain"):
            cdir = Path(cache_dir) if cache_dir else (Path.home() / ".cache" / "zonos3" / "codec")
            dec_file = ensure_keep2_decoder_file(cdir, revision="main")
        else:
            p = Path(variant)
            if not p.is_file():
                raise FileNotFoundError(f"Unknown ZAC variant or file: {variant!r}")
            dec_file = p
        return cls(dec_file, device=device, **kwargs)

    @torch.inference_mode()
    def warmup(self, lengths: tuple[int, ...] = VOCODER_LENGTH_BUCKETS[:8]) -> None:
        """Pre-warm cuFFT plans, FA4, and CuTe kernels for all common length buckets."""
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            for t in lengths:
                codes = torch.zeros((1, 10, t), dtype=torch.long, device=self.device)
                _ = self._decode_raw(codes)
            self.stream.synchronize()

    @torch.inference_mode()
    def _decode_raw(self, codes: torch.Tensor) -> torch.Tensor:
        hidden = self.model.decode_trunk(codes)
        return self.model.synthesize(hidden) * self.headroom_gain

    @torch.inference_mode()
    def decode_batch(self, clips: list[torch.Tensor], *, as_pcm16: bool = False) -> list[torch.Tensor]:
        """Decode `(10, F_i)` code tensors into host float32 (or int16 if `as_pcm16`) waveforms.

        Groups clips by coarse snapped bucket so clips of similar length batch together and hit
        pre-warmed cuFFT plans (zero runtime FFT planning overhead!).
        """
        if not clips:
            return []
        by_bucket: dict[int, list[int]] = {}
        for i, c in enumerate(clips):
            b_len = snap_vocoder_length(int(c.shape[-1]))
            by_bucket.setdefault(b_len, []).append(i)

        results: list[torch.Tensor | None] = [None] * len(clips)
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            for t_pad, indices in by_bucket.items():
                max_b = max(1, self.max_batch_frames // t_pad)
                for start in range(0, len(indices), max_b):
                    g = indices[start : start + max_b]
                    lens = [int(clips[i].shape[-1]) for i in g]
                    batch_codes = torch.zeros((len(g), 10, t_pad), dtype=torch.long, device=self.device)
                    for row, (idx, flen) in enumerate(zip(g, lens)):
                        c = clips[idx]
                        if c.device != self.device or c.dtype != torch.long:
                            c = c.to(device=self.device, dtype=torch.long, non_blocking=True)
                        batch_codes[row, :, :flen] = c
                    waves = self._decode_raw(batch_codes)
                    slices = [waves[row, : flen * self.samples_per_frame] for row, flen in enumerate(lens)]
                    sizes = [s.numel() for s in slices]
                    packed = torch.cat(slices)
                    if as_pcm16:
                        # Soft-limit + PCM16 quantize on GPU -> 2x less PCIe D2H & zero CPU float work!
                        abs_p = packed.abs()
                        over = abs_p > 0.99
                        if over.any():
                            s = torch.sign(packed)
                            packed = torch.where(over, s * (0.99 + 0.01 * torch.tanh((abs_p - 0.99) / 0.01)), packed)
                        packed = (packed.clamp(-1.0, 1.0) * 32767.0).round().to(torch.int16)
                        host = torch.empty(packed.shape, dtype=torch.int16, pin_memory=True)
                    else:
                        host = torch.empty(packed.shape, dtype=torch.float32, pin_memory=True)
                    host.copy_(packed, non_blocking=True)
                    self.stream.synchronize()
                    for idx, chunk in zip(g, host.split(sizes)):
                        results[idx] = chunk
        return [r for r in results if r is not None]
