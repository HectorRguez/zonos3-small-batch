"""Whole-clip, length-bucketed batched ZAC-1 decoder for offline synthesis.

Supports both:
  - `full` / `full_mr`: 80-layer decoder (32+12+12+12+12) from `codec_decoder.safetensors`
  - `keep2` / `keep2_plain`: 10-layer pruned decoder (2+2+2+2+2) exported from `Zyphra/ZAC-1-hf` (`main`)

How it works:
  - Clips are grouped by padded length (`VOCODER_LENGTH_BUCKETS`), which bounds the number of trunk graph shapes.
  - The trunk is causal and its hidden states are trimmed to each clip's length before `synthesize()`, so padding
    never reaches the audio.
  - Optional GPU soft_limit + int16 quantization before the D2H copy (half the PCIe traffic, less CPU work).
  - Runs on its own CUDA stream, overlapped with LM decode, without per-slot KV rings.
"""
from __future__ import annotations

import bisect
import fcntl
import json
import logging
import math
import os
import re
import threading
from dataclasses import replace
from pathlib import Path

import torch

log = logging.getLogger(__name__)

# Held for every CUDA graph capture and device-wide synchronize: the LM and the vocoder capture on their own threads,
# and CUDA refuses a device-wide synchronize while any stream is capturing.
CAPTURE_LOCK = threading.Lock()

# Padded clip lengths in frames
VOCODER_LENGTH_BUCKETS = (64, 96, 128, 192, 256, 320, 384, 512, 768, 1024)
# Prepending 1.0 s (15 frames at 15 Hz) of ZAC silence codes before causal decoding eliminates
# cold-start iSTFT phase dispersion on utterance onsets; the leading 15 * 2940 samples are trimmed.
DEFAULT_LEFT_CONTEXT_FRAMES = 15
FRAME_HOP_SAMPLES = 2940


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


def cache_root() -> Path:
    """Where every cache of this package goes: `$ZONOS3_CACHE`, else `~/.cache/zonos3`."""
    return Path(os.environ.get("ZONOS3_CACHE") or (Path.home() / ".cache" / "zonos3")).expanduser()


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

    lock_path = out_file.with_suffix(".lock")
    with open(lock_path, "wb") as lock_fd:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
        try:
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

            safetensors.write(
                out_file,
                dict(sorted(tensors.items())),
                metadata={
                    "codec": CODEC_NAME,
                    "headroom_db": repr(HEADROOM_DB),
                    "silence_frame": json.dumps(list(SILENCE_FRAME)),
                    "generator_sha256": GENERATOR_SHA256,
                    "istft_head": f"{ZAC_REPO}@{revision}",
                },
            )
            return out_file
        finally:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)


def load_flex_decoder(decoder_file: str | Path, device: torch.device | str):
    """Load `Zonos3CodecDecoder` with dynamic stage layer counts (supports both full_mr and keep2_plain)."""
    from zonos3 import safetensors
    from zonos3.codec.codec import DECODER_TRANSFORMER_STAGES, Zonos3CodecDecoder
    from zonos3.codec.codec_transformer import ProjectedTransformer
    from zonos3.codec.kernels.codec_kernels import is_kernel_device

    device = torch.device(device)
    with safetensors.open(Path(decoder_file)) as f:
        keys = list(f.keys())
        layer_counts = infer_stage_layer_counts(keys)
        state = {name: f.read(name).to(device) for name in keys}
        headroom_db = float(f.metadata.get("headroom_db", "3.0"))
        raw_silence = f.metadata.get("silence_frame")
    if raw_silence is not None:
        silence_frame = tuple(int(v) for v in json.loads(raw_silence))
    else:
        from zonos3.codec.from_hf import SILENCE_FRAME

        silence_frame = tuple(int(v) for v in SILENCE_FRAME)

    specs = tuple(
        replace(spec, layer_count=lc)
        for spec, lc in zip(DECODER_TRANSFORMER_STAGES, layer_counts, strict=True)
    )
    with torch.device("meta"):
        dec = Zonos3CodecDecoder()
        dec.transformer_stages = torch.nn.ModuleList(ProjectedTransformer(s) for s in specs)

    dec.load_state_dict(state, strict=True, assign=True)
    dec = dec.eval()
    dec.headroom_db = headroom_db
    dec.silence_frame = silence_frame
    dec.uses_fused_trunk = is_kernel_device(dec.to_external_kernel)
    return dec, layer_counts


class FastZacDecoder:
    """Offline whole-clip batched ZAC-1 decoder on a dedicated CUDA stream with trunk CUDA graphs."""

    left_context_frames: int = 0
    _silence_frame: torch.Tensor | None = None

    def __init__(
        self,
        decoder_file: str | Path,
        device: torch.device | str = "cuda:0",
        *,
        max_batch_frames: int = 3072,
        left_context_frames: int = DEFAULT_LEFT_CONTEXT_FRAMES,
    ):
        self.device = torch.device(device)
        self.model, self.layer_counts = load_flex_decoder(decoder_file, self.device)
        self.headroom_gain = float(10.0 ** (-self.model.headroom_db / 20.0))
        self.stream = torch.cuda.Stream(self.device)
        self.max_batch_frames = max_batch_frames
        self.left_context_frames = max(0, int(left_context_frames))
        self._silence_frame = (
            torch.tensor(self.model.silence_frame, dtype=torch.long, device=self.device).view(10, 1)
            if self.left_context_frames > 0
            else None
        )
        self._graph_pool = torch.cuda.graph_pool_handle()
        self._trunk_graphs: dict[tuple[int, int], tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]] = {}
        self._eager_seen: set[tuple[int, int]] = set()
        total_b = torch.cuda.get_device_properties(self.device).total_memory
        # On a 32 GB card the graphs bring no speed and hold memory that the LM needs;
        # on 48 GB+ cards cap the 80-layer full_mr graph pool so VRAM headroom stays wide.
        self._max_graphs = 0 if total_b < 40 * (1 << 30) else (8 if sum(self.layer_counts) > 20 else 24)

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
            dec_file = ensure_keep2_decoder_file(cache_dir or cache_root() / "codec", revision="main")
        else:
            p = Path(variant)
            if not p.is_file():
                raise FileNotFoundError(f"Unknown ZAC variant or file: {variant!r}")
            dec_file = p
        return cls(dec_file, device=device, **kwargs)

    @torch.inference_mode()
    def _decode_trunk_graphed(self, batch_codes: torch.Tensor) -> torch.Tensor:
        """Run the ZAC trunk: eagerly the first time a shape is seen, through a captured CUDA graph from the second."""
        key = (int(batch_codes.shape[0]), int(batch_codes.shape[-1]))
        entry = self._trunk_graphs.get(key)
        if entry is not None:
            g, static_in, static_out = entry
            static_in.copy_(batch_codes)
            g.replay()
            return static_out
        if (
            key in self._eager_seen
            and len(self._trunk_graphs) < self._max_graphs
            and key[0] * key[1] <= self.max_batch_frames
        ):
            try:
                static_in = batch_codes.clone()
                g = torch.cuda.CUDAGraph()
                with CAPTURE_LOCK:
                    g.capture_begin(pool=self._graph_pool, capture_error_mode="thread_local")
                    try:
                        static_out = self.model.decode_trunk(static_in)
                    finally:
                        g.capture_end()
                self._trunk_graphs[key] = (g, static_in, static_out)
                g.replay()
                return static_out
            except (RuntimeError, torch.OutOfMemoryError):
                # Gracefully fall back to eager if VRAM headroom is tight or shape is uncapturable
                self._max_graphs = len(self._trunk_graphs)
                return self.model.decode_trunk(batch_codes)
        self._eager_seen.add(key)
        return self.model.decode_trunk(batch_codes)

    @torch.inference_mode()
    def warmup(self, lengths: tuple[int, ...] = VOCODER_LENGTH_BUCKETS[:8]) -> None:
        """Pre-warm cuFFT plans and attention kernels for the common length buckets."""
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            for t in lengths:
                if t > self.max_batch_frames:
                    continue
                self._decode_raw(torch.zeros((1, 10, t), dtype=torch.long, device=self.device))
            self.stream.synchronize()

    @torch.inference_mode()
    def _decode_raw(self, codes: torch.Tensor) -> torch.Tensor:
        hidden = self.model.decode_trunk(codes)
        return self.model.synthesize(hidden) * self.headroom_gain

    @torch.inference_mode()
    def decode_batch(self, clips: list[torch.Tensor], *, as_pcm16: bool = False) -> list[torch.Tensor]:
        """Decode `(10, F_i)` code tensors into host float32 (or int16 if `as_pcm16`) waveforms.

        Every clip needs at least one frame.
        """
        ctx = self.left_context_frames
        by_bucket: dict[int, list[int]] = {}
        for i, c in enumerate(clips):
            by_bucket.setdefault(snap_vocoder_length(int(c.shape[-1]) + ctx), []).append(i)

        results: list[torch.Tensor] = [None] * len(clips)
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            for t_pad, indices in by_bucket.items():
                max_b = max(1, self.max_batch_frames // t_pad)
                for start in range(0, len(indices), max_b):
                    g = indices[start : start + max_b]
                    group = [clips[i] for i in g]
                    try:
                        pcms = self._decode_group(group, t_pad, as_pcm16)
                    except torch.OutOfMemoryError:
                        pcms = None  # retry outside of this block, whose traceback keeps the failed tensors alive
                    if pcms is None:
                        # The LM's stream caches freed blocks that this stream cannot reuse; hand them back
                        log.warning("Vocoder ran out of GPU memory; emptying the allocator cache and retrying")
                        with CAPTURE_LOCK:
                            torch.cuda.empty_cache()
                        pcms = self._decode_group(group, t_pad, as_pcm16)
                    for i, pcm in zip(g, pcms):
                        results[i] = pcm
        return results

    def _decode_group(self, clips: list[torch.Tensor], t_pad: int, as_pcm16: bool) -> list[torch.Tensor]:
        """Decode clips of at most `t_pad` frames (including left context) as one padded batch."""
        ctx = self.left_context_frames
        lens = [int(c.shape[-1]) for c in clips]
        batch_codes = torch.zeros((len(clips), 10, t_pad), dtype=torch.long, device=self.device)
        for row, (c, flen) in enumerate(zip(clips, lens)):
            if ctx > 0:
                batch_codes[row, :, :ctx] = self._silence_frame
                batch_codes[row, :, ctx : ctx + flen] = c
            else:
                batch_codes[row, :, :flen] = c

        hidden = self._decode_trunk_graphed(batch_codes)
        steps_per_frame = int(hidden.shape[-1]) // t_pad

        # Group rows by exact frame length so synthesize() never runs iSTFT over padded tails
        by_exact: dict[int, list[int]] = {}
        for row, flen in enumerate(lens):
            by_exact.setdefault(flen, []).append(row)

        trim_samples = ctx * FRAME_HOP_SAMPLES
        slices: list[torch.Tensor] = [None] * len(clips)
        for flen, rows in by_exact.items():
            eff_len = flen + ctx
            # Chunk iSTFT synthesis to bound F.fold peak workspace when many clips share one length
            for s in range(0, len(rows), 4):
                sub_rows = rows[s : s + 4]
                wave = self.model.synthesize(hidden[sub_rows, :, : eff_len * steps_per_frame]) * self.headroom_gain
                for sub_r, row in enumerate(sub_rows):
                    slices[row] = wave[sub_r, trim_samples:] if trim_samples else wave[sub_r]

        packed = torch.cat(slices)
        if as_pcm16:
            # GPU soft-limit + PCM16 quantize, branchless to avoid a host sync
            abs_p = packed.abs()
            limited = torch.sign(packed) * (0.99 + 0.01 * torch.tanh((abs_p - 0.99) / 0.01))
            packed = torch.where(abs_p > 0.99, limited, packed)
            packed = (packed.clamp(-1.0, 1.0) * 32767.0).round().to(torch.int16)
        host = torch.empty(packed.shape, dtype=packed.dtype, pin_memory=True)
        host.copy_(packed, non_blocking=True)
        self.stream.synchronize()
        return list(host.split([s.numel() for s in slices]))
