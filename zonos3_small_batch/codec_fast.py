"""Whole-clip, length-bucketed batched ZAC-1 decoder for offline synthesis.

Supports both:
  - `full` / `full_mr`: 80-layer decoder (32+12+12+12+12) from `codec_decoder.safetensors`
  - `keep2` / `keep2_plain`: 10-layer pruned decoder (2+2+2+2+2) exported from `Zyphra/ZAC-1-hf` (`main`)

Key optimizations:
  - Coarse pre-warmed frame length ladder (64, 96, 128, 192, 256, 320, 384, 512, 768, 1024):
    eliminates 2–4s of runtime cuFFT plan compilation!
  - Pads codes with ZAC-1's true `silence_frame` (not code 0) and trims hidden states before
    `synthesize()` when lengths differ, preventing padded tail leakage into abrupt endings.
  - Optional GPU soft_limit + int16 quantization before D2H copy (halves PCIe D2H traffic & CPU work).
  - 0 MiB of per-LM-slot KV rings; runs on a dedicated CUDA stream overlapped with LM decode.
"""
from __future__ import annotations

import bisect
import fcntl
import json
import math
import os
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


def default_codec_cache_dir() -> Path:
    """Resolve codec cache inside ZONOS3_CACHE when set so Docker `/cache` mounts persist keep2."""
    base = Path(os.environ.get("ZONOS3_CACHE") or (Path.home() / ".cache" / "zonos3")).expanduser()
    return base / "codec"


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

            layer_counts = infer_stage_layer_counts(tensors.keys())
            tmp = out_file.with_name(f"{out_file.name}.{os.getpid()}.part")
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
            os.replace(tmp, out_file)
            return out_file
        finally:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)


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
        sf_raw = f.metadata.get("silence_frame")
        silence_frame = tuple(int(x) for x in json.loads(sf_raw)) if sf_raw else None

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
    return dec, layer_counts, silence_frame


class FastZacDecoder:
    """Offline whole-clip batched ZAC-1 decoder on a dedicated CUDA stream with trunk CUDA graphs."""

    def __init__(
        self,
        decoder_file: str | Path,
        device: torch.device | str = "cuda:0",
        *,
        max_batch_frames: int = 3072,
        use_cuda_graphs: bool = True,
    ):
        self.device = torch.device(device)
        self.model, self.layer_counts, silence_frame = load_flex_decoder(decoder_file, self.device)
        self.headroom_gain = float(10.0 ** (-self.model.headroom_db / 20.0))
        self.stream = torch.cuda.Stream(self.device)
        self.max_batch_frames = max_batch_frames
        self.samples_per_frame = 2940
        self.use_cuda_graphs = bool(use_cuda_graphs and self.device.type == "cuda")
        self._graph_pool = torch.cuda.graph_pool_handle() if self.use_cuda_graphs else None
        self._trunk_graphs: dict[tuple[int, int], tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]] = {}
        self._eager_seen: set[tuple[int, int]] = set()
        # Cap cached vocoder graphs conservatively on 32 GB GPUs to keep static output pool small
        total_b = torch.cuda.get_device_properties(self.device).total_memory if self.device.type == "cuda" else 0
        self._max_graphs = 8 if total_b < 40 * (1 << 30) else 24
        if silence_frame is None:
            try:
                from zonos3.codec.from_hf import SILENCE_FRAME

                silence_frame = tuple(int(x) for x in SILENCE_FRAME)
            except Exception:
                silence_frame = (0,) * 10
        self.silence_frame = torch.tensor(silence_frame, dtype=torch.long, device=self.device).view(1, 10, 1)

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
            cdir = Path(cache_dir) if cache_dir else default_codec_cache_dir()
            dec_file = ensure_keep2_decoder_file(cdir, revision="main")
        else:
            p = Path(variant)
            if not p.is_file():
                raise FileNotFoundError(f"Unknown ZAC variant or file: {variant!r}")
            dec_file = p
        return cls(dec_file, device=device, **kwargs)

    @torch.inference_mode()
    def _decode_trunk_graphed(self, batch_codes: torch.Tensor) -> torch.Tensor:
        """Run ZAC trunk with lazy per-shape CUDA graph capture (replays on 2nd hit, zero eager overhead)."""
        if not self.use_cuda_graphs:
            return self.model.decode_trunk(batch_codes)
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
        """Pre-warm cuFFT plans, attention kernels, and trunk CUDA graphs for common length buckets."""
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            for t in lengths:
                if t > self.max_batch_frames:
                    continue
                codes = self.silence_frame.expand(1, 10, t).contiguous()
                _ = self._decode_raw(codes)
            self.stream.synchronize()

    @torch.inference_mode()
    def _decode_raw(self, codes: torch.Tensor) -> torch.Tensor:
        hidden = self.model.decode_trunk(codes)
        return self.model.synthesize(hidden) * self.headroom_gain

    @torch.inference_mode()
    def decode_batch(self, clips: list[torch.Tensor], *, as_pcm16: bool = False) -> list[torch.Tensor]:
        """Decode `(10, F_i)` code tensors into host float32 (or int16 if `as_pcm16`) waveforms.

        Pads each bucket with ZAC-1's true `silence_frame` (never code 0) and trims hidden states
        per exact clip length before `synthesize()` so padded frames cannot leak into clip endings.
        """
        if not clips:
            return []
        by_bucket: dict[int, list[int]] = {}
        for i, c in enumerate(clips):
            flen = int(c.shape[-1])
            if flen <= 0:
                continue
            b_len = snap_vocoder_length(flen)
            by_bucket.setdefault(b_len, []).append(i)

        results: list[torch.Tensor | None] = [None] * len(clips)
        for i, c in enumerate(clips):
            if int(c.shape[-1]) <= 0:
                results[i] = torch.empty(0, dtype=torch.int16 if as_pcm16 else torch.float32)

        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            for t_pad, indices in by_bucket.items():
                max_b = max(1, self.max_batch_frames // t_pad)
                for start in range(0, len(indices), max_b):
                    g = indices[start : start + max_b]
                    lens = [int(clips[i].shape[-1]) for i in g]
                    # Initialize padded frames with true silence_frame (not code 0 which decodes to -21.6 dBFS)
                    batch_codes = self.silence_frame.expand(len(g), 10, t_pad).clone()
                    for row, (idx, flen) in enumerate(zip(g, lens)):
                        c = clips[idx]
                        if c.device != self.device or c.dtype != torch.long:
                            c = c.to(device=self.device, dtype=torch.long, non_blocking=True)
                        batch_codes[row, :, :flen] = c

                    hidden = self._decode_trunk_graphed(batch_codes)
                    # Determine hidden-time steps per code frame (16x upsampling in ZAC-1 trunk)
                    h_time = int(hidden.shape[-1])
                    steps_per_frame = h_time // t_pad

                    # Group rows by exact frame length so synthesize() never runs iSTFT over padded tails
                    by_exact: dict[int, list[int]] = {}
                    for row, flen in enumerate(lens):
                        by_exact.setdefault(flen, []).append(row)

                    slices: list[torch.Tensor | None] = [None] * len(g)
                    for flen, rows in by_exact.items():
                        h_sub = hidden[rows, :, : flen * steps_per_frame].contiguous()
                        w_sub = self.model.synthesize(h_sub) * self.headroom_gain
                        want_samples = flen * self.samples_per_frame
                        for sub_r, orig_r in enumerate(rows):
                            slices[orig_r] = w_sub[sub_r, :want_samples]

                    ordered_slices = [s for s in slices if s is not None]
                    sizes = [s.numel() for s in ordered_slices]
                    packed = torch.cat(ordered_slices)
                    if as_pcm16:
                        # Branchless GPU soft-limit + PCM16 quantize (zero host sync!) -> 2x less PCIe D2H
                        abs_p = packed.abs()
                        over = abs_p > 0.99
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
