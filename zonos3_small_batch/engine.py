"""Continuous-batching offline TTS engine and CLI for Zyphra/ZONOS3-Small.

Matches the JSONL input/output contract, duration-plausibility retry logic, overlapped GPU vocoding,
in-process audio mastering, and SIGTERM graceful drain of `zonos3-mini-batch` (Mini).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gc
import hashlib
import json
import logging
import math
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch

from .batch_lm import OfflineBatchLM, default_bucket_ladder
from .codec_fast import FastZacDecoder, default_codec_cache_dir
from .mastering import (
    SAMPLE_RATE,
    master_passage,
    measure_lead_in_ms,
    soft_limit,
    write_pcm16_wav_atomic,
    write_wav_atomic,
)

log = logging.getLogger(__name__)

_UNSET: Any = object()  # "argument omitted", where None is itself a meaningful value

FRAME_RATE = 15.0
TTS_ONLY_FILES = (
    "config.json",
    "tokenizer.json",
    "lm_dense.safetensors",
    "refcomp.safetensors",
    "codec_decoder.safetensors",
    "wave_encoder.safetensors",
    "manifest.json",
)
EXPERT_FILES = {
    "nvfp4": "lm_experts_nvfp4.safetensors",
    "q8": "lm_experts_q8.safetensors",
    "bf16": "lm_experts_bf16.safetensors",
}


def resolve_tts_artifact(
    artifact: str | Path = "Zyphra/ZONOS3-Small",
    *,
    precision: str = "nvfp4",
    zac_variant: str = "full",
    revision: str | None = None,
) -> Path:
    """Download ONLY the files needed for offline TTS (skips codec_encoder 2.0 GB & teacher 0.8 GB!)."""
    local = Path(artifact).expanduser()
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download

    files = list(TTS_ONLY_FILES) + [EXPERT_FILES[precision]]
    if zac_variant in ("keep2", "keep2_plain"):
        files.remove("codec_decoder.safetensors")  # don't even download 2.07 GB full_mr if using keep2!
    allow = ["config.json"] + [f"zonos3/{f}" for f in files]
    return Path(snapshot_download(repo_id=str(artifact), revision=revision, allow_patterns=allow)) / "zonos3"


def duration_plausible(seconds: float, spoken_chars: int, *, hit_cap: bool = False) -> bool:
    """Check whether a synthesized take is plausible (rejects zero-length, cap-truncated, or absurd durations)."""
    if hit_cap or seconds <= 0.0:
        return False
    if spoken_chars >= 25:
        min_s = max(0.35, spoken_chars / 48.0)
        max_s = max(16.0, spoken_chars / 2.5)
        if seconds < min_s or seconds > max_s:
            return False
    return True


def validate_passage_ids(ids: Sequence[str]) -> None:
    """Validate passage IDs up front to prevent path traversal or silent duplicate overwrites."""
    seen: set[str] = set()
    for pid in ids:
        if not pid or pid in (".", "..") or "/" in pid or "\\" in pid or "\x00" in pid or ".." in pid:
            raise ValueError(f"Unsafe or empty passage id: {pid!r}")
        if pid in seen:
            raise ValueError(f"Duplicate passage id: {pid!r}")
        seen.add(pid)


def id_seed(item_id: str) -> int:
    """FNV-1a default seed matching cpp/zonos3-batch.cpp."""
    h = 2166136261
    for b in item_id.encode("utf-8"):
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h % 2147483647


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@dataclass
class PassageJob:
    job_id: int
    id: str
    raw_text: str
    norm_text: str
    out_path: str
    base_seed: int
    suffix_tokens: torch.Tensor | None = None
    max_frames: int = 1000
    attempt: int = 0
    best_audio_s: float = 0.0
    best_codes: torch.Tensor | None = None  # CPU [10, F] if fallback needed
    best_stop_reason: str = "eos"
    best_plausible: bool = False
    best_lead_ms: float = -1.0
    best_pcm: torch.Tensor | None = None  # CPU pcm fallback for lead-in retry
    empty_text: bool = False


@dataclass
class VocoderWork:
    job_id: int
    id: str
    out_path: str
    codes_gpu: torch.Tensor  # [10, F] int64 on GPU (or CPU)
    stop_reason: str = "eos"
    attempts: int = 1
    plausible: bool = True
    ready_event: torch.cuda.Event | None = None


def _read_audio_mono_f32(path: Path) -> tuple[torch.Tensor, int]:
    """Read WAV, FLAC, or MP3 reference audio into mono float32 tensor + sample rate."""
    if path.suffix.lower() == ".wav":
        from zonos3.audio import read_wav

        wave, sr = read_wav(str(path))
        arr = torch.as_tensor(wave, dtype=torch.float32)
        if arr.dim() == 2:
            arr = arr.mean(0)
        return arr, int(sr)
    try:
        import soundfile as sf

        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        arr = torch.from_numpy(np.asarray(data, dtype=np.float32))
        if arr.dim() == 2:
            arr = arr.mean(dim=-1)
        return arr, int(sr)
    except Exception as exc:
        raise ValueError(
            f"Unsupported audio format for {path!r}; provide a 44.1 kHz WAV (or install libsndfile/soundfile): {exc}"
        ) from exc


def load_narrator_voice(
    voice_arg: str,
    artifact: Path,
    cfg,
    device: torch.device,
    *,
    ref_text: str | None = None,
):
    """Load narrator voice as a `zonos3.engine.Voice`, freeing WaveEncoder immediately after encoding."""
    from zonos3.engine import Voice

    p = Path(voice_arg)
    if not p.is_file():
        raise FileNotFoundError(f"Voice file not found: {voice_arg!r}")

    suffix = p.suffix.lower()
    if suffix == ".safetensors":
        v = Voice.load(p)
        if ref_text is not None:
            v = Voice(v.codes, ref_text)
        return v
    if p.name.endswith(".codes.npy") or suffix == ".npy":
        arr = np.load(p)
        if arr.ndim == 2 and arr.shape[0] == 10 and arr.shape[1] != 10:
            arr = arr.T
        codes = torch.from_numpy(np.ascontiguousarray(arr)).to(torch.int16)
        return Voice(codes, ref_text)

    # Audio file (.wav/.flac/.mp3): encode once with WaveEncoder then immediately free VRAM
    from zonos3.audio import resample
    from zonos3.wave_encoder import load_wave_encoder

    wave, sr = _read_audio_mono_f32(p)
    dur_s = wave.numel() / float(max(1, sr))
    if dur_s < 1.0:
        raise ValueError(f"Reference audio {voice_arg!r} is too short ({dur_s:.2f}s); need at least 1.0s")
    if wave.numel() > 240 * sr:
        wave = wave[: 240 * sr]
    we_path = artifact / cfg.wave_encoder
    enc_device = device
    if device.type == "cuda":
        torch.cuda.empty_cache()
        try:
            free_b, _ = torch.cuda.mem_get_info(device)
            if free_b < int(2.5 * (1 << 30)):
                log.info("Low free VRAM (%.2f GiB); running WaveEncoder on CPU to avoid OOM", free_b / (1 << 30))
                enc_device = torch.device("cpu")
        except Exception:
            pass
    we = load_wave_encoder(we_path, enc_device)
    with torch.inference_mode():
        wave_44k = resample(wave.to(enc_device), sr, SAMPLE_RATE)
        latents = we.encode(wave_44k)  # CPU float32 [F, 1024]
    del we, wave_44k
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return Voice(latents, ref_text)


def compute_shared_prefix(
    tokenizer,
    voice,
    instructions: str | None,
    pauses: bool,
    artifact: Path,
    cfg,
    device: torch.device,
    rope: torch.Tensor,
):
    """Build shared narrator prefix tokens & refcomp override once, then immediately free `refcomp` VRAM."""
    from zonos3 import prompt, safetensors
    from zonos3.config import SYSTEM, TOKENS, USER
    from zonos3.refcomp import refcomp_rows

    ops = [prompt._t(SYSTEM, TOKENS["tts"])]
    if pauses:
        ops.append(prompt._t(TOKENS["pauses"]))
    if voice is not None:
        prompt._references(tokenizer, ops, (voice,), x_tts=cfg.refcomp_x_tts)
    for t in prompt._instructions(instructions):
        prompt._text(ops, tokenizer.chat_text_ids(" " + t))
    ops.append(prompt._t(USER))

    rows = prompt.build_rows(ops)
    override = override_rows = None
    if rows.ctx:
        with safetensors.open(artifact / "refcomp.safetensors") as f:
            rw = {k: f.read(k).to(device) for k in f.keys()}
        with torch.inference_mode():
            override = refcomp_rows(rw, [(s.codes, s.x) for s in rows.ctx], cfg, device, rope=rope)
            override_rows = torch.cat([torch.arange(s.row, s.row + s.rows) for s in rows.ctx])
        del rw
        gc.collect()
        torch.cuda.empty_cache()
    return rows.tokens, override, override_rows


def build_passage_suffix(tokenizer, text: str) -> torch.Tensor:
    """Build suffix rows `[ids(text), ASSISTANT, AUDIO]` (shared prefix already ends with USER)."""
    from zonos3 import prompt
    from zonos3.config import ASSISTANT, AUDIO

    ids = list(tokenizer.chat_text_ids(text)) + [ASSISTANT, AUDIO]
    rows = prompt.build_rows([prompt.Text(tuple(ids))])
    return rows.tokens


def auto_kv_pages(
    free_bytes: int,
    cfg,
    max_batch: int,
    *,
    precision: str = "nvfp4",
    zac_variant: str = "full",
    gdn_dtype: str = "fp32",
    max_frames: int = 1000,
    reserve_gib: float | None = None,
    weights_gib_override: float | None = None,
) -> int:
    """Pick safe kv_pages fitting in free VRAM after weights, GDN states, codec, and workspaces."""
    gib = 1 << 30
    if reserve_gib is None:
        reserve_gib = 1.2 if (free_bytes / gib) < 40.0 else 5.0
    weights_gib = (
        float(weights_gib_override)
        if weights_gib_override is not None
        else {"nvfp4": 34.7, "q8": 59.1}.get(precision, 35.0)
    )
    zac_gib = 0.45 if zac_variant in ("keep2", "keep2_plain") else 2.1
    n_gdn = len(cfg.gdn_layers)
    state_b = 2 if gdn_dtype in ("fp16", "bf16") else 4
    gdn_per_slot_b = n_gdn * (cfg.gdn_v_heads * cfg.gdn_head_dim * cfg.gdn_head_dim * state_b + 4 * cfg.gdn_conv_dim * 2)
    gdn_gib = ((max_batch + 1) * gdn_per_slot_b) / gib
    avail_gib = (free_bytes / gib) - weights_gib - zac_gib - gdn_gib - reserve_gib
    if avail_gib <= 0.5:
        raise RuntimeError(
            f"Not enough VRAM for precision={precision} max_batch={max_batch}: "
            f"free={free_bytes/gib:.1f} GiB, needed ~{weights_gib + zac_gib + gdn_gib + reserve_gib:.1f} GiB"
        )
    # 1 page = 128 * 4 * 128 * 2(bf16) * 2(KV) * 12(attn) = 3.0 MiB
    page_bytes = len(cfg.attn_layers) * 128 * cfg.n_kv_heads * cfg.head_dim * 2 * 2
    pages = int((avail_gib * gib) // page_bytes)
    # Allow enough pages per slot to cover prefix + suffix + max_frames without artificial 8-page ceiling
    max_pages_per_slot = max(8, math.ceil((max_frames + 512) / 128))
    return max(256, min(pages, (max_batch + 1) * max_pages_per_slot))


def _worst_case_slot_pages(prefix_len: int, suffix_len: int, max_frames: int) -> int:
    """Worst-case KV pages a slot can consume over its full lifetime (excluding shared full prefix pages)."""
    shared_full_pages = prefix_len // 128
    total_pages = math.ceil((prefix_len + suffix_len + max_frames + 16) / 128)
    return max(2, total_pages - shared_full_pages)


def _expected_slot_pages(prefix_len: int, suffix_len: int, norm_chars: int, max_frames: int) -> int:
    """Realistic KV page budget (~1.5x expected speech duration + 48-frame buffer) for continuous admission.

    Prevents overly pessimistic worst-case caps from leaving half the batch idle on 32 GB GPUs;
    rare runaway bursts are safely handled by the `OutOfPages` eviction-and-requeue backstop.
    """
    shared_full_pages = prefix_len // 128
    # ~1.0 frame per spoken char (15 chars/s at 15 fps) * 1.5 headroom + 48 frames
    est_frames = min(max_frames, max(64, int(norm_chars * 1.5) + 48))
    total_pages = math.ceil((prefix_len + suffix_len + est_frames + 16) / 128)
    return max(2, total_pages - shared_full_pages)


class BatchEngine:
    """Offline continuous-batching audiobook engine for ZONOS3-Small.

    Compatible with both native keyword configuration and `zonos3_batch.Engine` positional/alias arguments
    (`Engine(voice, language=..., model=..., zac=..., gain_db=..., ceiling_dbtp=...)`).
    """

    def __init__(
        self,
        voice: str | None = None,
        *,
        artifact: str | Path = "Zyphra/ZONOS3-Small",
        model: str | Path | None = None,
        revision: str | None = None,
        ref_text: str | None = None,
        instructions: str | None = None,
        language: str | None = None,
        precision: str = "nvfp4",
        zac_variant: str = "full",
        zac: str | None = None,
        device: int = 0,
        max_batch: int = 128,
        batch: int | None = None,
        kv_pages: int | None = None,
        max_prefill_rows: int = 8192,
        max_frames: int = 1000,
        burst_steps: int = 8,
        min_admit: int | None = None,
        min_lead_in_ms: float = 0.0,
        temperature: float = 0.75,
        top_k: int = 80,
        top_p: float = 0.69,
        repetition_penalty: float = 2.4,
        gain_db: float | None = None,
        ceiling_dbtp: float | None = -3.0,
        use_cute_glue: bool = True,
        moe_mode: str = "auto",
        head_gemm_mode: str = "cublas",
        gdn_dtype: str = "fp16",
        nvfp4_cache_path: str | Path | None = None,
        voice_cache_dir: str | Path | None = None,
        codec_cache_dir: str | Path | None = None,
        lazy_drain: bool = False,
        vocoder_batch_frames: int = 4096,
        io_workers: int = 8,
        buckets: Sequence[int] | None = None,
        **ignored_compat_kwargs,
    ):
        t0 = time.monotonic()
        if model is not None and artifact == "Zyphra/ZONOS3-Small":
            # Support `zonos3_batch.Engine(..., model=...)` callers (ignore .gguf paths meant for Mini)
            m_str = str(model)
            if m_str and not m_str.endswith(".gguf"):
                artifact = model
        if zac is not None:
            z_str = str(zac)
            if z_str.endswith(".gguf"):
                zac_variant = "keep2" if "keep2" in Path(z_str).name.lower() else "full"
            elif z_str:
                zac_variant = z_str
        if batch is not None:
            max_batch = int(batch)
        if ignored_compat_kwargs:
            log.debug("Ignoring Mini-only Engine kwargs: %s", sorted(ignored_compat_kwargs))

        self.device = torch.device("cuda", device)
        torch.cuda.set_device(self.device)
        from .sm120_ops import install_sm120_patches

        install_sm120_patches(self.device)
        self.precision = precision
        self.zac_variant = zac_variant
        self.gdn_dtype = gdn_dtype
        self.language = language
        self.instructions = instructions
        self.max_batch = max_batch
        self.max_frames = max_frames
        self.burst_steps = max(1, burst_steps)
        # Immediate continuous-batching refill (matching zonos3-mini-batch): refill as soon as ~1/8 slots free
        self.min_admit = max(1, min_admit if min_admit is not None else min(24, max(4, max_batch // 8)))
        self.min_lead_in_ms = max(0.0, float(min_lead_in_ms))
        self.gain_db = gain_db
        self.ceiling_dbtp = -3.0 if ceiling_dbtp is None else float(ceiling_dbtp)
        self.io_workers = max(1, io_workers)

        from zonos3.config import ModelConfig
        from zonos3.tokenizer import SuperBPE

        self.artifact = resolve_tts_artifact(
            artifact, precision=precision, zac_variant=zac_variant, revision=revision
        )
        meta = json.loads((self.artifact / "config.json").read_text())
        self.cfg = ModelConfig.from_params(meta["model"])
        self.tokenizer = SuperBPE.load(self.artifact / "tokenizer.json")

        # 1. Load cached prefix (tokens + refcomp override) OR encode narrator voice once & cache (~380 KB!)
        t_v0 = time.monotonic()
        self._voice_cache_dir = Path(voice_cache_dir) if voice_cache_dir is not None else None
        self._revision = revision
        voice_key = self._make_voice_key(voice, ref_text, instructions)
        prefix_tokens, prefix_ov, prefix_ov_rows = self._prepare_prefix(
            voice, ref_text, instructions, content_sha=voice_key[0]
        )
        self.voice_prep_s = time.monotonic() - t_v0

        # 2. Size KV pages from free VRAM and load OfflineBatchLM + FastZacDecoder
        free_b, _ = torch.cuda.mem_get_info(self.device)
        if free_b < 40 * (1 << 30):
            # Keep prefill & vocoder workspaces compact on 32 GB cards to maximize batch size & KV pages
            max_prefill_rows = min(max_prefill_rows, 1024)
            vocoder_batch_frames = min(vocoder_batch_frames, 768)
        if kv_pages is None:
            w_gib = None
            exp_f = self.artifact / EXPERT_FILES.get(precision, "")
            den_f = self.artifact / "lm_dense.safetensors"
            if exp_f.is_file() and den_f.is_file():
                w_gib = (exp_f.stat().st_size + den_f.stat().st_size) / float(1 << 30)
            reserve = 1.2 if (free_b / float(1 << 30)) < 40.0 else 5.0
            kv_pages = auto_kv_pages(
                free_b,
                self.cfg,
                max_batch,
                precision=precision,
                zac_variant=zac_variant,
                gdn_dtype=gdn_dtype,
                max_frames=max_frames,
                reserve_gib=reserve,
                weights_gib_override=w_gib,
            )
        self.kv_pages = kv_pages

        t_lm0 = time.monotonic()
        self.blm = OfflineBatchLM.load(
            self.artifact,
            device=device,
            precision=precision,
            max_batch=max_batch,
            kv_pages=kv_pages,
            max_prefill_rows=max_prefill_rows,
            max_frames_cap=max_frames + 16,
            buckets=buckets,
            use_cute_glue=use_cute_glue,
            moe_mode=moe_mode,
            head_gemm_mode=head_gemm_mode,
            gdn_dtype=gdn_dtype,
            nvfp4_cache_path=nvfp4_cache_path,
        )
        self._sampling = (temperature, top_k, top_p, repetition_penalty)
        self.blm.set_sampling(*self._sampling)
        self.load_lm_s = time.monotonic() - t_lm0

        t_zac0 = time.monotonic()
        self.vocoder = FastZacDecoder.from_variant(
            self.artifact,
            variant=zac_variant,
            device=self.device,
            cache_dir=codec_cache_dir or default_codec_cache_dir(),
            max_batch_frames=vocoder_batch_frames,
        )
        self.load_zac_s = time.monotonic() - t_zac0

        # 3. Capture compact CUDA graph ladder upfront, then build GPU-HBM narrator prefix snapshot.
        t_w0 = time.monotonic()
        self.blm.warmup_and_capture(lazy_drain=lazy_drain, warm_prefill=False)
        self.warmup_s = time.monotonic() - t_w0
        self._voc_warmed = False

        t_p0 = time.monotonic()
        self.prefix_snap = self.blm.build_prefix_cache(prefix_tokens, prefix_ov, prefix_ov_rows)
        self._voice_key: tuple | None = voice_key
        del prefix_tokens, prefix_ov, prefix_ov_rows
        self.prefix_s = time.monotonic() - t_p0
        self.boot_s = time.monotonic() - t0

        from zonos3 import safetensors

        safetensors.close_readers()

    @staticmethod
    def _make_voice_key(voice: str | None, ref_text: str | None, instructions: str | None) -> tuple:
        """Identity of a narrator prefix: `(voice file SHA-256, ref_text, instructions)`.

        Hashes the file's bytes, so a rewritten file at the same path counts as a new voice and a copy at
        another path does not.
        """
        if not voice:
            return (None, None, instructions)  # ref_text is only used alongside a voice
        vp = Path(voice)
        if not vp.is_file():
            raise FileNotFoundError(f"Voice file not found: {voice!r}")
        return (_file_sha256(vp), ref_text, instructions)

    def _prepare_prefix(
        self,
        voice: str | None,
        ref_text: str | None,
        instructions: str | None,
        *,
        content_sha: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Load `(tokens, override, override_rows)` from the disk cache, or encode the voice and cache it.

        `content_sha` is the voice file's SHA-256 if already known. WaveEncoder and refcomp weights are freed
        before returning.
        """
        from zonos3 import safetensors as _zst

        vcache_file = None
        if self._voice_cache_dir is not None and voice:
            # Hash actual file bytes + artifact identity + conditioning so edits or model swaps invalidate cache
            if content_sha is None:
                content_sha = self._make_voice_key(voice, ref_text, instructions)[0]
            vkey = hashlib.sha256(
                f"v2:{content_sha}:{self.artifact.resolve()}:{self._revision or ''}:{ref_text or ''}:{instructions or ''}".encode()
            ).hexdigest()[:20]
            vcache_file = self._voice_cache_dir / f"prefix_{vkey}.safetensors"

        if vcache_file is not None and vcache_file.is_file():
            with _zst.open(vcache_file) as f:
                prefix_tokens = f.read("tokens")
                prefix_ov = f.read("override").to(self.device) if "override" in f else None
                prefix_ov_rows = f.read("override_rows") if "override_rows" in f else None
            return prefix_tokens, prefix_ov, prefix_ov_rows

        from zonos3.lm import rope_table

        try:
            voice_obj = (
                load_narrator_voice(voice, self.artifact, self.cfg, self.device, ref_text=ref_text)
                if voice
                else None
            )
            tmp_rope = rope_table(self.cfg, self.device)
            prefix_tokens, prefix_ov, prefix_ov_rows = compute_shared_prefix(
                self.tokenizer, voice_obj, instructions, False, self.artifact, self.cfg, self.device, tmp_rope
            )
            del tmp_rope, voice_obj
        finally:
            _zst.close_readers()  # idle reader threads would outlive a voice switch
            gc.collect()
            torch.cuda.empty_cache()
        if vcache_file is not None:
            try:
                vcache_file.parent.mkdir(parents=True, exist_ok=True)
                to_w = {"tokens": prefix_tokens.cpu()}
                if prefix_ov is not None and prefix_ov_rows is not None:
                    to_w["override"] = prefix_ov.cpu()
                    to_w["override_rows"] = prefix_ov_rows.cpu()
                tmp = vcache_file.with_name(f"{vcache_file.name}.{os.getpid()}.{threading.get_ident()}.part")
                _zst.write(tmp, to_w)
                os.replace(tmp, vcache_file)
            except OSError as exc:
                log.warning("Failed to write narrator prefix cache %s: %s", vcache_file, exc)
        return prefix_tokens, prefix_ov, prefix_ov_rows

    def set_voice(
        self,
        voice: str | None,
        *,
        ref_text: str | None = None,
        instructions: str | None = None,
        language: str | None = None,
        gain_db: float | None = _UNSET,
        ceiling_dbtp: float | None = _UNSET,
        min_lead_in_ms: float | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float | None = None,
    ) -> bool:
        """Switch narrator between `run()` calls without reloading the model.

        `voice`, `ref_text` and `instructions` together replace the current narrator, so an omitted `ref_text`
        or `instructions` means none. Every other argument keeps its current value when omitted. Pass
        `gain_db=None` to turn mastering off, `ceiling_dbtp=None` for the default ceiling, and `language=""`
        to turn text normalization off.

        Returns True if the narrator prefix was rebuilt, False if the current one was reused. Raises
        `FileNotFoundError` (no such voice) or `RuntimeError` (slots still active) with the engine unchanged.
        If encoding the new voice fails, the engine has no voice until a later `set_voice()` succeeds.
        """
        voice_key = self._make_voice_key(voice, ref_text, instructions)
        rebuild = voice_key != self._voice_key
        if rebuild:
            self.blm.assert_no_active_slots()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            # Prepare the new prefix BEFORE clearing the old one so encoding errors leave the old voice intact.
            t0 = time.monotonic()
            prefix = self._prepare_prefix(voice, ref_text, instructions, content_sha=voice_key[0])
            self.voice_prep_s = time.monotonic() - t0
            self.blm.clear_prefix_cache()
            self._voice_key = None
            self.prefix_snap = None  # also drops the old snapshot's GPU tensors
            t0 = time.monotonic()
            self.prefix_snap = self.blm.build_prefix_cache(*prefix)
            self.prefix_s = time.monotonic() - t0
            self._voice_key = voice_key
            self.instructions = instructions

        if language is not None:
            self.language = language
        if gain_db is not _UNSET:
            self.gain_db = gain_db
        if ceiling_dbtp is not _UNSET:
            self.ceiling_dbtp = -3.0 if ceiling_dbtp is None else float(ceiling_dbtp)
        if min_lead_in_ms is not None:
            self.min_lead_in_ms = max(0.0, float(min_lead_in_ms))
        requested = (temperature, top_k, top_p, repetition_penalty)
        sampling = tuple(old if new is None else new for old, new in zip(self._sampling, requested))
        if sampling != self._sampling:
            self.blm.set_sampling(*sampling)
            self._sampling = sampling
        return rebuild

    def _prepare_text(self, raw: str) -> str:
        from zonos3 import prompt, tags, textnorm

        code = textnorm.language_code(self.language) if self.language else None
        t = tags.normalize(raw)
        if code is not None:
            t = textnorm.normalize(t, code)
        t = prompt.drop_short_pauses(t)
        return prompt.drop_enclosing_quote(t)

    def run(
        self,
        requests: Iterable[dict],
        out_dir: str | Path,
        *,
        on_result: Callable[[dict], None] | None = None,
        stop_flag: Callable[[], bool] | None = None,
        should_stop: Callable[[], bool] | None = None,
        sort_by_length: bool = False,
    ) -> dict:
        if self.prefix_snap is None:
            raise RuntimeError("No narrator prefix: the last set_voice() failed; call set_voice() again before run()")
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        stop_cb = stop_flag or should_stop

        def _check_stop() -> bool:
            if stop_cb is None:
                return False
            try:
                return bool(stop_cb())
            except Exception as exc:
                log.warning("stop callback raised (%s); ignoring and continuing", exc)
                return False

        # Start vocoder warmup: run synchronously on non-Hopper GPUs (PyTorch SDPA context manager mutates
        # global backend flags), or overlap on a background thread on Hopper where fused CuTe trunk is used.
        voc_warm_err: list[BaseException] = []
        voc_warm_thread: threading.Thread | None = None
        if not self._voc_warmed:
            if not getattr(self.vocoder.model, "uses_fused_trunk", True):
                self.vocoder.warmup()
                self._voc_warmed = True
            else:
                def _warm_voc() -> None:
                    try:
                        self.vocoder.warmup()
                        self._voc_warmed = True
                    except BaseException as exc:
                        voc_warm_err.append(exc)

                voc_warm_thread = threading.Thread(target=_warm_voc, name="z3-voc-warm", daemon=True)
                voc_warm_thread.start()

        # 1. Validate IDs, normalize & tokenize passages on CPU
        t_norm0 = time.monotonic()
        from zonos3.program import chunk_max_frames

        req_list = list(requests)
        validate_passage_ids([str(item["id"]) for item in req_list])

        jobs: list[PassageJob] = []
        for idx, item in enumerate(req_list):
            pid = str(item["id"])
            raw = str(item["input"])
            norm = self._prepare_text(raw)
            seed = int(item["seed"]) % 2147483647 if item.get("seed") is not None else id_seed(pid)
            if not norm:
                jobs.append(
                    PassageJob(
                        job_id=idx,
                        id=pid,
                        raw_text=raw,
                        norm_text="",
                        out_path=str(out_path / f"{pid}.wav"),
                        base_seed=seed,
                        empty_text=True,
                    )
                )
                continue
            suffix = build_passage_suffix(self.tokenizer, norm)
            mf = min(self.max_frames, chunk_max_frames(norm))
            jobs.append(
                PassageJob(
                    job_id=idx,
                    id=pid,
                    raw_text=raw,
                    norm_text=norm,
                    out_path=str(out_path / f"{pid}.wav"),
                    base_seed=seed,
                    suffix_tokens=suffix,
                    max_frames=mf,
                )
            )
        norm_s = time.monotonic() - t_norm0
        if not jobs:
            return {
                "done": True,
                "stopped": False,
                "passages": 0,
                "audio_s": 0.0,
                "synth_s": 0.0,
                "boot_s": round(self.boot_s, 3),
                "zac_wait_s": 0.0,
                "sample_s": 0.0,
                "synth_vcpus": os.cpu_count() or 1,
                "vram_used_mib": round(torch.cuda.max_memory_allocated(self.device) / (1 << 20), 1),
            }

        # Handle empty/markup-only passages immediately as 0.1 s silence (prevents hallucinated speech)
        out_mtx = threading.Lock()
        total_audio_s = 0.0
        passages_written = 0
        synth_indices: list[int] = []
        for idx, pj in enumerate(jobs):
            if pj.empty_text:
                silence = np.zeros(int(round(SAMPLE_RATE * 0.1)), dtype=np.int16)
                sha, nsamples = write_pcm16_wav_atomic(pj.out_path, silence, SAMPLE_RATE)
                dur = nsamples / float(SAMPLE_RATE)
                total_audio_s += dur
                passages_written += 1
                if on_result is not None:
                    on_result(
                        {
                            "id": pj.id,
                            "path": pj.out_path,
                            "audio_s": round(dur, 3),
                            "samples": nsamples,
                            "sha256": sha,
                            "attempts": 0,
                            "plausible": True,
                            "stop_reason": "empty_text",
                        }
                    )
            else:
                synth_indices.append(idx)

        if sort_by_length:
            synth_indices.sort(key=lambda i: len(jobs[i].norm_text), reverse=True)
        pending: collections.deque[int] = collections.deque(synth_indices)

        # 2. Background vocoder thread + CPU WAV/mastering pool + optional lead-in retry queue
        voc_mtx = threading.Lock()
        voc_cv = threading.Condition(voc_mtx)
        voc_q: collections.deque[VocoderWork] = collections.deque()
        voc_eof = False
        voc_err: list[BaseException] = []

        requeue_mtx = threading.Lock()
        requeue_cv = threading.Condition(requeue_mtx)
        requeue_q: collections.deque[int] = collections.deque()
        in_flight_voc = 0
        lead_in_retries = 0

        io_pool = concurrent.futures.ThreadPoolExecutor(max_workers=self.io_workers, thread_name_prefix="z3-wav")
        io_futs: list[concurrent.futures.Future] = []
        io_futs_mtx = threading.Lock()

        def _check_io_errors() -> None:
            """Raise promptly if any completed WAV writer future failed."""
            with io_futs_mtx:
                still: list[concurrent.futures.Future] = []
                for f in io_futs:
                    if f.done():
                        f.result()
                    else:
                        still.append(f)
                io_futs[:] = still

        def finish_wav(item: VocoderWork, pcm_cpu: torch.Tensor) -> None:
            nonlocal total_audio_s, passages_written
            if pcm_cpu.numel() == 0:
                raise RuntimeError(f"Empty waveform produced for passage id={item.id!r}")
            if pcm_cpu.dtype == torch.int16:
                sha, nsamples = write_pcm16_wav_atomic(item.out_path, pcm_cpu.numpy(), SAMPLE_RATE)
            else:
                arr = pcm_cpu.numpy()
                arr = soft_limit(arr)
                if self.gain_db is not None:
                    arr = master_passage(arr, SAMPLE_RATE, self.gain_db, self.ceiling_dbtp)
                sha, nsamples = write_wav_atomic(item.out_path, arr, SAMPLE_RATE)
            dur = nsamples / float(SAMPLE_RATE)
            ev = {
                "id": item.id,
                "path": item.out_path,
                "audio_s": round(dur, 3),
                "samples": nsamples,
                "sha256": sha,
                "attempts": item.attempts,
                "plausible": item.plausible,
                "stop_reason": item.stop_reason,
            }
            with out_mtx:
                total_audio_s += dur
                passages_written += 1
                if on_result is not None:
                    on_result(ev)

        def vocoder_loop() -> None:
            nonlocal in_flight_voc, lead_in_retries
            torch.cuda.set_device(self.device)
            gpu_pcm16 = self.gain_db is None
            try:
                if voc_warm_thread is not None:
                    voc_warm_thread.join()
                if voc_warm_err:
                    raise voc_warm_err[0]
                while True:
                    batch: list[VocoderWork] = []
                    with voc_cv:
                        while not voc_q and not voc_eof:
                            voc_cv.wait()
                        if not voc_q and voc_eof:
                            return
                        while voc_q and len(batch) < 64:
                            batch.append(voc_q.popleft())
                    with torch.cuda.stream(self.vocoder.stream):
                        for item in batch:
                            if item.ready_event is not None:
                                self.vocoder.stream.wait_event(item.ready_event)
                    pcms = self.vocoder.decode_batch([item.codes_gpu for item in batch], as_pcm16=gpu_pcm16)
                    for item, pcm in zip(batch, pcms):
                        if self.min_lead_in_ms > 0.0:
                            pj = jobs[item.job_id]
                            lm = measure_lead_in_ms(pcm.numpy(), SAMPLE_RATE)
                            if lm > pj.best_lead_ms:
                                pj.best_lead_ms = lm
                                pj.best_pcm = pcm
                            if lm < self.min_lead_in_ms and pj.attempt < 2:
                                pj.attempt += 1
                                with requeue_cv:
                                    lead_in_retries += 1
                                    requeue_q.append(item.job_id)
                                    in_flight_voc -= 1
                                    requeue_cv.notify_all()
                                continue
                            # Use best-lead take across attempts if final draw was shorter
                            if lm < self.min_lead_in_ms and pj.best_pcm is not None:
                                pcm = pj.best_pcm
                            pj.best_pcm = None
                        fut = io_pool.submit(finish_wav, item, pcm)
                        with io_futs_mtx:
                            io_futs.append(fut)
                        with requeue_cv:
                            in_flight_voc -= 1
                            requeue_cv.notify_all()
            except BaseException as exc:
                log.exception("Vocoder thread failed")
                voc_err.append(exc)
                with requeue_cv:
                    in_flight_voc = 0
                    requeue_cv.notify_all()

        voc_thread = threading.Thread(target=vocoder_loop, name="z3-vocoder", daemon=True)
        voc_thread.start()

        # 3. Main continuous-batching LM loop
        t_synth0 = time.monotonic()
        lm_stream = torch.cuda.current_stream(self.device)
        blm = self.blm
        free_slots: list[int] = list(range(self.max_batch - 1, -1, -1))
        slot_to_job: dict[int, int] = {}

        prefill_s = 0.0
        decode_s = 0.0
        total_bursts = 0
        total_steps = 0
        total_slot_steps = 0
        retries = 0
        stopped = False

        # Realistic page-budget helper: reserves expected remaining pages (with OutOfPages eviction backstop)
        def live_remaining_pages() -> int:
            rem = 0
            for s, jid in slot_to_job.items():
                pj = jobs[jid]
                est = _expected_slot_pages(
                    self.prefix_snap.length, int(pj.suffix_tokens.shape[0]), len(pj.norm_text), pj.max_frames
                )
                have = max(0, len(blm.lm.pages[s]) - (self.prefix_snap.length // 128))
                rem += max(0, est - have)
            return rem

        def select_admissions(max_avail_free_slots: int) -> tuple[list[int], list[torch.Tensor], list[int], list[int]]:
            new_slots: list[int] = []
            new_suffixes: list[torch.Tensor] = []
            new_seeds: list[int] = []
            new_mf: list[int] = []
            avail_pages = len(blm.lm.free_pages) - live_remaining_pages()
            while pending and free_slots and len(new_slots) < max_avail_free_slots:
                cand = jobs[pending[0]]
                need = _expected_slot_pages(
                    self.prefix_snap.length, int(cand.suffix_tokens.shape[0]), len(cand.norm_text), cand.max_frames
                )
                # Always allow at least 1 slot when batch is empty so a single long passage can run if physically possible
                if (slot_to_job or new_slots) and avail_pages < need:
                    break
                if not slot_to_job and not new_slots and len(blm.lm.free_pages) < max(2, math.ceil((self.prefix_snap.length + int(cand.suffix_tokens.shape[0])) / 128) + 1):
                    raise RuntimeError(
                        f"Passage {cand.id!r} requires more KV pages than pool capacity ({self.kv_pages}); increase --kv-pages"
                    )
                jid = pending.popleft()
                pj = jobs[jid]
                s = free_slots.pop()
                slot_to_job[s] = jid
                avail_pages -= need
                new_slots.append(s)
                new_suffixes.append(pj.suffix_tokens)
                new_seeds.append((pj.base_seed + pj.attempt * 7919) % 2147483647)
                new_mf.append(pj.max_frames)
            return new_slots, new_suffixes, new_seeds, new_mf

        def drain_requeues() -> None:
            with requeue_cv:
                while requeue_q:
                    pending.appendleft(requeue_q.popleft())

        try:
            from zonos3.lm import OutOfPages
        except Exception:
            class OutOfPages(RuntimeError):  # type: ignore[no-redef]
                pass

        try:
            while not voc_err:
                drain_requeues()
                _check_io_errors()
                if _check_stop():
                    stopped = True
                    pending.clear()

                if not pending and not slot_to_job:
                    # If lead-in retries are enabled, wait until in-flight vocoder items settle.
                    # Check requeue_q under the lock first so a retry arriving after drain_requeues() is never lost.
                    if self.min_lead_in_ms > 0.0 and not stopped:
                        with requeue_cv:
                            if requeue_q:
                                continue
                            if in_flight_voc > 0 and not voc_err:
                                requeue_cv.wait(timeout=0.05)
                                continue
                    break

                # (a) Admit new passages when enough slots are free (or nothing running / tail of queue)
                n_free = len(free_slots)
                want_admit = bool(pending) and (
                    not slot_to_job or n_free >= min(self.min_admit, len(pending))
                )
                if want_admit:
                    new_slots, new_suffixes, new_seeds, new_mf = select_admissions(n_free)
                    if new_slots:
                        tp0 = time.monotonic()
                        frame0, plens = blm.prefill_and_sample_first(new_slots, new_suffixes, new_seeds, new_mf)
                        surv_rows = list(range(len(blm.row_slots)))
                        surv_slots = list(blm.row_slots)
                        blm.repack_rows(surv_rows, surv_slots, new_slots, frame0, plens, new_seeds, new_mf)
                        prefill_s += time.monotonic() - tp0

                if not slot_to_job:
                    if pending and not stopped:
                        raise RuntimeError(
                            f"Deadlock: {len(pending)} passages pending but 0 slots could be admitted (kv_pages={self.kv_pages})"
                        )
                    break

                # (b) Run a K-step GPU burst (single CUDA graph launch; shrink to 4 steps in drain tail)
                step_k = self.burst_steps if pending else min(self.burst_steps, 4)
                td0 = time.monotonic()
                try:
                    done_l, eos_l, step_l = blm.run_burst(step_k)
                except OutOfPages:
                    if len(blm.row_slots) <= 1:
                        raise
                    # Backstop: evict and requeue the newest slot(s) to free KV pages and retry burst
                    evict_count = max(1, len(blm.row_slots) // 8)
                    keep_n = len(blm.row_slots) - evict_count
                    for s_ev in blm.row_slots[keep_n:]:
                        jid_ev = slot_to_job.pop(s_ev)
                        pending.appendleft(jid_ev)
                        blm.release_slot(s_ev)
                        free_slots.append(s_ev)
                    blm.repack_rows(list(range(keep_n)), list(blm.row_slots[:keep_n]), [], None, [], [], [])
                    log.warning("KV pressure hit OutOfPages; requeued %d slot(s) and continuing", evict_count)
                    continue
                decode_s += time.monotonic() - td0
                total_bursts += 1
                total_steps += step_k
                total_slot_steps += len(blm.row_slots) * step_k

                # (c) Check finished slots -> duration/cap guard -> extract ALL clips -> record ONE CUDA event -> enqueue
                if any(done_l):
                    surv_rows: list[int] = []
                    surv_slots: list[int] = []
                    ready_work: list[VocoderWork] = []
                    slots_to_release: list[int] = []

                    for r_idx, (s, is_done, eos_end) in enumerate(zip(blm.row_slots, done_l, eos_l)):
                        if not is_done:
                            surv_rows.append(r_idx)
                            surv_slots.append(s)
                            continue
                        jid = slot_to_job.pop(s)
                        pj = jobs[jid]
                        frames = max(0, int(eos_end))
                        hit_cap = frames >= pj.max_frames
                        stop_reason = "length" if hit_cap else "eos"
                        audio_s = frames / FRAME_RATE
                        spoken_chars = max(len(pj.raw_text.strip()), len(pj.norm_text.strip()))
                        expected_s = max(0.5, spoken_chars / 15.0)
                        plausible = duration_plausible(audio_s, spoken_chars, hit_cap=hit_cap)

                        codes_gpu = blm.extract_codes_gpu(s, frames)
                        slots_to_release.append(s)

                        # Keep best non-empty take across attempts as fallback
                        better = audio_s > 0.0 and (
                            pj.best_codes is None
                            or (not pj.best_plausible and plausible)
                            or (
                                pj.best_plausible == plausible
                                and abs(audio_s - expected_s) < abs(pj.best_audio_s - expected_s)
                            )
                        )
                        if better:
                            pj.best_audio_s = audio_s
                            pj.best_stop_reason = stop_reason
                            pj.best_plausible = plausible
                            if not plausible:
                                pj.best_codes = codes_gpu.cpu()

                        if not plausible and pj.attempt < 2:
                            pj.attempt += 1
                            retries += 1
                            pending.appendleft(jid)
                            continue

                        final_stop = stop_reason
                        final_plausible = plausible
                        if not plausible and pj.best_codes is not None:
                            codes_gpu = pj.best_codes.to(self.device, non_blocking=True)
                            final_stop = pj.best_stop_reason
                            final_plausible = pj.best_plausible
                        pj.best_codes = None

                        if int(codes_gpu.shape[-1]) == 0:
                            raise RuntimeError(
                                f"Passage {pj.id!r} produced 0 audio frames after {pj.attempt + 1} attempts"
                            )

                        ready_work.append(
                            VocoderWork(
                                job_id=jid,
                                id=pj.id,
                                out_path=pj.out_path,
                                codes_gpu=codes_gpu,
                                stop_reason=final_stop,
                                attempts=pj.attempt + 1,
                                plausible=final_plausible,
                            )
                        )

                    # Release slots now that extract_codes_gpu has queued copies on lm_stream
                    for s in slots_to_release:
                        blm.release_slot(s)
                        free_slots.append(s)

                    # H1 FIX: Record ONE event AFTER ALL extractions & H2D copies in this burst are queued!
                    if ready_work:
                        ev = torch.cuda.Event()
                        ev.record(lm_stream)
                        for work in ready_work:
                            work.ready_event = ev
                        with requeue_cv:
                            in_flight_voc += len(ready_work)
                        with voc_cv:
                            voc_q.extend(ready_work)
                            voc_cv.notify_all()

                    # Immediately repack surviving rows (or admit right away if due!)
                    drain_requeues()
                    new_slots = []
                    new_suffixes = []
                    new_seeds = []
                    new_mf = []
                    n_free = len(free_slots)
                    if pending and not stopped and (not surv_slots or n_free >= min(self.min_admit, len(pending))):
                        new_slots, new_suffixes, new_seeds, new_mf = select_admissions(n_free)
                    if new_slots:
                        tp0 = time.monotonic()
                        frame0, plens = blm.prefill_and_sample_first(new_slots, new_suffixes, new_seeds, new_mf)
                        blm.repack_rows(surv_rows, surv_slots, new_slots, frame0, plens, new_seeds, new_mf)
                        prefill_s += time.monotonic() - tp0
                    elif surv_slots:
                        blm.repack_rows(surv_rows, surv_slots, [], None, [], [], [])
                    else:
                        blm.row_slots = []
                        blm.cur_bucket = 0
        finally:
            t_vw0 = time.monotonic()
            with voc_cv:
                voc_eof = True
                voc_cv.notify_all()
            voc_thread.join()
            # Release any slots left occupied on abort/exception so set_voice() remains usable on warm workers.
            try:
                stale_slots = set(slot_to_job.keys()) | set(blm.row_slots)
                for s in stale_slots:
                    blm.release_slot(s)
                slot_to_job.clear()
                blm.row_slots = []
                blm.cur_bucket = 0
            except Exception as exc:
                log.warning("Failed to release stale slots during run() cleanup: %s", exc)
            io_err: BaseException | None = None
            with io_futs_mtx:
                remaining_futs = list(io_futs)
            for f in remaining_futs:
                try:
                    f.result()
                except BaseException as exc:
                    if io_err is None:
                        io_err = exc
            io_pool.shutdown(wait=True)
            voc_wait_s = time.monotonic() - t_vw0

        if voc_err:
            raise RuntimeError(f"Vocoder thread failed: {voc_err[0]}") from voc_err[0]
        if io_err is not None:
            raise RuntimeError(f"WAV writer failed: {io_err}") from io_err
        if not stopped and passages_written != len(jobs):
            raise RuntimeError(
                f"Incomplete run: wrote {passages_written} of {len(jobs)} requested passages"
            )

        synth_s = time.monotonic() - t_synth0
        rt_x = total_audio_s / max(1e-6, synth_s)
        avg_batch = total_slot_steps / max(1, total_steps)
        return {
            "done": True,
            "stopped": stopped,
            "passages": passages_written,
            "audio_s": round(total_audio_s, 3),
            "boot_s": round(self.boot_s, 3),
            "voice_prep_s": round(self.voice_prep_s, 3),
            "load_lm_s": round(self.load_lm_s, 3),
            "load_zac_s": round(self.load_zac_s, 3),
            "warmup_s": round(self.warmup_s, 3),
            "prefix_s": round(self.prefix_s, 3),
            "norm_s": round(norm_s, 3),
            "synth_s": round(synth_s, 3),
            "rt_x": round(rt_x, 2),
            "rt_x_with_boot": round(total_audio_s / max(1e-6, synth_s + self.boot_s), 2),
            "prefill_s": round(prefill_s, 3),
            "decode_s": round(decode_s, 3),
            "sample_s": 0.0,
            "voc_wait_s": round(voc_wait_s, 3),
            "zac_wait_s": round(voc_wait_s, 3),
            "bursts": total_bursts,
            "steps": total_steps,
            "avg_batch": round(avg_batch, 1),
            "retries": retries + lead_in_retries,
            "lead_in_retries": lead_in_retries,
            "max_batch": self.max_batch,
            "kv_pages": self.kv_pages,
            "precision": self.precision,
            "zac_variant": self.zac_variant,
            "gdn_dtype": self.gdn_dtype,
            "burst_steps": self.burst_steps,
            "synth_vcpus": os.cpu_count() or 1,
            "vram_used_mib": round(torch.cuda.max_memory_allocated(self.device) / (1 << 20), 1),
        }


def _default_nvfp4_cache() -> Path | None:
    env = os.environ.get("ZONOS3_NVFP4_CACHE")
    if env is not None:
        return Path(env).expanduser() if env.strip() else None
    base = Path(os.environ.get("ZONOS3_CACHE") or (Path.home() / ".cache" / "zonos3")).expanduser()
    return base / "lm_experts_nvfp4_repacked.safetensors"


def _default_voice_cache() -> Path | None:
    env = os.environ.get("ZONOS3_VOICE_CACHE")
    if env is not None:
        return Path(env).expanduser() if env.strip() else None
    base = Path(os.environ.get("ZONOS3_CACHE") or (Path.home() / ".cache" / "zonos3")).expanduser()
    return base / "voice_cache"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="High-throughput offline batch TTS for Zyphra/ZONOS3-Small")
    ap.add_argument("requests", type=Path, help="JSONL file with {id, input, seed?} per line")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--voice", type=str, default=None, help="Narrator voice (.wav, .flac, .mp3, .safetensors, or .codes.npy)")
    ap.add_argument("--ref-text", type=str, default=None, help="Transcript of narrator reference clip (recommended)")
    ap.add_argument("--instructions", type=str, default=None, help="Voice design / delivery instructions")
    ap.add_argument("--language", type=str, default=None, help="Language code for zyphra-textnorm (e.g. en, es)")
    ap.add_argument("--artifact", type=str, default="Zyphra/ZONOS3-Small")
    ap.add_argument("--revision", type=str, default=None, help="Optional Hugging Face model revision/commit SHA")
    ap.add_argument("--precision", choices=("nvfp4", "q8"), default="nvfp4")
    ap.add_argument("--zac", default="full", help="full | keep2 | path/to/codec_decoder.safetensors")
    ap.add_argument(
        "--gdn-dtype",
        choices=("fp16", "bf16", "fp32"),
        default="fp16",
        help="GDN recurrent state dtype (fp16 halves state VRAM and speeds up the GDN kernel ~2x)",
    )
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--batch", type=int, default=384, help="Max concurrent slots (up to 384 on 80GB, 512-640 on 94GB)")
    ap.add_argument("--kv-pages", type=int, default=None)
    ap.add_argument("--max-prefill-rows", type=int, default=8192)
    ap.add_argument("--burst-steps", type=int, default=8)
    ap.add_argument("--min-admit", type=int, default=None, help="Free slots before admitting (default: auto ~batch/8)")
    ap.add_argument(
        "--min-lead-in-ms",
        type=float,
        default=0.0,
        help="Optional onset guard: retry clips starting with less than N ms of leading silence (e.g. 60)",
    )
    ap.add_argument("--max-new-tokens", type=int, default=1000)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--top-k", type=int, default=80)
    ap.add_argument("--top-p", type=float, default=0.69)
    ap.add_argument("--repetition-penalty", type=float, default=2.4)
    ap.add_argument("--gain-db", type=float, default=None)
    ap.add_argument("--ceiling-dbtp", type=float, default=-3.0)
    ap.add_argument(
        "--nvfp4-cache",
        type=Path,
        default=_default_nvfp4_cache(),
        help="Disk cache path for pre-repacked NVFP4 expert weights (pass '' via env to disable)",
    )
    ap.add_argument(
        "--voice-cache-dir",
        type=Path,
        default=_default_voice_cache(),
        help="Disk cache dir for encoded narrator voice prefix",
    )
    ap.add_argument("--no-nvfp4-cache", action="store_true", help="Disable pre-repacked NVFP4 disk cache")
    ap.add_argument("--no-voice-cache", action="store_true", help="Disable narrator prefix disk cache")
    ap.add_argument(
        "--sort-by-length",
        action="store_true",
        default=True,
        help="Schedule longest passages first to minimize drain tail (default: enabled)",
    )
    ap.add_argument("--no-sort-by-length", dest="sort_by_length", action="store_false")
    args = ap.parse_args(argv)

    stop_requested = False

    def _sig(*_):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    reqs = [json.loads(line) for line in args.requests.read_text(encoding="utf-8").splitlines() if line.strip()]
    engine = BatchEngine(
        voice=args.voice,
        artifact=args.artifact,
        revision=args.revision,
        ref_text=args.ref_text,
        instructions=args.instructions,
        language=args.language,
        precision=args.precision,
        zac_variant=args.zac,
        gdn_dtype=args.gdn_dtype,
        device=args.device,
        max_batch=args.batch,
        kv_pages=args.kv_pages,
        max_prefill_rows=args.max_prefill_rows,
        max_frames=args.max_new_tokens,
        burst_steps=args.burst_steps,
        min_admit=args.min_admit,
        min_lead_in_ms=args.min_lead_in_ms,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        gain_db=args.gain_db,
        ceiling_dbtp=args.ceiling_dbtp,
        nvfp4_cache_path=None if args.no_nvfp4_cache else args.nvfp4_cache,
        voice_cache_dir=None if args.no_voice_cache else args.voice_cache_dir,
    )
    stats = engine.run(
        reqs,
        args.out_dir,
        on_result=lambda ev: print(json.dumps(ev), flush=True),
        stop_flag=lambda: stop_requested,
        sort_by_length=args.sort_by_length,
    )
    print(json.dumps(stats), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
