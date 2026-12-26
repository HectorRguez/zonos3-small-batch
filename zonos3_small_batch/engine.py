"""Continuous-batching offline TTS engine and CLI for Zyphra/ZONOS3-Small.

Reads JSONL passages and writes one WAV per passage, with duration-plausibility retries, overlapped GPU vocoding,
in-process audio mastering and a graceful drain on SIGTERM.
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
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch

from .batch_lm import PAGE, GpuPrefixSnapshot, OfflineBatchLM
from .codec_fast import FastZacDecoder, cache_root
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
MAX_RETRIES = 2  # extra takes per passage, for implausible durations and short lead-ins together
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
    """Download only the files needed for offline TTS (skips codec_encoder 2.0 GB & teacher 0.8 GB)."""
    local = Path(artifact).expanduser()
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download

    files = list(TTS_ONLY_FILES) + [EXPERT_FILES[precision]]
    if zac_variant in ("keep2", "keep2_plain"):
        files.remove("codec_decoder.safetensors")  # keep2 replaces the 2.07 GB full decoder
    allow = ["config.json"] + [f"zonos3/{f}" for f in files]
    return Path(snapshot_download(repo_id=str(artifact), revision=revision, allow_patterns=allow)) / "zonos3"


def duration_plausible(seconds: float, spoken_chars: int, *, hit_cap: bool = False, pause_s: float = 0.0) -> bool:
    """Check whether a synthesized take is plausible (rejects zero-length, cap-truncated, or absurd durations).

    `pause_s` is the silence the text asks for with pause tags.
    """
    if hit_cap or seconds <= 0.0:
        return False
    if spoken_chars >= 25:
        min_s = max(0.35, spoken_chars / 48.0)
        max_s = max(16.0, spoken_chars / 2.5) + pause_s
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
    """FNV-1a default seed, the same as `cpp/zonos3-batch.cpp` of the ZONOS3-Mini batch engine."""
    h = 2166136261
    for b in item_id.encode("utf-8"):
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h % 2147483647


def _file_sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@dataclass
class Take:
    """One synthesized attempt at a passage."""

    codes: torch.Tensor | None  # [10, F] int64
    stop_reason: str  # "eos", "length" or "empty_text"
    plausible: bool
    ready_event: torch.cuda.Event | None = None  # set once `codes` is safe to read from another stream


@dataclass
class PassageJob:
    id: str
    out_path: str
    text: str  # normalized
    base_seed: int
    spoken_chars: int  # without speaker and pause tags
    pause_s: float  # silence asked for with [pause:x] tags
    suffix_tokens: torch.Tensor | None = None  # None: nothing to speak
    max_frames: int = 0
    prefix: GpuPrefixSnapshot | None = None
    kv_pages: int = 0  # expected use, without the prefix's shared pages
    started: bool = False
    attempt: int = 0
    fallback: tuple[Take, float] | None = None  # best implausible take (codes on the CPU) and its duration error
    voiced: tuple[Take, torch.Tensor, float] | None = None  # decoded take with the longest lead-in: (take, pcm, ms)


def _read_audio_mono_f32(path: Path) -> tuple[torch.Tensor, int]:
    """Read WAV, FLAC, or MP3 reference audio into mono float32 tensor + sample rate."""
    if path.suffix.lower() == ".wav":
        from zonos3.audio import read_wav

        return read_wav(str(path))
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
    artifact: Path,
    cfg,
    device: torch.device,
    rope: torch.Tensor,
):
    """Build the narrator prefix shared by all passages: its tokens and the refcomp override of its reference rows."""
    from zonos3 import prompt, safetensors
    from zonos3.config import SYSTEM, TOKENS, USER
    from zonos3.refcomp import refcomp_rows

    ops = [prompt._t(SYSTEM, TOKENS["tts"])]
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
    return rows.tokens, override, override_rows


def add_pause_marker(
    tokens: torch.Tensor, override: torch.Tensor | None, override_rows: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """The narrator prefix in pause mode: upstream puts `<pauses>` right after `<system><tts>`."""
    from zonos3 import prompt
    from zonos3.config import TOKENS

    marker = prompt.build_rows([prompt._t(TOKENS["pauses"])]).tokens
    tokens = torch.cat([tokens[:2], marker.to(tokens), tokens[2:]])
    return tokens, override, None if override_rows is None else override_rows + 1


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
    weights_gib: float,
    *,
    precision: str = "nvfp4",
    zac_variant: str = "full",
    gdn_dtype: str = "fp32",
    max_frames: int = 1000,
    reserve_gib: float | None = None,
) -> int:
    """Pick safe kv_pages fitting in free VRAM after weights, GDN states, codec, and workspaces."""
    gib = 1 << 30
    if reserve_gib is None:
        reserve_gib = 2.1 if (free_bytes / gib) < 40.0 else 5.0
    zac_gib = 0.45 if zac_variant in ("keep2", "keep2_plain") else (2.5 if (free_bytes / gib) < 40.0 else 4.0)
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
    # Pages per slot: enough for prefix + suffix + max_frames
    max_pages_per_slot = max(8, math.ceil((max_frames + 512) / 128))
    return max(256, min(pages, (max_batch + 1) * max_pages_per_slot))


def _expected_slot_pages(
    prefix_len: int, suffix_len: int, norm_chars: int, max_frames: int, pause_frames: int = 0
) -> int:
    """KV pages a passage is expected to use beyond the prefix's shared ones: ~1.5x its likely duration + 48 frames.

    A take that runs longer can exceed this; `run()` then evicts and requeues passages on `OutOfPages`.
    """
    # ~1.0 frame per spoken char (15 chars/s at 15 fps) * 1.5 headroom + 48 frames
    est_frames = min(max_frames, max(64, int(norm_chars * 1.5) + 48) + pause_frames)
    total_pages = math.ceil((prefix_len + suffix_len + est_frames + 16) / PAGE)
    return max(2, total_pages - prefix_len // PAGE)


class BatchEngine:
    """Offline continuous-batching audiobook engine for ZONOS3-Small."""

    def __init__(
        self,
        voice: str | None = None,
        *,
        artifact: str | Path = "Zyphra/ZONOS3-Small",
        revision: str | None = None,
        ref_text: str | None = None,
        instructions: str | None = None,
        language: str | None = None,
        precision: str = "nvfp4",
        zac_variant: str = "full",
        device: int = 0,
        max_batch: int = 128,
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
        moe_mode: str = "auto",
        gdn_dtype: str = "fp16",
        nvfp4_cache_path: str | Path | None = None,
        voice_cache_dir: str | Path | None = None,
        codec_cache_dir: str | Path | None = None,
        lazy_drain: bool = False,
        vocoder_batch_frames: int = 4096,
        io_workers: int = 8,
    ):
        t0 = time.monotonic()
        if precision not in EXPERT_FILES:
            raise ValueError(f"Unknown precision {precision!r}; use one of {sorted(EXPERT_FILES)}")
        if max_batch < 1:
            raise ValueError(f"max_batch must be at least 1, got {max_batch}")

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
        # Refill as soon as 1/8 of the slots are free, clamped to 4..24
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

        t_v0 = time.monotonic()
        self._voice_cache_dir = Path(voice_cache_dir) if voice_cache_dir is not None else None
        self._revision = revision
        voice_key = self._make_voice_key(voice, ref_text, instructions)
        self._prefix = self._prepare_prefix(voice, ref_text, instructions, content_sha=voice_key[0])
        self.voice_prep_s = time.monotonic() - t_v0

        free_b, _ = torch.cuda.mem_get_info(self.device)
        if free_b < 40 * (1 << 30):
            # Keep prefill & vocoder workspaces compact on 32 GB cards to maximize batch size & KV pages
            max_prefill_rows = min(max_prefill_rows, 1024)
            vocoder_batch_frames = min(vocoder_batch_frames, 768)
        elif zac_variant not in ("keep2", "keep2_plain"):
            # 80-layer full_mr has 8x deeper trunk activations; 2048 frames (~136 s) keeps VRAM headroom wide at >350x RT
            vocoder_batch_frames = min(vocoder_batch_frames, 2048)
        if kv_pages is None:
            files = [self.artifact / name for name in (EXPERT_FILES[precision], "lm_dense.safetensors")]
            kv_pages = auto_kv_pages(
                free_b,
                self.cfg,
                max_batch,
                sum(f.stat().st_size for f in files) / (1 << 30),
                precision=precision,
                zac_variant=zac_variant,
                gdn_dtype=gdn_dtype,
                max_frames=max_frames,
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
            moe_mode=moe_mode,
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
            cache_dir=codec_cache_dir,
            max_batch_frames=vocoder_batch_frames,
        )
        self.load_zac_s = time.monotonic() - t_zac0

        t_w0 = time.monotonic()
        self.blm.warmup_and_capture((self.burst_steps, self.drain_burst_steps), lazy_drain=lazy_drain)
        self.warmup_s = time.monotonic() - t_w0
        self._voc_warmed = False

        t_p0 = time.monotonic()
        self.prefix_snap = self.blm.build_prefix_cache(*self._prefix)
        self._pause_snap: GpuPrefixSnapshot | None = None  # built by the first run() with pause tags
        self._voice_key: tuple | None = voice_key
        self.prefix_s = time.monotonic() - t_p0
        self.boot_s = time.monotonic() - t0

        from zonos3 import safetensors

        safetensors.close_readers()

    @property
    def drain_burst_steps(self) -> int:
        """Burst length once the queue is empty: rows that finish early then idle for less time."""
        return min(self.burst_steps, 4)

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
                return prefix_tokens, f.read("override").to(self.device), f.read("override_rows")

        from zonos3.lm import rope_table

        try:
            voice_obj = (
                load_narrator_voice(voice, self.artifact, self.cfg, self.device, ref_text=ref_text)
                if voice
                else None
            )
            tmp_rope = rope_table(self.cfg, self.device)
            prefix_tokens, prefix_ov, prefix_ov_rows = compute_shared_prefix(
                self.tokenizer, voice_obj, instructions, self.artifact, self.cfg, self.device, tmp_rope
            )
            del tmp_rope, voice_obj
        finally:
            _zst.close_readers()  # idle reader threads would outlive a voice switch
            gc.collect()
            torch.cuda.empty_cache()
        if vcache_file is not None:
            try:
                vcache_file.parent.mkdir(parents=True, exist_ok=True)
                to_w = {
                    "tokens": prefix_tokens.cpu(),
                    "override": prefix_ov.cpu(),
                    "override_rows": prefix_ov_rows.cpu(),
                }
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
        If encoding the new voice fails, the current one stays. If its GPU prefill fails, the engine has no voice
        until a later `set_voice()` succeeds.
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
            self.prefix_snap = self._pause_snap = None  # also drops the old snapshots' GPU tensors
            t0 = time.monotonic()
            self.prefix_snap = self.blm.build_prefix_cache(*prefix)
            self._prefix = prefix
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

    def _pause_prefix(self) -> GpuPrefixSnapshot:
        """The narrator prefix for passages with pause tags. Built on first use, while no slot is active."""
        if self._pause_snap is None:
            self._pause_snap = self.blm.build_prefix_cache(*add_pause_marker(*self._prefix))
        return self._pause_snap

    def _prepare_text(self, raw: str) -> str:
        from zonos3 import prompt, tags, textnorm

        code = textnorm.language_code(self.language) if self.language else None
        t = tags.normalize(raw)
        if code is not None:
            t = textnorm.normalize(t, code)
        t = prompt.drop_short_pauses(t)
        return prompt.drop_enclosing_quote(t)

    def _prepare_jobs(self, requests: Iterable[dict], out_dir: Path) -> list[PassageJob]:
        """Validate ids, normalize and tokenize every passage. Text with nothing to speak gets no `suffix_tokens`."""
        from zonos3.program import chunk_max_frames
        from zonos3.tokenizer import SPECIAL_SURFACE

        reqs = list(requests)
        validate_passage_ids([str(r["id"]) for r in reqs])
        jobs: list[PassageJob] = []
        for r in reqs:
            pid, raw = str(r["id"]), str(r["input"])
            text = self._prepare_text(raw)
            marks = list(SPECIAL_SURFACE.finditer(text))
            pause_s = sum(float(m["p"]) for m in marks if m["p"])
            if pause_s and any(m["k"] and not m["bc"] for m in marks):
                raise ValueError(f"Passage {pid!r} mixes [pause:x] and [speaker:k] tags; one passage can use only one")
            spoken = SPECIAL_SURFACE.sub("", text).strip()
            job = PassageJob(
                id=pid,
                out_path=str(out_dir / f"{pid}.wav"),
                text=text,
                base_seed=int(r["seed"]) % 2147483647 if r.get("seed") is not None else id_seed(pid),
                spoken_chars=max(len(spoken), len(SPECIAL_SURFACE.sub("", raw).strip())),
                pause_s=pause_s,
            )
            if spoken:
                pause_frames = math.ceil(pause_s * FRAME_RATE)
                job.suffix_tokens = build_passage_suffix(self.tokenizer, text)
                job.max_frames = min(self.max_frames, chunk_max_frames(text) + pause_frames)
                job.prefix = self._pause_prefix() if pause_s else self.prefix_snap
                job.kv_pages = _expected_slot_pages(
                    job.prefix.length, len(job.suffix_tokens), len(text), job.max_frames, pause_frames
                )
            jobs.append(job)
        return jobs

    def run(
        self,
        requests: Iterable[dict],
        out_dir: str | Path,
        *,
        on_result: Callable[[dict], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        sort_by_length: bool = False,
    ) -> dict:
        """Synthesize `{id, input, seed?}` requests into `out_dir/<id>.wav` and return the run's statistics.

        `on_result` gets one event per finished WAV, from a writer thread. Once `should_stop()` returns True no
        further passage is started, and those already started are finished, retries included.
        """
        if self.prefix_snap is None:
            raise RuntimeError("No narrator prefix: the last set_voice() failed; call set_voice() again before run()")
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        def _check_stop() -> bool:
            if should_stop is None:
                return False
            try:
                return bool(should_stop())
            except Exception as exc:
                log.warning("stop callback raised (%s); ignoring and continuing", exc)
                return False

        # On a warm engine the previous run's cached blocks would leave a 32 GB card no room for this one
        torch.cuda.empty_cache()

        # Start vocoder warmup: run synchronously on non-Hopper GPUs (PyTorch SDPA context manager mutates
        # global backend flags), or overlap on a background thread on Hopper where fused CuTe trunk is used.
        voc_warm_err: list[BaseException] = []
        voc_warm_thread: threading.Thread | None = None
        if not self._voc_warmed:
            if not self.vocoder.model.uses_fused_trunk:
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

        t_norm0 = time.monotonic()
        jobs = self._prepare_jobs(requests, out_path)
        norm_s = time.monotonic() - t_norm0

        out_mtx = threading.Lock()
        total_audio_s = 0.0
        passages_written = 0

        def finish_wav(job: PassageJob, take: Take, pcm_cpu: torch.Tensor, attempts: int) -> None:
            nonlocal total_audio_s, passages_written
            if pcm_cpu.numel() == 0:
                raise RuntimeError(f"Empty waveform produced for passage id={job.id!r}")
            if pcm_cpu.dtype == torch.int16:
                sha, nsamples = write_pcm16_wav_atomic(job.out_path, pcm_cpu.numpy(), SAMPLE_RATE)
            else:
                arr = master_passage(soft_limit(pcm_cpu.numpy()), SAMPLE_RATE, self.gain_db, self.ceiling_dbtp)
                sha, nsamples = write_wav_atomic(job.out_path, arr, SAMPLE_RATE)
            dur = nsamples / float(SAMPLE_RATE)
            ev = {
                "id": job.id,
                "path": job.out_path,
                "audio_s": round(dur, 3),
                "samples": nsamples,
                "sha256": sha,
                "attempts": attempts,
                "plausible": take.plausible,
                "stop_reason": take.stop_reason,
            }
            with out_mtx:
                total_audio_s += dur
                passages_written += 1
                if on_result is not None:
                    on_result(ev)

        # Text with nothing to speak becomes silence (its pause tags, or 0.1 s): the model would invent speech
        to_speak: list[PassageJob] = []
        for job in jobs:
            if job.suffix_tokens is not None:
                to_speak.append(job)
                continue
            silence = torch.zeros(round(SAMPLE_RATE * max(0.1, job.pause_s)), dtype=torch.int16)
            finish_wav(job, Take(None, "empty_text", True), silence, attempts=0)
        blanks = len(jobs) - len(to_speak)
        if sort_by_length:
            to_speak.sort(key=lambda job: len(job.text), reverse=True)
        pending: collections.deque[PassageJob] = collections.deque(to_speak)

        # Background vocoder thread + CPU WAV/mastering pool + lead-in retry queue
        voc_cv = threading.Condition()
        voc_q: collections.deque[tuple[PassageJob, Take]] = collections.deque()
        voc_eof = False
        voc_err: list[BaseException] = []

        requeue_cv = threading.Condition()
        requeue_q: collections.deque[PassageJob] = collections.deque()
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

        def submit_wav(job: PassageJob, take: Take, pcm: torch.Tensor) -> None:
            job.fallback = job.voiced = None
            fut = io_pool.submit(finish_wav, job, take, pcm, job.attempt + 1)
            with io_futs_mtx:
                io_futs.append(fut)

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
                    batch: list[tuple[PassageJob, Take]] = []
                    with voc_cv:
                        while not voc_q and not voc_eof:
                            voc_cv.wait()
                        if not voc_q:
                            return
                        while voc_q and len(batch) < 64:
                            batch.append(voc_q.popleft())
                    for _, take in batch:
                        self.vocoder.stream.wait_event(take.ready_event)
                    pcms = self.vocoder.decode_batch([take.codes for _, take in batch], as_pcm16=gpu_pcm16)
                    for (job, take), pcm in zip(batch, pcms):
                        retry = False
                        if self.min_lead_in_ms > 0.0:
                            lead = measure_lead_in_ms(pcm.numpy(), SAMPLE_RATE)
                            if job.voiced is None or lead > job.voiced[2]:
                                job.voiced = (take, pcm, lead)
                            retry = lead < self.min_lead_in_ms and job.attempt < MAX_RETRIES
                            if not retry and lead < self.min_lead_in_ms:
                                take, pcm, _ = job.voiced  # the longest lead-in of all takes
                        if retry:
                            job.attempt += 1
                        else:
                            submit_wav(job, take, pcm)
                        with requeue_cv:
                            if retry:
                                lead_in_retries += 1
                                requeue_q.append(job)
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

        # Main continuous-batching LM loop
        t_synth0 = time.monotonic()
        lm_stream = torch.cuda.current_stream(self.device)
        blm = self.blm
        free_slots: list[int] = list(range(self.max_batch - 1, -1, -1))
        slot_to_job: dict[int, PassageJob] = {}
        live_rows: list[int] = []  # rows of `blm.row_slots` that are still speaking

        prefill_s = 0.0
        decode_s = 0.0
        total_bursts = 0
        total_steps = 0
        total_slot_steps = 0
        retries = 0
        stopped = False
        hold_admissions = False  # after an eviction, until a passage finishes and frees its KV pages for good

        def select_admissions() -> list[int]:
            """Move pending passages into free slots while their expected KV pages fit; returns the new slots."""
            new_slots: list[int] = []
            # Free pages, minus what the live passages are still expected to take
            avail_pages = len(blm.lm.free_pages)
            for s, job in slot_to_job.items():
                have = len(blm.lm.pages[s]) - job.prefix.length // PAGE
                avail_pages -= max(0, job.kv_pages - have)
            while pending and free_slots:
                job = pending[0]
                if slot_to_job and avail_pages < job.kv_pages:
                    break
                # An empty batch always takes one passage, even an over-budget one, if its prompt fits
                if not slot_to_job and len(blm.lm.free_pages) < max(
                    2, math.ceil((job.prefix.length + len(job.suffix_tokens)) / PAGE) + 1
                ):
                    raise RuntimeError(
                        f"Passage {job.id!r} requires more KV pages than pool capacity ({self.kv_pages}); "
                        "increase --kv-pages"
                    )
                pending.popleft()
                s = free_slots.pop()
                slot_to_job[s] = job
                job.started = True
                avail_pages -= job.kv_pages
                new_slots.append(s)
            return new_slots

        def release(slot: int) -> None:
            blm.release_slot(slot)
            free_slots.append(slot)

        from zonos3.lm import OutOfPages

        try:
            while not voc_err:
                with requeue_cv:
                    while requeue_q:
                        pending.appendleft(requeue_q.popleft())
                _check_io_errors()
                if not stopped and _check_stop():
                    stopped = True
                    pending = collections.deque(job for job in pending if job.started)

                # (a) Admit passages when enough slots are free (or nothing runs / tail of queue), and drop dead rows
                new_slots: list[int] = []
                if pending and not hold_admissions and (
                    not slot_to_job or len(free_slots) >= min(self.min_admit, len(pending))
                ):
                    new_slots = select_admissions()
                if new_slots:
                    tp0 = time.monotonic()
                    new = [slot_to_job[s] for s in new_slots]
                    seeds = [(job.base_seed + job.attempt * 7919) % 2147483647 for job in new]
                    max_frames = [job.max_frames for job in new]
                    frame0 = blm.prefill_and_sample_first(
                        new_slots, [job.suffix_tokens for job in new], seeds, max_frames, [job.prefix for job in new]
                    )
                    blm.repack_rows(live_rows, new_slots, frame0, seeds, max_frames)
                    prefill_s += time.monotonic() - tp0
                elif len(live_rows) != len(blm.row_slots):
                    blm.repack_rows(live_rows)
                live_rows = list(range(len(blm.row_slots)))

                if not slot_to_job:
                    # A take still in the vocoder may come back for a lead-in retry. Check requeue_q under the lock
                    # first, so a retry that arrived after the drain above is never lost.
                    if self.min_lead_in_ms > 0.0:
                        with requeue_cv:
                            if requeue_q:
                                continue
                            if in_flight_voc > 0:
                                requeue_cv.wait(timeout=0.05)
                                continue
                    break

                # (b) Run a K-step GPU burst (single CUDA graph launch; shrink to 4 steps in drain tail)
                step_k = self.burst_steps if pending else self.drain_burst_steps
                td0 = time.monotonic()
                try:
                    done_l, eos_l = blm.run_burst(step_k)
                except OutOfPages:
                    if len(live_rows) <= 1:
                        raise
                    # Requeue the passages that lose the least audio, and let the others finish first
                    def generated(row: int) -> int:
                        slot = blm.row_slots[row]
                        job = slot_to_job[slot]
                        return blm.lm.length[slot] - job.prefix.length - len(job.suffix_tokens)

                    n_evict = max(1, len(live_rows) // 8)
                    evicted = sorted(live_rows, key=generated)[:n_evict]
                    for r in evicted:
                        s = blm.row_slots[r]
                        pending.appendleft(slot_to_job.pop(s))
                        release(s)
                    live_rows = [r for r in live_rows if r not in evicted]
                    hold_admissions = True
                    log.warning("KV pressure hit OutOfPages; requeued %d slot(s) and continuing", n_evict)
                    continue
                decode_s += time.monotonic() - td0
                total_bursts += 1
                total_steps += step_k
                total_slot_steps += len(blm.row_slots) * step_k

                # (c) Judge finished takes, then hand the good ones to the vocoder
                done_rows = [r for r, done in enumerate(done_l) if done]
                if not done_rows:
                    continue
                live_rows = [r for r, done in enumerate(done_l) if not done]
                hold_admissions = False
                ready: list[tuple[PassageJob, Take]] = []
                done_slots = [blm.row_slots[r] for r in done_rows]
                for r, s in zip(done_rows, done_slots):
                    job = slot_to_job.pop(s)
                    frames = eos_l[r]
                    hit_cap = frames >= job.max_frames
                    audio_s = frames / FRAME_RATE
                    take = Take(
                        codes=blm.extract_codes_gpu(s, frames),
                        stop_reason="length" if hit_cap else "eos",
                        plausible=duration_plausible(
                            audio_s, job.spoken_chars, hit_cap=hit_cap, pause_s=job.pause_s
                        ),
                    )
                    if not take.plausible:
                        # Keep the implausible take closest to the expected duration
                        miss_s = abs(audio_s - max(0.5, job.spoken_chars / 15.0) - job.pause_s)
                        if frames > 0 and (job.fallback is None or miss_s < job.fallback[1]):
                            job.fallback = (replace(take, codes=take.codes.cpu()), miss_s)
                        if job.attempt < MAX_RETRIES:
                            job.attempt += 1
                            retries += 1
                            pending.appendleft(job)
                            continue
                        if job.voiced is not None:  # an earlier plausible take, retried only for its lead-in
                            submit_wav(job, job.voiced[0], job.voiced[1])
                            continue
                        if job.fallback is None:
                            raise RuntimeError(
                                f"Passage {job.id!r} produced 0 audio frames after {job.attempt + 1} attempts"
                            )
                        take = job.fallback[0]
                        take.codes = take.codes.to(self.device, non_blocking=True)
                    ready.append((job, take))

                # The copies made by extract_codes_gpu are queued on lm_stream, so the slots can be reused
                for s in done_slots:
                    release(s)

                if ready:
                    # One event, recorded after every extraction and H2D copy of this burst, so the vocoder never
                    # reads codes early
                    ev = torch.cuda.Event()
                    ev.record(lm_stream)
                    for _, take in ready:
                        take.ready_event = ev
                    with requeue_cv:
                        in_flight_voc += len(ready)
                    with voc_cv:
                        voc_q.extend(ready)
                        voc_cv.notify_all()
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
        expected = blanks + sum(job.started for job in to_speak)
        if passages_written != expected:
            raise RuntimeError(f"Incomplete run: wrote {passages_written} of {expected} started passages")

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


def _default_cache(env_name: str, leaf: str) -> Path | None:
    """`$env_name` if set (empty: no cache), else `leaf` in the package's cache directory."""
    env = os.environ.get(env_name)
    if env is None:
        return cache_root() / leaf
    return Path(env).expanduser() if env.strip() else None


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
    ap.add_argument(
        "--batch",
        type=int,
        default=384,
        help="Max concurrent slots (80 on a 32 GB RTX 5090, 256-384 on 80 GB, 512 on 94 GB)",
    )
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
        default=_default_cache("ZONOS3_NVFP4_CACHE", "lm_experts_nvfp4_repacked.safetensors"),
        help="Disk cache path for pre-repacked NVFP4 expert weights (pass '' via env to disable)",
    )
    ap.add_argument(
        "--voice-cache-dir",
        type=Path,
        default=_default_cache("ZONOS3_VOICE_CACHE", "voice_cache"),
        help="Disk cache dir for encoded narrator voice prefix",
    )
    ap.add_argument("--no-nvfp4-cache", action="store_true", help="Disable pre-repacked NVFP4 disk cache")
    ap.add_argument("--no-voice-cache", action="store_true", help="Disable narrator prefix disk cache")
    ap.add_argument(
        "--sort-by-length",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Schedule longest passages first to minimize drain tail (default: enabled)",
    )
    args = ap.parse_args(argv)

    stop_requested = False

    def _sig(*_):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    with open(args.requests, encoding="utf-8") as f:
        reqs = [json.loads(line) for line in f if line.strip()]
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
        should_stop=lambda: stop_requested,
        sort_by_length=args.sort_by_length,
    )
    print(json.dumps(stats), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
