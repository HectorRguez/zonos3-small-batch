"""Continuous-batching offline TTS engine and CLI for Zyphra/ZONOS3-Small.

Matches the JSONL input/output contract, duration-plausibility retry logic, overlapped GPU vocoding,
in-process audio mastering, and SIGTERM graceful drain of `zonos3-batch` (Mini).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gc
import json
import math
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch

from .batch_lm import OfflineBatchLM, default_bucket_ladder
from .codec_fast import FastZacDecoder
from .mastering import SAMPLE_RATE, master_passage, soft_limit, write_pcm16_wav_atomic, write_wav_atomic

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


def resolve_tts_artifact(artifact: str | Path = "Zyphra/ZONOS3-Small", *, precision: str = "nvfp4",
                         zac_variant: str = "full", revision: str | None = None) -> Path:
    """Download ONLY the files needed for offline TTS (skips codec_encoder 2.0 GB & teacher 0.8 GB!)."""
    local = Path(artifact).expanduser()
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download

    files = list(TTS_ONLY_FILES) + [EXPERT_FILES[precision]]
    if zac_variant in ("keep2", "keep2_plain"):
        files.remove("codec_decoder.safetensors")  # don't even download 2.07 GB full_mr if using keep2!
    allow = [f"zonos3/{f}" for f in files]
    return Path(snapshot_download(repo_id=str(artifact), revision=revision, allow_patterns=allow)) / "zonos3"


def duration_plausible(seconds: float, spoken_chars: int) -> bool:
    """Matches cpp/zonos3-batch.cpp duration_plausible()."""
    if seconds <= 0.0:
        return False
    if spoken_chars >= 25:
        min_s = max(0.35, spoken_chars / 48.0)
        max_s = max(16.0, spoken_chars / 2.5)
        if seconds < min_s or seconds > max_s:
            return False
    return True


def id_seed(item_id: str) -> int:
    """FNV-1a default seed matching cpp/zonos3-batch.cpp."""
    h = 2166136261
    for b in item_id.encode("utf-8"):
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h % 2147483647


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


@dataclass
class VocoderWork:
    id: str
    out_path: str
    codes_gpu: torch.Tensor  # [10, F] int64 on GPU (or CPU)
    ready_event: torch.cuda.Event | None = None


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

    # Audio file (.wav/.mp3/.flac): encode once with WaveEncoder then immediately free VRAM
    from zonos3.audio import read_wav, resample
    from zonos3.wave_encoder import load_wave_encoder

    wave, sr = read_wav(str(p))
    wave = torch.as_tensor(wave, dtype=torch.float32)
    if wave.dim() == 2:
        wave = wave.mean(0)
    # Truncate to max 240s
    if wave.numel() > 240 * sr:
        wave = wave[: 240 * sr]
    we_path = artifact / cfg.wave_encoder
    we = load_wave_encoder(we_path, device)
    with torch.inference_mode():
        wave_44k = resample(wave.to(device), sr, SAMPLE_RATE)
        latents = we.encode(wave_44k)  # CPU float32 [F, 1024]
    del we, wave_44k
    gc.collect()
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
    reserve_gib: float = 5.0,
) -> int:
    """Pick safe kv_pages fitting in free VRAM after weights, GDN states, codec, and workspaces."""
    gib = 1 << 30
    weights_gib = {"nvfp4": 34.7, "q8": 59.1}.get(precision, 35.0)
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
    # Cap at 8 pages per slot (1024 tokens/slot; avg passage is ~330 tokens) to leave headroom for B=512-640
    return max(256, min(pages, (max_batch + 1) * 8))


class BatchEngine:
    """Offline continuous-batching audiobook engine for ZONOS3-Small."""

    def __init__(
        self,
        *,
        artifact: str | Path = "Zyphra/ZONOS3-Small",
        voice: str | None = None,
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
        min_admit: int = 48,
        temperature: float = 0.75,
        top_k: int = 80,
        top_p: float = 0.69,
        repetition_penalty: float = 2.4,
        gain_db: float | None = None,
        ceiling_dbtp: float = -3.0,
        use_cute_glue: bool = True,
        moe_mode: str = "auto",
        head_gemm_mode: str = "cublas",
        gdn_dtype: str = "fp16",
        nvfp4_cache_path: str | Path | None = None,
        voice_cache_dir: str | Path | None = None,
        lazy_drain: bool = False,
        vocoder_batch_frames: int = 4096,
        io_workers: int = 8,
        buckets: Sequence[int] | None = None,
    ):
        t0 = time.monotonic()
        self.device = torch.device("cuda", device)
        torch.cuda.set_device(self.device)
        self.precision = precision
        self.zac_variant = zac_variant
        self.gdn_dtype = gdn_dtype
        self.language = language
        self.instructions = instructions
        self.max_batch = max_batch
        self.max_frames = max_frames
        self.burst_steps = max(1, burst_steps)
        self.min_admit = max(1, min_admit)
        self.gain_db = gain_db
        self.ceiling_dbtp = ceiling_dbtp
        self.io_workers = max(1, io_workers)

        from zonos3.config import ModelConfig
        from zonos3.tokenizer import SuperBPE

        self.artifact = resolve_tts_artifact(artifact, precision=precision, zac_variant=zac_variant)
        meta = json.loads((self.artifact / "config.json").read_text())
        self.cfg = ModelConfig.from_params(meta["model"])
        self.tokenizer = SuperBPE.load(self.artifact / "tokenizer.json")

        # 1. Load cached prefix (tokens + refcomp override) OR encode narrator voice once & cache (~380 KB!)
        t_v0 = time.monotonic()
        import hashlib
        from zonos3 import safetensors as _zst

        vcache_file = None
        if voice_cache_dir is not None and voice:
            vp = Path(voice)
            vkey = hashlib.sha256(
                f"{vp.resolve()}:{vp.stat().st_size}:{ref_text or ''}:{instructions or ''}".encode()
            ).hexdigest()[:16]
            vcache_file = Path(voice_cache_dir) / f"prefix_{vkey}.safetensors"

        if vcache_file is not None and vcache_file.is_file():
            with _zst.open(vcache_file) as f:
                prefix_tokens = f.read("tokens")
                prefix_ov = f.read("override").to(self.device) if "override" in f else None
                prefix_ov_rows = f.read("override_rows") if "override_rows" in f else None
        else:
            voice_obj = (
                load_narrator_voice(voice, self.artifact, self.cfg, self.device, ref_text=ref_text)
                if voice
                else None
            )
            from zonos3.lm import rope_table

            tmp_rope = rope_table(self.cfg, self.device)
            prefix_tokens, prefix_ov, prefix_ov_rows = compute_shared_prefix(
                self.tokenizer, voice_obj, instructions, False, self.artifact, self.cfg, self.device, tmp_rope
            )
            del tmp_rope, voice_obj
            gc.collect()
            torch.cuda.empty_cache()
            if vcache_file is not None:
                vcache_file.parent.mkdir(parents=True, exist_ok=True)
                to_w = {"tokens": prefix_tokens.cpu()}
                if prefix_ov is not None and prefix_ov_rows is not None:
                    to_w["override"] = prefix_ov.cpu()
                    to_w["override_rows"] = prefix_ov_rows.cpu()
                _zst.write(vcache_file, to_w)
        self.voice_prep_s = time.monotonic() - t_v0

        # 2. Size KV pages from free VRAM and load OfflineBatchLM + FastZacDecoder
        free_b, _ = torch.cuda.mem_get_info(self.device)
        if kv_pages is None:
            kv_pages = auto_kv_pages(
                free_b, self.cfg, max_batch, precision=precision, zac_variant=zac_variant, gdn_dtype=gdn_dtype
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
        self.blm.set_sampling(temperature, top_k, top_p, repetition_penalty)
        self.load_lm_s = time.monotonic() - t_lm0

        t_zac0 = time.monotonic()
        self.vocoder = FastZacDecoder.from_variant(
            self.artifact, variant=zac_variant, device=self.device, max_batch_frames=vocoder_batch_frames
        )
        self.load_zac_s = time.monotonic() - t_zac0

        # 3. Capture compact CUDA graph ladder upfront, then build GPU-HBM narrator prefix snapshot.
        #    (Vocoder warmup runs lazily in the background vocoder thread at start of `run()`,
        #    overlapping completely with CPU textnorm + initial prefill + first decode steps!)
        t_w0 = time.monotonic()
        self.blm.warmup_and_capture(lazy_drain=lazy_drain, warm_prefill=False)
        self.warmup_s = time.monotonic() - t_w0
        self._voc_warmed = False

        t_p0 = time.monotonic()
        self.prefix_snap = self.blm.build_prefix_cache(prefix_tokens, prefix_ov, prefix_ov_rows)
        del prefix_tokens, prefix_ov, prefix_ov_rows
        self.prefix_s = time.monotonic() - t_p0
        self.boot_s = time.monotonic() - t0

        from zonos3 import safetensors

        safetensors.close_readers()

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
        sort_by_length: bool = False,
    ) -> dict:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        # Start vocoder warmup in background IMMEDIATELY so it overlaps with CPU textnorm + initial prefill!
        voc_warm_err: list[BaseException] = []
        voc_warm_thread: threading.Thread | None = None
        if not self._voc_warmed:
            def _warm_voc() -> None:
                try:
                    self.vocoder.warmup()
                    self._voc_warmed = True
                except BaseException as exc:
                    voc_warm_err.append(exc)

            voc_warm_thread = threading.Thread(target=_warm_voc, name="z3-voc-warm", daemon=True)
            voc_warm_thread.start()

        # 1. Normalize & tokenize passages on CPU (single-threaded avoids Python GIL thrashing in
        #    zyphra-textnorm and leaves CPU/GIL free for background vocoder warmup!)
        t_norm0 = time.monotonic()
        from zonos3.program import chunk_max_frames

        jobs: list[PassageJob] = []
        for idx, item in enumerate(requests):
            pid = str(item["id"])
            raw = str(item["input"])
            norm = self._prepare_text(raw)
            if not norm:
                norm = raw.strip()
            seed = int(item["seed"]) % 2147483647 if item.get("seed") is not None else id_seed(pid)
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
            return {"done": True, "stopped": False, "passages": 0, "audio_s": 0.0, "synth_s": 0.0, "boot_s": round(self.boot_s, 3)}

        order = list(range(len(jobs)))
        if sort_by_length:
            # Longest first minimizes drain tail variance
            order.sort(key=lambda i: len(jobs[i].norm_text), reverse=True)
        pending: collections.deque[int] = collections.deque(order)

        # 2. Background vocoder thread + CPU WAV/mastering pool
        voc_mtx = threading.Lock()
        voc_cv = threading.Condition(voc_mtx)
        voc_q: collections.deque[VocoderWork] = collections.deque()
        voc_eof = False
        voc_err: list[BaseException] = []

        out_mtx = threading.Lock()
        total_audio_s = 0.0
        passages_written = 0
        io_pool = concurrent.futures.ThreadPoolExecutor(max_workers=self.io_workers, thread_name_prefix="z3-wav")
        io_futs: list[concurrent.futures.Future] = []

        def finish_wav(wid: str, wpath: str, pcm_cpu: torch.Tensor) -> None:
            nonlocal total_audio_s, passages_written
            if pcm_cpu.dtype == torch.int16:
                sha, nsamples = write_pcm16_wav_atomic(wpath, pcm_cpu.numpy(), SAMPLE_RATE)
            else:
                arr = pcm_cpu.numpy()
                arr = soft_limit(arr)
                if self.gain_db is not None:
                    arr = master_passage(arr, SAMPLE_RATE, self.gain_db, self.ceiling_dbtp)
                sha, nsamples = write_wav_atomic(wpath, arr, SAMPLE_RATE)
            dur = nsamples / float(SAMPLE_RATE)
            ev = {
                "id": wid,
                "path": wpath,
                "audio_s": round(dur, 3),
                "samples": nsamples,
                "sha256": sha,
            }
            with out_mtx:
                total_audio_s += dur
                passages_written += 1
                if on_result is not None:
                    on_result(ev)

        def vocoder_loop() -> None:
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
                        # Drain up to 64 ready clips so coarse length-bucketing forms wide batches
                        while voc_q and len(batch) < 64:
                            batch.append(voc_q.popleft())
                    with torch.cuda.stream(self.vocoder.stream):
                        for item in batch:
                            if item.ready_event is not None:
                                self.vocoder.stream.wait_event(item.ready_event)
                    pcms = self.vocoder.decode_batch([item.codes_gpu for item in batch], as_pcm16=gpu_pcm16)
                    for item, pcm in zip(batch, pcms):
                        io_futs.append(io_pool.submit(finish_wav, item.id, item.out_path, pcm))
            except BaseException as exc:
                voc_err.append(exc)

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

        # Adaptive page-budget check before admitting a slot (avoid KV exhaustion)
        def can_admit_one(job: PassageJob) -> bool:
            if not free_slots:
                return False
            # Need at least ~4 pages (512 tokens) headroom for the new slot + current live slots
            est_new_pages = max(2, math.ceil((self.prefix_snap.length + int(job.suffix_tokens.shape[0]) + 256) / 128))
            return len(blm.lm.free_pages) >= est_new_pages + len(slot_to_job) // 2

        try:
            while (pending or slot_to_job) and not voc_err:
                if stop_flag is not None and stop_flag():
                    stopped = True
                    pending.clear()

                # (a) Admit new passages when enough slots are free (or nothing running / tail of queue)
                n_free = len(free_slots)
                want_admit = bool(pending) and (
                    not slot_to_job or n_free >= min(self.min_admit, len(pending))
                )
                if want_admit:
                    new_slots: list[int] = []
                    new_suffixes: list[torch.Tensor] = []
                    new_seeds: list[int] = []
                    new_mf: list[int] = []
                    while pending and can_admit_one(jobs[pending[0]]):
                        jid = pending.popleft()
                        pj = jobs[jid]
                        s = free_slots.pop()
                        slot_to_job[s] = jid
                        new_slots.append(s)
                        new_suffixes.append(pj.suffix_tokens)
                        new_seeds.append((pj.base_seed + pj.attempt * 7919) % 2147483647)
                        new_mf.append(pj.max_frames)
                    if new_slots:
                        tp0 = time.monotonic()
                        frame0, plens = blm.prefill_and_sample_first(new_slots, new_suffixes, new_seeds, new_mf)
                        surv_rows = list(range(len(blm.row_slots)))
                        surv_slots = list(blm.row_slots)
                        blm.repack_rows(surv_rows, surv_slots, new_slots, frame0, plens, new_seeds, new_mf)
                        prefill_s += time.monotonic() - tp0

                if not slot_to_job:
                    break

                # (b) Run a K-step GPU burst with ZERO host syncs inside the burst
                td0 = time.monotonic()
                done_l, eos_l, step_l = blm.run_burst(self.burst_steps)
                decode_s += time.monotonic() - td0
                total_bursts += 1
                total_steps += self.burst_steps
                total_slot_steps += len(blm.row_slots) * self.burst_steps

                # (c) Check finished slots -> duration_plausible -> enqueue GPU codes to vocoder
                if any(done_l):
                    surv_rows: list[int] = []
                    surv_slots: list[int] = []
                    enqueued_any = False
                    ev = torch.cuda.Event()
                    for r_idx, (s, is_done, eos_end) in enumerate(zip(blm.row_slots, done_l, eos_l)):
                        if not is_done:
                            surv_rows.append(r_idx)
                            surv_slots.append(s)
                            continue
                        jid = slot_to_job.pop(s)
                        pj = jobs[jid]
                        audio_s = max(0, eos_end) / FRAME_RATE
                        spoken_chars = max(len(pj.raw_text.strip()), len(pj.norm_text.strip()))
                        expected_s = max(0.5, spoken_chars / 15.0)

                        codes_gpu = blm.extract_codes_gpu(s, max(0, eos_end))
                        if audio_s > 0.0 and (
                            pj.best_codes is None
                            or abs(audio_s - expected_s) < abs(pj.best_audio_s - expected_s)
                        ):
                            pj.best_audio_s = audio_s
                            # Keep CPU copy only if we might retry
                            if not duration_plausible(audio_s, spoken_chars):
                                pj.best_codes = codes_gpu.cpu()

                        if not duration_plausible(audio_s, spoken_chars) and pj.attempt < 2:
                            pj.attempt += 1
                            retries += 1
                            pending.appendleft(jid)
                            blm.release_slot(s)
                            free_slots.append(s)
                            continue

                        if not duration_plausible(audio_s, spoken_chars) and pj.best_codes is not None:
                            codes_gpu = pj.best_codes.to(self.device, non_blocking=True)
                        pj.best_codes = None

                        if not enqueued_any:
                            ev.record(lm_stream)
                            enqueued_any = True
                        with voc_cv:
                            voc_q.append(VocoderWork(id=pj.id, out_path=pj.out_path, codes_gpu=codes_gpu, ready_event=ev))
                            voc_cv.notify_all()
                        blm.release_slot(s)
                        free_slots.append(s)

                    # Immediately repack surviving rows (or admit right away if due!)
                    new_slots = []
                    new_suffixes = []
                    new_seeds = []
                    new_mf = []
                    n_free = len(free_slots)
                    if pending and (not surv_slots or n_free >= min(self.min_admit, len(pending))):
                        while pending and can_admit_one(jobs[pending[0]]):
                            jid = pending.popleft()
                            pj = jobs[jid]
                            s = free_slots.pop()
                            slot_to_job[s] = jid
                            new_slots.append(s)
                            new_suffixes.append(pj.suffix_tokens)
                            new_seeds.append((pj.base_seed + pj.attempt * 7919) % 2147483647)
                            new_mf.append(pj.max_frames)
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
            for f in io_futs:
                f.result()
            io_pool.shutdown(wait=True)
            voc_wait_s = time.monotonic() - t_vw0

        if voc_err:
            raise RuntimeError(f"Vocoder thread failed: {voc_err[0]}") from voc_err[0]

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
            "voc_wait_s": round(voc_wait_s, 3),
            "bursts": total_bursts,
            "steps": total_steps,
            "avg_batch": round(avg_batch, 1),
            "retries": retries,
            "max_batch": self.max_batch,
            "kv_pages": self.kv_pages,
            "precision": self.precision,
            "zac_variant": self.zac_variant,
            "gdn_dtype": self.gdn_dtype,
            "burst_steps": self.burst_steps,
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
    ap.add_argument("--voice", type=str, default=None, help="Narrator voice (.wav, .safetensors, or .codes.npy)")
    ap.add_argument("--ref-text", type=str, default=None, help="Optional transcript of narrator reference clip")
    ap.add_argument("--instructions", type=str, default=None, help="Voice design / delivery instructions")
    ap.add_argument("--language", type=str, default=None, help="Language code for zyphra-textnorm (e.g. en, es)")
    ap.add_argument("--artifact", type=str, default="Zyphra/ZONOS3-Small")
    ap.add_argument("--precision", choices=("nvfp4", "q8"), default="nvfp4")
    ap.add_argument("--zac", default="full", help="full | keep2 | path/to/codec_decoder.safetensors")
    ap.add_argument("--gdn-dtype", choices=("fp16", "bf16", "fp32"), default="fp16",
                    help="GDN recurrent state dtype (fp16 is lossless and 2.18x faster)")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--batch", type=int, default=384, help="Max concurrent slots (384-512 on 80GB, 512-640 on 94GB)")
    ap.add_argument("--kv-pages", type=int, default=None)
    ap.add_argument("--max-prefill-rows", type=int, default=8192)
    ap.add_argument("--burst-steps", type=int, default=8)
    ap.add_argument("--min-admit", type=int, default=48)
    ap.add_argument("--max-new-tokens", type=int, default=1000)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--top-k", type=int, default=80)
    ap.add_argument("--top-p", type=float, default=0.69)
    ap.add_argument("--repetition-penalty", type=float, default=2.4)
    ap.add_argument("--gain-db", type=float, default=None)
    ap.add_argument("--ceiling-dbtp", type=float, default=-3.0)
    ap.add_argument("--nvfp4-cache", type=Path, default=_default_nvfp4_cache(),
                    help="Disk cache path for pre-repacked NVFP4 expert weights (pass '' via env to disable)")
    ap.add_argument("--voice-cache-dir", type=Path, default=_default_voice_cache(),
                    help="Disk cache dir for encoded narrator voice prefix")
    ap.add_argument("--no-nvfp4-cache", action="store_true", help="Disable pre-repacked NVFP4 disk cache")
    ap.add_argument("--no-voice-cache", action="store_true", help="Disable narrator prefix disk cache")
    ap.add_argument("--sort-by-length", action="store_true", default=True,
                    help="Schedule longest passages first to minimize drain tail (default: enabled)")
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
        artifact=args.artifact,
        voice=args.voice,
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
