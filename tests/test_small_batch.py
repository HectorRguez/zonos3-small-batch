"""CPU unit tests for zonos3_small_batch logic (exact parity with AudioSpan, mastering, codec helpers, audit fixes)."""
from __future__ import annotations

import inspect
import math
import time
import wave
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from zonos3_small_batch.batch_lm import default_bucket_ladder
from zonos3_small_batch.batch_sampler import (
    EOA,
    N_CODEBOOKS,
    TEXT_PAD,
    advance_step_ref,
    prep_step_controls_ref,
    unshear_gpu_codes,
)
from zonos3_small_batch.codec_fast import default_codec_cache_dir, infer_stage_layer_counts
from zonos3_small_batch.engine import (
    BatchEngine,
    _worst_case_slot_pages,
    auto_kv_pages,
    duration_plausible,
    id_seed,
    validate_passage_ids,
)
from zonos3_small_batch.mastering import (
    _release_envelope,
    _sliding_min_forward,
    master_passage,
    measure_lead_in_ms,
    soft_limit,
    write_wav_atomic,
)


def test_prep_and_advance_match_audio_span_parity():
    """Verify exact step-by-step parity with AudioSpan (allow_eoa, force, EOA detection, flush, unshear)."""
    B = 4
    S = 5
    max_buf = 64
    slot_codes = torch.zeros((S + 1, max_buf, N_CODEBOOKS), dtype=torch.int16)
    slots = torch.tensor([0, 1, 2, S], dtype=torch.int32)  # row 3 is scratch pad!
    active = torch.tensor([1, 1, 1, 0], dtype=torch.uint8)
    gen_step = torch.zeros(B, dtype=torch.int32)
    max_frames = torch.tensor([12, 8, 15, 10], dtype=torch.int32)
    eos_end = torch.full((B,), -1, dtype=torch.int32)
    done = torch.tensor([0, 0, 0, 1], dtype=torch.uint8)
    pos = torch.tensor([100, 100, 100, 0], dtype=torch.int32)
    seqused = torch.tensor([101, 101, 101, 1], dtype=torch.int32)
    next_tokens = torch.zeros((B, N_CODEBOOKS + 1), dtype=torch.int64)
    seed = torch.tensor([42, 42, 99, 0], dtype=torch.int32)

    u = torch.zeros((B, N_CODEBOOKS), dtype=torch.float32)
    allow = torch.zeros((B, N_CODEBOOKS), dtype=torch.uint8)
    force = torch.zeros((B, N_CODEBOOKS), dtype=torch.int64)

    for step in range(30):
        prep_step_controls_ref(gen_step, max_frames, eos_end, seed, u, allow, force)
        assert (u >= 0.0).all() and (u < 1.0).all()
        if step <= 14:
            assert torch.equal(u[0], u[1])
        for m in range(3):
            if not done[m]:
                j = int(gen_step[m])
                expected_allow = [1 if (j - c) >= 1 else 0 for c in range(N_CODEBOOKS)]
                assert allow[m].tolist() == expected_allow

        sampled = torch.zeros((B, N_CODEBOOKS), dtype=torch.int64)
        for m in range(B):
            j = int(gen_step[m])
            for c in range(N_CODEBOOKS):
                sampled[m, c] = (100 * j + c) % 4096
        if step == 5:
            sampled[0, 0] = EOA
        if step == 7:
            sampled[2, 3] = EOA
        sampled = torch.where(force >= 0, force, sampled)

        advance_step_ref(sampled, slots, active, gen_step, eos_end, done, pos, seqused, next_tokens, slot_codes)
        assert (next_tokens[:, N_CODEBOOKS] == TEXT_PAD).all()
        assert int(pos[3]) == 0 and int(seqused[3]) == 1 and int(done[3]) == 1

    assert done[:3].tolist() == [1, 1, 1]
    assert eos_end[:3].tolist() == [5, 8, 4]
    assert gen_step[:3].tolist() == [15, 18, 14]
    assert pos[:3].tolist() == [114, 117, 113]

    c0 = unshear_gpu_codes(slot_codes, 0, 5)
    assert c0.shape == (10, 5)
    for f in range(5):
        for c in range(10):
            assert int(c0[c, f]) == (100 * (f + c) + c) % 4096

    c2 = unshear_gpu_codes(slot_codes, 2, 4)
    assert c2.shape == (10, 4)
    for f in range(4):
        for c in range(10):
            assert int(c2[c, f]) == (100 * (f + c) + c) % 4096


def test_infer_stage_layer_counts():
    full_keys = [
        f"transformer_stages.{s}.layers.{l}.qkv.weight"
        for s, cnt in enumerate((32, 12, 12, 12, 12))
        for l in range(cnt)
    ]
    assert infer_stage_layer_counts(full_keys) == (32, 12, 12, 12, 12)

    keep2_keys = [f"transformer_stages.{s}.layers.{l}.qkv.weight" for s in range(5) for l in range(2)]
    assert infer_stage_layer_counts(keep2_keys) == (2, 2, 2, 2, 2)


def test_vectorized_limiter_exact_parity_and_speed():
    """Verify H6 vectorized lookahead min & release match the scalar reference and run >>100x RT at +12.8 dB."""
    rng = np.random.default_rng(7)
    for n in (1, 17, 220, 221, 5000):
        req = np.ones(n, dtype=np.float32)
        spikes = rng.choice(n, size=max(1, n // 30), replace=False)
        req[spikes] = rng.uniform(0.2, 0.9, size=spikes.size).astype(np.float32)
        la = 220

        # Reference scalar sliding min
        ref_min = np.empty(n, dtype=np.float32)
        dq: deque[int] = deque()
        hi = 0
        for i in range(n):
            want = min(n - 1, i + la)
            while hi <= want:
                v = req[hi]
                while dq and req[dq[-1]] >= v:
                    dq.pop()
                dq.append(hi)
                hi += 1
            while dq[0] < i:
                dq.popleft()
            ref_min[i] = req[dq[0]]

        got_min = _sliding_min_forward(req, la)
        assert np.array_equal(got_min, ref_min)

        # Reference scalar release
        rel = 1.0 - math.exp(-1.0 / (0.050 * 44100))
        ref_rel = np.empty(n, dtype=np.float32)
        r = 1.0
        for i in range(n):
            r = min(float(ref_min[i]), r + (1.0 - r) * rel)
            ref_rel[i] = r

        got_rel = _release_envelope(got_min, rel)
        assert float(np.max(np.abs(got_rel - ref_rel))) < 1e-6

    # Speed test on a 10-second heavily limited signal (+12.8 dB like Savannah)
    sr = 44100
    t = np.arange(sr * 10, dtype=np.float32) / sr
    sig = 0.5 * np.sin(2 * np.pi * 220.0 * t) + 0.25 * np.sin(2 * np.pi * 660.0 * t)
    _ = master_passage(sig[:sr], sr=sr, gain_db=12.8, ceiling_dbtp=-3.0)  # warm up scipy import
    t0 = time.monotonic()
    out = master_passage(sig, sr=sr, gain_db=12.8, ceiling_dbtp=-3.0)
    elapsed = time.monotonic() - t0
    assert float(np.max(np.abs(out))) <= 10.0 ** (-3.0 / 20.0) * 1.02
    assert (10.0 / max(1e-6, elapsed)) > 80.0  # >80x RT single-core even on 100%-limiting signal


def test_mastering_enforces_ceiling_and_writes_wav(tmp_path: Path):
    sr = 44100
    t = np.arange(sr // 2, dtype=np.float32) / sr
    sig = 0.8 * np.sin(2 * np.pi * 440.0 * t) + 0.3 * np.sin(2 * np.pi * 30.0 * t)
    out = master_passage(soft_limit(sig), sr=sr, gain_db=6.0, ceiling_dbtp=-3.0)
    ceil_lin = 10.0 ** (-3.0 / 20.0)
    assert float(np.max(np.abs(out))) <= ceil_lin * 1.02

    wav_path = tmp_path / "test.wav"
    sha, n = write_wav_atomic(wav_path, out, sr)
    assert len(sha) == 64 and n == len(out)
    with wave.open(str(wav_path), "rb") as w:
        assert w.getframerate() == sr and w.getnchannels() == 1 and w.getnframes() == n


def test_audit_guards_and_compat(monkeypatch):
    # H2/H3: runaway cap truncation rejected even when duration is numerically plausible
    assert duration_plausible(5.0, 80, hit_cap=False)
    assert not duration_plausible(5.0, 80, hit_cap=True)
    assert not duration_plausible(0.2, 80)

    # M5: unsafe / duplicate IDs rejected
    validate_passage_ids(["ch01-0001", "ch01-0002"])
    for bad in ([""], ["../escape"], ["a/b"], ["a\\b"], ["dup", "dup"]):
        with pytest.raises(ValueError):
            validate_passage_ids(bad)

    # Onset lead-in measurement (float32 & int16)
    sr = 44100
    lead = np.zeros(int(0.08 * sr), dtype=np.float32)
    tone = 0.5 * np.ones(int(0.1 * sr), dtype=np.float32)
    clip = np.concatenate([lead, tone])
    assert 79.0 <= measure_lead_in_ms(clip, sr) <= 81.0
    clip16 = (clip * 32767.0).astype(np.int16)
    assert 79.0 <= measure_lead_in_ms(clip16, sr) <= 81.0

    # H4: auto_kv_pages not artificially capped at 8/slot when VRAM allows more
    cfg = SimpleNamespace(
        gdn_layers=list(range(36)),
        attn_layers=list(range(12)),
        gdn_v_heads=24,
        gdn_head_dim=128,
        gdn_conv_dim=2048,
        n_kv_heads=4,
        head_dim=128,
    )
    pages = auto_kv_pages(94 * (1 << 30), cfg, max_batch=640, precision="nvfp4", zac_variant="keep2", gdn_dtype="fp16", max_frames=1000)
    assert pages > 641 * 8
    assert _worst_case_slot_pages(130, 80, 1000) >= 9

    # M7: codec cache honors ZONOS3_CACHE
    monkeypatch.setenv("ZONOS3_CACHE", "/cache/zonos3")
    assert default_codec_cache_dir() == Path("/cache/zonos3/codec")

    # H5: BatchEngine accepts Mini Engine positional & keyword contract
    sig_init = inspect.signature(BatchEngine.__init__)
    params = list(sig_init.parameters)
    assert params[1] == "voice"
    for kw in ("model", "zac", "batch", "gain_db", "ceiling_dbtp", "min_lead_in_ms", "revision"):
        assert kw in sig_init.parameters
    sig_run = inspect.signature(BatchEngine.run)
    assert "should_stop" in sig_run.parameters and "stop_flag" in sig_run.parameters


def test_helpers():
    assert default_bucket_ladder(128)[-1] == 128
    assert 32 in default_bucket_ladder(128)
    assert default_bucket_ladder(640) == (32, 128, 256, 384, 512, 640)
    assert id_seed("a") != id_seed("b")
