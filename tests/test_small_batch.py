"""CPU unit tests for zonos3_small_batch logic (exact parity with AudioSpan, mastering, codec helpers)."""
from __future__ import annotations

import sys
import wave
from pathlib import Path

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
from zonos3_small_batch.codec_fast import infer_stage_layer_counts
from zonos3_small_batch.engine import duration_plausible, id_seed
from zonos3_small_batch.mastering import master_passage, soft_limit, write_wav_atomic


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

    # Run 30 steps:
    # - row 0 emits EOA in cb=0 at j=5 -> eos_end=5, completes after j=14 (gen_step=15)
    # - row 1 never emits EOA voluntarily -> forced EOA in cb=0 at j=8 -> eos_end=8, completes at gen_step=18
    # - row 2 emits EOA in cb=3 at j=7 -> eos_end=4, completes at gen_step=14
    # - row 3 is scratch pad (active=0, done=1) -> pos/seqused/gen_step never advance
    for step in range(30):
        prep_step_controls_ref(gen_step, max_frames, eos_end, seed, u, allow, force)
        assert (u >= 0.0).all() and (u < 1.0).all()
        # Batch-invariance: rows 0 and 1 have same seed=42 and same gen_step while both active
        if step <= 14:
            assert torch.equal(u[0], u[1])
        # Check allow_eoa rule: (j - c) >= 1
        for m in range(3):
            if not done[m]:
                j = int(gen_step[m])
                expected_allow = [1 if (j - c) >= 1 else 0 for c in range(N_CODEBOOKS)]
                assert allow[m].tolist() == expected_allow

        # Synthetic sampled codes: unique value (100 * j + c) unless EOA injected/forced
        sampled = torch.zeros((B, N_CODEBOOKS), dtype=torch.int64)
        for m in range(B):
            j = int(gen_step[m])
            for c in range(N_CODEBOOKS):
                sampled[m, c] = (100 * j + c) % 4096
        if step == 5:
            sampled[0, 0] = EOA
        if step == 7:
            sampled[2, 3] = EOA
        # Apply force
        sampled = torch.where(force >= 0, force, sampled)

        advance_step_ref(sampled, slots, active, gen_step, eos_end, done, pos, seqused, next_tokens, slot_codes)
        assert (next_tokens[:, N_CODEBOOKS] == TEXT_PAD).all()
        assert int(pos[3]) == 0 and int(seqused[3]) == 1 and int(done[3]) == 1

    assert done[:3].tolist() == [1, 1, 1]
    assert eos_end[:3].tolist() == [5, 8, 4]
    assert gen_step[:3].tolist() == [15, 18, 14]
    # Pos stops incrementing on the step that marks done=1
    assert pos[:3].tolist() == [114, 117, 113]

    # Verify unshear recovers exact delayed matrix: frame f, codebook c comes from row j = f + c
    c0 = unshear_gpu_codes(slot_codes, 0, 5)
    assert c0.shape == (10, 5)
    for f in range(5):
        for c in range(10):
            expected = (100 * (f + c) + c) % 4096
            assert int(c0[c, f]) == expected

    c2 = unshear_gpu_codes(slot_codes, 2, 4)
    assert c2.shape == (10, 4)
    for f in range(4):
        for c in range(10):
            expected = (100 * (f + c) + c) % 4096
            assert int(c2[c, f]) == expected


def test_infer_stage_layer_counts():
    full_keys = [
        f"transformer_stages.{s}.layers.{l}.qkv.weight"
        for s, cnt in enumerate((32, 12, 12, 12, 12))
        for l in range(cnt)
    ]
    assert infer_stage_layer_counts(full_keys) == (32, 12, 12, 12, 12)

    keep2_keys = [
        f"transformer_stages.{s}.layers.{l}.qkv.weight"
        for s in range(5)
        for l in range(2)
    ]
    assert infer_stage_layer_counts(keep2_keys) == (2, 2, 2, 2, 2)


def test_mastering_enforces_ceiling_and_writes_wav(tmp_path: Path):
    sr = 44100
    t = np.arange(sr // 2, dtype=np.float32) / sr
    # Loud 440 Hz + 50 Hz rumble
    sig = 0.8 * np.sin(2 * np.pi * 440.0 * t) + 0.3 * np.sin(2 * np.pi * 30.0 * t)
    out = master_passage(soft_limit(sig), sr=sr, gain_db=6.0, ceiling_dbtp=-3.0)
    ceil_lin = 10.0 ** (-3.0 / 20.0)
    assert float(np.max(np.abs(out))) <= ceil_lin * 1.02

    wav_path = tmp_path / "test.wav"
    sha, n = write_wav_atomic(wav_path, out, sr)
    assert len(sha) == 64 and n == len(out)
    with wave.open(str(wav_path), "rb") as w:
        assert w.getframerate() == sr and w.getnchannels() == 1 and w.getnframes() == n


def test_helpers():
    assert default_bucket_ladder(128)[-1] == 128
    assert 32 in default_bucket_ladder(128)
    assert default_bucket_ladder(640) == (32, 128, 256, 384, 512, 640)
    assert duration_plausible(5.0, 80)
    assert not duration_plausible(0.2, 80)
    assert id_seed("a") != id_seed("b")
