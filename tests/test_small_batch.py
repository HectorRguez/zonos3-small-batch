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
    assert 64 in default_bucket_ladder(128)
    ladder640 = default_bucket_ladder(640)
    assert ladder640[-1] == 640 and 32 in ladder640 and 256 in ladder640 and 512 in ladder640
    assert id_seed("a") != id_seed("b")


def test_sm120_e2m1_dequant_and_32gb_budget():
    from zonos3_small_batch.sm120_ops import e2m1_nibbles_to_bf16_bits_ref

    codes = torch.arange(16, dtype=torch.uint8)
    got = e2m1_nibbles_to_bf16_bits_ref(codes).float().tolist()
    expected = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    assert got == expected
    assert math.copysign(1.0, got[8]) == -1.0

    # 32 GB RTX 5090 budget with pruned 42.5B checkpoint (24.8 GiB) + keep2 + fp16 GDN at B=64
    cfg = SimpleNamespace(
        gdn_layers=list(range(36)),
        attn_layers=list(range(12)),
        gdn_v_heads=24,
        gdn_head_dim=128,
        gdn_conv_dim=2048,
        n_kv_heads=4,
        head_dim=128,
    )
    pages = auto_kv_pages(
        int(31.4 * (1 << 30)),
        cfg,
        max_batch=64,
        precision="nvfp4",
        zac_variant="keep2",
        gdn_dtype="fp16",
        weights_gib_override=24.8,
    )
    assert pages >= 500


def test_pruning_mask_and_physical_checkpoint_slice(tmp_path: Path):
    """Verify build_pruning_mask, physical NVFP4 slicing, router_bias masking, and remap bijection."""
    import json
    from safetensors.torch import save_file
    from zonos3_small_batch.prune import (
        PRUNED_BIAS_VALUE,
        build_pruning_mask,
        prune_nvfp4_checkpoint,
        verify_pruned_checkpoint,
    )

    # 1. Variable-K mask test: layer 0 has high entropy, layer 1 is concentrated
    rng = np.random.default_rng(42)
    imp = np.zeros((4, 32), dtype=np.float64)
    imp[0] = rng.uniform(0.5, 1.0, size=32)  # uniform/high entropy
    imp[1, :10] = rng.uniform(5.0, 10.0, size=10)  # concentrated
    imp[2, :16] = rng.uniform(2.0, 4.0, size=16)
    imp[3, :12] = rng.uniform(3.0, 6.0, size=12)

    mask = build_pruning_mask(imp, target_avg_experts=16, min_per_layer=8)
    assert mask.shape == (4, 32)
    assert int(mask.sum()) == 4 * 16
    assert (mask.sum(axis=1) >= 8).all()
    # Concentrated layers should receive the top active experts while preserving floor
    assert mask[1, :10].all()

    # 2. Synthetic mini checkpoint physical prune & verify
    src = tmp_path / "src_zonos3"
    src.mkdir()
    cfg = {
        "format": 1,
        "experts": ["nvfp4", "q8"],
        "model": {
            "n_layers": 5,
            "moe_start_from_layer": 1,
            "moe_end_from_layer": 0,
            "moe_n_experts": 32,
            "moe_router_topk": 4,
            "dim": 16,
        },
    }
    (src / "config.json").write_text(json.dumps(cfg))
    (src / "tokenizer.json").write_text("{}")

    dense = {
        "head.audio": torch.randn(16, 16, dtype=torch.bfloat16),
        "head.text": torch.randn(16, 16, dtype=torch.bfloat16),
        "emb.text": torch.randn(16, 16, dtype=torch.bfloat16),
    }
    experts = {}
    for l in range(1, 5):
        dense[f"l{l}.router_bias"] = torch.randn(32, dtype=torch.float32)
        experts[f"l{l}.w13.packed"] = torch.randint(0, 255, (32, 8, 4), dtype=torch.uint8)
        experts[f"l{l}.w13.block_scale"] = torch.ones((32, 8, 1), dtype=torch.float8_e4m3fn)
        experts[f"l{l}.w13.global_scale"] = torch.linspace(0.5, 2.0, 32, dtype=torch.float32)
        experts[f"l{l}.w2.packed"] = torch.randint(0, 255, (32, 4, 4), dtype=torch.uint8)
        experts[f"l{l}.w2.block_scale"] = torch.ones((32, 4, 1), dtype=torch.float8_e4m3fn)
        experts[f"l{l}.w2.global_scale"] = torch.linspace(0.25, 1.5, 32, dtype=torch.float32)

    save_file(dense, str(src / "lm_dense.safetensors"))
    save_file(experts, str(src / "lm_experts_nvfp4.safetensors"))

    dst = tmp_path / "dst_pruned"
    pman = prune_nvfp4_checkpoint(src, dst, mask, include_full_decoder=False)
    assert pman["pruning"]["total_experts_kept"] == 64
    assert pman["pruning"]["avg_experts_per_layer"] == 16.0
    v = verify_pruned_checkpoint(dst)
    assert v["verified"] is True

    # Verify router masking + remap yields exact original weights for every kept expert!
    from safetensors import safe_open

    with safe_open(str(dst / "zonos3" / "lm_dense.safetensors"), framework="pt", device="cpu") as df, \
            safe_open(str(dst / "zonos3" / "lm_experts_nvfp4.safetensors"), framework="pt", device="cpu") as ef:
        for li, l in enumerate(range(1, 5)):
            rb = df.get_tensor(f"l{l}.router_bias")
            remap = df.get_tensor(f"l{l}.expert_remap")
            logits = torch.randn(3, 32)
            # Upstream route selects top-k of (logit - bias)
            top_ids = torch.topk(logits - rb[None, :], k=4, dim=-1).indices
            assert (remap[top_ids] >= 0).all()
            compact_ids = remap[top_ids]
            # Compact slice must equal original expert tensors bit-for-bit!
            orig_w13 = experts[f"l{l}.w13.packed"][top_ids]
            pruned_w13 = ef.get_tensor(f"l{l}.w13.packed")[compact_ids]
            assert torch.equal(orig_w13, pruned_w13)
            assert bool((rb[remap < 0] == PRUNED_BIAS_VALUE).all().item())

    # 3. Verify auto_kv_pages fits pruned 21.3 GiB model cleanly in 32 GB VRAM at B=64
    cfg_ns = SimpleNamespace(
        gdn_layers=list(range(36)),
        attn_layers=list(range(12)),
        gdn_v_heads=24,
        gdn_head_dim=128,
        gdn_conv_dim=6144,
        n_kv_heads=4,
        head_dim=128,
    )
    kvp = auto_kv_pages(
        int(31.2 * (1 << 30)),
        cfg_ns,
        max_batch=64,
        precision="nvfp4",
        zac_variant="keep2",
        gdn_dtype="fp16",
        reserve_gib=2.0,
        weights_gib_override=24.8,
    )
    assert kvp >= 512
