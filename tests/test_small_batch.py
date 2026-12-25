"""CPU unit tests for zonos3_small_batch logic (exact parity with AudioSpan, mastering, codec helpers, audit fixes)."""
from __future__ import annotations

import inspect
import math
import sys
import time
import wave
from collections import deque
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from zonos3_small_batch import engine as engine_mod
from zonos3_small_batch.batch_lm import PAGE, OfflineBatchLM, default_bucket_ladder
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
    t0 = time.process_time()
    out = master_passage(sig, sr=sr, gain_db=12.8, ceiling_dbtp=-3.0)
    elapsed = time.process_time() - t0
    assert float(np.max(np.abs(out))) <= 10.0 ** (-3.0 / 20.0) * 1.02
    assert (10.0 / max(1e-6, elapsed)) > 40.0  # >40x RT single-core CPU even on 100%-limiting signal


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


# ------------------------------------------------------------------------------------ Warm voice switching
class _FakeLM:
    """CPU stand-in for `zonos3.lm.LM` with upstream's KV page allocator; prefill only does the bookkeeping."""

    def __init__(self, seg, slots: int, kv_pages: int, max_pages: int = 16):
        self.seg = seg
        self.length = [0] * slots
        self.pages: list[list[int]] = [[] for _ in range(slots)]
        self.free_pages = list(range(kv_pages - 1, -1, -1))
        self.page_table_host = torch.zeros(slots, max_pages, dtype=torch.int32)
        self.heads = SimpleNamespace(reset_slot=lambda slot: None)
        self.fail_prefill = False

    def prefill(self, items):
        for it in items:
            n = int(it.tokens.shape[0])
            while len(self.pages[it.slot]) * PAGE < self.length[it.slot] + n:
                pg = self.free_pages.pop()
                self.page_table_host[it.slot, len(self.pages[it.slot])] = pg
                self.pages[it.slot].append(pg)
            if self.fail_prefill:
                raise RuntimeError("prefill failed")
            self.length[it.slot] += n
            for pg in self.pages[it.slot]:
                self.seg.pool_k[:, pg] = float(it.tokens[0, 0])
        return []


@pytest.fixture
def cpu_blm(monkeypatch):
    """Real `OfflineBatchLM` prefix/slot code over CPU tensors (4 slots + scratch, 32 KV pages incl. scratch)."""
    from safetensors.torch import load_file, save_file

    fake_lm_mod = ModuleType("zonos3.lm")
    fake_lm_mod.PrefillItem = lambda **kw: SimpleNamespace(**kw)
    fake_lm_mod.rope_table = lambda cfg, device: torch.zeros(1)
    fake_st = ModuleType("zonos3.safetensors")
    fake_st.close_readers = lambda: None
    fake_st.write = lambda path, tensors: save_file(dict(tensors), str(path))

    class _File(dict):
        read = dict.__getitem__

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    fake_st.open = lambda path: _File(load_file(str(path)))
    pkg = ModuleType("zonos3")
    pkg.lm, pkg.safetensors = fake_lm_mod, fake_st
    for name, mod in (("zonos3", pkg), ("zonos3.lm", fake_lm_mod), ("zonos3.safetensors", fake_st)):
        monkeypatch.setitem(sys.modules, name, mod)

    slots, kv_pages = 5, 32
    seg = SimpleNamespace(
        pool_k=torch.zeros(1, kv_pages, 2),
        pool_v=torch.zeros(1, kv_pages, 2),
        gdn_state=torch.zeros(1, slots, 2),
        gdn_ring=torch.zeros(1, slots, 2),
        page_table=torch.zeros(slots, 16, dtype=torch.int32),
    )
    blm = OfflineBatchLM.__new__(OfflineBatchLM)
    blm.lm, blm.seg, blm.device = _FakeLM(seg, slots, kv_pages), seg, torch.device("cpu")
    blm.scratch_slot = slots - 1
    blm.scratch_page = blm.lm.free_pages.pop()
    blm.shared_pages = {blm.scratch_page}
    blm.prefix, blm.row_slots = None, []
    blm.set_sampling = lambda *a: None
    return blm


def _tokens(n: int, value: int = 1) -> torch.Tensor:
    return torch.full((n, N_CODEBOOKS + 1), value, dtype=torch.int64)


def test_clear_prefix_cache_returns_shared_pages_and_keeps_scratch(cpu_blm):
    blm, lm = cpu_blm, cpu_blm.lm
    pool0 = list(lm.free_pages)
    blm.clear_prefix_cache()  # no prefix yet: no-op
    assert lm.free_pages == pool0

    snap = blm.build_prefix_cache(_tokens(2 * PAGE + 10))
    assert len(snap.full_pages) == 2 and snap.has_tail
    assert blm.shared_pages == {blm.scratch_page, *snap.full_pages}
    assert len(lm.free_pages) == len(pool0) - 2

    blm.clear_prefix_cache()
    blm.clear_prefix_cache()  # a second clear must not free anything twice
    assert blm.prefix is None
    assert blm.shared_pages == {blm.scratch_page}
    assert blm.scratch_page not in lm.free_pages
    assert lm.free_pages == pool0


def test_clear_prefix_cache_rejects_active_slots(cpu_blm):
    blm, lm = cpu_blm, cpu_blm.lm
    snap = blm.build_prefix_cache(_tokens(PAGE + 5))

    def assert_rejected():
        before = (list(lm.free_pages), set(blm.shared_pages))
        with pytest.raises(RuntimeError, match="active"):
            blm.clear_prefix_cache()
        assert blm.prefix is snap and (lm.free_pages, blm.shared_pages) == before

    blm.restore_prefix_batch([2])  # a real admission: length and pages both set
    assert_rejected()
    blm.release_slot(2)
    lm.length[1] = 7
    assert_rejected()
    lm.length[1] = 0
    blm.row_slots = [0]
    assert_rejected()
    blm.row_slots = []
    blm.clear_prefix_cache()
    assert blm.prefix is None


def test_prefix_swap_cycles_leak_no_pages(cpu_blm):
    blm, lm = cpu_blm, cpu_blm.lm
    pool0 = sorted(lm.free_pages)
    # Shorter than a page, exactly N pages (no tail), and N pages + tail; far more cycles than the pool has pages
    for i in range(200):
        plen = (4, PAGE, 3 * PAGE, 2 * PAGE + 17)[i % 4]
        snap = blm.build_prefix_cache(_tokens(plen, value=i + 1))
        assert snap.length == plen and len(snap.full_pages) == plen // PAGE
        blm.restore_prefix_batch([0, 3])
        assert (blm.seg.pool_k[:, lm.pages[3]] == i + 1).all()  # slots read the new narrator, not an old one
        blm.release_slot(0)
        blm.release_slot(3)
        if i % 2:  # build_prefix_cache() also replaces a prefix that was not cleared first
            blm.clear_prefix_cache()
    blm.clear_prefix_cache()
    assert sorted(lm.free_pages) == pool0
    assert blm.shared_pages == {blm.scratch_page}

    lm.fail_prefill = True
    with pytest.raises(RuntimeError, match="prefill failed"):
        blm.build_prefix_cache(_tokens(2 * PAGE + 1))
    assert sorted(lm.free_pages) == pool0 and blm.prefix is None and lm.length[0] == 0


@pytest.fixture
def warm_engine(cpu_blm, monkeypatch, tmp_path):
    """`BatchEngine` as `__init__(voice=None)` leaves it, with voice encoding stubbed and recorded in `.encoded`."""
    encoded: list[tuple] = []

    def fake_load(voice, artifact, cfg, device, *, ref_text=None):
        data = Path(voice).read_bytes()
        if data == b"corrupt":
            raise ValueError("bad audio")
        return data

    def fake_prefix(tokenizer, voice, instructions, *rest):
        encoded.append((voice, instructions))
        if voice is None:
            return _tokens(4), None, None
        return _tokens(PAGE + 20, value=voice[0]), torch.ones(2, 3), torch.tensor([1, 2])

    monkeypatch.setattr(engine_mod, "load_narrator_voice", fake_load)
    monkeypatch.setattr(engine_mod, "compute_shared_prefix", fake_prefix)
    eng = BatchEngine.__new__(BatchEngine)
    eng.blm, eng.device, eng.artifact = cpu_blm, torch.device("cpu"), tmp_path / "artifact"
    eng.cfg = eng.tokenizer = None
    eng._voice_cache_dir, eng._revision = None, None
    eng.language, eng.instructions = "en", None
    eng.gain_db, eng.ceiling_dbtp, eng.min_lead_in_ms = 4.5, -3.0, 0.0
    eng._sampling = (0.75, 80, 0.69, 2.4)
    eng._voice_key = eng._make_voice_key(None, None, None)
    eng.prefix_snap = cpu_blm.build_prefix_cache(*eng._prepare_prefix(None, None, None))
    eng.encoded = encoded
    encoded.clear()
    return eng


def test_set_voice_reuses_identical_voice(warm_engine, tmp_path):
    eng = warm_engine
    assert eng.set_voice(None) is False  # booted voiceless, still voiceless
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    a.write_bytes(b"A")
    b.write_bytes(b"B")

    assert eng.set_voice(str(a), ref_text="hi", instructions="warm") is True
    snap = eng.prefix_snap
    assert snap is eng.blm.prefix and eng.instructions == "warm"
    free = list(eng.blm.lm.free_pages)

    # Same voice: settings change, prefix and pages untouched
    assert eng.set_voice(str(a), ref_text="hi", instructions="warm", language="es", min_lead_in_ms=60) is False
    assert eng.prefix_snap is snap and eng.blm.lm.free_pages == free and len(eng.encoded) == 1
    assert (eng.language, eng.min_lead_in_ms) == ("es", 60.0)

    # Each of ref_text, instructions, file content and voice is part of the identity; the path is not
    assert eng.set_voice(str(a), ref_text="other", instructions="warm") is True
    assert eng.set_voice(str(a), ref_text="other") is True and eng.instructions is None
    copy = tmp_path / "copy.wav"
    copy.write_bytes(b"A")
    assert eng.set_voice(str(copy), ref_text="other") is False
    a.write_bytes(b"A2")
    assert eng.set_voice(str(a), ref_text="other") is True
    assert eng.set_voice(str(b)) is True
    assert eng.set_voice(None) is True and eng.prefix_snap.length == 4


def test_set_voice_preserves_or_clears_mastering_and_sampling(warm_engine, tmp_path):
    eng = warm_engine
    calls: list[tuple] = []
    eng.blm.set_sampling = lambda *a: calls.append(a)
    voice = tmp_path / "v.wav"
    voice.write_bytes(b"V")

    assert eng.set_voice(str(voice)) is True
    assert (eng.gain_db, eng.ceiling_dbtp, eng.language) == (4.5, -3.0, "en") and not calls  # omitted: kept
    assert eng.set_voice(str(voice), gain_db=None, ceiling_dbtp=-1.0) is False
    assert eng.gain_db is None and eng.ceiling_dbtp == -1.0  # explicit None clears
    assert eng.set_voice(str(voice), gain_db=0.0, ceiling_dbtp=None) is False
    assert eng.gain_db == 0.0 and eng.ceiling_dbtp == -3.0
    assert eng.set_voice(str(voice), temperature=0.5) is False
    assert calls == [(0.5, 80, 0.69, 2.4)]


def test_set_voice_failures_leave_engine_recoverable(warm_engine, tmp_path):
    eng = warm_engine
    good, bad = tmp_path / "good.wav", tmp_path / "bad.wav"
    good.write_bytes(b"G")
    bad.write_bytes(b"corrupt")
    eng.set_voice(str(good))
    snap, pages = eng.prefix_snap, len(eng.blm.lm.free_pages)

    # Missing file or active slots: nothing changes, settings included
    with pytest.raises(FileNotFoundError):
        eng.set_voice(str(tmp_path / "missing.wav"), gain_db=None)
    eng.blm.row_slots = [0]
    with pytest.raises(RuntimeError, match="active"):
        eng.set_voice(None, gain_db=None)
    eng.blm.row_slots = []
    assert eng.prefix_snap is snap and eng.gain_db == 4.5
    assert eng.set_voice(str(good)) is False

    # Encoding failure before prefix clear leaves the previous voice completely intact
    with pytest.raises(ValueError, match="bad audio"):
        eng.set_voice(str(bad))
    assert eng.prefix_snap is snap and len(eng.blm.lm.free_pages) == pages
    assert eng.set_voice(str(good)) is False

    # Prefill failure after prefix clear leaves no voice, run() says so, and a later set_voice() recovers
    other = tmp_path / "other.wav"
    other.write_bytes(b"O")
    eng.blm.lm.fail_prefill = True
    with pytest.raises(RuntimeError, match="prefill failed"):
        eng.set_voice(str(other))
    eng.blm.lm.fail_prefill = False
    with pytest.raises(RuntimeError, match="set_voice"):
        eng.run([], tmp_path / "out")
    assert eng.set_voice(str(good)) is True
    assert len(eng.blm.lm.free_pages) == pages


def test_prepare_prefix_disk_cache_roundtrip(warm_engine, tmp_path):
    import hashlib

    eng = warm_engine
    eng._voice_cache_dir, eng._revision = tmp_path / "vc", "rev1"
    voice = tmp_path / "v.wav"
    voice.write_bytes(b"V")

    first = eng._prepare_prefix(str(voice), "text", "calm")
    second = eng._prepare_prefix(str(voice), "text", "calm")
    assert len(eng.encoded) == 1  # second call came from disk
    assert all(torch.equal(x, y) for x, y in zip(first, second))

    # File name must stay stable: workers ship with prefixes cached by earlier releases
    sha = hashlib.sha256(b"V").hexdigest()
    key = hashlib.sha256(f"v2:{sha}:{eng.artifact.resolve()}:rev1:text:calm".encode()).hexdigest()[:20]
    assert [f.name for f in eng._voice_cache_dir.iterdir()] == [f"prefix_{key}.safetensors"]


def test_run_cleanup_releases_slots_and_lead_in_requeue_race(warm_engine, monkeypatch, tmp_path):
    """Regression tests for M1 (aborted run releases active slots) and H1 (lead-in retry race)."""
    import threading
    import time as _time

    eng = warm_engine
    eng.max_batch = 4
    eng.max_frames = 100
    eng.burst_steps = 4
    eng.min_admit = 1
    eng.io_workers = 1
    eng.boot_s = eng.load_lm_s = eng.load_zac_s = eng.warmup_s = 0.0
    eng.precision, eng.zac_variant, eng.gdn_dtype, eng.kv_pages = "nvfp4", "keep2", "fp16", 32
    eng._voc_warmed = True

    monkeypatch.setattr(eng, "_prepare_text", lambda raw: raw)
    monkeypatch.setattr(engine_mod, "build_passage_suffix", lambda tok, text: _tokens(4))
    prog_mod = ModuleType("zonos3.program")
    prog_mod.chunk_max_frames = lambda text: 100
    monkeypatch.setitem(sys.modules, "zonos3.program", prog_mod)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: SimpleNamespace())
    monkeypatch.setattr(torch.cuda, "Event", lambda: SimpleNamespace(record=lambda s: None))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda dev: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda dev: None)
    import contextlib
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())

    # M1: exception during run_burst must still release slots so set_voice() works afterward
    def fake_prefill_admit(slots, suffixes, seeds, mf):
        eng.blm.restore_prefix_batch(slots)
        return torch.zeros((len(slots), N_CODEBOOKS), dtype=torch.int64), [10] * len(slots)

    def fake_repack(surv_rows, surv_slots, new_slots, *a):
        eng.blm.row_slots = list(surv_slots) + list(new_slots)
        eng.blm.cur_bucket = len(eng.blm.row_slots)
        return eng.blm.cur_bucket

    eng.blm.prefill_and_sample_first = fake_prefill_admit
    eng.blm.repack_rows = fake_repack
    eng.blm.extract_codes_gpu = lambda s, frames: torch.zeros((N_CODEBOOKS, max(1, frames)), dtype=torch.long)
    eng.vocoder = SimpleNamespace(
        stream=SimpleNamespace(wait_event=lambda ev: None),
        model=SimpleNamespace(uses_fused_trunk=True),
        warmup=lambda: None,
        decode_batch=lambda clips, as_pcm16=False: [torch.ones(44100, dtype=torch.int16) for _ in clips],
    )

    eng.blm.run_burst = lambda k: (_ for _ in ()).throw(RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        eng.run([{"id": "p1", "input": "hello world"}], tmp_path / "out_m1")
    assert eng.blm.row_slots == [] and eng.blm.cur_bucket == 0
    # Warm voice switch must NOT raise "slots are active" after aborted run()
    v2 = tmp_path / "v2.wav"
    v2.write_bytes(b"V2")
    assert eng.set_voice(str(v2)) is True

    # H1: lead-in retry queued while stop_flag is slow must NOT trigger Incomplete run
    eng.min_lead_in_ms = 60.0
    decode_calls = [0]
    first_sent = threading.Event()

    def slow_voc(clips, as_pcm16=False):
        decode_calls[0] += 1
        first_sent.set()
        _time.sleep(0.02)
        if decode_calls[0] == 1:
            # 0 ms lead-in -> triggers lead-in retry!
            return [torch.full((44100,), 10000, dtype=torch.int16) for _ in clips]
        # 100 ms silence lead-in -> passes onset guard!
        pcm = torch.zeros(44100, dtype=torch.int16)
        pcm[4410:] = 10000
        return [pcm for _ in clips]

    eng.vocoder.decode_batch = slow_voc
    eng.blm.run_burst = lambda k: ([1] * len(eng.blm.row_slots), [30] * len(eng.blm.row_slots), [40] * len(eng.blm.row_slots))

    def slow_stop():
        if first_sent.is_set() and decode_calls[0] == 1:
            _time.sleep(0.06)  # widen race window between drain_requeues() and empty check
        return False

    stats = eng.run([{"id": "p2", "input": "hello world"}], tmp_path / "out_h1", stop_flag=slow_stop)
    assert stats["passages"] == 1 and stats["lead_in_retries"] == 1
