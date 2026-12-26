"""CPU unit tests: sampler reference, mastering, checkpoint pruning, voice switching and the `run()` scheduler."""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import math
import re
import sys
import threading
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
from zonos3_small_batch.codec_fast import FastZacDecoder, cache_root, infer_stage_layer_counts, snap_vocoder_length
from zonos3_small_batch.engine import (
    BatchEngine,
    _expected_slot_pages,
    auto_kv_pages,
    duration_plausible,
    id_seed,
    validate_passage_ids,
)
from zonos3_small_batch.mastering import (
    _release_envelope,
    master_passage,
    measure_lead_in_ms,
    soft_limit,
    write_wav_atomic,
)

# The fields of upstream's ModelConfig that size the KV pool
MODEL_CFG = SimpleNamespace(
    gdn_layers=range(36),
    attn_layers=range(12),
    gdn_v_heads=24,
    gdn_head_dim=128,
    gdn_conv_dim=6144,
    n_kv_heads=4,
    head_dim=128,
)


def test_sampler_reference_follows_audio_span_rules():
    """Step the PyTorch reference and check allow_eoa, force, end-of-audio, codebook flush and unshear by hand."""
    B = 4
    S = 5
    max_buf = 64
    slot_codes = torch.zeros((S + 1, max_buf, N_CODEBOOKS), dtype=torch.int16)
    slots = torch.tensor([0, 1, 2, S], dtype=torch.int32)  # row 3 pads the bucket with the scratch slot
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

        advance_step_ref(sampled, slots, gen_step, eos_end, done, pos, seqused, next_tokens, slot_codes)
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


def test_limiter_envelope_matches_scalar_reference():
    """The lookahead minimum and the release scan match a sample-by-sample loop."""
    from scipy.ndimage import minimum_filter1d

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

        got_min = minimum_filter1d(req, la + 1, mode="nearest", origin=-((la + 1) // 2))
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


def test_limiter_catches_sparse_and_dense_true_peaks():
    """Peaks between samples are limited, whether a few samples are loud or all of them."""
    from scipy.signal import resample_poly

    sr = 44100
    t = np.arange(sr) / sr
    # A quarter-rate sine sampled 45 degrees off its crest: true peaks lie 3 dB above the samples
    tone = np.sin(2 * np.pi * (sr / 4) * t + np.pi / 4).astype(np.float32)
    burst = np.where((t > 0.5) & (t < 0.51), tone, 0.01 * tone).astype(np.float32)
    ceil_lin = 10.0 ** (-3.0 / 20.0)
    for sig in (0.9 * tone, 0.9 * burst):
        assert float(np.max(np.abs(resample_poly(sig, 8, 1)))) > ceil_lin * 1.1
        out = master_passage(sig, sr=sr, gain_db=0.0, ceiling_dbtp=-3.0)
        settled = np.abs(resample_poly(out, 8, 1))[8 * 1000 : -8 * 1000]
        assert ceil_lin * 0.9 < float(settled.max()) <= ceil_lin * 1.02
    # Quiet input only gets the gain
    quiet = 0.01 * tone
    np.testing.assert_allclose(
        np.abs(master_passage(quiet, sr=sr, gain_db=6.0)[2000:]).max(), 0.01 * math.sqrt(0.5) * 10 ** 0.3, rtol=0.01
    )


def test_duration_plausible():
    assert duration_plausible(5.0, 80)
    assert not duration_plausible(5.0, 80, hit_cap=True)  # truncated, whatever its length
    assert not duration_plausible(0.0, 5)
    assert not duration_plausible(80 / 48 - 0.01, 80) and duration_plausible(80 / 48 + 0.01, 80)
    assert duration_plausible(39.9, 100) and not duration_plausible(40.1, 100)
    assert duration_plausible(44.0, 100, pause_s=4.5)  # requested pauses are not runaway speech


def test_validate_passage_ids():
    validate_passage_ids(["ch01-0001", "ch01-0002"])
    for bad in ([""], ["../escape"], ["a/b"], ["a\\b"], ["a\0b"], ["dup", "dup"]):
        with pytest.raises(ValueError):
            validate_passage_ids(bad)


def test_measure_lead_in():
    sr = 44100
    clip = np.zeros(int(0.18 * sr), dtype=np.float32)
    clip[int(0.08 * sr) :] = -0.02  # quiet, and negative first
    assert measure_lead_in_ms(clip, sr) == pytest.approx(80.0, abs=0.1)
    assert measure_lead_in_ms((clip * 32767.0).astype(np.int16), sr) == pytest.approx(80.0, abs=0.1)
    assert measure_lead_in_ms(np.zeros(sr // 10, dtype=np.int16), sr) == pytest.approx(100.0)


def test_auto_kv_pages():
    kw = dict(zac_variant="keep2", gdn_dtype="fp16")
    # Long passages may get more than 8 pages per slot when the card has room
    assert auto_kv_pages(94 << 30, MODEL_CFG, 640, 34.7, max_frames=1000, **kw) > 641 * 8
    # Pruned 42.5B checkpoint with the free memory of an empty RTX 5090. 780 pages left the vocoder and the graph
    # captures too little.
    free = int(30.76 * (1 << 30))
    assert 480 <= auto_kv_pages(free, MODEL_CFG, 64, 24.8, **kw) <= 560
    with pytest.raises(RuntimeError, match="Not enough VRAM"):
        auto_kv_pages(free, MODEL_CFG, 64, 34.7, **kw)


def test_expected_slot_pages():
    # 130 prefix rows share one full page; 130 + 80 + (100 * 1.5 + 48) + 16 = 424 rows are 4 pages
    assert _expected_slot_pages(130, 80, 100, 1000) == 3
    assert _expected_slot_pages(130, 80, 100, 1000, pause_frames=150) == 4
    assert _expected_slot_pages(130, 80, 5000, 1000) == 9  # capped by max_frames


def test_cache_root_honors_env(monkeypatch):
    monkeypatch.setenv("ZONOS3_CACHE", "/cache/zonos3")
    assert cache_root() == Path("/cache/zonos3")


def test_engine_signature():
    assert list(inspect.signature(BatchEngine.__init__).parameters)[1] == "voice"
    with pytest.raises(TypeError, match="max_new_tokens"):  # misspelled or unknown options are errors
        BatchEngine("v.wav", max_new_tokens=5)
    with pytest.raises(ValueError, match="precision"):
        BatchEngine("v.wav", precision="nvfp5")


def test_helpers():
    assert default_bucket_ladder(128) == (8, 16, 24, 32, 48, 64, 80, 96, 128)
    assert default_bucket_ladder(640)[-3:] == (384, 512, 640)
    assert default_bucket_ladder(100)[-1] == 100
    assert id_seed("a") == 0xE40C292C % 2147483647  # published FNV-1a test vector
    assert id_seed("a") != id_seed("b")
    assert [snap_vocoder_length(n) for n in (1, 64, 65, 1024)] == [64, 64, 96, 1024]


def test_vocoder_retries_once_after_running_out_of_memory(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device", lambda dev: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    emptied, calls = [], []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    dec = FastZacDecoder.__new__(FastZacDecoder)
    dec.device, dec.stream, dec.max_batch_frames = None, None, 128
    fail_at = {1}

    def group(clips, t_pad, as_pcm16):
        calls.append((len(clips), t_pad))
        if len(calls) - 1 in fail_at:
            raise torch.OutOfMemoryError("vocoder")
        return [c[0] for c in clips]

    dec._decode_group = group
    clips = [torch.full((N_CODEBOOKS, n), n) for n in (10, 100, 20, 30)]
    assert [len(w) for w in dec.decode_batch(clips)] == [10, 100, 20, 30]  # in the order of the clips
    assert calls == [(2, 64), (1, 64), (1, 64), (1, 128)] and emptied == [1]

    calls.clear()
    fail_at |= {0}
    with pytest.raises(torch.OutOfMemoryError):  # twice in a row is a real shortage
        dec.decode_batch(clips)


def test_vocoder_prepends_and_trims_silence_left_context(monkeypatch):
    """Left-context silence frames are prepended before trunk decode and trimmed cleanly after synthesize."""
    from zonos3_small_batch.codec_fast import FRAME_HOP_SAMPLES

    monkeypatch.setattr(torch.cuda, "device", lambda dev: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())

    seen_codes: list[torch.Tensor] = []

    class FakeModel:
        def decode_trunk(self, codes):
            seen_codes.append(codes.clone())
            # [B, 1, T] where each frame carries its first codebook id
            return codes[:, :1, :].to(torch.float32)

        def synthesize(self, hidden):
            # Repeat each frame's marker across FRAME_HOP_SAMPLES so trimming can be verified sample-for-sample
            return hidden[:, 0, :].repeat_interleave(FRAME_HOP_SAMPLES, dim=1)

    dec = FastZacDecoder.__new__(FastZacDecoder)
    dec.device = torch.device("cpu")
    dec.stream = SimpleNamespace(synchronize=lambda: None)
    dec.max_batch_frames = 256
    dec.headroom_gain = 1.0
    dec.left_context_frames = 15
    dec._silence_frame = torch.arange(10, 20, dtype=torch.long).view(10, 1)
    dec._trunk_graphs, dec._eager_seen, dec._max_graphs, dec._graph_pool = {}, set(), 0, None
    dec.model = FakeModel()

    # Use torch.empty(..., pin_memory=False) on CPU without CUDA
    orig_empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: orig_empty(*a, **{k: v for k, v in kw.items() if k != "pin_memory"}))

    c1 = torch.full((N_CODEBOOKS, 10), 77, dtype=torch.long)
    c2 = torch.full((N_CODEBOOKS, 60), 88, dtype=torch.long)  # 60 + 15 = 75 -> snaps to bucket 96!
    outs = dec.decode_batch([c1, c2])

    assert [len(w) for w in outs] == [10 * FRAME_HOP_SAMPLES, 60 * FRAME_HOP_SAMPLES]
    assert (outs[0] == 77.0).all() and (outs[1] == 88.0).all()
    assert [tuple(t.shape) for t in seen_codes] == [(1, 10, 64), (1, 10, 96)]
    assert (seen_codes[0][0, :, :15] == dec._silence_frame).all()
    assert (seen_codes[0][0, :, 15:25] == 77).all()
    assert (seen_codes[1][0, :, :15] == dec._silence_frame).all()
    assert (seen_codes[1][0, :, 15:75] == 88).all()


def test_lm_capture_waits_for_a_vocoder_capture(monkeypatch):
    """CUDA refuses the LM's device-wide synchronize while the vocoder thread is capturing a graph."""
    capturing, synced_while_capturing = threading.Event(), []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: synced_while_capturing.append(capturing.is_set()))

    class Graph:
        def capture_begin(self, **kw):
            capturing.set()

        def capture_end(self):
            capturing.clear()

        def replay(self):
            pass

    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    started = threading.Event()

    def decode_trunk(codes):
        if capturing.is_set():
            started.set()
            time.sleep(0.2)
        return codes

    dec = FastZacDecoder.__new__(FastZacDecoder)
    dec._trunk_graphs, dec._eager_seen, dec._max_graphs, dec._graph_pool = {}, {(1, 64)}, 1, None
    dec.max_batch_frames, dec.model = 768, SimpleNamespace(decode_trunk=decode_trunk)
    vocoder = threading.Thread(target=dec._decode_trunk_graphed, args=(torch.zeros(1, N_CODEBOOKS, 64),))
    vocoder.start()
    assert started.wait(5)

    blm = OfflineBatchLM.__new__(OfflineBatchLM)
    blm.device, blm._set_dry_decode_inputs = None, lambda lo, hi: None
    for name in ("tokens", "pos", "slots", "seqused", "pages", "done", "gen_step", "eos_end"):
        setattr(blm, f"dec_{name}", torch.zeros(4))
    with blm._dry_rows(4):
        pass
    vocoder.join()
    assert dec._trunk_graphs and synced_while_capturing == [False, False]


def test_pruning_mask_and_physical_checkpoint_slice(tmp_path: Path):
    """Verify build_pruning_mask, physical NVFP4 slicing, router_bias masking, and remap bijection."""
    from safetensors.torch import load_file, save_file

    from zonos3_small_batch.nvfp4_cache import EXPERT_TENSORS
    from zonos3_small_batch.prune import (
        PRUNED_BIAS_VALUE,
        build_pruning_mask,
        prune_nvfp4_checkpoint,
        verify_pruned_checkpoint,
    )

    # Variable-K mask: layer 0 has high entropy, layer 1 is concentrated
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

    # Prune a synthetic mini checkpoint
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
        experts[f"l{l}.w13.block_scale"] = (torch.rand(32, 8, 1) + 0.5).to(torch.float8_e4m3fn)
        experts[f"l{l}.w13.global_scale"] = torch.linspace(0.5, 2.0, 32, dtype=torch.float32)
        experts[f"l{l}.w2.packed"] = torch.randint(0, 255, (32, 4, 4), dtype=torch.uint8)
        experts[f"l{l}.w2.block_scale"] = (torch.rand(32, 4, 1) + 0.5).to(torch.float8_e4m3fn)
        experts[f"l{l}.w2.global_scale"] = torch.linspace(0.25, 1.5, 32, dtype=torch.float32)

    save_file(dense, str(src / "lm_dense.safetensors"))
    save_file(experts, str(src / "lm_experts_nvfp4.safetensors"))

    dst = tmp_path / "dst_pruned"
    pman = prune_nvfp4_checkpoint(src, dst, mask, include_full_decoder=False)
    assert pman["pruning"]["total_experts_kept"] == 64
    assert pman["pruning"]["avg_experts_per_layer"] == 16.0
    assert verify_pruned_checkpoint(dst)["total_experts_kept"] == 64

    # Router masking and remap lead to the original weights of every kept expert
    from safetensors import safe_open

    with safe_open(str(dst / "zonos3" / "lm_dense.safetensors"), framework="pt", device="cpu") as df, \
            safe_open(str(dst / "zonos3" / "lm_experts_nvfp4.safetensors"), framework="pt", device="cpu") as ef:
        assert "head.text" not in df.keys()
        for l in range(1, 5):
            rb = df.get_tensor(f"l{l}.router_bias")
            remap = df.get_tensor(f"l{l}.expert_remap")
            kept = torch.nonzero(remap >= 0).squeeze(1)
            assert torch.equal(rb[kept], dense[f"l{l}.router_bias"][kept])
            assert (rb[remap < 0] == PRUNED_BIAS_VALUE).all()
            for suffix in EXPERT_TENSORS:
                key = f"l{l}.{suffix}"
                assert torch.equal(ef.get_tensor(key)[remap[kept]], experts[key][kept]), key

    # A checkpoint whose bias no longer masks a pruned expert is rejected
    dense_file = dst / "zonos3" / "lm_dense.safetensors"
    broken = {k: v.clone() for k, v in load_file(str(dense_file)).items()}
    broken["l2.router_bias"].zero_()
    save_file(broken, str(dense_file))
    with pytest.raises(AssertionError, match="Layer 2"):
        verify_pruned_checkpoint(dst)


# ------------------------------------------------------------------------------------ Warm voice switching
class OutOfPages(RuntimeError):
    pass


class _FakeLM:
    """CPU stand-in for `zonos3.lm.LM` with upstream's KV page allocator; prefill only does the bookkeeping."""

    def __init__(self, seg, slots: int, kv_pages: int, max_pages: int = 16):
        self.seg = seg
        self.length = [0] * slots
        self.pages: list[list[int]] = [[] for _ in range(slots)]
        self.free_pages = list(range(kv_pages - 1, -1, -1))
        self.page_table_host = torch.zeros(slots, max_pages, dtype=torch.int32)
        self.max_prefill_rows = 1024
        self.hidden = torch.zeros(slots, 4, dtype=torch.bfloat16)
        self.fail_prefill = False

    def prefill(self, items):
        for it in items:
            n = int(it.tokens.shape[0])
            while len(self.pages[it.slot]) * PAGE < self.length[it.slot] + n:
                if not self.free_pages:
                    raise OutOfPages("prefill")
                pg = self.free_pages.pop()
                self.page_table_host[it.slot, len(self.pages[it.slot])] = pg
                self.pages[it.slot].append(pg)
            if self.fail_prefill:
                raise RuntimeError("prefill failed")
            self.length[it.slot] += n
            for pg in self.pages[it.slot]:
                self.seg.pool_k[:, pg] = float(it.tokens[0, 0])
        return [it for it in items if it.want]

    def release(self, slot):
        self.free_pages.extend(reversed(self.pages[slot]))
        self.pages[slot] = []
        self.length[slot] = 0


@pytest.fixture
def cpu_blm(monkeypatch):
    """Real `OfflineBatchLM` prefix/slot code over CPU tensors (4 slots + scratch, 32 KV pages incl. scratch)."""
    from safetensors.torch import load_file, save_file

    fake_lm_mod = ModuleType("zonos3.lm")
    fake_lm_mod.PrefillItem = lambda **kw: SimpleNamespace(**kw)
    fake_lm_mod.OutOfPages = OutOfPages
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
    blm.prefixes, blm.row_slots, blm.cur_bucket = [], [], 0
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
    assert blm.prefixes == []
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
        assert blm.prefixes == [snap] and (lm.free_pages, blm.shared_pages) == before

    blm.restore_prefix_batch([2], snap)  # a real admission: length and pages both set
    assert_rejected()
    blm.release_slot(2)
    lm.length[1] = 7
    assert_rejected()
    lm.length[1] = 0
    blm.row_slots = [0]
    assert_rejected()
    blm.row_slots = []
    blm.clear_prefix_cache()
    assert blm.prefixes == []


def test_prefix_swap_cycles_leak_no_pages(cpu_blm):
    blm, lm = cpu_blm, cpu_blm.lm
    pool0 = sorted(lm.free_pages)
    # Shorter than a page, exactly N pages (no tail), and N pages + tail; far more cycles than the pool has pages
    for i in range(200):
        plen = (4, PAGE, 3 * PAGE, 2 * PAGE + 17)[i % 4]
        snap = blm.build_prefix_cache(_tokens(plen, value=i + 1))
        assert snap.length == plen and len(snap.full_pages) == plen // PAGE
        other = blm.build_prefix_cache(_tokens(plen + 1, value=1000)) if i % 2 else None  # a second one beside it
        blm.restore_prefix_batch([0, 3], snap)
        assert (blm.seg.pool_k[:, lm.pages[3]] == i + 1).all()  # slots read the new narrator, not an old one
        if other is not None:
            blm.restore_prefix_batch([1], other)
            assert (blm.seg.pool_k[:, lm.pages[1]] == 1000).all()
            blm.release_slot(1)
        blm.release_slot(0)
        blm.release_slot(3)
        blm.clear_prefix_cache()
    assert sorted(lm.free_pages) == pool0
    assert blm.shared_pages == {blm.scratch_page}

    lm.fail_prefill = True
    with pytest.raises(RuntimeError, match="prefill failed"):
        blm.build_prefix_cache(_tokens(2 * PAGE + 1))
    assert sorted(lm.free_pages) == pool0 and blm.prefixes == [] and lm.length[0] == 0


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
    eng._prefix = eng._prepare_prefix(None, None, None)
    eng.prefix_snap, eng._pause_snap = cpu_blm.build_prefix_cache(*eng._prefix), None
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
    assert eng.blm.prefixes == [snap] and eng.instructions == "warm"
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


# ------------------------------------------------------------------------------------ run() scheduler
class Sim:
    """`BatchEngine.run()` over the real slot, page and row code, with scripted takes instead of a model.

    `takes[text]` lists the attempts of a passage as `(frames, lead_in_ms)`; the last one repeats. Text without a
    script gets one take of `len(text)` frames with 100 ms of lead-in. `log` records `(text, attempt)` at prefill.
    """

    BASE_SEED = 1_000_000  # leaves room for attempt * 7919

    def __init__(self, eng, tmp_path):
        self.eng, self.out = eng, tmp_path / "out"
        self.takes: dict[str, list[tuple[int, float]]] = {}
        self.log: list[tuple[str, int]] = []
        self.bursts = 0
        self.on_burst = lambda: None
        self.events: dict[str, dict] = {}
        self.texts: list[str] = []
        self.out_of_pages = 0

    def _script(self, seed: int) -> tuple[str, int, tuple[int, float]]:
        index, attempt = divmod(seed, self.BASE_SEED)
        text, attempt = self.texts[index - 1], attempt // 7919
        plan = self.takes.get(text, [(len(text), 100.0)])
        return text, attempt, plan[min(attempt, len(plan) - 1)]

    def run(self, texts, **kw):
        self.texts, self.log, self.events, self.bursts = list(texts), [], {}, 0
        reqs = [{"id": f"p{i}", "input": t, "seed": i * self.BASE_SEED} for i, t in enumerate(texts, 1)]
        return self.eng.run(reqs, self.out, on_result=lambda ev: self.events.__setitem__(ev["id"], ev), **kw)

    def sample_first(self, logits, gen_step, max_frames, eos_end, seeds, slots):
        for s, seed in zip(slots.tolist(), seeds.tolist()):
            self.slot_seed[s] = seed
            self.log.append(self._script(seed)[:2])
        return torch.zeros((len(slots), N_CODEBOOKS), dtype=torch.int64)

    slot_seed: dict[int, int] = {}

    def run_burst(self, k):
        self.bursts += 1
        assert self.bursts < 5000, "run() makes no progress"
        self.on_burst()
        blm = self.eng.blm
        try:
            blm.reserve_for_burst(k)
        except OutOfPages:
            self.out_of_pages += 1
            raise
        done, eos = [], []
        for r, s in enumerate(blm.row_slots):
            assert int(blm.dec_slots[r]) == s and int(blm.dec_seed[r]) == self.slot_seed[s]
            assert blm.dec_pages[r].tolist() == blm.lm.page_table_host[s].tolist()
            frames = min(self._script(self.slot_seed[s])[2][0], int(blm.dec_max_frames[r]))
            blm.dec_gen_step[r] += k
            done.append(int(blm.dec_gen_step[r] >= frames + N_CODEBOOKS))
            eos.append(frames if done[-1] else -1)
            if not done[-1]:
                blm.lm.length[s] += k
        return done, eos

    def extract(self, slot, frames):
        return torch.full((N_CODEBOOKS, frames), self.slot_seed[slot], dtype=torch.long)

    def decode_batch(self, clips, as_pcm16=False):
        out = []
        for c in clips:
            assert c.shape[1] > 0
            pcm = torch.full((c.shape[1] * 2940,), 9000, dtype=torch.int16)
            pcm[: int(self._script(int(c[0, 0]))[2][1] * 44.1)] = 0
            out.append(pcm)
        return out


@pytest.fixture
def sim(warm_engine, monkeypatch, tmp_path):
    eng, blm = warm_engine, warm_engine.blm
    eng.max_batch, eng.max_frames, eng.burst_steps, eng.min_admit, eng.io_workers = 4, 200, 4, 1, 2
    eng.boot_s = eng.load_lm_s = eng.load_zac_s = eng.warmup_s = eng.voice_prep_s = eng.prefix_s = 0.0
    eng.precision, eng.zac_variant, eng.gdn_dtype, eng.kv_pages = "nvfp4", "keep2", "fp16", 32
    eng._voc_warmed, eng.gain_db = True, None
    s = Sim(eng, tmp_path)
    s.slot_seed = {}

    # Row buffers that OfflineBatchLM.__init__ would allocate on the GPU
    b = 4
    for name in ("pos", "seqused", "gen_step", "max_frames", "eos_end", "done", "seed", "slots"):
        setattr(blm, f"dec_{name}", torch.zeros(b, dtype=torch.int32))
    blm.dec_tokens = torch.zeros((b, N_CODEBOOKS + 1), dtype=torch.int64)
    blm.dec_pages, blm._pages_host = (torch.zeros((b, 16), dtype=torch.int32) for _ in range(2))
    blm._slots_host = torch.zeros(b, dtype=torch.int32)
    blm.dec_logits = torch.zeros((b, 4), dtype=torch.bfloat16)
    blm.slot_codes = torch.zeros((5, 1, N_CODEBOOKS), dtype=torch.int16)
    blm.buckets, blm.cfg = (2, 4), SimpleNamespace(dim=4)
    blm._audio_head = lambda hidden, out: None
    blm._sample_rows, blm.run_burst, blm.extract_codes_gpu = s.sample_first, s.run_burst, s.extract
    eng.vocoder = SimpleNamespace(
        stream=SimpleNamespace(wait_event=lambda ev: None),
        model=SimpleNamespace(uses_fused_trunk=True),
        decode_batch=s.decode_batch,
    )

    monkeypatch.setattr(eng, "_prepare_text", lambda raw: raw.strip())
    prog = ModuleType("zonos3.program")
    prog.chunk_max_frames = lambda text: 200
    tok = ModuleType("zonos3.tokenizer")
    tok.SPECIAL_SURFACE = re.compile(
        r"\[(?P<bc>backchannel:)?speaker[: ](?P<k>\d{1,2})\]|\[pause:(?P<p>\d+(?:\.\d+)?)s?\]"
    )
    config = ModuleType("zonos3.config")
    config.TOKENS = {"pauses": 41022}
    prompt = ModuleType("zonos3.prompt")
    prompt._t = lambda *ids: ids
    prompt.build_rows = lambda ops: SimpleNamespace(tokens=torch.cat([_tokens(1, value=i) for op in ops for i in op]))
    for mod in (prog, tok, config, prompt):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
        monkeypatch.setattr(sys.modules["zonos3"], mod.__name__.split(".")[1], mod, raising=False)
    monkeypatch.setattr(engine_mod, "build_passage_suffix", lambda tok, text: _tokens(4))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: SimpleNamespace())
    monkeypatch.setattr(torch.cuda, "Event", lambda: SimpleNamespace(record=lambda s: None))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda dev: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda dev: None)
    s.free0 = len(blm.lm.free_pages)
    return s


def _assert_idle(sim):
    blm = sim.eng.blm
    assert blm.row_slots == [] and blm.lm.length == [0] * 5
    assert len(blm.lm.free_pages) == sim.free0


def test_run_refills_slots_and_writes_every_passage(sim):
    texts = ["x" * n for n in (30, 90, 45, 120, 60, 33, 75, 50, 41)]
    stats = sim.run(texts, sort_by_length=True)
    assert [t for t, _ in sim.log] == sorted(texts, key=len, reverse=True)
    assert stats["passages"] == len(texts) and stats["retries"] == 0 and not stats["stopped"]
    for i, t in enumerate(texts, 1):
        ev = sim.events[f"p{i}"]
        assert ev["samples"] == len(t) * 2940 and (ev["attempts"], ev["plausible"], ev["stop_reason"]) == (1, True, "eos")
        with wave.open(ev["path"], "rb") as w:
            assert w.getnframes() == ev["samples"]
        assert hashlib.sha256(Path(ev["path"]).read_bytes()).hexdigest() == ev["sha256"]
    _assert_idle(sim)
    assert sim.run([])["passages"] == 0


def test_run_writes_silence_for_blank_text(sim):
    stats = sim.run(["  ", "y" * 40, "[pause:1.5]"])
    assert stats["passages"] == 3 and [t for t, _ in sim.log] == ["y" * 40]
    assert sim.events["p1"]["samples"] == 4410 and sim.events["p3"]["samples"] == 66150
    assert sim.events["p1"]["stop_reason"] == "empty_text" and sim.events["p1"]["attempts"] == 0


def test_run_retries_implausible_takes_and_keeps_the_closest(sim):
    good, never, silent = "a" * 60, "b" * 60, "c" * 60
    sim.takes = {
        good: [(3, 100.0), (60, 100.0)],
        never: [(3, 100.0), (12, 100.0), (200, 100.0)],  # 4 s expected: 0.2, 0.8 and 13.3 s
    }
    stats = sim.run([good, never])
    assert stats["retries"] == 3
    assert (sim.events["p1"]["attempts"], sim.events["p1"]["plausible"]) == (2, True)
    ev = sim.events["p2"]
    assert (ev["attempts"], ev["plausible"], ev["stop_reason"], ev["samples"]) == (3, False, "eos", 12 * 2940)

    sim.takes = {silent: [(0, 0.0)]}
    with pytest.raises(RuntimeError, match="0 audio frames after 3 attempts"):
        sim.run([silent])
    _assert_idle(sim)


def test_run_lead_in_retry_never_ends_worse_than_an_earlier_take(sim):
    sim.eng.min_lead_in_ms = 60.0
    late, short, worse, empty = ("d" * 60, "e" * 61, "f" * 62, "g" * 63)
    sim.takes = {
        late: [(60, 0.0), (60, 80.0)],
        short: [(61, 10.0), (55, 40.0), (50, 20.0)],
        worse: [(62, 10.0), (3, 0.0), (200, 100.0)],
        empty: [(63, 10.0), (0, 0.0)],
    }
    stats = sim.run([late, short, worse, empty])
    assert stats["passages"] == 4 and stats["lead_in_retries"] == 5
    got = {k: (ev["attempts"], ev["plausible"], ev["stop_reason"], ev["samples"] // 2940) for k, ev in sim.events.items()}
    assert got == {
        "p1": (2, True, "eos", 60),
        "p2": (3, True, "eos", 55),  # the longest lead-in
        "p3": (3, True, "eos", 62),  # both retries were implausible: the first take stays
        "p4": (3, True, "eos", 63),
    }
    _assert_idle(sim)


def test_run_waits_for_a_late_lead_in_retry(sim):
    """A retry that arrives while the LM loop is between its queue check and its exit check is not lost."""
    sim.eng.min_lead_in_ms = 60.0
    sim.takes = {"h" * 40: [(40, 0.0), (40, 100.0)]}
    decoding = threading.Event()
    decode = sim.decode_batch

    def slow_decode(clips, as_pcm16=False):
        decoding.set()
        time.sleep(0.02)
        return decode(clips)

    def slow_stop():
        if decoding.is_set():
            time.sleep(0.04)
        return False

    sim.eng.vocoder.decode_batch = slow_decode
    stats = sim.run(["h" * 40], should_stop=slow_stop)
    assert stats["passages"] == 1 and stats["lead_in_retries"] == 1


def test_run_recovers_from_kv_pressure(sim):
    """Takes far longer than budgeted exhaust the pool; evicted passages are redone and the run still ends."""
    lm = sim.eng.blm.lm
    sim.eng.max_frames = 400
    sys.modules["zonos3.program"].chunk_max_frames = lambda text: 400
    texts = [c * 100 for c in "ijklmn"]
    sim.takes = {t: [(300, 100.0)] for t in texts}  # 3 pages each, 2 budgeted
    for pages in (5, 6, 7):
        taken = [lm.free_pages.pop() for _ in range(len(lm.free_pages) - pages)]
        sim.free0, sim.out_of_pages = pages, 0
        stats = sim.run(texts)
        assert stats["passages"] == 6 and stats["retries"] == 0
        assert 0 < sim.out_of_pages < 12 and sim.bursts < 6 * 300 / 4 * 1.5
        _assert_idle(sim)
        lm.free_pages.extend(reversed(taken))

    # One passage that can never fit is an error, not a loop
    taken = [lm.free_pages.pop() for _ in range(len(lm.free_pages) - 2)]
    sim.free0 = 2
    sim.takes = {"o" * 70: [(380, 100.0)]}
    with pytest.raises(OutOfPages):
        sim.run(["o" * 70])
    _assert_idle(sim)


def test_reserve_for_burst_is_all_or_nothing(sim):
    blm, lm = sim.eng.blm, sim.eng.blm.lm
    blm.restore_prefix_batch([0, 1], sim.eng.prefix_snap)
    blm.repack_rows([], [0, 1], torch.zeros((2, N_CODEBOOKS), dtype=torch.int64), [1, 2], [9, 9])
    lm.length[0] = lm.length[1] = PAGE - 2
    taken, lm.free_pages = lm.free_pages[1:], lm.free_pages[:1]
    before = (list(lm.free_pages), [list(p) for p in lm.pages], lm.page_table_host.clone())
    with pytest.raises(OutOfPages):
        blm.reserve_for_burst(4)
    assert (lm.free_pages, lm.pages) == before[:2] and torch.equal(lm.page_table_host, before[2])
    lm.free_pages += taken
    blm.reserve_for_burst(4)
    assert [len(p) for p in lm.pages[:2]] == [2, 2]
    assert blm.dec_pages[0, :2].tolist() == lm.pages[0] and blm.seg.page_table[1, :2].tolist() == lm.pages[1]


def test_run_stop_finishes_started_passages(sim):
    """After a stop no new passage starts, and those in flight are finished with their retries."""
    sim.eng.max_batch = 2
    sim.eng.min_lead_in_ms = 60.0
    retried, leadless = "q" * 60, "r" * 61
    sim.takes = {retried: [(3, 100.0), (60, 100.0)], leadless: [(61, 0.0), (61, 100.0)]}
    for stop_at in range(1, 12):  # before, while and after the first retry is queued
        calls = []

        def stop():
            calls.append(sim.bursts >= stop_at)
            return calls[-1]

        stats = sim.run([retried, leadless] + ["s" * 200] * 3, should_stop=stop)
        assert stats["stopped"] and stats["passages"] == 2
        assert sorted(sim.events) == ["p1", "p2"] and all(ev["attempts"] == 2 for ev in sim.events.values())
        assert calls.count(True) == 1  # not asked again once stopped
    assert sim.run(["t" * 40], should_stop=lambda: True)["passages"] == 0
    _assert_idle(sim)


def test_run_failure_releases_slots(sim, tmp_path):
    def boom():
        raise RuntimeError("boom")

    sim.on_burst = boom
    with pytest.raises(RuntimeError, match="boom"):
        sim.run(["hello world"])
    _assert_idle(sim)
    voice = tmp_path / "v2.wav"
    voice.write_bytes(b"V2")
    assert sim.eng.set_voice(str(voice)) is True


def test_run_pause_tags(sim, tmp_path):
    """Passages with pause tags use a prefix with the `<pauses>` marker and get time for their pauses."""
    voice = tmp_path / "v.wav"
    voice.write_bytes(b"V")
    sim.eng.set_voice(str(voice))  # tokens of value 86, override rows 1 and 2
    snaps = {}
    prefill = sim.eng.blm.prefill_and_sample_first

    def spy(slots, suffixes, seeds, max_frames, prefixes):
        for seed, mf, snap in zip(seeds, max_frames, prefixes):
            snaps[sim._script(seed)[0]] = (mf, snap)
        return prefill(slots, suffixes, seeds, max_frames, prefixes)

    sim.eng.blm.prefill_and_sample_first = spy
    sys.modules["zonos3.program"].chunk_max_frames = lambda text: 100
    plain, paused = "u" * 40, "v" * 30 + " [pause:2] " + "v" * 30
    sim.takes = {paused: [(60 + 30, 100.0)]}
    stats = sim.run([plain, paused, plain + "2"])
    assert stats["passages"] == 3 and stats["retries"] == 0
    assert snaps[plain] == (100, sim.eng.prefix_snap)
    assert snaps[paused] == (130, sim.eng._pause_snap)
    assert sim.eng._pause_snap.length == sim.eng.prefix_snap.length + 1

    # The marker goes right after <system><tts>, and the reference rows move down by one
    tokens, override, rows = engine_mod.add_pause_marker(*sim.eng._prefix)
    assert tokens[:4, 0].tolist() == [86, 86, 41022, 86] and rows.tolist() == [2, 3]
    assert override is sim.eng._prefix[1]

    # Built once per voice, and dropped with it
    assert len(sim.eng.blm.prefixes) == 2
    sim.run([paused])
    assert len(sim.eng.blm.prefixes) == 2
    sim.eng.set_voice(None)
    assert len(sim.eng.blm.prefixes) == 1 and sim.eng._pause_snap is None

    with pytest.raises(ValueError, match="p1.*pause.*speaker"):
        sim.run(["[speaker:1] hi [pause:1] there"])


def test_run_waits_for_mastering_and_reports_writer_errors(sim):
    sim.eng.gain_db = 3.0
    sim.eng.vocoder.decode_batch = lambda clips, as_pcm16: [
        torch.full((c.shape[1] * 2940,), 0.1) for c in clips if not as_pcm16
    ]
    assert sim.run(["w" * 40, "x" * 50])["passages"] == 2

    def fail(ev):
        raise OSError("disk full")

    with pytest.raises(RuntimeError, match="disk full|WAV writer") as err:
        sim.eng.run([{"id": "p1", "input": "w" * 40, "seed": sim.BASE_SEED}], sim.out, on_result=fail)
    assert "disk full" in str(err.value) or "disk full" in str(err.value.__cause__)
    _assert_idle(sim)
