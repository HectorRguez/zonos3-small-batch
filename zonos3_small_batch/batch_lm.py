"""High-throughput offline batch LM wrapper around Zyphra/ZONOS3-Small (`zonos3.lm.LM`).

Differences from upstream `zonos3/lm.py` + `zonos3/engine.py`:
  1. Narrator prefixes stay on the GPU (about 35 MiB each with fp16 GDN state) and share their full KV pages, so
     admitting a passage restores no state from host memory.
  2. The audio head uses `torch.mm` above 16 rows instead of upstream's looped `skinny_gemm` GEMV on N = 40980.
  3. One CUDA graph per batch size of `default_bucket_ladder`, padded with a scratch slot.
  4. Each graph is a complete step: LM trunk -> audio head -> prep_step_controls -> sample -> recent_push ->
     advance_step, so `run_burst` decodes K steps without a host sync or per-step copies.
  5. Generated codes stay in `slot_codes[S+1, max_rows, 10]` on the GPU, where finished clips are un-sheared for the
     vocoder.
"""
from __future__ import annotations

import bisect
import contextlib
import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import torch

from .batch_sampler import AUDIO_PAD, N_CODEBOOKS, TEXT_PAD, advance_step, prep_step_controls, unshear_gpu_codes
from .codec_fast import CAPTURE_LOCK

PAGE = 128
AUDIO = "audio"


def default_bucket_ladder(max_batch: int) -> tuple[int, ...]:
    """CUDA-graph batch sizes up to `max_batch`, spaced finely so that few rows are padding while a run drains."""
    base = (8, 16, 24, 32, 48, 64, 80, 96, 128, 192, 256, 384, 512, 640, 768)
    ladder = [b for b in base if b < max_batch]
    ladder.append(max_batch)
    return tuple(ladder)


@dataclass
class GpuPrefixSnapshot:
    """Narrator prefix state kept on the GPU."""

    length: int
    full_pages: list[int]          # read-only shared physical KV pages for [0, n_full * 128)
    has_tail: bool                 # True if length % 128 != 0
    gdn_state: torch.Tensor        # [n_gdn, HV, HD, HD] in the segment's GDN dtype
    gdn_ring: torch.Tensor         # [n_gdn, 4, conv_dim] bf16
    tail_k: torch.Tensor | None    # [n_attn, 128, KVH, HD] bf16
    tail_v: torch.Tensor | None    # [n_attn, 128, KVH, HD] bf16


class OfflineBatchLM:
    """Single-GPU offline batch LM for ZONOS3-Small (nvfp4 or q8)."""

    def __init__(
        self,
        lm,
        *,
        max_batch: int,
        max_frames_cap: int = 1200,
        buckets: Sequence[int] | None = None,
        moe_mode: str = "auto",
        gdn_dtype: str = "fp32",
    ):
        assert len(lm.segments) == 1, "OfflineBatchLM currently targets single-GPU nvfp4/q8 replicas"
        self.lm = lm
        self.seg = lm.first
        self.cfg = lm.cfg
        self.device = self.seg.device
        self.moe_mode = moe_mode

        if gdn_dtype in ("fp16", "bf16"):
            from zonos3.kernels import gdn as gdn_mod
            from .gdn_fast import gdn_step_any

            gdn_mod.gdn_step = gdn_step_any

        # The last slot and KV page 0 (the first one popped) are padding targets for the graph buckets
        self.scratch_slot = max_batch
        assert lm.slots >= max_batch + 1, f"LM needs slots >= {max_batch + 1}, got {lm.slots}"
        self.scratch_page = lm.free_pages.pop()
        self.shared_pages: set[int] = {self.scratch_page}
        lm.page_table_host[self.scratch_slot].fill_(self.scratch_page)
        self.seg.page_table[self.scratch_slot].fill_(self.scratch_page)

        self.buckets = tuple(sorted(set(buckets or default_bucket_ladder(max_batch))))
        assert self.buckets[-1] >= max_batch
        self.max_bucket = self.buckets[-1]
        self.max_pages = lm.max_pages

        self._install_moe_hook()

        # Static row buffers of the captured graphs
        B = self.max_bucket
        dev = self.device
        self.dec_tokens = torch.full((B, N_CODEBOOKS + 1), AUDIO_PAD, dtype=torch.int64, device=dev)
        self.dec_tokens[:, N_CODEBOOKS] = TEXT_PAD
        self.dec_pos = torch.zeros(B, dtype=torch.int32, device=dev)
        self.dec_slots = torch.full((B,), self.scratch_slot, dtype=torch.int32, device=dev)
        self.dec_seqused = torch.ones(B, dtype=torch.int32, device=dev)
        self.dec_pages = torch.full((B, self.max_pages), self.scratch_page, dtype=torch.int32, device=dev)

        self.dec_gen_step = torch.zeros(B, dtype=torch.int32, device=dev)
        self.dec_max_frames = torch.full((B,), max_frames_cap, dtype=torch.int32, device=dev)
        self.dec_eos_end = torch.full((B,), -1, dtype=torch.int32, device=dev)
        self.dec_done = torch.ones(B, dtype=torch.uint8, device=dev)
        self.dec_seed = torch.zeros(B, dtype=torch.int32, device=dev)

        self.dec_temp = torch.full((B,), 0.75, dtype=torch.float32, device=dev)
        self.dec_topk = torch.full((B,), 80, dtype=torch.int32, device=dev)
        self.dec_topp = torch.full((B,), 0.69, dtype=torch.float32, device=dev)
        self.dec_penalty = torch.full((B,), 2.4, dtype=torch.float32, device=dev)
        self.dec_mask_id = torch.full((B,), -1, dtype=torch.int32, device=dev)

        # Scratch of `_sample_rows`
        self.dec_u = torch.zeros((B, N_CODEBOOKS), dtype=torch.float32, device=dev)
        self.dec_allow_eoa = torch.zeros((B, N_CODEBOOKS), dtype=torch.uint8, device=dev)
        self.dec_force = torch.full((B, N_CODEBOOKS), -1, dtype=torch.int64, device=dev)
        self.dec_logits = torch.zeros((B, N_CODEBOOKS * self.cfg.audio_vocab), dtype=torch.bfloat16, device=dev)
        self.dec_sampled = torch.zeros((B, N_CODEBOOKS), dtype=torch.int64, device=dev)
        self.dummy_mask_bits = torch.zeros((1, 1), dtype=torch.int32, device=dev)

        # Generated codes per slot, still delayed by codebook
        self.slot_codes = torch.zeros((max_batch + 1, max_frames_cap + 16, N_CODEBOOKS), dtype=torch.int16, device=dev)

        # Burst status (done, eos_end) and its pinned host copy
        self._status_dev = torch.zeros((2, B), dtype=torch.int32, device=dev)
        self._status_host = torch.zeros((2, B), dtype=torch.int32, pin_memory=True)

        # Pinned staging buffers for row-table updates
        self._pages_host = torch.zeros((B, self.max_pages), dtype=torch.int32, pin_memory=True)
        self._slots_host = torch.zeros(B, dtype=torch.int32, pin_memory=True)

        # Captured CUDA graphs of one step, keyed by bucket B, and of a whole burst, keyed by (B, K)
        self.step_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.burst_graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self.graph_pool = None
        self.prefixes: list[GpuPrefixSnapshot] = []

        # Slot of each live row 0..live-1
        self.row_slots: list[int] = []
        self.cur_bucket: int = 0

    @classmethod
    def load(
        cls,
        artifact: str | Path,
        *,
        device: int = 0,
        precision: str = "nvfp4",
        max_batch: int = 128,
        kv_pages: int = 2048,
        max_prefill_rows: int = 8192,
        max_frames_cap: int = 1200,
        buckets: Sequence[int] | None = None,
        moe_mode: str = "auto",
        gdn_dtype: str = "fp32",
        nvfp4_cache_path: str | Path | None = None,
    ) -> "OfflineBatchLM":
        import json
        from zonos3 import safetensors
        from zonos3.config import ModelConfig
        from zonos3.lm import AUDIO, LM, TEXT, LayerWeights, Segment, _load

        artifact_p = Path(artifact)
        dev = torch.device("cuda", device)
        from .sm120_ops import install_sm120_patches, prepare_sm120_nvfp4_weights

        use_sm120 = install_sm120_patches(dev)
        orig_seg_init = Segment.__init__
        if gdn_dtype in ("fp16", "bf16"):
            dt = torch.float16 if gdn_dtype == "fp16" else torch.bfloat16

            def _patched_seg_init(self_seg, cfg, dev, first, last, slots, kvp):
                orig_seg_init(self_seg, cfg, dev, first, last, slots, kvp)
                shape = self_seg.gdn_state.shape
                self_seg.gdn_state = torch.empty(0, dtype=dt, device=dev)
                torch.cuda.empty_cache()
                self_seg.gdn_state = torch.zeros(shape, dtype=dt, device=dev)

            Segment.__init__ = _patched_seg_init
        try:
            has_pruned_or_tts_only = False
            if precision == "nvfp4":
                with safetensors.open(artifact_p / "lm_dense.safetensors") as _dprobe:
                    has_pruned_or_tts_only = ("head.text" not in _dprobe) or ("l1.expert_remap" in _dprobe)

            if precision == "nvfp4" and (use_sm120 or nvfp4_cache_path is not None or has_pruned_or_tts_only):
                meta = json.loads((artifact_p / "config.json").read_text())
                cfg = ModelConfig.from_params(meta["model"])
                seg = Segment(cfg, dev, 0, cfg.n_layers, max_batch + 1, kv_pages + 1)
                lm = LM(cfg, [seg], max_batch + 1, kv_pages + 1, max_prefill_rows)
                remaps: dict[int, torch.Tensor] = {}
                with safetensors.open(artifact_p / "lm_dense.safetensors") as dense:
                    lm.emb_a0 = _load(dense, "emb.audio0", dev)
                    lm.emb_a1 = _load(dense, "emb.audio1", dev)
                    lm.emb_t = _load(dense, "emb.text", dev)
                    lm.out_norm = _load(dense, "out_norm", dev)
                    lm.head = {AUDIO: _load(dense, "head.audio", dev)}
                    if "head.text" in dense:
                        lm.head[TEXT] = _load(dense, "head.text", dev)
                    seg.queries = _load(dense, "queries", dev)
                    for l in range(seg.first, seg.last):
                        g = lambda name: _load(dense, f"l{l}.{name}", dev)  # noqa: E731
                        w = LayerWeights(
                            attn_norm=g("attn_norm"), ffn_norm=g("ffn_norm"),
                            mixer_in=g("gdn_in" if cfg.is_gdn(l) else "attn_in"), wo=g("wo"),
                            ffn_in=g("ffn_in"), ffn_out=g("latent_up" if cfg.is_moe(l) else "ffn_out"),
                        )
                        if cfg.is_gdn(l):
                            w.conv, w.A_log, w.dt_bias, w.out_weight = g("conv"), g("A_log"), g("dt_bias"), g("out_weight")
                        else:
                            w.temp_abs = g("temp_abs")
                        if cfg.is_moe(l):
                            w.router_bias = g("router_bias")
                            if f"l{l}.expert_remap" in dense:
                                remaps[l] = g("expert_remap").to(torch.int32)
                        seg.layers[l] = w
                from .nvfp4_cache import load_or_build_repacked_nvfp4, read_experts

                moe_layers = [l for l in range(seg.first, seg.last) if cfg.is_moe(l)]
                experts_p = artifact_p / "lm_experts_nvfp4.safetensors"
                if use_sm120:
                    prepare = prepare_sm120_nvfp4_weights
                else:
                    from zonos3.kernels.nvfp4_moe import prepare_nvfp4_moe_weights, set_next_weight_prefetch
                    from zonos3.kernels.nvfp4_moe_prefill import nvfp4_moe_prefill_workspace

                    prepare = functools.partial(prepare_nvfp4_moe_weights, interleaved_up_gate=True)
                    nvfp4_moe_prefill_workspace(dev)
                if nvfp4_cache_path is not None and not use_sm120:
                    load_or_build_repacked_nvfp4(seg, moe_layers, experts_p, Path(nvfp4_cache_path))
                else:
                    with safetensors.open(experts_p) as experts:
                        for l in moe_layers:
                            seg.layers[l].nvfp4 = prepare(*read_experts(experts, l), device=dev)
                if not use_sm120:
                    for l in moe_layers:
                        if l + 1 < seg.last:
                            set_next_weight_prefetch(seg.layers[l].nvfp4, seg.layers[l + 1].mixer_in)
                for l, rmap in remaps.items():
                    seg.layers[l].nvfp4["expert_remap"] = rmap
                lm._init_runtime()
            else:
                lm = LM.load(
                    artifact_p,
                    devices=(device,),
                    precision=precision,
                    max_streams=max_batch + 1,
                    kv_pages=kv_pages + 1,
                    max_prefill_rows=max_prefill_rows,
                )
        finally:
            Segment.__init__ = orig_seg_init
        return cls(
            lm,
            max_batch=max_batch,
            max_frames_cap=max_frames_cap,
            buckets=buckets,
            moe_mode=moe_mode,
            gdn_dtype=gdn_dtype,
        )

    def _install_moe_hook(self) -> None:
        """Install NVFP4 MoE dispatch hook for SM120, pruned expert remapping, and/or explicit `moe_mode`."""
        needs_hook = any(
            w.nvfp4 is not None and ("expert_remap" in w.nvfp4 or "sm120" in w.nvfp4) for w in self.seg.layers.values()
        )
        if self.moe_mode == "auto" and not needs_hook:
            return
        from zonos3.kernels import experts as ex_mod
        from zonos3.kernels.nvfp4_moe import nvfp4_moe_forward
        from zonos3.kernels.nvfp4_moe_prefill import nvfp4_moe_grouped_prefill
        from zonos3.kernels import router as router_mod
        from zonos3.nvfp4 import GROUPED_PREFILL_MIN_TOKENS
        from .sm120_ops import sm120_nvfp4_moe_forward, sm120_route_and_remap

        mode = self.moe_mode

        def patched_nvfp4_expert_ffn(raw, rstd, bias, prepared, ws, out, *, latent_up=None, residual=None):
            n = raw.shape[0]
            w, ids = ws.w[:n], ws.ids[:n]
            remap = prepared.get("expert_remap")
            latent = ws.x_routed.shape[1]
            if prepared.get("sm120"):
                sm120_route_and_remap(raw, rstd, bias, remap, w, ids)
                sm120_nvfp4_moe_forward(
                    raw[:, :latent], ids, w, prepared, latent_up_weight=latent_up, residual=residual, out=out
                )
                return out
            router_mod.route(raw, rstd, bias, w, ids)
            if remap is not None:
                mapped = remap[ids.to(torch.long)]
                valid = mapped >= 0
                ids.copy_(mapped.clamp_min(0))
                w.mul_(valid.to(w.dtype))
            x = ws.x_routed[:n]
            x.copy_(raw[:, :latent])
            if latent_up is None and (mode == "grouped" or (mode == "auto" and n >= GROUPED_PREFILL_MIN_TOKENS)):
                nvfp4_moe_grouped_prefill(x, ids, w, prepared, out=out)
            else:
                nvfp4_moe_forward(x, ids, w, prepared, latent_up_weight=latent_up, residual=residual, out=out)
            return out

        ex_mod.nvfp4_expert_ffn = patched_nvfp4_expert_ffn

    def set_sampling(self, temperature: float, top_k: int, top_p: float, repetition_penalty: float) -> None:
        self.dec_temp.fill_(float(temperature))
        self.dec_topk.fill_(int(top_k))
        self.dec_topp.fill_(float(top_p))
        self.dec_penalty.fill_(float(repetition_penalty))

    def _audio_head(self, hidden: torch.Tensor, out: torch.Tensor) -> None:
        """Compute `out = hidden @ head_audio.T`, with cuBLAS above 16 rows."""
        w = self.lm.head[AUDIO]
        m = hidden.shape[0]
        if m > 16:
            torch.mm(hidden, w.mT, out=out)
        else:
            from zonos3.kernels.linear import linear

            linear(hidden, w, None, out)

    def _sample_rows(
        self,
        logits: torch.Tensor,
        gen_step: torch.Tensor,
        max_frames: torch.Tensor,
        eos_end: torch.Tensor,
        seeds: torch.Tensor,
        slots: torch.Tensor,
    ) -> torch.Tensor:
        """Sample one audio row per slot; returns the codes `[b, 10]`, a view that the next call overwrites."""
        from zonos3.kernels.sample import recent_push, sample

        b = logits.shape[0]
        recent = self.lm.heads.recent
        u, allow_eoa, force = self.dec_u[:b], self.dec_allow_eoa[:b], self.dec_force[:b]
        sampled = self.dec_sampled[:b]
        prep_step_controls(gen_step, max_frames, eos_end, seeds, u, allow_eoa, force)
        sample(
            logits.view(b, N_CODEBOOKS, self.cfg.audio_vocab),
            u,
            self.dec_temp[:b],
            self.dec_topk[:b],
            self.dec_topp[:b],
            self.dec_penalty[:b],
            recent,
            allow_eoa,
            force,
            self.dummy_mask_bits,
            self.dec_mask_id[:b],
            sampled,
            recent_slots=slots,
        )
        recent_push(recent, slots, sampled)
        return sampled

    def _step_body(self, b: int) -> None:
        """Complete decode step on rows [0, b): trunk + audio head + controls + sample + advance."""
        from zonos3.lm import PassMeta

        lm = self.lm
        ws = lm.decode_ws[0]
        tokens, pos, slots, seqused = self.dec_tokens[:b], self.dec_pos[:b], self.dec_slots[:b], self.dec_seqused[:b]
        gen_step, eos_end = self.dec_gen_step[:b], self.dec_eos_end[:b]

        lm._embed(ws, tokens, b, None, lm._no_override(b))
        meta = PassMeta(decode=True, pos=pos, slots=slots, page_rows=self.dec_pages[:b], seqused_k=seqused)
        self.seg.run(ws, b, meta)
        lm._final(ws, None, b)

        logits = self.dec_logits[:b]
        self._audio_head(lm.hidden[:b], logits)
        sampled = self._sample_rows(logits, gen_step, self.dec_max_frames[:b], eos_end, self.dec_seed[:b], slots)
        advance_step(sampled, slots, gen_step, eos_end, self.dec_done[:b], pos, seqused, tokens, self.slot_codes)

    @contextlib.contextmanager
    def _dry_rows(self, b: int) -> Iterator[None]:
        """Point rows [0, b) at the scratch slot for a graph capture, then restore them: it may happen mid-run."""
        rows = [
            t[:b]
            for t in (
                self.dec_tokens, self.dec_pos, self.dec_slots, self.dec_seqused, self.dec_pages,
                self.dec_done, self.dec_gen_step, self.dec_eos_end,
            )
        ]
        with CAPTURE_LOCK:
            saved = [t.clone() for t in rows]
            self._set_dry_decode_inputs(0, b)
            torch.cuda.synchronize(self.device)
            try:
                yield
            finally:
                for t, old in zip(rows, saved):
                    t.copy_(old)
                torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def _capture_bucket(self, b: int, *, warm_iters: int = 1) -> None:
        if b in self.step_graphs:
            return
        if self.graph_pool is None:
            self.graph_pool = torch.cuda.graph_pool_handle()
            self._cap_stream = torch.cuda.Stream(self.device)
        g = torch.cuda.CUDAGraph()
        with self._dry_rows(b):
            with torch.cuda.stream(self._cap_stream):
                for _ in range(warm_iters):
                    self._step_body(b)
            torch.cuda.synchronize(self.device)
            with torch.cuda.stream(self._cap_stream):
                torch.cuda.empty_cache()  # the driver allocates graphs outside of PyTorch's cache
                g.capture_begin(pool=self.graph_pool, capture_error_mode="thread_local")
                try:
                    self._step_body(b)
                finally:
                    g.capture_end()
            torch.cuda.synchronize(self.device)
        self.step_graphs[b] = g

    @torch.inference_mode()
    def _capture_burst(self, b: int, k_steps: int) -> torch.cuda.CUDAGraph:
        """Capture `k_steps` consecutive decode steps + status packing as one CUDA graph (bucket `b` already captured)."""
        key = (b, k_steps)
        if key in self.burst_graphs:
            return self.burst_graphs[key]
        g = torch.cuda.CUDAGraph()
        with self._dry_rows(b), torch.cuda.stream(self._cap_stream):
            torch.cuda.empty_cache()
            g.capture_begin(pool=self.graph_pool, capture_error_mode="thread_local")
            try:
                for _ in range(k_steps):
                    self._step_body(b)
                self._pack_status(b)
            finally:
                g.capture_end()
        self.burst_graphs[key] = g
        return g

    def _pack_status(self, b: int) -> None:
        self._status_dev[0, :b] = self.dec_done[:b].to(torch.int32)
        self._status_dev[1, :b] = self.dec_eos_end[:b]

    @torch.inference_mode()
    def warmup_and_capture(self, burst_sizes: Sequence[int] = (), *, lazy_drain: bool = False) -> None:
        """Capture the step graph of every bucket, or only of the largest one with `lazy_drain`.

        Also captures the largest bucket's burst graph for each of `burst_sizes`, while the card still has free memory.
        """
        with torch.cuda.device(self.device):
            # Largest bucket first, so the shared pool grows once
            to_capture = [self.buckets[-1]] if lazy_drain else list(reversed(self.buckets))
            for idx_b, b in enumerate(to_capture):
                self._capture_bucket(b, warm_iters=2 if idx_b == 0 else 1)
            for k_steps in burst_sizes:
                if k_steps > 1:
                    self._capture_burst(self.max_bucket, k_steps)

    def _set_dry_decode_inputs(self, lo: int, hi: int) -> None:
        """Make rows [lo, hi) padding: finished rows of the scratch slot."""
        self.dec_tokens[lo:hi, :N_CODEBOOKS].fill_(AUDIO_PAD)
        self.dec_tokens[lo:hi, N_CODEBOOKS].fill_(TEXT_PAD)
        self.dec_pos[lo:hi].zero_()
        self.dec_slots[lo:hi].fill_(self.scratch_slot)
        self.dec_seqused[lo:hi].fill_(1)
        self.dec_pages[lo:hi].fill_(self.scratch_page)
        self.dec_done[lo:hi].fill_(1)
        self.dec_gen_step[lo:hi].fill_(1)
        self.dec_eos_end[lo:hi].fill_(-1)

    # -------------------------------------------------------------------------------- Narrator prefixes
    def assert_no_active_slots(self) -> None:
        """Raise `RuntimeError` if any non-scratch slot or decode row is still active."""
        lm = self.lm
        busy = [
            s for s in range(len(lm.length)) if s != self.scratch_slot and (lm.length[s] > 0 or lm.pages[s])
        ]
        if self.row_slots or busy:
            raise RuntimeError(
                f"Cannot clear the narrator prefix while slots are active (rows={self.row_slots}, slots={busy})"
            )

    def clear_prefix_cache(self) -> None:
        """Drop every narrator prefix and return its shared full KV pages to the pool.

        Raises `RuntimeError`, changing nothing, while any slot is in use: live slots map the shared pages.
        """
        self.assert_no_active_slots()
        for snap in reversed(self.prefixes):
            self.shared_pages.difference_update(snap.full_pages)
            self.lm.free_pages.extend(reversed(snap.full_pages))
        self.prefixes = []

    @torch.inference_mode()
    def build_prefix_cache(
        self,
        prefix_tokens: torch.Tensor,
        override: torch.Tensor | None = None,
        override_rows: torch.Tensor | None = None,
    ) -> GpuPrefixSnapshot:
        """Prefill a narrator prefix once in slot 0 and keep its state on the GPU, next to any existing prefix.

        If the build fails, slot 0 and its KV pages are released.
        """
        from zonos3.lm import PrefillItem

        lm = self.lm
        seg = self.seg
        self.assert_no_active_slots()
        try:
            lm.prefill(
                [PrefillItem(slot=0, tokens=prefix_tokens, override=override, override_rows=override_rows, want=False)]
            )
            plen = lm.length[0]
            n_full = plen // PAGE
            has_tail = (plen % PAGE) != 0
            pages = lm.pages[0]
            snap = GpuPrefixSnapshot(
                length=plen,
                full_pages=pages[:n_full],
                has_tail=has_tail,
                gdn_state=seg.gdn_state[:, 0].clone(),
                gdn_ring=seg.gdn_ring[:, 0].clone(),
                tail_k=seg.pool_k[:, pages[n_full]].clone() if has_tail else None,
                tail_v=seg.pool_v[:, pages[n_full]].clone() if has_tail else None,
            )
            self.shared_pages.update(snap.full_pages)
            self.prefixes.append(snap)
        finally:
            self.release_slot(0)  # keeps the pages that are shared by now
        return snap

    @torch.inference_mode()
    def restore_prefix_batch(self, slots: Sequence[int], snap: GpuPrefixSnapshot) -> None:
        """Copy narrator prefix `snap` into the empty `slots` on the device; full KV pages are shared, not copied."""
        lm = self.lm
        seg = self.seg
        n_full = len(snap.full_pages)
        slot_idx = torch.tensor(slots, dtype=torch.long, device=self.device)
        seg.gdn_state[:, slot_idx] = snap.gdn_state[:, None]
        seg.gdn_ring[:, slot_idx] = snap.gdn_ring[:, None]

        tail_pages = []
        n_pages = n_full + (1 if snap.has_tail else 0)
        pt_rows = torch.empty((len(slots), n_pages), dtype=torch.int32)
        pt_rows[:, :n_full] = torch.tensor(snap.full_pages, dtype=torch.int32)
        for i_s, s in enumerate(slots):
            assert lm.length[s] == 0 and not lm.pages[s], f"slot {s} not empty"
            pages = list(snap.full_pages)
            if snap.has_tail:
                tp = lm.free_pages.pop()
                pages.append(tp)
                tail_pages.append(tp)
                pt_rows[i_s, n_full] = tp
            lm.pages[s] = pages
            lm.length[s] = snap.length
        slot_idx_cpu = torch.tensor(slots, dtype=torch.long)
        lm.page_table_host[slot_idx_cpu, :n_pages] = pt_rows
        seg.page_table[slot_idx, :n_pages] = pt_rows.to(self.device, non_blocking=True)

        if snap.has_tail:
            tp_idx = torch.tensor(tail_pages, dtype=torch.long, device=self.device)
            seg.pool_k[:, tp_idx] = snap.tail_k[:, None]
            seg.pool_v[:, tp_idx] = snap.tail_v[:, None]

    def release_slot(self, slot: int) -> None:
        """Release `slot`, returning only its non-shared KV pages to the pool."""
        lm = self.lm
        lm.pages[slot] = [p for p in lm.pages[slot] if p not in self.shared_pages]
        lm.release(slot)

    # -------------------------------------------------------------------------------- Admission & Prefill
    @torch.inference_mode()
    def prefill_and_sample_first(
        self,
        slots: Sequence[int],
        suffix_tokens: Sequence[torch.Tensor],
        seeds: Sequence[int],
        max_frames: Sequence[int],
        prefixes: Sequence[GpuPrefixSnapshot],
    ) -> torch.Tensor:
        """Restore each slot's prefix, prefill the suffixes in packed passes, and sample frame 0 on the GPU.

        Returns the sampled codes `[M, 10]` (i64, on the GPU).
        """
        from zonos3.lm import PrefillItem

        m = len(slots)
        for snap in {id(p): p for p in prefixes}.values():
            self.restore_prefix_batch([s for s, p in zip(slots, prefixes) if p is snap], snap)

        lm = self.lm
        # Passes of at most max_prefill_rows rows, collecting the final hidden vector of every slot
        h_all = torch.empty((m, self.cfg.dim), dtype=torch.bfloat16, device=self.device)
        idx = 0
        while idx < m:
            chunk_items = []
            chunk_indices = []
            rows_used = 0
            while idx < m:
                t = int(suffix_tokens[idx].shape[0])
                if chunk_items and rows_used + t > lm.max_prefill_rows:
                    break
                chunk_items.append(PrefillItem(slot=slots[idx], tokens=suffix_tokens[idx], want=True))
                chunk_indices.append(idx)
                rows_used += t
                idx += 1
            hidden_rows = lm.prefill(chunk_items)
            h_all[chunk_indices] = lm.hidden[: len(hidden_rows)]

        logits = self.dec_logits[:m]
        self._audio_head(h_all, logits)
        i32 = dict(dtype=torch.int32, device=self.device)
        slots_t = torch.tensor(slots, **i32)
        frame0 = self._sample_rows(
            logits,
            torch.zeros(m, **i32),
            torch.tensor(max_frames, **i32),
            torch.full((m,), -1, **i32),
            torch.tensor(seeds, **i32),
            slots_t,
        )
        self.slot_codes[slots_t.to(torch.long), 0] = frame0.to(torch.int16)
        return frame0

    # -------------------------------------------------------------------------------- Row Packing & Burst Decode
    def pick_bucket(self, live_count: int) -> int:
        return self.buckets[bisect.bisect_left(self.buckets, live_count)]

    @torch.inference_mode()
    def repack_rows(
        self,
        keep_rows: list[int],
        new_slots: Sequence[int] = (),
        new_frame0: torch.Tensor | None = None,
        new_seeds: Sequence[int] = (),
        new_max_frames: Sequence[int] = (),
    ) -> None:
        """Keep the live rows `keep_rows`, drop the others and add newly admitted slots, all on the GPU.

        If the new slots exactly replace the dropped rows, only those rows are written.
        """
        live = len(keep_rows) + len(new_slots)
        if live == 0:
            self.row_slots = []
            self.cur_bucket = 0
            return
        if live == len(self.row_slots):
            kept = set(keep_rows)
            new_rows = [r for r in range(live) if r not in kept]
            for r, s in zip(new_rows, new_slots):
                self.row_slots[r] = s
        else:
            n_keep = len(keep_rows)
            new_rows = list(range(n_keep, live))
            if keep_rows != list(range(n_keep)):
                src = torch.tensor(keep_rows, dtype=torch.long, device=self.device)
                for t in (
                    self.dec_tokens, self.dec_pos, self.dec_seqused, self.dec_gen_step,
                    self.dec_max_frames, self.dec_eos_end, self.dec_done, self.dec_seed,
                ):
                    t[:n_keep] = t[src]
            self.row_slots = [self.row_slots[r] for r in keep_rows] + list(new_slots)
            self.cur_bucket = self.pick_bucket(live)
            self._set_dry_decode_inputs(live, self.cur_bucket)

        if new_rows:
            i32 = dict(dtype=torch.int32, device=self.device)
            rows = torch.tensor(new_rows, dtype=torch.long, device=self.device)
            prompt_len = torch.tensor([self.lm.length[s] for s in new_slots], **i32)
            self.dec_tokens[rows, :N_CODEBOOKS] = new_frame0
            self.dec_tokens[rows, N_CODEBOOKS] = TEXT_PAD
            self.dec_pos[rows] = prompt_len
            self.dec_seqused[rows] = prompt_len + 1
            self.dec_gen_step[rows] = 1
            self.dec_max_frames[rows] = torch.tensor(new_max_frames, **i32)
            self.dec_eos_end[rows] = -1
            self.dec_done[rows] = 0
            self.dec_seed[rows] = torch.tensor(new_seeds, **i32)

        self._slots_host[:live] = torch.tensor(self.row_slots, dtype=torch.int32)
        self.dec_slots[:live].copy_(self._slots_host[:live], non_blocking=True)
        self._upload_row_pages()

    def _upload_row_pages(self) -> None:
        live = len(self.row_slots)
        self._pages_host[:live] = self.lm.page_table_host[torch.tensor(self.row_slots, dtype=torch.long)]
        self.dec_pages[:live].copy_(self._pages_host[:live], non_blocking=True)

    @torch.inference_mode()
    def reserve_for_burst(self, k_steps: int) -> None:
        """Reserve KV pages for the next `k_steps` steps of every active row, uploading the page tables once.

        All or nothing: `OutOfPages` leaves the page tables untouched, so the caller can evict rows and retry.
        """
        from zonos3.lm import OutOfPages

        lm = self.lm
        grow = {s: -(-(lm.length[s] + k_steps) // PAGE) - len(lm.pages[s]) for s in self.row_slots}
        changed_slots = [s for s, add in grow.items() if add > 0]
        need = sum(grow[s] for s in changed_slots)
        if need > len(lm.free_pages):
            raise OutOfPages(f"need {need} pages, only {len(lm.free_pages)} free")
        for s in changed_slots:
            for _ in range(grow[s]):
                p = lm.free_pages.pop()
                lm.page_table_host[s, len(lm.pages[s])] = p
                lm.pages[s].append(p)
        if changed_slots:
            idx_cpu = torch.tensor(changed_slots, dtype=torch.long)
            idx_dev = idx_cpu.to(self.device, non_blocking=True)
            self.seg.page_table.index_copy_(0, idx_dev, lm.page_table_host[idx_cpu].to(self.device, non_blocking=True))
            self._upload_row_pages()

    @torch.inference_mode()
    def run_burst(self, k_steps: int) -> tuple[list[int], list[int]]:
        """Decode `k_steps` steps for every live row; returns `(done, eos_end)` lists over the rows.

        The largest bucket replays one graph for the whole burst, smaller ones replay their step graph `k_steps` times.
        """
        b = self.cur_bucket
        live = len(self.row_slots)
        self._capture_bucket(b)
        self.reserve_for_burst(k_steps)
        if b == self.max_bucket and k_steps > 1:
            self._capture_burst(b, k_steps).replay()
        else:
            for _ in range(k_steps):
                self.step_graphs[b].replay()
            self._pack_status(live)

        self._status_host[:, :live].copy_(self._status_dev[:, :live], non_blocking=True)
        torch.cuda.current_stream(self.device).synchronize()
        done_l, eos_l = self._status_host[:, :live].tolist()

        # Keep host lm.length in sync for active slots
        for s, is_done in zip(self.row_slots, done_l):
            if not is_done:
                self.lm.length[s] += k_steps
        return done_l, eos_l

    @torch.inference_mode()
    def extract_codes_gpu(self, slot: int, eos_end: int) -> torch.Tensor:
        """Un-shear a finished slot's codes -> `(10, eos_end)` int64 tensor on the GPU."""
        return unshear_gpu_codes(self.slot_codes, slot, eos_end)
