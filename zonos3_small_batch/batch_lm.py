"""High-throughput offline batch LM wrapper around Zyphra/ZONOS3-Small (`zonos3.lm.LM`).

Key optimizations over upstream `zonos3/lm.py` + `zonos3/engine.py`:
  1. Single-narrator GPU-HBM prefix cache (~60 MiB) with read-only shared full KV pages (eliminates PCIe H2D restore).
  2. Audio-head Tensor Core fix (`torch.mm` for M > 16 instead of looped `skinny_gemm` GEMV on N = 40980).
  3. Sparse AUDIO-only CUDA graph ladder `(1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256)` with a scratch padding slot.
  4. Fused full-step CUDA graphs:
       LM trunk -> Audio Head GEMM -> prep_step_controls -> sample -> recent_push -> advance_step
     allowing K back-to-back GPU decode steps (`run_burst`) with ZERO host syncs and ZERO per-step H2D/D2H copies.
  5. GPU-resident `slot_codes[S+1, max_rows, 10]` buffer so finished clips un-shear on GPU straight to the vocoder.
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch

from .batch_sampler import AUDIO_PAD, EOA, N_CODEBOOKS, TEXT_PAD, advance_step, prep_step_controls, unshear_gpu_codes

PAGE = 128
AUDIO = "audio"


def default_bucket_ladder(max_batch: int) -> tuple[int, ...]:
    """Fine CUDA-graph bucket ladder up to `max_batch` (shared pool; minimal padded rows in drain)."""
    base = (8, 16, 24, 32, 48, 64, 80, 96, 128, 192, 256, 384, 512, 640, 768)
    ladder = [b for b in base if b < max_batch]
    ladder.append(max_batch)
    return tuple(ladder)


@dataclass
class GpuPrefixSnapshot:
    """Single-narrator prefix state kept resident on GPU HBM for instant D2D restore."""

    length: int
    full_pages: list[int]          # read-only shared physical KV pages for [0, n_full * 128)
    has_tail: bool                 # True if length % 128 != 0
    gdn_state: torch.Tensor        # [n_gdn, HV, HD, HD] fp32 on GPU
    gdn_ring: torch.Tensor         # [n_gdn, 4, conv_dim] bf16 on GPU
    tail_k: torch.Tensor | None    # [n_attn, 128, KVH, HD] bf16 on GPU
    tail_v: torch.Tensor | None    # [n_attn, 128, KVH, HD] bf16 on GPU


class OfflineBatchLM:
    """Single-GPU offline batch LM for ZONOS3-Small (nvfp4 or q8)."""

    def __init__(
        self,
        lm,
        *,
        max_batch: int,
        max_frames_cap: int = 1200,
        buckets: Sequence[int] | None = None,
        use_cute_glue: bool = True,
        moe_mode: str = "auto",
        head_gemm_mode: str = "cublas",
        gdn_dtype: str = "fp32",
    ):
        assert len(lm.segments) == 1, "OfflineBatchLM currently targets single-GPU nvfp4/q8 replicas"
        self.lm = lm
        self.seg = lm.first
        self.cfg = lm.cfg
        self.device = self.seg.device
        self.max_batch = max_batch
        self.max_frames_cap = max_frames_cap
        self.use_cute_glue = use_cute_glue
        self.moe_mode = moe_mode
        self.head_gemm_mode = head_gemm_mode  # "cublas" (torch.mm for M>16) or "upstream" (linear)
        self.gdn_dtype = gdn_dtype

        # Optional fp16 / bf16 GDN state compression (halves GDN VRAM & GDN HBM traffic!)
        if gdn_dtype in ("fp16", "bf16"):
            dt = torch.float16 if gdn_dtype == "fp16" else torch.bfloat16
            if self.seg.gdn_state.dtype != dt:
                shape = self.seg.gdn_state.shape
                self.seg.gdn_state = torch.empty(0, dtype=dt, device=self.device)
                torch.cuda.empty_cache()
                self.seg.gdn_state = torch.zeros(shape, dtype=dt, device=self.device)
            from zonos3.kernels import gdn as gdn_mod
            from .gdn_fast import gdn_step_any

            gdn_mod.gdn_step = gdn_step_any

        # Last slot & last KV page are dedicated scratch padding targets for sparse graph buckets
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

        # Optionally patch MoE dispatch mode on the segment
        self._install_moe_hook()

        # Static device buffers for CUDA-graphed fused decode+sample+advance
        B = self.max_bucket
        dev = self.device
        self.dec_tokens = torch.full((B, N_CODEBOOKS + 1), AUDIO_PAD, dtype=torch.int64, device=dev)
        self.dec_tokens[:, N_CODEBOOKS] = TEXT_PAD
        self.dec_pos = torch.zeros(B, dtype=torch.int32, device=dev)
        self.dec_slots = torch.full((B,), self.scratch_slot, dtype=torch.int32, device=dev)
        self.dec_seqused = torch.ones(B, dtype=torch.int32, device=dev)
        self.dec_pages = torch.full((B, self.max_pages), self.scratch_page, dtype=torch.int32, device=dev)

        self.dec_active = torch.zeros(B, dtype=torch.uint8, device=dev)
        self.dec_gen_step = torch.zeros(B, dtype=torch.int32, device=dev)
        self.dec_max_frames = torch.full((B,), max_frames_cap, dtype=torch.int32, device=dev)
        self.dec_eos_end = torch.full((B,), -1, dtype=torch.int32, device=dev)
        self.dec_done = torch.ones(B, dtype=torch.uint8, device=dev)
        self.dec_seed = torch.zeros(B, dtype=torch.int32, device=dev)

        # Sampling params per row
        self.dec_temp = torch.full((B,), 0.75, dtype=torch.float32, device=dev)
        self.dec_topk = torch.full((B,), 80, dtype=torch.int32, device=dev)
        self.dec_topp = torch.full((B,), 0.69, dtype=torch.float32, device=dev)
        self.dec_penalty = torch.full((B,), 2.4, dtype=torch.float32, device=dev)
        self.dec_mask_id = torch.full((B,), -1, dtype=torch.int32, device=dev)

        # Sample scratch
        self.dec_u = torch.zeros((B, N_CODEBOOKS), dtype=torch.float32, device=dev)
        self.dec_allow_eoa = torch.zeros((B, N_CODEBOOKS), dtype=torch.uint8, device=dev)
        self.dec_force = torch.full((B, N_CODEBOOKS), -1, dtype=torch.int64, device=dev)
        self.dec_logits = torch.zeros((B, N_CODEBOOKS * self.cfg.audio_vocab), dtype=torch.bfloat16, device=dev)
        self.dec_sampled = torch.zeros((B, N_CODEBOOKS), dtype=torch.int64, device=dev)
        self.dummy_mask_bits = torch.zeros((1, 1), dtype=torch.int32, device=dev)

        # GPU-resident generated code buffer: [S+1, max_frames_cap + 16, 10] int16 (~6 MiB at B=256!)
        self.slot_codes = torch.zeros((max_batch + 1, max_frames_cap + 16, N_CODEBOOKS), dtype=torch.int16, device=dev)

        # Pinned host readback buffer for tiny burst status: [3, B] int32 (done, eos_end, gen_step)
        self._status_dev = torch.zeros((3, B), dtype=torch.int32, device=dev)
        self._status_host = torch.zeros((3, B), dtype=torch.int32, pin_memory=True)

        # Pinned staging buffers for row-table updates
        self._pages_host = torch.full((B, self.max_pages), self.scratch_page, dtype=torch.int32, pin_memory=True)
        self._slots_host = torch.full((B,), self.scratch_slot, dtype=torch.int32, pin_memory=True)

        # Captured full-step and multi-step burst CUDA graphs keyed by bucket B / (B, K)
        self.step_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.burst_graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self.graph_pool = None
        self.prefix: GpuPrefixSnapshot | None = None

        # Current row layout: list of active slot IDs occupying rows 0..live-1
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
        use_cute_glue: bool = True,
        moe_mode: str = "auto",
        head_gemm_mode: str = "cublas",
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
                if use_sm120:
                    with safetensors.open(artifact_p / "lm_experts_nvfp4.safetensors") as experts:
                        for l in range(seg.first, seg.last):
                            if cfg.is_moe(l):
                                seg.layers[l].nvfp4 = prepare_sm120_nvfp4_weights(
                                    experts.read(f"l{l}.w13.packed"),
                                    experts.read(f"l{l}.w13.block_scale"),
                                    experts.read(f"l{l}.w13.global_scale"),
                                    experts.read(f"l{l}.w2.packed"),
                                    experts.read(f"l{l}.w2.block_scale"),
                                    experts.read(f"l{l}.w2.global_scale"),
                                    device=dev,
                                    interleaved_up_gate=True,
                                )
                elif nvfp4_cache_path is not None:
                    from .nvfp4_cache import load_or_build_repacked_nvfp4

                    load_or_build_repacked_nvfp4(
                        lm, artifact_p / "lm_experts_nvfp4.safetensors", Path(nvfp4_cache_path), dev
                    )
                else:
                    from zonos3.kernels.nvfp4_moe import prepare_nvfp4_moe_weights, set_next_weight_prefetch
                    from zonos3.kernels.nvfp4_moe_prefill import nvfp4_moe_prefill_workspace

                    nvfp4_moe_prefill_workspace(dev)
                    with safetensors.open(artifact_p / "lm_experts_nvfp4.safetensors") as experts:
                        for l in range(seg.first, seg.last):
                            if cfg.is_moe(l):
                                seg.layers[l].nvfp4 = prepare_nvfp4_moe_weights(
                                    experts.read(f"l{l}.w13.packed"),
                                    experts.read(f"l{l}.w13.block_scale"),
                                    experts.read(f"l{l}.w13.global_scale"),
                                    experts.read(f"l{l}.w2.packed"),
                                    experts.read(f"l{l}.w2.block_scale"),
                                    experts.read(f"l{l}.w2.global_scale"),
                                    device=dev,
                                    interleaved_up_gate=True,
                                )
                    for l in range(seg.first, seg.last - 1):
                        if cfg.is_moe(l):
                            set_next_weight_prefetch(seg.layers[l].nvfp4, seg.layers[l + 1].mixer_in)
                for l, rmap in remaps.items():
                    if seg.layers[l].nvfp4 is not None:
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
            use_cute_glue=use_cute_glue,
            moe_mode=moe_mode,
            head_gemm_mode=head_gemm_mode,
            gdn_dtype=gdn_dtype,
        )

    def _install_moe_hook(self) -> None:
        """Install NVFP4 MoE dispatch hook for SM120, pruned expert remapping, and/or explicit `moe_mode`."""
        has_remap = any(
            getattr(w, "nvfp4", None) is not None and "expert_remap" in w.nvfp4
            for w in self.seg.layers.values()
        )
        has_sm120 = any(
            getattr(w, "nvfp4", None) is not None and w.nvfp4.get("sm120")
            for w in self.seg.layers.values()
        )
        if self.moe_mode == "auto" and not has_remap and not has_sm120:
            return
        from zonos3.kernels import experts as ex_mod
        from zonos3.kernels.nvfp4_moe import MAX_TOKENS, nvfp4_moe_forward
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
                # 1-kernel fused route + remap, and zero-copy strided slice of raw[:, :latent]!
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
            if mode == "grouped" and latent_up is None:
                nvfp4_moe_grouped_prefill(x, ids, w, prepared, out=out)
            elif mode == "chunked" and latent_up is None:
                for first in range(0, n, MAX_TOKENS):
                    last = min(n, first + MAX_TOKENS)
                    nvfp4_moe_forward(x[first:last], ids[first:last], w[first:last], prepared, out=out[first:last])
            elif n >= GROUPED_PREFILL_MIN_TOKENS:
                nvfp4_moe_grouped_prefill(x, ids, w, prepared, out=out)
            elif n <= MAX_TOKENS:
                nvfp4_moe_forward(x, ids, w, prepared, latent_up_weight=latent_up, residual=residual, out=out)
            else:
                nvfp4_moe_forward(x, ids, w, prepared, out=out)
            return out

        ex_mod.nvfp4_expert_ffn = patched_nvfp4_expert_ffn

    def set_sampling(self, temperature: float, top_k: int, top_p: float, repetition_penalty: float) -> None:
        self.dec_temp.fill_(float(temperature))
        self.dec_topk.fill_(int(top_k))
        self.dec_topp.fill_(float(top_p))
        self.dec_penalty.fill_(float(repetition_penalty))

    def _audio_head(self, hidden: torch.Tensor, out: torch.Tensor) -> None:
        """Compute `out = hidden @ head_audio.T` using cuBLAS Tensor Cores for M > 16."""
        w = self.lm.head[AUDIO]
        m = hidden.shape[0]
        if self.head_gemm_mode == "cublas" and m > 16:
            torch.mm(hidden, w.mT, out=out)
        else:
            from zonos3.kernels.linear import linear

            linear(hidden, w, None, out)

    def _step_body(self, b: int) -> None:
        """Complete single decode step on rows [0, b): trunk + audio head + controls + sample + advance."""
        from zonos3.kernels.sample import recent_push, sample
        from zonos3.lm import PassMeta

        lm = self.lm
        seg = self.seg
        ws = lm.decode_ws[0]

        tokens = self.dec_tokens[:b]
        pos = self.dec_pos[:b]
        slots = self.dec_slots[:b]
        seqused = self.dec_seqused[:b]
        pages = self.dec_pages[:b]

        lm._embed(ws, tokens, b, None, lm._no_override(b))
        meta = PassMeta(decode=True, pos=pos, slots=slots, page_rows=pages, seqused_k=seqused)
        seg.run(ws, b, meta)
        lm._final(ws, None, b)

        logits = self.dec_logits[:b]
        self._audio_head(lm.hidden[:b], logits)

        prep_step_controls(
            self.dec_gen_step[:b],
            self.dec_max_frames[:b],
            self.dec_eos_end[:b],
            self.dec_seed[:b],
            self.dec_u[:b],
            self.dec_allow_eoa[:b],
            self.dec_force[:b],
            use_cute=self.use_cute_glue,
        )
        sampled = self.dec_sampled[:b]
        sample(
            logits.view(b, N_CODEBOOKS, self.cfg.audio_vocab),
            self.dec_u[:b],
            self.dec_temp[:b],
            self.dec_topk[:b],
            self.dec_topp[:b],
            self.dec_penalty[:b],
            lm.heads.recent,
            self.dec_allow_eoa[:b],
            self.dec_force[:b],
            self.dummy_mask_bits,
            self.dec_mask_id[:b],
            sampled,
            recent_slots=slots,
        )
        recent_push(lm.heads.recent, slots, sampled)
        advance_step(
            sampled,
            slots,
            self.dec_active[:b],
            self.dec_gen_step[:b],
            self.dec_eos_end[:b],
            self.dec_done[:b],
            pos,
            seqused,
            tokens,
            self.slot_codes,
            use_cute=self.use_cute_glue,
        )

    @torch.inference_mode()
    def _capture_bucket(self, b: int, *, warm_iters: int = 1) -> None:
        if b in self.step_graphs:
            return
        if self.graph_pool is None:
            self.graph_pool = torch.cuda.graph_pool_handle()
            self._cap_stream = torch.cuda.Stream(self.device)
        # Save live state if capturing lazily mid-run? Lazy capture only touches dry inputs
        # on scratch_slot/scratch_page, so save/restore only dec_* metadata tensors!
        saved = (
            self.dec_tokens[:b].clone(),
            self.dec_pos[:b].clone(),
            self.dec_slots[:b].clone(),
            self.dec_seqused[:b].clone(),
            self.dec_pages[:b].clone(),
            self.dec_active[:b].clone(),
            self.dec_done[:b].clone(),
            self.dec_gen_step[:b].clone(),
            self.dec_eos_end[:b].clone(),
        )
        self._set_dry_decode_inputs(b)
        torch.cuda.synchronize(self.device)
        with torch.cuda.stream(self._cap_stream):
            for _ in range(warm_iters):
                self._step_body(b)
        torch.cuda.synchronize(self.device)
        self._set_dry_decode_inputs(b)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(self._cap_stream):
            g.capture_begin(pool=self.graph_pool, capture_error_mode="thread_local")
            try:
                self._step_body(b)
            finally:
                g.capture_end()
        torch.cuda.synchronize(self.device)
        self.step_graphs[b] = g
        (
            self.dec_tokens[:b],
            self.dec_pos[:b],
            self.dec_slots[:b],
            self.dec_seqused[:b],
            self.dec_pages[:b],
            self.dec_active[:b],
            self.dec_done[:b],
            self.dec_gen_step[:b],
            self.dec_eos_end[:b],
        ) = saved
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def _capture_burst(self, b: int, k_steps: int) -> torch.cuda.CUDAGraph:
        """Capture `k_steps` consecutive decode steps + status packing as ONE single CUDA graph."""
        key = (b, k_steps)
        if key in self.burst_graphs:
            return self.burst_graphs[key]
        if b not in self.step_graphs:
            self._capture_bucket(b, warm_iters=1)
        saved = (
            self.dec_tokens[:b].clone(),
            self.dec_pos[:b].clone(),
            self.dec_slots[:b].clone(),
            self.dec_seqused[:b].clone(),
            self.dec_pages[:b].clone(),
            self.dec_active[:b].clone(),
            self.dec_done[:b].clone(),
            self.dec_gen_step[:b].clone(),
            self.dec_eos_end[:b].clone(),
        )
        self._set_dry_decode_inputs(b)
        torch.cuda.synchronize(self.device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(self._cap_stream):
            g.capture_begin(pool=self.graph_pool, capture_error_mode="thread_local")
            try:
                for _ in range(k_steps):
                    self._step_body(b)
                self._status_dev[0, :b] = self.dec_done[:b].to(torch.int32)
                self._status_dev[1, :b] = self.dec_eos_end[:b]
                self._status_dev[2, :b] = self.dec_gen_step[:b]
            finally:
                g.capture_end()
        torch.cuda.synchronize(self.device)
        self.burst_graphs[key] = g
        (
            self.dec_tokens[:b],
            self.dec_pos[:b],
            self.dec_slots[:b],
            self.dec_seqused[:b],
            self.dec_pages[:b],
            self.dec_active[:b],
            self.dec_done[:b],
            self.dec_gen_step[:b],
            self.dec_eos_end[:b],
        ) = saved
        torch.cuda.synchronize(self.device)
        return g

    @torch.inference_mode()
    def warmup_and_capture(self, *, lazy_drain: bool = False, warm_prefill: bool = False) -> None:
        """Capture fused full-step CUDA graphs (all compact buckets upfront by default; ~0.17s for tails).

        `warm_prefill` defaults to False because `build_prefix_cache()` already warms the grouped prefill
        path on the real narrator prefix (~130 rows), avoiding ~2s warm / ~15s cold redundant compilation.
        """
        from zonos3.lm import PrefillItem

        lm = self.lm
        cfg = self.cfg
        with torch.cuda.device(self.device):
            if warm_prefill:
                for n in (40,):
                    rows = torch.full((n, N_CODEBOOKS + 1), AUDIO_PAD, dtype=torch.long)
                    rows[:, N_CODEBOOKS] = TEXT_PAD
                    ov = torch.zeros(1, cfg.dim, dtype=torch.bfloat16, device=self.device)
                    lm.prefill([PrefillItem(0, rows, ov, torch.tensor([1]), want=True)])
                    self.release_slot(0)

            # Capture largest bucket first (shared pool grows once)
            to_capture = [self.buckets[-1]] if lazy_drain else list(reversed(self.buckets))
            for idx_b, b in enumerate(to_capture):
                self._capture_bucket(b, warm_iters=2 if idx_b == 0 else 1)

            # Reset scratch/dry state cleanly
            self.seg.gdn_state.zero_()
            self.seg.gdn_ring.zero_()
            lm.heads.recent.fill_(-1)
            self.slot_codes.zero_()
            torch.cuda.synchronize(self.device)

    def _set_dry_decode_inputs(self, b: int) -> None:
        self.dec_tokens[:b, :N_CODEBOOKS].fill_(AUDIO_PAD)
        self.dec_tokens[:b, N_CODEBOOKS].fill_(TEXT_PAD)
        self.dec_pos[:b].zero_()
        self.dec_slots[:b].fill_(self.scratch_slot)
        self.dec_seqused[:b].fill_(1)
        self.dec_pages[:b].fill_(self.scratch_page)
        self.dec_active[:b].zero_()
        self.dec_done[:b].fill_(1)
        self.dec_gen_step[:b].fill_(1)
        self.dec_eos_end[:b].fill_(-1)

    # -------------------------------------------------------------------------------- GPU-HBM Prefix Cache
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
        """Drop the narrator prefix and return its shared full KV pages to the pool (no-op without a prefix).

        Raises `RuntimeError`, changing nothing, while any slot is in use: live slots map the shared pages.
        """
        self.assert_no_active_slots()
        if self.prefix is None:
            return
        lm = self.lm
        for p in reversed(self.prefix.full_pages):
            if p != self.scratch_page and p in self.shared_pages:
                self.shared_pages.remove(p)
                lm.free_pages.append(p)
        self.prefix = None

    @torch.inference_mode()
    def build_prefix_cache(
        self,
        prefix_tokens: torch.Tensor,
        override: torch.Tensor | None = None,
        override_rows: torch.Tensor | None = None,
    ) -> GpuPrefixSnapshot:
        """Prefill the shared narrator prefix once in slot 0 and pin its state in GPU HBM.

        Replaces any existing prefix. If the build fails, slot 0 and its KV pages are released.
        """
        from zonos3.lm import PrefillItem

        lm = self.lm
        seg = self.seg
        self.clear_prefix_cache()
        try:
            lm.prefill(
                [PrefillItem(slot=0, tokens=prefix_tokens, override=override, override_rows=override_rows, want=False)]
            )
            plen = lm.length[0]
            n_full = plen // PAGE
            has_tail = (plen % PAGE) != 0
            slot_pages = list(lm.pages[0])
            snap = GpuPrefixSnapshot(
                length=plen,
                full_pages=slot_pages[:n_full],
                has_tail=has_tail,
                gdn_state=seg.gdn_state[:, 0].clone(),
                gdn_ring=seg.gdn_ring[:, 0].clone(),
                tail_k=seg.pool_k[:, slot_pages[n_full]].clone() if has_tail else None,
                tail_v=seg.pool_v[:, slot_pages[n_full]].clone() if has_tail else None,
            )
        except BaseException:
            self.release_slot(0)  # nothing is shared yet, so every page goes back to the pool
            raise
        self.shared_pages.update(snap.full_pages)
        if has_tail:
            # Return the temporary tail page to free_pages
            lm.free_pages.append(slot_pages[n_full])
        # Clear slot 0 bookkeeping without freeing the shared full_pages
        lm.pages[0] = []
        lm.page_table_host[0].zero_()
        lm.length[0] = 0
        seg.page_table[0].zero_()
        seg.gdn_state[:, 0].zero_()
        seg.gdn_ring[:, 0].zero_()
        lm.heads.reset_slot(0)
        self.prefix = snap
        return snap

    @torch.inference_mode()
    def restore_prefix_batch(self, slots: Sequence[int]) -> None:
        """Batch-restore the GPU-HBM narrator prefix into `slots` (zero PCIe traffic, shared full KV pages)."""
        snap = self.prefix
        if snap is None or not slots:
            return
        lm = self.lm
        seg = self.seg
        n_full = len(snap.full_pages)
        slot_idx = torch.tensor(slots, dtype=torch.long, device=self.device)
        seg.gdn_state[:, slot_idx] = snap.gdn_state[:, None]
        seg.gdn_ring[:, slot_idx] = snap.gdn_ring[:, None]

        tail_pages = []
        n_pages = n_full + (1 if snap.has_tail else 0)
        pt_rows = torch.empty((len(slots), n_pages), dtype=torch.int32)
        if n_full > 0:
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

        if snap.has_tail and tail_pages:
            tp_idx = torch.tensor(tail_pages, dtype=torch.long, device=self.device)
            seg.pool_k[:, tp_idx] = snap.tail_k[:, None]
            seg.pool_v[:, tp_idx] = snap.tail_v[:, None]

    def release_slot(self, slot: int) -> None:
        """Release slot and return only its non-shared KV pages."""
        lm = self.lm
        seg = self.seg
        for p in reversed(lm.pages[slot]):
            if p not in self.shared_pages:
                lm.free_pages.append(p)
        lm.pages[slot] = []
        lm.page_table_host[slot].zero_()
        lm.length[slot] = 0
        seg.page_table[slot].zero_()
        seg.gdn_state[:, slot].zero_()
        seg.gdn_ring[:, slot].zero_()
        lm.heads.reset_slot(slot)

    # -------------------------------------------------------------------------------- Admission & Prefill
    @torch.inference_mode()
    def prefill_and_sample_first(
        self,
        slots: Sequence[int],
        suffix_tokens: Sequence[torch.Tensor],
        seeds: Sequence[int],
        max_frames: Sequence[int],
    ) -> tuple[torch.Tensor, list[int]]:
        """Restore prefix, run wide packed prefill for `slots`, and sample frame 0 on GPU.

        Returns `(sampled_frame0 [M, 10] i64 on GPU, prompt_lengths [M])`.
        """
        from zonos3.kernels.sample import recent_push, sample
        from zonos3.lm import PrefillItem

        m = len(slots)
        assert m > 0
        self.restore_prefix_batch(slots)

        lm = self.lm
        # Pack into chunks <= max_prefill_rows, collecting final hidden vectors for all M slots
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

        prompt_lens = [lm.length[s] for s in slots]

        # Sample frame 0 (j = 0) on GPU for all M admitted slots
        logits = torch.empty((m, N_CODEBOOKS * self.cfg.audio_vocab), dtype=torch.bfloat16, device=self.device)
        self._audio_head(h_all, logits)

        gen0 = torch.zeros(m, dtype=torch.int32, device=self.device)
        mf = torch.tensor(max_frames, dtype=torch.int32, device=self.device)
        eos = torch.full((m,), -1, dtype=torch.int32, device=self.device)
        sd = torch.tensor(seeds, dtype=torch.int32, device=self.device)
        sl = torch.tensor(slots, dtype=torch.int32, device=self.device)

        u0 = torch.empty((m, N_CODEBOOKS), dtype=torch.float32, device=self.device)
        allow0 = torch.empty((m, N_CODEBOOKS), dtype=torch.uint8, device=self.device)
        force0 = torch.empty((m, N_CODEBOOKS), dtype=torch.int64, device=self.device)
        prep_step_controls(gen0, mf, eos, sd, u0, allow0, force0, use_cute=self.use_cute_glue)

        out0 = torch.empty((m, N_CODEBOOKS), dtype=torch.int64, device=self.device)
        sample(
            logits.view(m, N_CODEBOOKS, self.cfg.audio_vocab),
            u0,
            self.dec_temp[:m],
            self.dec_topk[:m],
            self.dec_topp[:m],
            self.dec_penalty[:m],
            lm.heads.recent,
            allow0,
            force0,
            self.dummy_mask_bits,
            self.dec_mask_id[:m],
            out0,
            recent_slots=sl,
        )
        recent_push(lm.heads.recent, sl, out0)
        # Store frame 0 into slot_codes[slot, 0, :] on GPU
        self.slot_codes[sl.to(torch.long), 0] = out0.to(torch.int16)
        return out0, prompt_lens

    # -------------------------------------------------------------------------------- Row Packing & Burst Decode
    def pick_bucket(self, live_count: int) -> int:
        i = bisect.bisect_left(self.buckets, live_count)
        return self.buckets[min(i, len(self.buckets) - 1)]

    @torch.inference_mode()
    def repack_rows(
        self,
        surviving_old_rows: list[int],
        surviving_slots: list[int],
        new_slots: list[int],
        new_frame0: torch.Tensor | None,
        new_prompt_lens: list[int],
        new_seeds: list[int],
        new_max_frames: list[int],
    ) -> int:
        """Compact surviving live rows and append newly admitted rows entirely on GPU.

        When `new_slots` exactly replaces finished holes inside the same bucket, writes
        new slots in-place with ZERO clones/shifts of surviving rows!
        Returns the selected bucket size `B`.
        """
        n_surv = len(surviving_slots)
        n_new = len(new_slots)
        live = n_surv + n_new
        b = self.pick_bucket(live) if live > 0 else 0
        if live == 0:
            self.row_slots = []
            self.cur_bucket = 0
            return 0

        # Fast path: in-place refill of finished holes in the same bucket (zero shifts of surviving rows!)
        old_live = len(self.row_slots)
        if (
            n_new > 0
            and n_surv > 0
            and live == old_live
            and b == self.cur_bucket
            and surviving_old_rows != list(range(n_surv))
        ):
            surv_set = set(surviving_old_rows)
            holes = [r for r in range(old_live) if r not in surv_set]
            if len(holes) == n_new:
                assert new_frame0 is not None
                new_row_slots = list(self.row_slots)
                for h_idx, s in zip(holes, new_slots):
                    new_row_slots[h_idx] = s
                self.row_slots = new_row_slots
                h_t = torch.tensor(holes, dtype=torch.long, device=self.device)
                self.dec_tokens[h_t, :N_CODEBOOKS] = new_frame0
                self.dec_tokens[h_t, N_CODEBOOKS] = TEXT_PAD
                pl = torch.tensor(new_prompt_lens, dtype=torch.int32, device=self.device)
                self.dec_pos[h_t] = pl
                self.dec_seqused[h_t] = pl + 1
                self.dec_gen_step[h_t] = 1
                self.dec_max_frames[h_t] = torch.tensor(new_max_frames, dtype=torch.int32, device=self.device)
                self.dec_eos_end[h_t] = -1
                self.dec_done[h_t] = 0
                self.dec_active[h_t] = 1
                self.dec_seed[h_t] = torch.tensor(new_seeds, dtype=torch.int32, device=self.device)
                self._slots_host[:live] = torch.tensor(self.row_slots, dtype=torch.int32)
                self.dec_slots[:live].copy_(self._slots_host[:live], non_blocking=True)
                self._upload_pages_for_rows(b)
                return b

        self.row_slots = list(surviving_slots) + list(new_slots)
        self.cur_bucket = b

        # 1. Compact surviving rows on GPU (clone needed only when indices shift)
        if n_surv > 0 and surviving_old_rows != list(range(n_surv)):
            src = torch.tensor(surviving_old_rows, dtype=torch.long, device=self.device)
            self.dec_tokens[:n_surv] = self.dec_tokens[src].clone()
            self.dec_pos[:n_surv] = self.dec_pos[src].clone()
            self.dec_seqused[:n_surv] = self.dec_seqused[src].clone()
            self.dec_gen_step[:n_surv] = self.dec_gen_step[src].clone()
            self.dec_max_frames[:n_surv] = self.dec_max_frames[src].clone()
            self.dec_eos_end[:n_surv] = self.dec_eos_end[src].clone()
            self.dec_done[:n_surv] = self.dec_done[src].clone()
            self.dec_seed[:n_surv] = self.dec_seed[src].clone()
            self.dec_active[:n_surv] = 1

        # 2. Populate newly admitted rows [n_surv : live]
        if n_new > 0:
            assert new_frame0 is not None
            lo, hi = n_surv, live
            self.dec_tokens[lo:hi, :N_CODEBOOKS] = new_frame0
            self.dec_tokens[lo:hi, N_CODEBOOKS] = TEXT_PAD
            pl = torch.tensor(new_prompt_lens, dtype=torch.int32, device=self.device)
            self.dec_pos[lo:hi] = pl
            self.dec_seqused[lo:hi] = pl + 1
            self.dec_gen_step[lo:hi] = 1
            self.dec_max_frames[lo:hi] = torch.tensor(new_max_frames, dtype=torch.int32, device=self.device)
            self.dec_eos_end[lo:hi] = -1
            self.dec_done[lo:hi] = 0
            self.dec_active[lo:hi] = 1
            self.dec_seed[lo:hi] = torch.tensor(new_seeds, dtype=torch.int32, device=self.device)

        # 3. Pad tail rows [live : b] with scratch slot
        if b > live:
            self.dec_tokens[live:b, :N_CODEBOOKS] = AUDIO_PAD
            self.dec_tokens[live:b, N_CODEBOOKS] = TEXT_PAD
            self.dec_pos[live:b] = 0
            self.dec_seqused[live:b] = 1
            self.dec_gen_step[live:b] = 1
            self.dec_eos_end[live:b] = -1
            self.dec_done[live:b] = 1
            self.dec_active[live:b] = 0

        # 4. Upload slot IDs and page tables for rows [0 : b]
        self._slots_host[:live] = torch.tensor(self.row_slots, dtype=torch.int32)
        if b > live:
            self._slots_host[live:b] = self.scratch_slot
        self.dec_slots[:b].copy_(self._slots_host[:b], non_blocking=True)

        self._upload_pages_for_rows(b)
        return b

    def _upload_pages_for_rows(self, b: int) -> None:
        live = len(self.row_slots)
        if live > 0:
            idx = torch.tensor(self.row_slots, dtype=torch.long)
            self._pages_host[:live] = self.lm.page_table_host[idx]
        if b > live:
            self._pages_host[live:b].fill_(self.scratch_page)
        self.dec_pages[:b].copy_(self._pages_host[:b], non_blocking=True)

    @torch.inference_mode()
    def reserve_for_burst(self, k_steps: int) -> bool:
        """Ensure every active row has KV pages reserved for the next `k_steps` steps.

        Batches all page-table uploads into a single H2D copy when any slot grows.
        """
        changed_slots: list[int] = []
        lm = self.lm
        for s in self.row_slots:
            need = (lm.length[s] + k_steps + PAGE - 1) // PAGE
            have = len(lm.pages[s])
            if need > have:
                add = need - have
                if len(lm.free_pages) < add:
                    from zonos3.lm import OutOfPages

                    raise OutOfPages(f"need {add} pages, only {len(lm.free_pages)} free")
                for _ in range(add):
                    p = lm.free_pages.pop()
                    lm.page_table_host[s, len(lm.pages[s])] = p
                    lm.pages[s].append(p)
                changed_slots.append(s)
        if changed_slots:
            idx_cpu = torch.tensor(changed_slots, dtype=torch.long)
            idx_dev = idx_cpu.to(self.device, non_blocking=True)
            self.seg.page_table.index_copy_(0, idx_dev, lm.page_table_host[idx_cpu].to(self.device, non_blocking=True))
            self._upload_pages_for_rows(self.cur_bucket)
            return True
        return False

    @torch.inference_mode()
    def run_burst(self, k_steps: int) -> tuple[list[int], list[int], list[int]]:
        """Replay a multi-step fused decode CUDA graph (`k_steps` steps + status pack in 1 launch!).

        Returns `(done_list, eos_end_list, gen_step_list)` for rows `0..live-1`.
        """
        b = self.cur_bucket
        live = len(self.row_slots)
        assert live > 0
        if b not in self.step_graphs:
            self._capture_bucket(b, warm_iters=1)

        self.reserve_for_burst(k_steps)
        # Use single-launch multi-step burst CUDA graph for the primary steady-state bucket
        if b == self.max_bucket and k_steps > 1:
            bg = self.burst_graphs.get((b, k_steps))
            if bg is None:
                bg = self._capture_burst(b, k_steps)
            bg.replay()
        else:
            g = self.step_graphs[b]
            for _ in range(k_steps):
                g.replay()
            self._status_dev[0, :live] = self.dec_done[:live].to(torch.int32)
            self._status_dev[1, :live] = self.dec_eos_end[:live]
            self._status_dev[2, :live] = self.dec_gen_step[:live]

        self._status_host[:, :live].copy_(self._status_dev[:, :live], non_blocking=True)
        torch.cuda.current_stream(self.device).synchronize()

        done_l = self._status_host[0, :live].tolist()
        eos_l = self._status_host[1, :live].tolist()
        step_l = self._status_host[2, :live].tolist()

        # Keep host lm.length in sync for active slots
        for s, is_done in zip(self.row_slots, done_l):
            if not is_done:
                self.lm.length[s] += k_steps
        return done_l, eos_l, step_l

    @torch.inference_mode()
    def extract_codes_gpu(self, slot: int, eos_end: int) -> torch.Tensor:
        """Un-shear finished slot's codes on GPU -> `(10, eos_end)` int64 GPU tensor."""
        return unshear_gpu_codes(self.slot_codes, slot, eos_end)
