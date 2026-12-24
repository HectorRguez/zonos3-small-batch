"""Blackwell SM120 (RTX 5090 32 GB) backend for zonos3-small-batch.

Replaces the 4 Hopper-only (`sm_90a`) components of `Zyphra/ZONOS3-Small`:
  1. `common.OPTIONS` / `common.compile`: targets `sm_120a` for all portable CuTe DSL kernels
     (attnres, elementwise, embed, router, sample, gdn decode / GdnStep16, attn_prep, head_gate, batch_sampler).
  2. `linear.linear`: cuBLASLt (`torch.mm` / `torch.addmm`) using native Blackwell BF16 Tensor Cores.
  3. `attention.attention`: CUDA-graph-safe Triton paged causal GQA FlashAttention (decode + end-aligned varlen prefill).
  4. `delta_rule_prefill`: Triton recurrent GDN prefill matching `GdnStep16` V-major `[HV, V, K]` state layout.
  5. `nvfp4_moe`: Zero-repack, CUDA-graph-safe Triton fused W4A16 NVFP4 MoE (branchless 4-op E2M1->BF16 bitcast
     dequantization + `tl.dot` on Blackwell Tensor Cores) operating directly on compact pruned `[K_l, ...]` tensors.
"""
from __future__ import annotations

import logging
import math
import os
from pathlib import Path

import torch

log = logging.getLogger(__name__)

HIDDEN_SIZE = 640
INTERMEDIATE_SIZE = 2560
TOP_K = 8
GROUP_SIZE = 16
PAGE_SIZE = 128
SOFTMAX_SCALE = 128.0 ** -0.5

_SM120_PATCHED = False


def is_sm120_or_non_hopper(device: torch.device | int = 0) -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major != 9


def e2m1_nibbles_to_bf16_bits_ref(codes: torch.Tensor) -> torch.Tensor:
    """Reference 4-op branchless E2M1 (uint8 0..15) -> BF16 bit pattern (uint16/int32) matching Triton kernel."""
    c = codes.to(torch.int32)
    mag = c & 7
    sign = (c & 8) << 12
    # mag=0 -> 0x0000 (0.0), mag=1 -> 0x3F00 (0.5), mag>=2 -> 0x3F00 + (mag << 6) (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    mag_bits = torch.where(mag <= 1, mag * 0x3F00, 0x3F00 + (mag << 6))
    return (sign | mag_bits).to(torch.uint16).view(torch.bfloat16)


try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except Exception as _exc:
    _HAVE_TRITON = False
    _TRITON_ERR = repr(_exc)


if _HAVE_TRITON:
    # ------------------------------------------------------------------ 1. Paged GQA Attention (decode + varlen prefill)
    @triton.jit
    def _paged_gqa_decode_kernel(
        Q_ptr, K_ptr, V_ptr, PT_ptr, SeqK_ptr, Out_ptr,
        stride_qb, stride_qh, stride_qd,
        stride_kp, stride_kt, stride_kh, stride_kd,
        stride_vp, stride_vt, stride_vh, stride_vd,
        stride_ptb, stride_ptp,
        stride_ob, stride_oh, stride_od,
        sm_scale: tl.constexpr,
        G: tl.constexpr,        # H // KVH = 8
        G_PAD: tl.constexpr,    # 16 for tl.dot
        HD: tl.constexpr,       # 128
        PAGE: tl.constexpr,     # 128
        BLOCK_N: tl.constexpr,  # 32
    ):
        b = tl.program_id(0)
        kvh = tl.program_id(1)
        seq_len = tl.load(SeqK_ptr + b)

        offs_g = tl.arange(0, G_PAD)
        offs_d = tl.arange(0, HD)
        g_mask = offs_g < G
        q_ptrs = Q_ptr + b * stride_qb + (kvh * G + offs_g[:, None]) * stride_qh + offs_d[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=g_mask[:, None], other=0.0).to(tl.bfloat16)

        m_i = tl.full((G_PAD,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((G_PAD,), dtype=tl.float32)
        acc = tl.zeros((G_PAD, HD), dtype=tl.float32)

        offs_n = tl.arange(0, BLOCK_N)
        n_blocks = (seq_len + BLOCK_N - 1) // BLOCK_N
        for blk in range(0, n_blocks):
            start_n = blk * BLOCK_N
            pos = start_n + offs_n
            n_mask = pos < seq_len
            # Within a BLOCK_N=32 block aligned to 32 inside PAGE=128, all tokens share one physical page!
            page_idx = start_n // PAGE
            page_id = tl.load(PT_ptr + b * stride_ptb + page_idx * stride_ptp)
            page_off = pos - page_idx * PAGE

            k_ptrs = K_ptr + page_id * stride_kp + page_off[:, None] * stride_kt + kvh * stride_kh + offs_d[None, :] * stride_kd
            v_ptrs = V_ptr + page_id * stride_vp + page_off[:, None] * stride_vt + kvh * stride_vh + offs_d[None, :] * stride_vd
            k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0).to(tl.bfloat16)
            v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0).to(tl.bfloat16)

            qk = tl.dot(q, tl.trans(k)) * sm_scale
            qk = tl.where(n_mask[None, :], qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_ij

        out = (acc / tl.where(l_i > 0.0, l_i, 1.0)[:, None]).to(tl.bfloat16)
        o_ptrs = Out_ptr + b * stride_ob + (kvh * G + offs_g[:, None]) * stride_oh + offs_d[None, :] * stride_od
        tl.store(o_ptrs, out, mask=g_mask[:, None])

    @triton.jit
    def _paged_gqa_prefill_kernel(
        Q_ptr, K_ptr, V_ptr, PT_ptr, SeqK_ptr, CuQ_ptr, Out_ptr,
        stride_qn, stride_qh, stride_qd,
        stride_kp, stride_kt, stride_kh, stride_kd,
        stride_vp, stride_vt, stride_vh, stride_vd,
        stride_ptb, stride_ptp,
        stride_on, stride_oh, stride_od,
        sm_scale: tl.constexpr,
        G: tl.constexpr,        # 8
        HD: tl.constexpr,       # 128
        PAGE: tl.constexpr,     # 128
        BLOCK_Q: tl.constexpr,  # 16
        BLOCK_N: tl.constexpr,  # 32
    ):
        q_blk = tl.program_id(0)
        h = tl.program_id(1)
        seq_id = tl.program_id(2)
        kvh = h // G

        q_start = tl.load(CuQ_ptr + seq_id)
        q_end = tl.load(CuQ_ptr + seq_id + 1)
        q_len = q_end - q_start
        q_off = q_blk * BLOCK_Q
        if q_off >= q_len:
            return

        seq_k = tl.load(SeqK_ptr + seq_id)
        prefix_len = seq_k - q_len

        offs_q = q_off + tl.arange(0, BLOCK_Q)
        q_mask = offs_q < q_len
        q_pos = prefix_len + offs_q  # absolute position of each query row in K/V timeline
        offs_d = tl.arange(0, HD)

        q_ptrs = Q_ptr + (q_start + offs_q[:, None]) * stride_qn + h * stride_qh + offs_d[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0).to(tl.bfloat16)

        m_i = tl.full((BLOCK_Q,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_Q, HD), dtype=tl.float32)

        max_k = tl.minimum(seq_k, prefix_len + q_off + BLOCK_Q)
        offs_n = tl.arange(0, BLOCK_N)
        n_blocks = (max_k + BLOCK_N - 1) // BLOCK_N
        for blk in range(0, n_blocks):
            start_n = blk * BLOCK_N
            pos = start_n + offs_n
            page_idx = start_n // PAGE
            page_id = tl.load(PT_ptr + seq_id * stride_ptb + page_idx * stride_ptp)
            page_off = pos - page_idx * PAGE
            n_mask = pos < seq_k

            k_ptrs = K_ptr + page_id * stride_kp + page_off[:, None] * stride_kt + kvh * stride_kh + offs_d[None, :] * stride_kd
            v_ptrs = V_ptr + page_id * stride_vp + page_off[:, None] * stride_vt + kvh * stride_vh + offs_d[None, :] * stride_vd
            k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0).to(tl.bfloat16)
            v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0).to(tl.bfloat16)

            qk = tl.dot(q, tl.trans(k)) * sm_scale
            causal_mask = (pos[None, :] <= q_pos[:, None]) & n_mask[None, :]
            qk = tl.where(causal_mask, qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_ij

        out = (acc / tl.where(l_i > 0.0, l_i, 1.0)[:, None]).to(tl.bfloat16)
        o_ptrs = Out_ptr + (q_start + offs_q[:, None]) * stride_on + h * stride_oh + offs_d[None, :] * stride_od
        tl.store(o_ptrs, out, mask=q_mask[:, None])

    # ------------------------------------------------------------------ 2. GDN Prefill (recurrent Triton, V-major [HV, V, K])
    @triton.jit
    def _gdn_prefill_recurrent_kernel(
        Q_ptr, K_ptr, V_ptr, Alpha_ptr, Beta_ptr, State_ptr, Out_ptr,
        Cu_ptr, SlotIdx_ptr,
        stride_qn, stride_qh, stride_qd,
        stride_kn, stride_kh, stride_kd,
        stride_vn, stride_vh, stride_vd,
        stride_an, stride_ah,
        stride_bn, stride_bh,
        stride_ss, stride_sh, stride_sv, stride_sk,
        stride_on, stride_oh, stride_od,
        scale: tl.constexpr,
        HD: tl.constexpr,       # 128
        BLOCK_V: tl.constexpr,  # 32 (4 blocks per V-head -> tiny register footprint, huge occupancy!)
        HAS_SLOTS: tl.constexpr,
    ):
        v_blk = tl.program_id(0)
        hv = tl.program_id(1)
        seq_id = tl.program_id(2)
        hq = hv // 2

        slot = tl.load(SlotIdx_ptr + seq_id) if HAS_SLOTS else seq_id
        t_start = tl.load(Cu_ptr + seq_id)
        t_end = tl.load(Cu_ptr + seq_id + 1)

        offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)
        offs_k = tl.arange(0, HD)

        s_ptrs = State_ptr + slot * stride_ss + hv * stride_sh + offs_v[:, None] * stride_sv + offs_k[None, :] * stride_sk
        S = tl.load(s_ptrs).to(tl.float32)  # [BLOCK_V, 128]

        for t in range(t_start, t_end):
            q = tl.load(Q_ptr + t * stride_qn + hq * stride_qh + offs_k * stride_qd).to(tl.float32)
            k = tl.load(K_ptr + t * stride_kn + hq * stride_kh + offs_k * stride_kd).to(tl.float32)
            v = tl.load(V_ptr + t * stride_vn + hv * stride_vh + offs_v * stride_vd).to(tl.float32)
            a = tl.load(Alpha_ptr + t * stride_an + hv * stride_ah).to(tl.float32)
            b = tl.load(Beta_ptr + t * stride_bn + hv * stride_bh).to(tl.float32)

            # Old-state dot with k: dk[v] = sum_k S[v, k] * k[k]
            dk = tl.sum(S * k[None, :], axis=1)
            vn = (v - a * dk) * b
            # Update S <- a * S + vn[:, None] * k[None, :]
            S = a * S + vn[:, None] * k[None, :]
            # Output o[v] = (S @ q) * scale
            o = tl.sum(S * q[None, :], axis=1) * scale
            tl.store(Out_ptr + t * stride_on + hv * stride_oh + offs_v * stride_od, o.to(tl.bfloat16))

        tl.store(s_ptrs, S.to(State_ptr.dtype.element_ty))

    # ------------------------------------------------------------------ 3. Fused W4A16 NVFP4 MoE (zero host sync, CUDA-graph safe)
    @triton.jit
    def _nvfp4_dequant_tile(packed_u8, scale_fp8):
        """Convert packed uint8 `[BLOCK_N, BLOCK_K//2]` + fp8 scale `[BLOCK_N, BLOCK_K//16]`
        into interleaved BF16 `[BLOCK_N, BLOCK_K]` using exact 4-op branchless E2M1 -> BF16 bitcast."""
        # Low nibble = even cols, high nibble = odd cols
        lo = (packed_u8 & 0xF).to(tl.int32)
        hi = ((packed_u8 >> 4) & 0xF).to(tl.int32)

        lo_mag = lo & 7
        lo_bits = ((lo & 8) << 12) | tl.where(lo_mag <= 1, lo_mag * 0x3F00, 0x3F00 + (lo_mag << 6))
        hi_mag = hi & 7
        hi_bits = ((hi & 8) << 12) | tl.where(hi_mag <= 1, hi_mag * 0x3F00, 0x3F00 + (hi_mag << 6))

        lo_bf = lo_bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)
        hi_bf = hi_bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)

        # Interleave even/odd columns: [BLOCK_N, BLOCK_K//2, 2] -> [BLOCK_N, BLOCK_K]
        # Scale each group of 16 cols (8 packed bytes) by its fp8 e4m3fn block scale
        sc = scale_fp8.to(tl.bfloat16)  # [BLOCK_N, BLOCK_K // 16]
        # Broadcast sc over 8 bytes per group: [BLOCK_N, BLOCK_K//16, 1] -> [BLOCK_N, BLOCK_K//2]
        BN: tl.constexpr = packed_u8.shape[0]
        BK_HALF: tl.constexpr = packed_u8.shape[1]
        sc_half = tl.broadcast_to(tl.reshape(sc, (BN, BK_HALF // 8, 1)), (BN, BK_HALF // 8, 8))
        sc_half = tl.reshape(sc_half, (BN, BK_HALF))
        lo_bf = lo_bf * sc_half
        hi_bf = hi_bf * sc_half
        joined = tl.join(lo_bf, hi_bf)  # [BN, BK_HALF, 2]
        return tl.reshape(joined, (BN, BK_HALF * 2))

    @triton.jit
    def _sm120_route_remap_kernel(
        Raw_ptr, Rstd_ptr, Bias_ptr, Remap_ptr,
        W_ptr, Ids_ptr,
        stride_rn, stride_rd,
        stride_wn, stride_wk,
        stride_in, stride_ik,
        LATENT: tl.constexpr,
        N_EXPERTS: tl.constexpr,   # 256
        TOP_K_C: tl.constexpr,     # 8
        HAS_REMAP: tl.constexpr,
    ):
        """Fused MoE router + optional pruned expert_remap: 1 CTA per token, zero HBM temporaries."""
        n = tl.program_id(0)
        offs = tl.arange(0, N_EXPERTS)
        scale = tl.load(Rstd_ptr + n).to(tl.float32)
        raw_e = tl.load(Raw_ptr + n * stride_rn + (LATENT + offs) * stride_rd).to(tl.float32)
        bias = tl.load(Bias_ptr + offs).to(tl.float32)
        logits = raw_e * scale
        scores = logits - bias

        # Pick top-8 descending with lowest-index tie-break (matches upstream Route)
        neg_inf = -1.0e38
        max_l = tl.full((), neg_inf, dtype=tl.float32)
        sel_l0 = max_l
        sel_l1 = max_l
        sel_l2 = max_l
        sel_l3 = max_l
        sel_l4 = max_l
        sel_l5 = max_l
        sel_l6 = max_l
        sel_l7 = max_l
        z0 = tl.full((), 0, dtype=tl.int32)
        sel_i0 = z0
        sel_i1 = z0
        sel_i2 = z0
        sel_i3 = z0
        sel_i4 = z0
        sel_i5 = z0
        sel_i6 = z0
        sel_i7 = z0

        for k in tl.static_range(0, TOP_K_C):
            idx = tl.argmax(scores, axis=0).to(tl.int32)
            is_pick = offs == idx
            l_pick = tl.sum(tl.where(is_pick, logits, 0.0), axis=0).to(tl.float32)
            scores = tl.where(is_pick, neg_inf, scores)
            max_l = tl.maximum(max_l, l_pick)
            if k == 0:
                sel_l0 = l_pick
                sel_i0 = idx
            if k == 1:
                sel_l1 = l_pick
                sel_i1 = idx
            if k == 2:
                sel_l2 = l_pick
                sel_i2 = idx
            if k == 3:
                sel_l3 = l_pick
                sel_i3 = idx
            if k == 4:
                sel_l4 = l_pick
                sel_i4 = idx
            if k == 5:
                sel_l5 = l_pick
                sel_i5 = idx
            if k == 6:
                sel_l6 = l_pick
                sel_i6 = idx
            if k == 7:
                sel_l7 = l_pick
                sel_i7 = idx

        p0 = tl.exp(sel_l0 - max_l)
        p1 = tl.exp(sel_l1 - max_l)
        p2 = tl.exp(sel_l2 - max_l)
        p3 = tl.exp(sel_l3 - max_l)
        p4 = tl.exp(sel_l4 - max_l)
        p5 = tl.exp(sel_l5 - max_l)
        p6 = tl.exp(sel_l6 - max_l)
        p7 = tl.exp(sel_l7 - max_l)
        inv_s = 1.0 / (p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7)

        for k in tl.static_range(0, TOP_K_C):
            pk = p0 * inv_s
            ik = sel_i0
            if k == 1:
                pk = p1 * inv_s
                ik = sel_i1
            if k == 2:
                pk = p2 * inv_s
                ik = sel_i2
            if k == 3:
                pk = p3 * inv_s
                ik = sel_i3
            if k == 4:
                pk = p4 * inv_s
                ik = sel_i4
            if k == 5:
                pk = p5 * inv_s
                ik = sel_i5
            if k == 6:
                pk = p6 * inv_s
                ik = sel_i6
            if k == 7:
                pk = p7 * inv_s
                ik = sel_i7
            if HAS_REMAP:
                rm = tl.load(Remap_ptr + ik)
                valid = rm >= 0
                ik = tl.where(valid, rm, 0)
                pk = tl.where(valid, pk, 0.0)
            tl.store(W_ptr + n * stride_wn + k * stride_wk, pk)
            tl.store(Ids_ptr + n * stride_in + k * stride_ik, ik.to(tl.int32))

    @triton.jit(do_not_specialize=["n_pairs"])
    def _sm120_sort_pairs_kernel(
        FlatIds_ptr, SortedIds_ptr, SortedPairs_ptr,
        n_pairs,
        N_PAD: tl.constexpr,       # power of 2 >= n_pairs (e.g. 512 or 1024)
        SENTINEL: tl.constexpr = 1024,
    ):
        """1-CTA in-register bitonic sort of `(expert_id << 16) | pair_idx` (zero temp alloc!)."""
        offs = tl.arange(0, N_PAD)
        mask = offs < n_pairs
        eid = tl.load(FlatIds_ptr + offs, mask=mask, other=SENTINEL).to(tl.int32)
        keys = (eid << 16) | offs
        skeys = tl.sort(keys)
        s_ids = skeys >> 16
        s_pairs = skeys & 0xFFFF
        tl.store(SortedIds_ptr + offs, s_ids, mask=mask)
        tl.store(SortedPairs_ptr + offs, s_pairs, mask=mask)

    @triton.jit
    def _nvfp4_moe_gate_up_kernel(
        X_ptr, SortedPairs_ptr, ExpStarts_ptr, ExpEnds_ptr,
        Wgate_ptr, Sgate_ptr, Wup_ptr, Sup_ptr, GScale_ptr,
        Act_ptr,
        stride_xt, stride_xd,
        stride_we, stride_wn, stride_wk,
        stride_se, stride_sn, stride_sk,
        stride_ap, stride_an,
        TOP_K_C: tl.constexpr,
        K_DIM: tl.constexpr,      # 640
        BLOCK_M: tl.constexpr,    # 16
        BLOCK_N: tl.constexpr,    # 64
        BLOCK_K: tl.constexpr,    # 64 (32 packed bytes, 4 scale groups)
    ):
        n_blk = tl.program_id(0)
        e = tl.program_id(1)

        start = tl.load(ExpStarts_ptr + e)
        end = tl.load(ExpEnds_ptr + e)
        if start >= end:
            return

        gscale = tl.load(GScale_ptr + e).to(tl.float32)
        offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_kb = tl.arange(0, BLOCK_K // 2)
        offs_ks = tl.arange(0, BLOCK_K // 16)
        offs_k = tl.arange(0, BLOCK_K)

        for m_off in range(start, end, BLOCK_M):
            offs_m = m_off + tl.arange(0, BLOCK_M)
            m_mask = offs_m < end
            pairs = tl.load(SortedPairs_ptr + offs_m, mask=m_mask, other=0, eviction_policy="evict_last")
            toks = pairs // TOP_K_C

            acc_gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

            for k_start in range(0, K_DIM, BLOCK_K):
                x = tl.load(
                    X_ptr + toks[:, None] * stride_xt + (k_start + offs_k[None, :]) * stride_xd,
                    mask=m_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.bfloat16)

                wg_p = tl.load(
                    Wgate_ptr + e * stride_we + offs_n[:, None] * stride_wn + (k_start // 2 + offs_kb[None, :]) * stride_wk,
                    eviction_policy="evict_first",
                )
                sg_p = tl.load(
                    Sgate_ptr + e * stride_se + offs_n[:, None] * stride_sn + (k_start // 16 + offs_ks[None, :]) * stride_sk,
                    eviction_policy="evict_first",
                )
                wg = _nvfp4_dequant_tile(wg_p, sg_p)
                acc_gate = tl.dot(x, tl.trans(wg), acc=acc_gate)

                wu_p = tl.load(
                    Wup_ptr + e * stride_we + offs_n[:, None] * stride_wn + (k_start // 2 + offs_kb[None, :]) * stride_wk,
                    eviction_policy="evict_first",
                )
                su_p = tl.load(
                    Sup_ptr + e * stride_se + offs_n[:, None] * stride_sn + (k_start // 16 + offs_ks[None, :]) * stride_sk,
                    eviction_policy="evict_first",
                )
                wu = _nvfp4_dequant_tile(wu_p, su_p)
                acc_up = tl.dot(x, tl.trans(wu), acc=acc_up)

            g = acc_gate * gscale
            u = acc_up * gscale
            act = (g * tl.sigmoid(g)) * u
            tl.store(
                Act_ptr + offs_m[:, None] * stride_ap + offs_n[None, :] * stride_an,
                act.to(tl.bfloat16),
                mask=m_mask[:, None],
            )

    @triton.jit
    def _nvfp4_moe_down_kernel(
        Act_ptr, SortedPairs_ptr, Weights_ptr, ExpStarts_ptr, ExpEnds_ptr,
        W2_ptr, S2_ptr, DScale_ptr,
        PairOut_ptr,
        stride_ap, stride_ak,
        stride_we, stride_wn, stride_wk,
        stride_se, stride_sn, stride_sk,
        stride_op, stride_on,
        K_DIM: tl.constexpr,      # 2560
        BLOCK_M: tl.constexpr,    # 16
        BLOCK_N: tl.constexpr,    # 64
        BLOCK_K: tl.constexpr,    # 64
    ):
        n_blk = tl.program_id(0)
        e = tl.program_id(1)

        start = tl.load(ExpStarts_ptr + e)
        end = tl.load(ExpEnds_ptr + e)
        if start >= end:
            return

        dscale = tl.load(DScale_ptr + e).to(tl.float32)
        offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_kb = tl.arange(0, BLOCK_K // 2)
        offs_ks = tl.arange(0, BLOCK_K // 16)
        offs_k = tl.arange(0, BLOCK_K)

        for m_off in range(start, end, BLOCK_M):
            offs_m = m_off + tl.arange(0, BLOCK_M)
            m_mask = offs_m < end
            pairs = tl.load(SortedPairs_ptr + offs_m, mask=m_mask, other=0, eviction_policy="evict_last")
            w_tok = tl.load(Weights_ptr + pairs, mask=m_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)

            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k_start in range(0, K_DIM, BLOCK_K):
                a = tl.load(
                    Act_ptr + offs_m[:, None] * stride_ap + (k_start + offs_k[None, :]) * stride_ak,
                    mask=m_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.bfloat16)
                w2_p = tl.load(
                    W2_ptr + e * stride_we + offs_n[:, None] * stride_wn + (k_start // 2 + offs_kb[None, :]) * stride_wk,
                    eviction_policy="evict_first",
                )
                s2_p = tl.load(
                    S2_ptr + e * stride_se + offs_n[:, None] * stride_sn + (k_start // 16 + offs_ks[None, :]) * stride_sk,
                    eviction_policy="evict_first",
                )
                w2 = _nvfp4_dequant_tile(w2_p, s2_p)
                acc = tl.dot(a, tl.trans(w2), acc=acc)

            out = acc * (dscale * w_tok[:, None])
            tl.store(
                PairOut_ptr + pairs[:, None] * stride_op + offs_n[None, :] * stride_on,
                out.to(tl.bfloat16),
                mask=m_mask[:, None],
            )

    @triton.jit
    def _nvfp4_moe_reduce_kernel(
        PairOut_ptr, Y_ptr,
        stride_op, stride_od,
        stride_yt, stride_yd,
        TOP_K_C: tl.constexpr,   # 8
        D_DIM: tl.constexpr,     # 640
        BLOCK_D: tl.constexpr,   # 128
    ):
        """Fast 1-pass L2-resident reduction: Y[t, d] = sum_{k=0..7} PairOut[t*8+k, d] in fp32 -> bf16."""
        d_blk = tl.program_id(0)
        t = tl.program_id(1)
        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        base = t * TOP_K_C
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for k in tl.static_range(0, TOP_K_C):
            acc += tl.load(PairOut_ptr + (base + k) * stride_op + offs_d * stride_od).to(tl.float32)
        tl.store(Y_ptr + t * stride_yt + offs_d * stride_yd, acc.to(tl.bfloat16))

    @triton.jit(do_not_specialize=["n_pairs", "n_experts"])
    def _build_expert_ranges_kernel(
        SortedIds_ptr, ExpStarts_ptr, ExpEnds_ptr,
        n_pairs,
        n_experts,
    ):
        """Find `[start, end)` in sorted `expert_ids` for each expert via binary search (zero host sync!)."""
        e = tl.program_id(0)
        if e >= n_experts:
            return
        # Lower bound: first index where SortedIds[i] >= e
        lo = 0
        hi = n_pairs
        while lo < hi:
            mid = (lo + hi) >> 1
            v = tl.load(SortedIds_ptr + mid)
            if v < e:
                lo = mid + 1
            else:
                hi = mid
        start = lo
        # Upper bound: first index where SortedIds[i] > e
        lo = start
        hi = n_pairs
        while lo < hi:
            mid = (lo + hi) >> 1
            v = tl.load(SortedIds_ptr + mid)
            if v <= e:
                lo = mid + 1
            else:
                hi = mid
        end = lo
        tl.store(ExpStarts_ptr + e, start)
        tl.store(ExpEnds_ptr + e, end)


# ------------------------------------------------------------------ Python dispatchers & workspace
# Fixed-size immortal workspace per device so captured CUDA graphs NEVER hold dangling pointers.
_SM120_MOE_CHUNK_TOKENS = 512
_SM120_MOE_WS: dict[torch.device, dict[str, torch.Tensor]] = {}

# Tunable Blackwell SM120 NVFP4 MoE tile configuration (measured fastest on RTX 5090: 0.359 ms/L, 16.9 ms/step)
SM120_MOE_CFG: dict[str, int] = {
    "bn_gu": 32,
    "bk_gu": 128,
    "warps_gu": 4,
    "stages_gu": 3,
    "bn_dn": 32,
    "bk_dn": 256,
    "warps_dn": 4,
    "stages_dn": 3,
    "block_m": 16,
}


def _get_sm120_moe_ws(device: torch.device, max_experts: int = 256) -> dict[str, torch.Tensor]:
    ws = _SM120_MOE_WS.get(device)
    if ws is None:
        cap = _SM120_MOE_CHUNK_TOKENS
        ws = {
            "act": torch.empty((cap * TOP_K, INTERMEDIATE_SIZE), dtype=torch.bfloat16, device=device),
            "pair_out": torch.empty((cap * TOP_K, HIDDEN_SIZE), dtype=torch.bfloat16, device=device),
            "y_buf": torch.empty((cap, HIDDEN_SIZE), dtype=torch.bfloat16, device=device),
            "sorted_ids": torch.empty(cap * TOP_K, dtype=torch.int32, device=device),
            "sorted_pairs": torch.empty(cap * TOP_K, dtype=torch.int32, device=device),
            "exp_starts": torch.empty(max(256, max_experts), dtype=torch.int32, device=device),
            "exp_ends": torch.empty(max(256, max_experts), dtype=torch.int32, device=device),
        }
        _SM120_MOE_WS[device] = ws
    return ws


def prepare_sm120_nvfp4_weights(
    w13_packed: torch.Tensor,
    w13_block_scale: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_packed: torch.Tensor,
    w2_block_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    *,
    device: torch.device,
    interleaved_up_gate: bool = True,
) -> dict[str, torch.Tensor]:
    """Store raw NVFP4 weights cleanly separated into contiguous gate/up/down tensors (0 byte overhead!)."""
    if interleaved_up_gate:
        w_up = w13_packed[:, 0::2].contiguous().to(device)
        w_gate = w13_packed[:, 1::2].contiguous().to(device)
        s_up = w13_block_scale[:, 0::2].contiguous().to(device)
        s_gate = w13_block_scale[:, 1::2].contiguous().to(device)
    else:
        w_gate = w13_packed[:, :INTERMEDIATE_SIZE].contiguous().to(device)
        w_up = w13_packed[:, INTERMEDIATE_SIZE:].contiguous().to(device)
        s_gate = w13_block_scale[:, :INTERMEDIATE_SIZE].contiguous().to(device)
        s_up = w13_block_scale[:, INTERMEDIATE_SIZE:].contiguous().to(device)

    return {
        "sm120": True,
        "n_experts": int(w13_packed.shape[0]),
        "w_gate": w_gate,
        "s_gate": s_gate,
        "w_up": w_up,
        "s_up": s_up,
        "w13_gscale": w13_global_scale.to(device=device, dtype=torch.float32).contiguous(),
        "w2": w2_packed.contiguous().to(device),
        "s2": w2_block_scale.contiguous().to(device),
        "w2_gscale": w2_global_scale.to(device=device, dtype=torch.float32).contiguous(),
    }


def sm120_nvfp4_moe_forward(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    prepared: dict[str, torch.Tensor],
    *,
    latent_up_weight: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """CUDA-graph-safe fused SM120 NVFP4 MoE for both decode (T<=512) and prefill (any T, chunked)."""
    assert _HAVE_TRITON, f"Triton required for SM120 NVFP4 MoE ({_TRITON_ERR})"
    T = int(x.shape[0])
    if T == 0:
        if out is not None:
            return out
        out_dim = latent_up_weight.shape[0] if latent_up_weight is not None else HIDDEN_SIZE
        return torch.empty((0, out_dim), dtype=torch.bfloat16, device=x.device)
    if T > _SM120_MOE_CHUNK_TOKENS:
        if out is None:
            out_dim = latent_up_weight.shape[0] if latent_up_weight is not None else HIDDEN_SIZE
            out = torch.empty((T, out_dim), dtype=torch.bfloat16, device=x.device)
        for start in range(0, T, _SM120_MOE_CHUNK_TOKENS):
            end = min(T, start + _SM120_MOE_CHUNK_TOKENS)
            sm120_nvfp4_moe_forward(
                x[start:end],
                topk_ids[start:end],
                topk_weights[start:end],
                prepared,
                latent_up_weight=latent_up_weight,
                residual=None if residual is None else residual[start:end],
                out=out[start:end],
            )
        return out

    E = int(prepared["n_experts"])
    ws = _get_sm120_moe_ws(x.device, max_experts=E)

    n_pairs = T * TOP_K
    flat_ids = topk_ids.reshape(-1)
    if flat_ids.dtype != torch.int32:
        flat_ids = flat_ids.to(torch.int32)
    flat_w = topk_weights.reshape(-1)
    if flat_w.dtype != torch.float32:
        flat_w = flat_w.to(torch.float32)

    if n_pairs <= 1024:
        # 1-CTA in-register bitonic sort: zero CUB temp allocations inside CUDA graphs!
        n_pad = 1 << (n_pairs - 1).bit_length()
        if n_pad < 64:
            n_pad = 64
        sorted_ids = ws["sorted_ids"][:n_pairs]
        sorted_pairs = ws["sorted_pairs"][:n_pairs]
        _sm120_sort_pairs_kernel[(1,)](
            flat_ids, sorted_ids, sorted_pairs,
            n_pairs, N_PAD=n_pad,
            num_warps=4 if n_pad <= 512 else 8,
        )
    else:
        sorted_ids, sorted_pairs_i64 = torch.sort(flat_ids, stable=False)
        sorted_pairs = ws["sorted_pairs"][:n_pairs]
        sorted_pairs.copy_(sorted_pairs_i64.to(torch.int32))

    exp_starts = ws["exp_starts"][:E]
    exp_ends = ws["exp_ends"][:E]
    _build_expert_ranges_kernel[(E,)](
        sorted_ids, exp_starts, exp_ends,
        n_pairs, E,
    )

    act = ws["act"][:n_pairs]
    pair_out = ws["pair_out"][:n_pairs]

    wg, sg = prepared["w_gate"], prepared["s_gate"]
    wu, su = prepared["w_up"], prepared["s_up"]
    w2, s2 = prepared["w2"], prepared["s2"]

    cfg = SM120_MOE_CFG
    BLOCK_N_GU = cfg["bn_gu"]
    BLOCK_K_GU = cfg["bk_gu"]
    BLOCK_N_DN = cfg["bn_dn"]
    BLOCK_K_DN = cfg["bk_dn"]
    BLOCK_M = cfg["block_m"]

    _nvfp4_moe_gate_up_kernel[(INTERMEDIATE_SIZE // BLOCK_N_GU, E)](
        x, sorted_pairs, exp_starts, exp_ends,
        wg, sg, wu, su, prepared["w13_gscale"],
        act,
        x.stride(0), x.stride(1),
        wg.stride(0), wg.stride(1), wg.stride(2),
        sg.stride(0), sg.stride(1), sg.stride(2),
        act.stride(0), act.stride(1),
        TOP_K_C=TOP_K, K_DIM=HIDDEN_SIZE, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N_GU, BLOCK_K=BLOCK_K_GU,
        num_warps=cfg["warps_gu"], num_stages=cfg["stages_gu"],
    )
    _nvfp4_moe_down_kernel[(HIDDEN_SIZE // BLOCK_N_DN, E)](
        act, sorted_pairs, flat_w, exp_starts, exp_ends,
        w2, s2, prepared["w2_gscale"],
        pair_out,
        act.stride(0), act.stride(1),
        w2.stride(0), w2.stride(1), w2.stride(2),
        s2.stride(0), s2.stride(1), s2.stride(2),
        pair_out.stride(0), pair_out.stride(1),
        K_DIM=INTERMEDIATE_SIZE, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N_DN, BLOCK_K=BLOCK_K_DN,
        num_warps=cfg["warps_dn"], num_stages=cfg["stages_dn"],
    )

    y = ws["y_buf"][:T] if (latent_up_weight is not None or out is None) else out
    _nvfp4_moe_reduce_kernel[(HIDDEN_SIZE // 128, T)](
        pair_out, y,
        pair_out.stride(0), pair_out.stride(1),
        y.stride(0), y.stride(1),
        TOP_K_C=TOP_K, D_DIM=HIDDEN_SIZE, BLOCK_D=128,
        num_warps=4,
    )

    if latent_up_weight is None:
        return y if out is not None else y.clone()

    # Fused latent_up (+ residual) contract matching upstream nvfp4_moe_forward
    if out is None:
        out = torch.empty((T, latent_up_weight.shape[0]), dtype=torch.bfloat16, device=x.device)
    if residual is None:
        torch.mm(y, latent_up_weight.mT, out=out)
    else:
        torch.addmm(residual, y, latent_up_weight.mT, out=out)
    return out


def sm120_route_and_remap(
    raw: torch.Tensor,
    rstd: torch.Tensor,
    bias: torch.Tensor,
    remap: torch.Tensor | None,
    w: torch.Tensor,
    ids: torch.Tensor,
):
    """Fused 1-kernel router + optional pruned expert_remap (replaces ~10 PyTorch kernels/layer)."""
    n, top_k = ids.shape
    if n == 0:
        return w, ids
    experts = int(bias.shape[0])
    latent = int(raw.shape[1]) - experts
    if _HAVE_TRITON and experts == 256 and top_k == TOP_K and raw.is_cuda:
        has_remap = remap is not None
        rm_ptr = remap if has_remap else ids
        _sm120_route_remap_kernel[(n,)](
            raw, rstd, bias, rm_ptr, w, ids,
            raw.stride(0), raw.stride(1),
            w.stride(0), w.stride(1),
            ids.stride(0), ids.stride(1),
            LATENT=latent, N_EXPERTS=256, TOP_K_C=TOP_K, HAS_REMAP=has_remap,
            num_warps=4,
        )
        return w, ids
    # Fallback
    logits = raw[:, latent:].float() * rstd[:, None]
    _, topk_idx = torch.topk(logits - bias[None, :], k=top_k, dim=-1, largest=True, sorted=True)
    sel = torch.gather(logits, 1, topk_idx)
    probs = torch.softmax(sel, dim=-1)
    if remap is not None:
        mapped = remap[topk_idx]
        valid = mapped >= 0
        topk_idx = mapped.clamp_min(0)
        probs = probs * valid.to(probs.dtype)
    w.copy_(probs)
    ids.copy_(topk_idx.to(torch.int32))
    return w, ids


def sm120_route(
    raw: torch.Tensor,
    rstd: torch.Tensor,
    bias: torch.Tensor,
    w: torch.Tensor,
    ids: torch.Tensor,
):
    """Exact CUDA-graph-safe router replacement for SM120 (`topk(logit - bias)`, unbiased softmax)."""
    return sm120_route_and_remap(raw, rstd, bias, None, w, ids)


def sm120_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """cuBLASLt BF16 GEMM replacement for Hopper-only quack GemmSm90 / skinny_gemm."""
    m = x.shape[0]
    n = w.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    if m == 0:
        return out
    if residual is None:
        torch.mm(x, w.mT, out=out)
    else:
        torch.addmm(residual, x, w.mT, out=out)
    return out


def sm120_attention(
    q: torch.Tensor,
    pool_k: torch.Tensor,
    pool_v: torch.Tensor,
    page_table: torch.Tensor,
    seqused_k: torch.Tensor,
    cu_seqlens_q: torch.Tensor | None = None,
    max_seqlen_q: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Triton paged causal GQA FlashAttention replacing Hopper FA4."""
    assert _HAVE_TRITON, f"Triton required for SM120 attention ({_TRITON_ERR})"
    if cu_seqlens_q is None:
        # Decode: q [B, 1, H, HD]
        B, _, H, HD = q.shape
        KVH = pool_k.shape[2]
        G = H // KVH
        if out is None:
            out = torch.empty_like(q)
        q2 = q.squeeze(1)
        o2 = out.squeeze(1)
        _paged_gqa_decode_kernel[(B, KVH)](
            q2, pool_k, pool_v, page_table, seqused_k, o2,
            q2.stride(0), q2.stride(1), q2.stride(2),
            pool_k.stride(0), pool_k.stride(1), pool_k.stride(2), pool_k.stride(3),
            pool_v.stride(0), pool_v.stride(1), pool_v.stride(2), pool_v.stride(3),
            page_table.stride(0), page_table.stride(1),
            o2.stride(0), o2.stride(1), o2.stride(2),
            sm_scale=SOFTMAX_SCALE,
            G=G, G_PAD=max(16, triton.next_power_of_2(G)), HD=HD, PAGE=PAGE_SIZE, BLOCK_N=32,
            num_warps=4, num_stages=2,
        )
        return out

    # Prefill: q [N, H, HD], cu_seqlens_q [n_seqs + 1]
    N, H, HD = q.shape
    KVH = pool_k.shape[2]
    G = H // KVH
    n_seqs = int(cu_seqlens_q.shape[0]) - 1
    if out is None:
        out = torch.empty_like(q)
    if N == 0:
        return out
    max_q = int(max_seqlen_q) if max_seqlen_q is not None else N
    BLOCK_Q = 16
    grid = (triton.cdiv(max_q, BLOCK_Q), H, n_seqs)
    _paged_gqa_prefill_kernel[grid](
        q, pool_k, pool_v, page_table, seqused_k, cu_seqlens_q, out,
        q.stride(0), q.stride(1), q.stride(2),
        pool_k.stride(0), pool_k.stride(1), pool_k.stride(2), pool_k.stride(3),
        pool_v.stride(0), pool_v.stride(1), pool_v.stride(2), pool_v.stride(3),
        page_table.stride(0), page_table.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        sm_scale=SOFTMAX_SCALE,
        G=G, HD=HD, PAGE=PAGE_SIZE, BLOCK_Q=BLOCK_Q, BLOCK_N=32,
        num_warps=4, num_stages=2,
    )
    return out


def sm120_delta_rule_prefill(
    o: torch.Tensor,
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    init_state: torch.Tensor | None,
    alpha: torch.Tensor | None,
    beta: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    scale: float,
    state_checkpoints: torch.Tensor | None = None,
    checkpoint_cu_starts: torch.Tensor | None = None,
    checkpoint_every_n_tokens: int = 0,
    state_indices: torch.Tensor | None = None,
):
    """Triton GDN prefill replacing Hopper `delta_rule_prefill_dsl_sm90`."""
    assert _HAVE_TRITON, f"Triton required for SM120 delta_rule_prefill ({_TRITON_ERR})"
    n_seqs = int(cu_seqlens.shape[0]) - 1
    if n_seqs <= 0 or q.shape[0] == 0:
        return
    if init_state is not None and init_state is not state:
        state.copy_(init_state)
    hv = int(v.shape[1])
    hd = int(v.shape[2])
    BLOCK_V = 32
    has_slots = state_indices is not None
    slot_idx = state_indices if has_slots else cu_seqlens  # unused when HAS_SLOTS=False
    grid = (hd // BLOCK_V, hv, n_seqs)
    _gdn_prefill_recurrent_kernel[grid](
        q, k, v, alpha, beta, state, o,
        cu_seqlens, slot_idx,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        alpha.stride(0), alpha.stride(1),
        beta.stride(0), beta.stride(1),
        state.stride(0), state.stride(1), state.stride(2), state.stride(3),
        o.stride(0), o.stride(1), o.stride(2),
        scale=float(scale),
        HD=hd, BLOCK_V=BLOCK_V, HAS_SLOTS=has_slots,
        num_warps=4,
    )


def install_sm120_patches(device: torch.device | int = 0) -> bool:
    """Auto-patch upstream `zonos3.kernels` for SM120 (RTX 5090) if not running on Hopper SM90.

    Returns True if SM120 patches were installed, False on native Hopper SM90.
    """
    global _SM120_PATCHED
    if not is_sm120_or_non_hopper(device):
        return False
    if _SM120_PATCHED:
        return True

    major, minor = torch.cuda.get_device_capability(device)
    arch = f"sm_{major}{minor}a" if major >= 9 else f"sm_{major}{minor}"
    log.info("Installing SM%d%d (%s) kernel backend for zonos3-small-batch", major, minor, arch)

    # Separate CuTe JIT cache dir per arch so SM90 and SM120 artifacts never collide
    import cutlass.cute as cute
    from zonos3.kernels import common

    sm_opts = f"--enable-tvm-ffi --gpu-arch {arch}"
    common.OPTIONS = sm_opts
    base_cache = Path(os.environ.get("QUACK_CACHE_DIR") or (Path.home() / ".cache" / "zonos3" / "cute"))
    if arch not in str(base_cache):
        import quack.cache as _qcache

        arch_cache = str(base_cache / arch)
        os.environ["QUACK_CACHE_DIR"] = arch_cache
        _qcache.CACHE_DIR = arch_cache

    def _compile_arch(kernel, *args, options: str | None = None):
        common.compiles += 1
        return cute.compile(kernel, *args, options=sm_opts if options is None else options)

    common.compile = _compile_arch

    # 1. Replace linear.linear with cuBLASLt
    from zonos3.kernels import linear as linear_mod

    linear_mod.linear = sm120_linear

    # 2. Replace attention.attention with Triton paged GQA FlashAttention
    from zonos3.kernels import attention as attn_mod

    attn_mod.attention = sm120_attention

    # 3. Replace delta_rule_prefill_dsl_sm90 with Triton GDN prefill
    from zonos3.kernels import delta_rule as dr_mod

    dr_mod.delta_rule_prefill_dsl_sm90 = sm120_delta_rule_prefill

    # 4. Replace router.route with exact CUDA-graph-safe PyTorch router
    from zonos3.kernels import router as router_mod

    router_mod.route = sm120_route

    # 5. Replace nvfp4_moe_forward & nvfp4_moe_grouped_prefill with SM120 Triton NVFP4 MoE
    from zonos3.kernels import nvfp4_moe as moe_mod
    from zonos3.kernels import nvfp4_moe_prefill as moe_pre_mod

    moe_mod.nvfp4_moe_forward = sm120_nvfp4_moe_forward
    moe_pre_mod.nvfp4_moe_grouped_prefill = sm120_nvfp4_moe_forward

    _SM120_PATCHED = True
    return True
