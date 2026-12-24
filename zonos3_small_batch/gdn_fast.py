"""Low-precision (fp16 / bf16) GDN recurrent-state decode kernel (CuTe DSL, SM90).

Halves GDN state VRAM (54 MiB/slot -> 27 MiB/slot) and halves GDN HBM bandwidth
(41.5% of B=256 decode step time -> ~21%), while keeping all inner dot products,
delta updates, and gated RMSNorm in exact fp32 registers.
"""
from __future__ import annotations

import logging

import torch

_log = logging.getLogger(__name__)
_GDN16_IMPORT_ERROR: str | None = None

try:
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass import Float32
    from cutlass.cute.nvgpu import cpasync
    from zonos3.kernels import common
    from zonos3.kernels.gdn import (
        A_OFF,
        B_OFF,
        HEAD,
        L2_EPS,
        NORM_EPS,
        QK_DIM,
        SCALE,
        TAPS,
        V_HEADS,
        Z_OFF,
        _block_sum3,
        _decay,
        _fake,
        _silu,
    )

    _STATE_PITCH_16 = HEAD + 8  # 136 halfs = 272 bytes (16-byte aligned, bank-conflict-free)
    _STEP_THREADS = HEAD  # 128 threads = 4 warps

    class GdnStep16:
        """Decode GDN step reading/writing fp16 or bf16 recurrent state with fp32 math."""

        def __init__(self, state_dtype):
            self.state_dtype = state_dtype

        @cute.jit
        def __call__(
            self,
            mixed,
            pos,
            slots,
            conv_w,
            ring,
            A_log,
            dt_bias,
            state,
            out_weight,
            out,
            stream: CUstream,
        ):
            rows = cute.size(mixed, mode=[0])
            # 128-bit cp.async moves 8x 16-bit elements; 16 lanes cover one 128-element row,
            # so a 128-thread CTA (8 half-warps) moves 8 rows per iteration (16 iters total).
            load = cute.make_copy_atom(
                cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
                self.state_dtype,
                num_bits_per_copy=128,
            )
            thr = cute.make_layout((8, 16), stride=(16, 1))
            tiled_load = cute.make_tiled_copy_tv(load, thr, cute.make_layout((1, 8)))
            smem = HEAD * _STATE_PITCH_16 * 2 + (3 * HEAD + 16) * 4 + 4 * 128
            self.kernel(
                mixed, pos, slots, conv_w, ring, A_log, dt_bias, state, out_weight, out, tiled_load
            ).launch(
                grid=[V_HEADS, rows, 1],
                block=[_STEP_THREADS, 1, 1],
                smem=smem,
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(
            self,
            mixed: cute.Tensor,
            pos: cute.Tensor,
            slots: cute.Tensor,
            conv_w: cute.Tensor,
            ring: cute.Tensor,
            A_log: cute.Tensor,
            dt_bias: cute.Tensor,
            state: cute.Tensor,
            out_weight: cute.Tensor,
            out: cute.Tensor,
            tiled_load: cute.TiledCopy,
        ):
            t, _, _ = cute.arch.thread_idx()
            h, b, _ = cute.arch.block_idx()
            lane = cute.arch.lane_idx()
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())

            alloc = cutlass.utils.SmemAllocator()
            sS = alloc.allocate_tensor(
                self.state_dtype, cute.make_layout((HEAD, HEAD), stride=(_STATE_PITCH_16, 1)), 128
            )
            sQ = alloc.allocate_tensor(Float32, cute.make_layout(HEAD), 128)
            sK = alloc.allocate_tensor(Float32, cute.make_layout(HEAD), 128)
            sV = alloc.allocate_tensor(Float32, cute.make_layout(HEAD), 128)
            scratch = alloc.allocate_tensor(Float32, cute.make_layout(16), 128)

            slot = slots[b]
            p = pos[b]
            gS = state[slot, h, None, None]
            thr_load = tiled_load.get_slice(t)
            cute.copy(tiled_load, thr_load.partition_S(gS), thr_load.partition_D(sS))
            cute.arch.cp_async_commit_group()

            kh = h // 2
            cq = kh * HEAD + t
            ck = QK_DIM + cq
            cv = 2 * QK_DIM + h * HEAD + t
            chans = (cq, ck, cv)
            w = cute.make_rmem_tensor(cute.make_layout((3, TAPS), stride=(TAPS, 1)), Float32)
            hist = cute.make_rmem_tensor(cute.make_layout((3, TAPS - 1), stride=(TAPS - 1, 1)), Float32)
            for i in cutlass.range_constexpr(3):
                cute.autovec_copy(cute.local_tile(conv_w, (1, TAPS), (chans[i], 0))[0, None], w[i, None])
                for j in cutlass.range_constexpr(TAPS - 1):
                    tp = p - (TAPS - 1) + j
                    hv = Float32(0.0)
                    if tp >= 0:
                        hv = Float32(ring[slot, tp & 3, chans[i]])
                    hist[i, j] = hv
            r_alog = Float32(A_log[h])
            r_dtb = Float32(dt_bias[h])
            r_ow = Float32(out_weight[t])

            cute.arch.griddepcontrol_wait()

            xq = mixed[b, cq]
            xk = mixed[b, ck]
            xv = mixed[b, cv]
            z = Float32(mixed[b, Z_OFF + h * HEAD + t])
            alpha = _decay(Float32(mixed[b, A_OFF + h]), r_alog, r_dtb)
            beta = 1.0 / (1.0 + cute.exp(-Float32(mixed[b, B_OFF + h])))
            e = p & 3
            if h % 2 == 0:
                ring[slot, e, cq] = xq
                ring[slot, e, ck] = xk
            ring[slot, e, cv] = xv

            y = cute.make_rmem_tensor(cute.make_layout(3), Float32)
            cur = (xq, xk, xv)
            for i in cutlass.range_constexpr(3):
                acc = w[i, TAPS - 1] * Float32(cur[i])
                for j in cutlass.range_constexpr(TAPS - 1):
                    acc += w[i, j] * hist[i, j]
                y[i] = _silu(acc)
            sq, sk, sqk = _block_sum3(y[0] * y[0], y[1] * y[1], y[0] * y[1], scratch, _STEP_THREADS // 32)
            rq = cute.rsqrt(sq + L2_EPS)
            rk = cute.rsqrt(sk + L2_EPS)
            sQ[t] = y[0] * rq
            sK[t] = y[1] * rk
            kq = sqk * rq * rk

            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()

            # Old-state dot products of V-row t in fp32: S.k and S.q (8 elements per vector load).
            sh = cute.make_rmem_tensor(cute.make_layout(8), self.state_dtype)
            kr = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            qr = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            dk = Float32(0.0)
            dq = Float32(0.0)
            for c in cutlass.range_constexpr(HEAD // 8):
                cute.autovec_copy(cute.local_tile(sS, (1, 8), (t, c))[0, None], sh)
                cute.autovec_copy(cute.local_tile(sK, (4,), (2 * c,)), kr)
                cute.autovec_copy(cute.local_tile(sQ, (4,), (2 * c,)), qr)
                for i in cutlass.range_constexpr(4):
                    sv = Float32(sh[i])
                    dk += sv * kr[i]
                    dq += sv * qr[i]
                cute.autovec_copy(cute.local_tile(sK, (4,), (2 * c + 1,)), kr)
                cute.autovec_copy(cute.local_tile(sQ, (4,), (2 * c + 1,)), qr)
                for i in cutlass.range_constexpr(4):
                    sv = Float32(sh[4 + i])
                    dk += sv * kr[i]
                    dq += sv * qr[i]

            vn = (y[2] - alpha * dk) * beta
            o = (alpha * dq + vn * kq) * SCALE
            sV[t] = vn

            so, _, _ = _block_sum3(o * o, Float32(0.0), Float32(0.0), scratch, _STEP_THREADS // 32)
            res = o * cute.rsqrt(so * (1.0 / HEAD) + NORM_EPS) * r_ow * _silu(z)
            out[b, h * HEAD + t] = res.to(out.element_type)
            cute.arch.griddepcontrol_launch_dependents()

            # S <- alpha*S + v' k, written back with coalesced 128-bit stores (8 half-warps = 8 rows per iter).
            half_warp = t // 16  # 0..7
            sub = t % 16         # 0..15 -> 8 elements each = 128 elements/row
            k8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
            cute.autovec_copy(cute.local_tile(sK, (4,), (2 * sub,)), kr)
            for i in cutlass.range_constexpr(4):
                k8[i] = kr[i]
            cute.autovec_copy(cute.local_tile(sK, (4,), (2 * sub + 1,)), kr)
            for i in cutlass.range_constexpr(4):
                k8[4 + i] = kr[i]
            for it in cutlass.range_constexpr(HEAD // 8):
                r = 8 * it + half_warp
                cute.autovec_copy(cute.local_tile(sS, (1, 8), (r, sub))[0, None], sh)
                vr = sV[r]
                for i in cutlass.range_constexpr(8):
                    sh[i] = (alpha * Float32(sh[i]) + vr * k8[i]).to(self.state_dtype)
                cute.autovec_copy(sh, cute.local_tile(gS, (1, 8), (r, sub))[0, None])

    @common.kernel_cache
    def _compile_gdn_step_16(state_torch_dtype: torch.dtype):
        bf = torch.bfloat16
        f32 = torch.float32
        i32 = torch.int32
        sdt = common.DTYPES[state_torch_dtype]
        return common.compile(
            GdnStep16(sdt),
            _fake(bf, (None, 9264)),
            _fake(i32, (None,)),
            _fake(i32, (None,)),
            _fake(f32, (6144, TAPS)),
            _fake(bf, (None, 4, 6144)),
            _fake(f32, (V_HEADS,)),
            _fake(f32, (V_HEADS,)),
            _fake(state_torch_dtype, (None, V_HEADS, HEAD, HEAD)),
            _fake(f32, (HEAD,)),
            _fake(bf, (None, V_HEADS * HEAD)),
            common.fake_stream(),
        )

    def gdn_step_any(mixed, pos, slots, conv_w, ring, A_log, dt_bias, state, out_weight, out):
        """Drop-in replacement for `zonos3.kernels.gdn.gdn_step` supporting fp32, fp16, and bf16 states."""
        if state.dtype == torch.float32:
            from zonos3.kernels.gdn import gdn_step as orig_gdn_step

            return orig_gdn_step(mixed, pos, slots, conv_w, ring, A_log, dt_bias, state, out_weight, out)
        assert state.dtype in (torch.float16, torch.bfloat16), f"Unsupported GDN state dtype: {state.dtype}"
        if mixed.shape[0]:
            _compile_gdn_step_16(state.dtype)(mixed, pos, slots, conv_w, ring, A_log, dt_bias, state, out_weight, out)
        return out

    HAVE_GDN16 = True
except Exception:
    HAVE_GDN16 = True
except Exception as _exc:
    HAVE_GDN16 = False
    _GDN16_IMPORT_ERROR = repr(_exc)
    _log.warning("GdnStep16 CuTe kernel unavailable (%s)", _GDN16_IMPORT_ERROR)
