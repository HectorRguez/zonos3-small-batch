"""Device-side audio-step glue kernels (CuTe DSL on CUDA, exact PyTorch reference on CPU).

Replaces per-step CPU RNG (`Uniforms`), per-step `AudioSpan.controls()` / `SamplerInputs.upload()`,
and per-step `AudioSpan.push()` / `StepInputs.upload()` so a single CUDA graph executes:
  LM trunk -> Audio Head GEMM -> prep_step_controls -> sample -> recent_push -> advance_step
allowing K back-to-back GPU decode steps with ZERO host syncs and ZERO per-step H2D/D2H copies.
"""
from __future__ import annotations

import logging

import torch

_log = logging.getLogger(__name__)
_CUTE_IMPORT_ERROR: str | None = None

N_CODEBOOKS = 10
EOA = 4096
AUDIO_PAD = 4097
TEXT_PAD = 41088


def _splitmix32_ref(x: torch.Tensor) -> torch.Tensor:
    """Deterministic uint32 hash (Murmur3 finalizer) -> float32 in [0, 1). Works on CPU/GPU."""
    x = x.to(torch.int64) & 0xFFFFFFFF
    x = (x ^ (x >> 16)) & 0xFFFFFFFF
    x = (x * 0x85EBCA6B) & 0xFFFFFFFF
    x = (x ^ (x >> 13)) & 0xFFFFFFFF
    x = (x * 0xC2B2AE35) & 0xFFFFFFFF
    x = (x ^ (x >> 16)) & 0xFFFFFFFF
    return ((x >> 8).to(torch.float32)) * (1.0 / 16777216.0)


def prep_step_controls_ref(
    gen_step: torch.Tensor,
    max_frames: torch.Tensor,
    eos_end: torch.Tensor,
    slot_seed: torch.Tensor,
    u_out: torch.Tensor,
    allow_eoa_out: torch.Tensor,
    force_out: torch.Tensor,
) -> None:
    """Pure-PyTorch reference matching AudioSpan.controls() + deterministic per-(seed, step, cb) RNG."""
    B = gen_step.shape[0]
    dev = gen_step.device
    c = torch.arange(N_CODEBOOKS, device=dev, dtype=torch.int32)[None, :]
    j = gen_step[:, None]

    h_in = (
        (slot_seed[:, None].to(torch.int64) * 0x9E3779B1)
        ^ (j.to(torch.int64) * 0x85EBCA6B)
        ^ (c.to(torch.int64) * 0xC2B2AE35)
    )
    u_out.copy_(_splitmix32_ref(h_in))
    allow_eoa_out.copy_(((j - c) >= 1).to(torch.uint8))

    force_out.fill_(-1)
    hit_limit = (eos_end < 0) & (gen_step == max_frames)
    force_out[:, 0] = torch.where(hit_limit, torch.full((B,), EOA, dtype=torch.int64, device=dev), force_out[:, 0])


def advance_step_ref(
    sampled: torch.Tensor,
    slots: torch.Tensor,
    active: torch.Tensor,
    gen_step: torch.Tensor,
    eos_end: torch.Tensor,
    done: torch.Tensor,
    pos: torch.Tensor,
    seqused_k: torch.Tensor,
    next_tokens: torch.Tensor,
    slot_codes: torch.Tensor,
) -> None:
    """Pure-PyTorch reference matching AudioSpan.push() + next-step StepInputs update."""
    dev = sampled.device
    live = (active != 0) & (done == 0)

    next_tokens[:, :N_CODEBOOKS] = sampled
    next_tokens[:, N_CODEBOOKS] = TEXT_PAD

    max_buf = slot_codes.shape[1] - 1
    safe_step = gen_step.clamp(0, max_buf).to(torch.long)
    safe_slot = slots.to(torch.long)
    old_row = slot_codes[safe_slot, safe_step]
    new_row = torch.where(live[:, None], sampled.to(torch.int16), old_row)
    slot_codes[safe_slot, safe_step] = new_row

    is_eoa = sampled == EOA
    c_idx = torch.arange(N_CODEBOOKS, device=dev, dtype=torch.int32)[None, :]
    c_max = torch.where(is_eoa, c_idx, torch.full_like(c_idx, -1)).amax(dim=1)
    newly_ended = live & (eos_end < 0) & (c_max >= 0)
    eos_end.copy_(torch.where(newly_ended, (gen_step - c_max).clamp(min=0), eos_end))

    j_next = torch.where(live, gen_step + 1, gen_step)
    just_done = live & (eos_end >= 0) & (j_next > eos_end + (N_CODEBOOKS - 1))
    done.copy_(torch.where(just_done, torch.ones_like(done), done))
    gen_step.copy_(j_next)

    still_going = live & (~just_done)
    pos.copy_(torch.where(still_going, pos + 1, pos))
    seqused_k.copy_(torch.where(still_going, seqused_k + 1, seqused_k))


# --------------------------------------------------------------------------------------------- CuTe DSL kernels (SM90)
_HAVE_CUTE = False
try:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int16, Int32, Int64, Uint8, Uint32
    from zonos3.kernels import common as _zcommon

    class PrepStepControls:
        """One warp (32 threads) per batch row; lanes 0..9 compute (u, allow_eoa, force) for codebooks 0..9."""

        @cute.jit
        def __call__(self, gen_step, max_frames, eos_end, slot_seed, u_out, allow_eoa_out, force_out, stream):
            self.kernel(gen_step, max_frames, eos_end, slot_seed, u_out, allow_eoa_out, force_out).launch(
                grid=[gen_step.shape[0], 1, 1], block=[32, 1, 1], stream=stream, use_pdl=True
            )

        @cute.kernel
        def kernel(
            self,
            gen_step: cute.Tensor,
            max_frames: cute.Tensor,
            eos_end: cute.Tensor,
            slot_seed: cute.Tensor,
            u_out: cute.Tensor,
            allow_eoa_out: cute.Tensor,
            force_out: cute.Tensor,
        ):
            c, _, _ = cute.arch.thread_idx()
            m, _, _ = cute.arch.block_idx()
            cute.arch.griddepcontrol_wait()
            if c < N_CODEBOOKS:
                j = gen_step[m]
                seed = slot_seed[m]
                h = Uint32(seed) * Uint32(0x9E3779B1)
                h = h ^ (Uint32(j) * Uint32(0x85EBCA6B))
                h = h ^ (Uint32(c) * Uint32(0xC2B2AE35))
                h = h ^ (h >> Uint32(16))
                h = h * Uint32(0x85EBCA6B)
                h = h ^ (h >> Uint32(13))
                h = h * Uint32(0xC2B2AE35)
                h = h ^ (h >> Uint32(16))
                u_out[m, c] = Float32(h >> Uint32(8)) * Float32(1.0 / 16777216.0)

                allow = Uint8(1) if (j - c) >= Int32(1) else Uint8(0)
                allow_eoa_out[m, c] = allow

                fval = Int64(-1)
                if c == Int32(0):
                    if eos_end[m] < Int32(0):
                        if j == max_frames[m]:
                            fval = Int64(EOA)
                force_out[m, c] = fval
            cute.arch.griddepcontrol_launch_dependents()

    class AdvanceStep:
        """One warp (32 threads) per batch row: feeds sampled codes to next_tokens, records slot_codes,
        tracks EOA/done, and increments pos/seqused_k on device."""

        @cute.jit
        def __call__(
            self, sampled, slots, active, gen_step, eos_end, done, pos, seqused_k, next_tokens, slot_codes, stream
        ):
            self.kernel(
                sampled, slots, active, gen_step, eos_end, done, pos, seqused_k, next_tokens, slot_codes
            ).launch(grid=[sampled.shape[0], 1, 1], block=[32, 1, 1], stream=stream, use_pdl=True)

        @cute.kernel
        def kernel(
            self,
            sampled: cute.Tensor,
            slots: cute.Tensor,
            active: cute.Tensor,
            gen_step: cute.Tensor,
            eos_end: cute.Tensor,
            done: cute.Tensor,
            pos: cute.Tensor,
            seqused_k: cute.Tensor,
            next_tokens: cute.Tensor,
            slot_codes: cute.Tensor,
        ):
            c, _, _ = cute.arch.thread_idx()
            m, _, _ = cute.arch.block_idx()
            cute.arch.griddepcontrol_wait()

            is_live = Int32(1) if (active[m] != Uint8(0) and done[m] == Uint8(0)) else Int32(0)
            s = slots[m]
            j = gen_step[m]
            max_buf = slot_codes.shape[1] - Int32(1)

            my_eoa = Int32(-1)
            if c < N_CODEBOOKS:
                code = sampled[m, c]
                next_tokens[m, c] = code
                if is_live != Int32(0):
                    sj = cutlass.min(cutlass.max(j, Int32(0)), max_buf)
                    slot_codes[s, sj, c] = Int16(code)
                    if code == Int64(EOA):
                        my_eoa = c
            elif c == N_CODEBOOKS:
                next_tokens[m, N_CODEBOOKS] = Int64(TEXT_PAD)

            c_max = cute.arch.warp_reduction(my_eoa, lambda a, b: cutlass.max(a, b))

            if c == Int32(0):
                if is_live != Int32(0):
                    end_v = eos_end[m]
                    if end_v < Int32(0):
                        if c_max >= Int32(0):
                            end_v = cutlass.max(j - c_max, Int32(0))
                            eos_end[m] = end_v
                    j_next = j + Int32(1)
                    gen_step[m] = j_next
                    if end_v >= Int32(0) and j_next > end_v + Int32(N_CODEBOOKS - 1):
                        done[m] = Uint8(1)
                    else:
                        pos[m] = pos[m] + Int32(1)
                        seqused_k[m] = seqused_k[m] + Int32(1)
            cute.arch.griddepcontrol_launch_dependents()

    @_zcommon.kernel_cache
    def _compile_prep():
        return _zcommon.compile(
            PrepStepControls(),
            _zcommon.fake(Int32, (None,)),
            _zcommon.fake(Int32, (None,)),
            _zcommon.fake(Int32, (None,)),
            _zcommon.fake(Int32, (None,)),
            _zcommon.fake(Float32, (None, N_CODEBOOKS)),
            _zcommon.fake(Uint8, (None, N_CODEBOOKS)),
            _zcommon.fake(Int64, (None, N_CODEBOOKS)),
            _zcommon.fake_stream(),
        )

    @_zcommon.kernel_cache
    def _compile_advance():
        return _zcommon.compile(
            AdvanceStep(),
            _zcommon.fake(Int64, (None, N_CODEBOOKS)),
            _zcommon.fake(Int32, (None,)),
            _zcommon.fake(Uint8, (None,)),
            _zcommon.fake(Int32, (None,)),
            _zcommon.fake(Int32, (None,)),
            _zcommon.fake(Uint8, (None,)),
            _zcommon.fake(Int32, (None,)),
            _zcommon.fake(Int32, (None,)),
            _zcommon.fake(Int64, (None, N_CODEBOOKS + 1)),
            _zcommon.fake(Int16, (None, None, N_CODEBOOKS)),
            _zcommon.fake_stream(),
        )

    _HAVE_CUTE = True
except Exception as _exc:
    _HAVE_CUTE = False
    _CUTE_IMPORT_ERROR = repr(_exc)
    _log.warning("CuTe batch sampler kernels unavailable (%s); using PyTorch fallback", _CUTE_IMPORT_ERROR)


def prep_step_controls(
    gen_step: torch.Tensor,
    max_frames: torch.Tensor,
    eos_end: torch.Tensor,
    slot_seed: torch.Tensor,
    u_out: torch.Tensor,
    allow_eoa_out: torch.Tensor,
    force_out: torch.Tensor,
    *,
    use_cute: bool = True,
) -> None:
    if use_cute and _HAVE_CUTE and gen_step.is_cuda:
        _compile_prep()(gen_step, max_frames, eos_end, slot_seed, u_out, allow_eoa_out, force_out)
    else:
        prep_step_controls_ref(gen_step, max_frames, eos_end, slot_seed, u_out, allow_eoa_out, force_out)


def advance_step(
    sampled: torch.Tensor,
    slots: torch.Tensor,
    active: torch.Tensor,
    gen_step: torch.Tensor,
    eos_end: torch.Tensor,
    done: torch.Tensor,
    pos: torch.Tensor,
    seqused_k: torch.Tensor,
    next_tokens: torch.Tensor,
    slot_codes: torch.Tensor,
    *,
    use_cute: bool = True,
) -> None:
    if use_cute and _HAVE_CUTE and sampled.is_cuda:
        _compile_advance()(sampled, slots, active, gen_step, eos_end, done, pos, seqused_k, next_tokens, slot_codes)
    else:
        advance_step_ref(sampled, slots, active, gen_step, eos_end, done, pos, seqused_k, next_tokens, slot_codes)


def unshear_gpu_codes(slot_codes: torch.Tensor, slot: int, eos_end: int) -> torch.Tensor:
    """Un-shear `[max_rows, 10]` delayed codes on device -> `(10, eos_end)` int64 codes in [0, 4095]."""
    if eos_end <= 0:
        return torch.empty((N_CODEBOOKS, 0), dtype=torch.long, device=slot_codes.device)
    dev = slot_codes.device
    f_idx = torch.arange(eos_end, device=dev, dtype=torch.long)[:, None]
    c_idx = torch.arange(N_CODEBOOKS, device=dev, dtype=torch.long)[None, :]
    frames = slot_codes[slot, f_idx + c_idx, c_idx].to(torch.long).clamp_(0, EOA - 1)
    return frames.t().contiguous()
