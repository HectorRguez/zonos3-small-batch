"""In-process audio mastering (60 Hz RBJ highpass -> static gain -> 4x true-peak lookahead limiter),
lead-in silence measurement, and atomic PCM16 WAV writer, matching cpp/zonos3-batch.cpp."""
from __future__ import annotations

import hashlib
import math
import os
import struct
from pathlib import Path

import numpy as np

SAMPLE_RATE = 44100


def _build_true_peak_fir() -> np.ndarray:
    """4x oversampling Kaiser-windowed sinc FIR (3 fractional phases x 48 taps, beta=8.0)."""
    taps = 48
    half = taps // 2
    phases = 3
    beta = 8.0

    def bessel_i0(x: float) -> float:
        s = 1.0
        term = 1.0
        for k in range(1, 32):
            term *= (x / (2.0 * k)) ** 2
            s += term
        return s

    i0_beta = bessel_i0(beta)
    h = np.zeros((phases, taps), dtype=np.float32)
    for p in range(phases):
        frac = (p + 1) / 4.0
        acc = 0.0
        for t in range(taps):
            x = (t - half + 1) - frac
            sinc = 1.0 if abs(x) < 1e-12 else math.sin(math.pi * x) / (math.pi * x)
            r = x / half
            w = 0.0 if abs(r) >= 1.0 else bessel_i0(beta * math.sqrt(1.0 - r * r)) / i0_beta
            val = sinc * w
            h[p, t] = val
            acc += val
        h[p] /= acc
    return h


_TRUE_PEAK_FIR = _build_true_peak_fir()


def measure_lead_in_ms(pcm: np.ndarray, sr: int = SAMPLE_RATE, threshold: float = 0.015) -> float:
    """Return milliseconds of leading silence before speech crosses `threshold`."""
    arr = np.asarray(pcm)
    if arr.size == 0:
        return 0.0
    if arr.dtype == np.int16:
        thr = int(round(threshold * 32767.0))
        idx = np.flatnonzero(np.abs(arr.astype(np.int32)) > thr)
    else:
        idx = np.flatnonzero(np.abs(arr.astype(np.float32, copy=False)) > threshold)
    if idx.size == 0:
        return float(arr.size) * 1000.0 / sr
    return float(idx[0]) * 1000.0 / sr


def soft_limit(x: np.ndarray, threshold: float = 0.99) -> np.ndarray:
    """Gentle clip guard (tanh knee above threshold) matching zonos3_soft_limit."""
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak <= threshold:
        return x
    out = x.copy()
    mask = np.abs(out) > threshold
    headroom = 1.0 - threshold
    s = np.sign(out[mask])
    excess = (np.abs(out[mask]) - threshold) / headroom
    out[mask] = s * (threshold + headroom * np.tanh(excess))
    return out


def _sliding_min_forward(req: np.ndarray, la: int) -> np.ndarray:
    """Exact forward sliding minimum: out[i] = min(req[i : min(n, i + la + 1)]).

    Uses Van Herk / Gil-Werman prefix-suffix block minimums in vectorized C/NumPy (~100x faster
    than a Python deque loop and releases the GIL for worker threads).
    """
    n = req.shape[0]
    w = la + 1
    if w <= 1 or n <= 1:
        return req.copy()
    # Pad on the right so length is a multiple of w (with req[-1], matching clamping want = min(n-1, i+la))
    pad = (w - (n % w)) % w + w  # extra block ensures i + w - 1 is always in bounds
    ext = np.empty(n + pad, dtype=np.float32)
    ext[:n] = req
    ext[n:] = req[-1]
    nb = ext.shape[0] // w
    blocks = ext.reshape(nb, w)
    # prefix_min[b, k] = min(blocks[b, 0..k])
    prefix_min = np.minimum.accumulate(blocks, axis=1)
    # suffix_min[b, k] = min(blocks[b, k..w-1])
    suffix_min = np.minimum.accumulate(blocks[:, ::-1], axis=1)[:, ::-1]
    # Window [i .. i + w - 1] starting at (b, k) spans suffix[b, k] and (if k > 0) prefix[b + 1, k - 1].
    out = suffix_min[:-1].copy()
    out[:, 1:] = np.minimum(out[:, 1:], prefix_min[1:, :-1])
    return out.reshape(-1)[:n].copy()


def _release_envelope(g1: np.ndarray, rel: float) -> np.ndarray:
    """Exact 1-pole release smoother: r[i] = min(g1[i], r[i-1] + (1 - r[i-1]) * rel), r[-1] = 1.0.

    Rewritten in reduction space d[i] = 1 - g1[i], y[i] = 1 - r[i]:
        y[i] = max(d[i], a * y[i-1]),  where a = 1 - rel.
    Solved via exact block-parallel max-plus scan (B=1024 -> a^B ~ 0.63, zero overflow/underflow).
    """
    n = g1.shape[0]
    if n == 0:
        return g1.copy()
    a = 1.0 - rel
    d = np.maximum(0.0, 1.0 - g1.astype(np.float64))
    block = 1024
    nb = (n + block - 1) // block
    pad = nb * block - n
    if pad:
        d_pad = np.empty(nb * block, dtype=np.float64)
        d_pad[:n] = d
        d_pad[n:] = 0.0
    else:
        d_pad = d
    d_blk = d_pad.reshape(nb, block)
    p = a ** np.arange(block, dtype=np.float64)  # [1, a, a^2, ..., a^(B-1)]
    inv_p = 1.0 / p
    # Local scan within each block assuming carry_in = 0
    local_y = np.maximum.accumulate(d_blk * inv_p[None, :], axis=1) * p[None, :]
    # Propagate only block-boundary carries (nb is ~400 for a 10s clip -> <0.05ms in Python)
    a_blk = a ** block
    carries = np.empty(nb, dtype=np.float64)
    c = 0.0
    ends = local_y[:, -1]
    for b in range(nb):
        carries[b] = c
        end_v = float(ends[b])
        c_next = c * a_blk
        c = end_v if end_v > c_next else c_next
    # Merge carries into all blocks in one vectorized pass: carry_in * a^(k+1) = (carry_in * a) * p[k]
    y_blk = np.maximum(local_y, (carries * a)[:, None] * p[None, :])
    return (1.0 - y_blk.reshape(-1)[:n]).astype(np.float32)


def master_passage(
    x: np.ndarray,
    sr: int = SAMPLE_RATE,
    gain_db: float = 0.0,
    ceiling_dbtp: float = -3.0,
) -> np.ndarray:
    """Apply 60 Hz RBJ highpass (Q=0.707) -> static gain -> 4x true-peak lookahead limiter."""
    x = np.asarray(x, dtype=np.float32)
    n = x.shape[0]
    if n == 0:
        return x

    # 60 Hz RBJ highpass + static gain (try scipy.signal.lfilter for C speed, fallback pure numpy)
    w0 = 2.0 * math.pi * 60.0 / sr
    cw = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * 0.707)
    a0 = 1.0 + alpha
    b = np.array([(1.0 + cw) / 2.0 / a0, -(1.0 + cw) / a0, (1.0 + cw) / 2.0 / a0], dtype=np.float64)
    a = np.array([1.0, -2.0 * cw / a0, (1.0 - alpha) / a0], dtype=np.float64)
    g = 10.0 ** (gain_db / 20.0)

    try:
        from scipy.signal import lfilter

        y = (lfilter(b, a, x.astype(np.float64)) * g).astype(np.float32)
    except Exception:
        b0, b1, b2 = float(b[0]), float(b[1]), float(b[2])
        a1, a2 = float(a[1]), float(a[2])
        y = np.empty(n, dtype=np.float32)
        x1 = x2 = y1 = y2 = 0.0
        for i in range(n):
            xi = float(x[i])
            yi = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            x2, x1 = x1, xi
            y2, y1 = y1, yi
            y[i] = yi * g

    ceil_lin = float(10.0 ** (ceiling_dbtp / 20.0))
    detect = ceil_lin * 0.5
    abs_y = np.abs(y)
    pair_max = np.empty(n, dtype=np.float32)
    pair_max[:-1] = np.maximum(abs_y[:-1], abs_y[1:])
    pair_max[-1] = abs_y[-1]
    hot = np.flatnonzero(pair_max >= detect)
    if hot.size == 0:
        return y

    req = np.ones(n, dtype=np.float32)
    taps = _TRUE_PEAK_FIR.shape[1]
    half = taps // 2
    padded = np.pad(y, (half - 1, half), mode="constant")
    any_over = False

    used_dense_fir = False
    if hot.size > n // 16:
        try:
            from scipy.signal import oaconvolve

            peaks_all = abs_y.copy()
            for p in range(_TRUE_PEAK_FIR.shape[0]):
                c = oaconvolve(padded, _TRUE_PEAK_FIR[p, ::-1], mode="valid")
                np.maximum(peaks_all, np.abs(c), out=peaks_all)
            over_idx = np.flatnonzero(peaks_all > ceil_lin)
            used_dense_fir = True
            if over_idx.size:
                any_over = True
                ratios = (ceil_lin / peaks_all[over_idx]).astype(np.float32)
                np.minimum.at(req, over_idx, ratios)
                nxt_mask = over_idx + 1 < n
                if np.any(nxt_mask):
                    np.minimum.at(req, over_idx[nxt_mask] + 1, ratios[nxt_mask])
        except Exception:
            used_dense_fir = False

    if not used_dense_fir:
        tap_offsets = np.arange(taps, dtype=np.int64)[None, :]
        fir_t = _TRUE_PEAK_FIR.T
        # Chunked sparse 4x FIR evaluation at hot indices (bounds peak temporary memory)
        chunk_sz = 32768
        for start in range(0, hot.size, chunk_sz):
            hc = hot[start : start + chunk_sz]
            windows = padded[hc[:, None] + tap_offsets]  # [<=32768, 48]
            interp = np.abs(windows @ fir_t)  # [<=32768, 3]
            peaks = np.maximum(abs_y[hc], interp.max(axis=1))
            over_mask = peaks > ceil_lin
            if not np.any(over_mask):
                continue
            any_over = True
            over_idx = hc[over_mask]
            ratios = (ceil_lin / peaks[over_mask]).astype(np.float32)
            np.minimum.at(req, over_idx, ratios)
            nxt_mask = over_idx + 1 < n
            if np.any(nxt_mask):
                np.minimum.at(req, over_idx[nxt_mask] + 1, ratios[nxt_mask])

    if not any_over:
        return y

    # 5 ms sliding minimum lookahead (vectorized Van Herk / Gil-Werman)
    la = max(1, sr * 5 // 1000)
    g1 = _sliding_min_forward(req, la)

    # 50 ms release (vectorized exact block-parallel max-plus scan)
    rel = 1.0 - math.exp(-1.0 / (0.050 * sr))
    g1 = _release_envelope(g1, rel)

    # 5 ms box average
    csum = np.empty(n + la, dtype=np.float64)
    csum[:la] = np.arange(1, la + 1, dtype=np.float64) * float(g1[0])
    csum[la:] = csum[la - 1] + np.cumsum(g1.astype(np.float64))
    box = (csum[la:] - csum[:-la]) / float(la)
    gain = np.minimum(1.0, box).astype(np.float32)
    return y * gain


def wav_pcm16_bytes(pcm: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    """Encode float32 mono waveform in [-1, 1] to 44-byte header + PCM16LE bytes."""
    arr = np.clip(np.asarray(pcm, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm16 = np.rint(arr * 32767.0).astype("<i2")
    raw = pcm16.tobytes()
    data_size = len(raw)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        1,  # mono
        sr,
        sr * 2,
        2,
        16,
        b"data",
        data_size,
    )
    return header + raw


def write_pcm16_wav_atomic(path: str | Path, pcm16: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[str, int]:
    """Write pre-quantized int16 PCM mono WAV atomically and return (sha256_hex, num_samples)."""
    path = Path(path)
    raw = np.ascontiguousarray(pcm16, dtype="<i2").tobytes()
    data_size = len(raw)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + data_size, b"WAVE", b"fmt ", 16, 1, 1, sr, sr * 2, 2, 16, b"data", data_size,
    )
    wav = header + raw
    sha = hashlib.sha256(wav).hexdigest()
    tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
    with open(tmp, "wb") as f:
        f.write(wav)
    os.replace(tmp, path)
    return sha, int(pcm16.size)


def write_wav_atomic(path: str | Path, pcm: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[str, int]:
    """Write PCM16 WAV atomically and return (sha256_hex, num_samples)."""
    path = Path(path)
    wav = wav_pcm16_bytes(pcm, sr)
    sha = hashlib.sha256(wav).hexdigest()
    tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
    with open(tmp, "wb") as f:
        f.write(wav)
    os.replace(tmp, path)
    return sha, int(np.asarray(pcm).size)
