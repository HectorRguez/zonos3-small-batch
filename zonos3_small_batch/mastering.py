"""In-process audio mastering (60 Hz RBJ highpass -> static gain -> 4x true-peak lookahead limiter),
and an atomic PCM16 WAV writer, both matching `cpp/zonos3-batch.cpp` of the ZONOS3-Mini batch engine, plus lead-in
silence measurement."""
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
    x = np.arange(-23, 25) - np.arange(1, 4)[:, None] / 4.0
    w = np.sinc(x) * np.i0(8.0 * np.sqrt(1.0 - (x / 24) ** 2)) / np.i0(8.0)
    return w.astype(np.float32) / w.sum(axis=1, keepdims=True).astype(np.float32)


_TRUE_PEAK_FIR = _build_true_peak_fir()


def measure_lead_in_ms(pcm: np.ndarray, sr: int = SAMPLE_RATE, threshold: float = 0.015) -> float:
    """Return milliseconds of leading silence before speech crosses `threshold`."""
    arr = np.asarray(pcm)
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


def _release_envelope(g1: np.ndarray, rel: float) -> np.ndarray:
    """Exact 1-pole release smoother: r[i] = min(g1[i], r[i-1] + (1 - r[i-1]) * rel), r[-1] = 1.0.

    Rewritten in reduction space d[i] = 1 - g1[i], y[i] = 1 - r[i]:
        y[i] = max(d[i], a * y[i-1]),  where a = 1 - rel.
    Solved via exact block-parallel max-plus scan (B=1024 -> a^B ~ 0.63, zero overflow/underflow).
    """
    n = g1.shape[0]
    a = 1.0 - rel
    block = 1024
    nb = (n + block - 1) // block
    d = np.zeros(nb * block)
    d[:n] = 1.0 - g1.astype(np.float64)
    d_blk = d.reshape(nb, block)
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
    from scipy.ndimage import minimum_filter1d
    from scipy.signal import lfilter, oaconvolve

    x = np.asarray(x, dtype=np.float32)
    n = x.shape[0]
    if n == 0:
        return x

    # 60 Hz RBJ highpass + static gain
    w0 = 2.0 * math.pi * 60.0 / sr
    cw = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * 0.707)
    a0 = 1.0 + alpha
    b = np.array([(1.0 + cw) / 2.0 / a0, -(1.0 + cw) / a0, (1.0 + cw) / 2.0 / a0], dtype=np.float64)
    a = np.array([1.0, -2.0 * cw / a0, (1.0 - alpha) / a0], dtype=np.float64)
    g = 10.0 ** (gain_db / 20.0)

    y = (lfilter(b, a, x.astype(np.float64)) * g).astype(np.float32)

    ceil_lin = float(10.0 ** (ceiling_dbtp / 20.0))
    detect = ceil_lin * 0.5
    abs_y = np.abs(y)
    pair_max = np.empty(n, dtype=np.float32)
    pair_max[:-1] = np.maximum(abs_y[:-1], abs_y[1:])
    pair_max[-1] = abs_y[-1]
    hot = np.flatnonzero(pair_max >= detect)
    if hot.size == 0:
        return y

    taps = _TRUE_PEAK_FIR.shape[1]
    half = taps // 2
    padded = np.pad(y, (half - 1, half), mode="constant")
    peaks = abs_y.copy()
    if hot.size > n // 16:
        for p in range(_TRUE_PEAK_FIR.shape[0]):
            np.maximum(peaks, np.abs(oaconvolve(padded, _TRUE_PEAK_FIR[p, ::-1], mode="valid")), out=peaks)
    else:
        tap_offsets = np.arange(taps, dtype=np.int64)[None, :]
        # Chunked so the gathered windows stay small
        chunk_sz = 32768
        for start in range(0, hot.size, chunk_sz):
            hc = hot[start : start + chunk_sz]
            interp = np.abs(padded[hc[:, None] + tap_offsets] @ _TRUE_PEAK_FIR.T)  # [<=32768, 3]
            peaks[hc] = np.maximum(peaks[hc], interp.max(axis=1))
    if not np.any(peaks > ceil_lin):
        return y

    # Gain each sample needs; a peak between samples i and i+1 limits both. fmax ignores NaN peaks.
    req = (ceil_lin / np.fmax(peaks, np.float32(ceil_lin))).astype(np.float32)
    req[1:] = np.minimum(req[1:], req[:-1].copy())

    # 5 ms lookahead: g1[i] = min(req[i .. i + la])
    la = max(1, sr * 5 // 1000)
    g1 = minimum_filter1d(req, la + 1, mode="nearest", origin=-((la + 1) // 2))

    # 50 ms release
    rel = 1.0 - math.exp(-1.0 / (0.050 * sr))
    g1 = _release_envelope(g1, rel)

    # 5 ms box average
    csum = np.empty(n + la, dtype=np.float64)
    csum[:la] = np.arange(1, la + 1, dtype=np.float64) * float(g1[0])
    csum[la:] = csum[la - 1] + np.cumsum(g1.astype(np.float64))
    box = (csum[la:] - csum[:-la]) / float(la)
    gain = np.minimum(1.0, box).astype(np.float32)
    return y * gain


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
    """Quantize a float waveform in [-1, 1] and write it like `write_pcm16_wav_atomic`."""
    arr = np.clip(np.asarray(pcm, dtype=np.float32).reshape(-1), -1.0, 1.0)
    return write_pcm16_wav_atomic(path, np.rint(arr * 32767.0).astype("<i2"), sr)
