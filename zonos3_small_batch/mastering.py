"""In-process audio mastering (60 Hz RBJ highpass -> static gain -> 4x true-peak lookahead limiter)
and atomic PCM16 WAV writer, matching cpp/zonos3-batch.cpp."""
from __future__ import annotations

import hashlib
import math
import os
import struct
from collections import deque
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
    # Vectorized 4x FIR evaluation only at hot indices
    offsets = hot[:, None] + np.arange(taps, dtype=np.int64)[None, :]
    windows = padded[offsets]  # [H, 48]
    interp = np.abs(windows @ _TRUE_PEAK_FIR.T)  # [H, 3]
    peaks = np.maximum(abs_y[hot], interp.max(axis=1))
    over_mask = peaks > ceil_lin
    if not np.any(over_mask):
        return y

    over_idx = hot[over_mask]
    ratios = (ceil_lin / peaks[over_mask]).astype(np.float32)
    np.minimum.at(req, over_idx, ratios)
    nxt = over_idx[over_idx + 1 < n] + 1
    if nxt.size:
        np.minimum.at(req, nxt, ratios[over_idx + 1 < n])
    any_over = True
    if not any_over:
        return y

    # 5 ms sliding minimum lookahead
    la = max(1, sr * 5 // 1000)
    g1 = np.empty(n, dtype=np.float32)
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
        g1[i] = req[dq[0]]

    # 50 ms release
    rel = 1.0 - math.exp(-1.0 / (0.050 * sr))
    r = 1.0
    for i in range(n):
        r = min(float(g1[i]), r + (1.0 - r) * rel)
        g1[i] = r

    # 5 ms box average
    csum = np.empty(n + la, dtype=np.float64)
    csum[:la] = np.arange(1, la + 1, dtype=np.float64) * float(g1[0])
    csum[la:] = csum[la - 1] + np.cumsum(g1.astype(np.float64))
    box = (csum[la:] - csum[:-la]) / float(la)
    # Fix index 0 to match exact C++ loop (window [-la+1 .. 0] all equal g1[0])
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
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        f.write(wav)
    os.replace(tmp, path)
    return sha, int(pcm16.size)


def write_wav_atomic(path: str | Path, pcm: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[str, int]:
    """Write PCM16 WAV atomically and return (sha256_hex, num_samples)."""
    path = Path(path)
    wav = wav_pcm16_bytes(pcm, sr)
    sha = hashlib.sha256(wav).hexdigest()
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        f.write(wav)
    os.replace(tmp, path)
    return sha, int(np.asarray(pcm).size)
