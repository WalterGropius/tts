"""Signal processing used by the expressive layer.

Everything here is numpy/scipy only and runs comfortably faster than realtime on
a couple of CPU cores. The model gives us a well-formed but emotionally neutral
waveform; these routines supply the paralinguistic colour on top of it.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy import signal

from .config import SAMPLE_RATE

_EPS = 1e-9


def rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def silence(seconds: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    return np.zeros(max(0, int(round(seconds * sr))), dtype=np.float32)


def trim_silence(x: np.ndarray, threshold_db: float = -42.0, pad_ms: float = 12.0,
                 sr: int = SAMPLE_RATE) -> np.ndarray:
    """Strip leading/trailing near-silence, keeping a short pad.

    Kokoro emits ~0.4 s of silence around short utterances, which is fatal when
    you are stitching non-verbal cues into a sentence.
    """
    if x.size == 0:
        return x
    peak = float(np.abs(x).max())
    if peak < _EPS:
        return x[:0]
    thresh = peak * (10.0 ** (threshold_db / 20.0))
    loud = np.flatnonzero(np.abs(x) > thresh)
    if loud.size == 0:
        return x[:0]
    pad = int(pad_ms * sr / 1000.0)
    start = max(0, int(loud[0]) - pad)
    end = min(x.size, int(loud[-1]) + pad)
    return x[start:end]


def fade(x: np.ndarray, in_ms: float = 6.0, out_ms: float = 6.0,
         sr: int = SAMPLE_RATE) -> np.ndarray:
    """Raised-cosine edges, so concatenated segments never click."""
    if x.size == 0:
        return x
    out = x.copy()
    n_in = min(int(in_ms * sr / 1000.0), out.size // 2)
    n_out = min(int(out_ms * sr / 1000.0), out.size // 2)
    if n_in > 0:
        out[:n_in] *= 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n_in, dtype=np.float32))
    if n_out > 0:
        out[-n_out:] *= 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, n_out, dtype=np.float32))
    return out


def crossfade_concat(segments: list[np.ndarray], overlap_ms: float = 8.0,
                     sr: int = SAMPLE_RATE) -> np.ndarray:
    """Concatenate with equal-power crossfades at the joins."""
    parts = [s for s in segments if s is not None and s.size]
    if not parts:
        return np.zeros(0, dtype=np.float32)
    if len(parts) == 1:
        return parts[0].astype(np.float32, copy=False)

    out = parts[0].astype(np.float32, copy=True)
    n_ov = int(overlap_ms * sr / 1000.0)
    for nxt in parts[1:]:
        nxt = nxt.astype(np.float32, copy=False)
        k = min(n_ov, out.size, nxt.size)
        if k <= 1:
            out = np.concatenate([out, nxt])
            continue
        ramp = np.linspace(0.0, 1.0, k, dtype=np.float32)
        tail = out[-k:] * np.cos(ramp * np.pi / 2.0)
        head = nxt[:k] * np.sin(ramp * np.pi / 2.0)
        out = np.concatenate([out[:-k], tail + head, nxt[k:]])
    return out


# --------------------------------------------------------------------------
# Time / pitch
# --------------------------------------------------------------------------

def wsola(x: np.ndarray, rate: float, sr: int = SAMPLE_RATE,
          frame: int = 512, tolerance: int = 128) -> np.ndarray:
    """Time-scale by ``rate`` (>1 = faster) preserving pitch.

    Waveform-similarity overlap-add: each frame is nudged within +/-tolerance to
    the position that best continues the previous output, which keeps periodic
    segments phase-aligned and avoids the metallic artefacts of plain OLA.
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.size < frame * 2 or abs(rate - 1.0) < 1e-3:
        return x.copy()

    win = np.hanning(frame).astype(np.float32)
    hop_syn = frame // 2
    hop_ana = max(1, int(round(hop_syn * rate)))

    n_out = int(x.size / rate) + frame * 2
    out = np.zeros(n_out, dtype=np.float32)
    norm = np.zeros(n_out, dtype=np.float32)

    ana = 0
    syn = 0
    while ana + frame <= x.size and syn + frame <= n_out:
        seg = x[ana:ana + frame]
        out[syn:syn + frame] += seg * win
        norm[syn:syn + frame] += win

        syn += hop_syn
        target = ana + hop_ana
        # Ideal continuation of the frame we just emitted.
        tmpl_end = ana + hop_syn + frame
        if target + frame > x.size or tmpl_end > x.size or syn + frame > n_out:
            break
        tmpl = x[ana + hop_syn:tmpl_end]

        lo = max(0, target - tolerance)
        hi = min(x.size - frame, target + tolerance)
        if hi <= lo:
            ana = target
            continue
        region = x[lo:hi + frame]
        corr = signal.fftconvolve(region, tmpl[::-1], mode="valid")
        ana = lo + int(np.argmax(corr))

    np.divide(out, np.maximum(norm, 1e-3), out=out)
    return out[:max(1, int(x.size / rate))]


def semitone_ratio(semitones: float) -> float:
    return float(2.0 ** (semitones / 12.0))


def resample_pitch(x: np.ndarray, ratio: float) -> np.ndarray:
    """Multiply pitch by ``ratio``, dividing duration by the same factor.

    Paired with a compensating change to the model's ``speed`` input this gives
    a pitch shift at constant duration for almost no CPU, and with better
    quality than time-domain stretching: the model regenerates natural
    durations instead of us splicing frames. See ``Pipeline._render_speech``.
    """
    if abs(ratio - 1.0) < 1e-3 or x.size < 64:
        return x
    up, down = _rational(1.0 / ratio, limit=96)
    return signal.resample_poly(x, up, down).astype(np.float32)


def pitch_shift(x: np.ndarray, semitones: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Shift pitch while holding duration, via time-stretch + resample.

    Only for audio we cannot re-synthesise. Prefer ``resample_pitch`` plus a
    compensating ``speed`` whenever the model call is still ahead of us.
    """
    if abs(semitones) < 0.05 or x.size < 1024:
        return x
    ratio = float(2.0 ** (semitones / 12.0))
    stretched = wsola(x, 1.0 / ratio, sr=sr)
    # Resampling by `ratio` restores the original length and moves the pitch.
    up, down = _rational(ratio, limit=64)
    shifted = signal.resample_poly(stretched, down, up).astype(np.float32)
    return _fit_length(shifted, x.size)


def _rational(value: float, limit: int = 64) -> tuple[int, int]:
    frac = Fraction(value).limit_denominator(limit)
    return max(1, frac.numerator), max(1, frac.denominator)


def _fit_length(x: np.ndarray, n: int) -> np.ndarray:
    if x.size == n:
        return x
    if x.size > n:
        return x[:n]
    return np.pad(x, (0, n - x.size))


# --------------------------------------------------------------------------
# Timbre / colour
# --------------------------------------------------------------------------

def spectral_tilt(x: np.ndarray, amount: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Brighten (amount > 0) or darken (amount < 0) with a gentle shelf.

    Brightness is one of the strongest perceptual cues for arousal: excitement
    lifts the high band, fatigue and sadness roll it off.
    """
    if abs(amount) < 1e-3 or x.size < 32:
        return x
    amount = float(np.clip(amount, -1.0, 1.0))
    g = 10.0 ** (6.0 * amount / 20.0)
    a = float(np.tan(np.pi * 2200.0 / sr))
    r = float(np.sqrt(g)) * a

    # First-order high shelf: unity at DC, gain g at Nyquist.
    #   H(1)  = (r + g + r - g) / (r + 1 + r - 1) = 1
    #   H(-1) = (r + g - r + g) / (r + 1 - r + 1) = g
    b = np.array([r + g, r - g], dtype=np.float64)
    den = np.array([r + 1.0, r - 1.0], dtype=np.float64)
    return signal.lfilter(b / den[0], den / den[0], x).astype(np.float32)


def add_breathiness(x: np.ndarray, amount: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Mix envelope-following filtered noise into the signal.

    Gating the noise by the speech envelope is what separates 'breathy voice'
    from 'hiss': the aspiration only exists while the speaker is phonating.
    """
    if amount < 1e-3 or x.size < 256:
        return x
    amount = float(np.clip(amount, 0.0, 1.0))
    env = _envelope(np.abs(x), sr, attack_ms=8.0, release_ms=45.0)
    rng = np.random.default_rng(1234)
    noise = rng.standard_normal(x.size).astype(np.float32)
    sos = signal.butter(2, [900.0, 6500.0], btype="bandpass", fs=sr, output="sos")
    noise = signal.sosfilt(sos, noise).astype(np.float32)
    noise *= env
    n_rms = rms(noise)
    if n_rms > _EPS:
        noise *= (rms(x) / n_rms) * 0.55 * amount
    return (x * (1.0 - 0.18 * amount) + noise).astype(np.float32)


def _envelope(x: np.ndarray, sr: int, attack_ms: float, release_ms: float) -> np.ndarray:
    """One-pole asymmetric follower (fast attack, slow release)."""
    atk = float(np.exp(-1.0 / max(1.0, attack_ms * sr / 1000.0)))
    rel = float(np.exp(-1.0 / max(1.0, release_ms * sr / 1000.0)))
    # Vectorised approximation: run the slow coefficient, then take the max with
    # a fast-smoothed copy. Cheaper than a Python-level sample loop.
    slow = signal.lfilter([1.0 - rel], [1.0, -rel], x)
    fast = signal.lfilter([1.0 - atk], [1.0, -atk], x)
    return np.maximum(slow, fast).astype(np.float32)


def jitter(x: np.ndarray, amount: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Slow random amplitude/rate wobble - a tremor cue for nervous or tender."""
    if amount < 1e-3 or x.size < sr // 8:
        return x
    rng = np.random.default_rng(7)
    n_ctrl = max(4, int(x.size / (sr * 0.09)))
    ctrl = rng.standard_normal(n_ctrl).astype(np.float32)
    sos = signal.butter(2, 0.25, output="sos")
    ctrl = signal.sosfilt(sos, ctrl).astype(np.float32)
    curve = np.interp(np.linspace(0, n_ctrl - 1, x.size),
                      np.arange(n_ctrl), ctrl).astype(np.float32)
    return (x * (1.0 + 0.12 * amount * curve)).astype(np.float32)


# --------------------------------------------------------------------------
# Non-verbal breath synthesis
# --------------------------------------------------------------------------

def synth_breath(kind: str = "inhale", duration: float = 0.34, intensity: float = 1.0,
                 sr: int = SAMPLE_RATE, seed: int | None = None) -> np.ndarray:
    """Generate an unvoiced breath.

    The model itself cannot produce these - asking it for `h:::` yields a
    *voiced* vowel with a full harmonic stack. Real breath is turbulent noise
    shaped by the vocal tract, so we synthesise it directly: bandpassed noise
    with a formant-ish resonance and an asymmetric envelope.
    """
    n = max(64, int(duration * sr))
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n).astype(np.float32)

    if kind == "inhale":
        band, res_f, res_q = (500.0, 4200.0), 1500.0, 1.2
        attack = 0.42          # ramps up, cuts off quickly
    else:  # exhale / sigh tail
        band, res_f, res_q = (280.0, 3000.0), 900.0, 1.0
        attack = 0.22

    sos = signal.butter(2, list(band), btype="bandpass", fs=sr, output="sos")
    x = signal.sosfilt(sos, x).astype(np.float32)
    res = signal.iirpeak(res_f, res_q, fs=sr)
    x = signal.lfilter(*res, x).astype(np.float32)

    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    env = np.where(t < attack,
                   np.sin(np.pi * t / (2.0 * attack)),
                   np.cos(np.pi * (t - attack) / (2.0 * (1.0 - attack + 1e-6))) ** 1.4)
    x *= np.clip(env, 0.0, 1.0)

    peak = float(np.abs(x).max())
    if peak > _EPS:
        x *= (0.11 * float(np.clip(intensity, 0.0, 2.0))) / peak
    return fade(x, 10.0, 18.0, sr)


# --------------------------------------------------------------------------
# Levels
# --------------------------------------------------------------------------

def normalize_peak(x: np.ndarray, ceiling: float = 0.92) -> np.ndarray:
    peak = float(np.abs(x).max()) if x.size else 0.0
    if peak > ceiling and peak > _EPS:
        x = x * (ceiling / peak)
    return x.astype(np.float32, copy=False)


def soft_limit(x: np.ndarray, ceiling: float = 0.95) -> np.ndarray:
    """tanh knee above the ceiling - transparent below it, no hard clipping."""
    if x.size == 0:
        return x
    over = np.abs(x) > ceiling
    if not np.any(over):
        return x.astype(np.float32, copy=False)
    y = x.copy()
    sign = np.sign(y[over])
    excess = (np.abs(y[over]) - ceiling) / max(1e-6, 1.0 - ceiling)
    y[over] = sign * (ceiling + (1.0 - ceiling) * np.tanh(excess))
    return y.astype(np.float32)


def to_pcm16(x: np.ndarray) -> bytes:
    x = np.clip(x, -1.0, 1.0)
    return (x * 32767.0).astype("<i2").tobytes()
