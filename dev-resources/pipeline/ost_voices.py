"""
Immortal Blades Tournament - OST voice library #2 (used by compose_ost3.py / compose_ost4.py).

Everything here is rendered offline with NumPy/SciPy (no samples, no third-party sound banks):
  * band-limited (PolyBLEP) oscillators, additive Korean instrument models, FM metals, noise drums
  * Korean traditional-instrument models: gayageum (plucked zither w/ nonghyeon pitch-bends),
    taepyeongso (double-reed shawm), daegeum (bamboo flute w/ cheong buzz), saenghwang (free-reed
    mouth organ cluster pad), janggu (hourglass drum), kkwaenggwari (small gong)
  * breakbeat kit (tight kick, ghost-note snares, ride, toms, room + bit-crush parallel grit)
  * rave / hard-techno voices: Reese bass, Mentasm-style hoover, TB-303 style acid, rave stabs,
    distorted tuned hard-kick, industrial clanks, risers / impacts
  * theory helpers: chord-symbol parser, smooth voice-leading, scale-tone lists
  * bus helpers: side-chain ducking, RMS glue compressor, short room, saturation, bit-crusher
All functions return float64 stereo arrays of shape (n, 2) unless noted.
"""
import math
import os
import re
import sys
from itertools import product

import numpy as np
from scipy import signal

sys.path.insert(0, os.path.dirname(__file__))
import compose_ost as co  # noqa: E402  (shared mastering chain, reverb, delay, base percussion)

SR = co.SR
TAU = 2.0 * math.pi
mtof = co.midi_to_hz


# --------------------------------------------------------------------------- basics
def tvec(n):
    return np.arange(n, dtype=np.float64) / SR


def new_bus(n):
    return np.zeros((n, 2), np.float32)


def pan_gains(p):
    ang = (float(np.clip(p, -1, 1)) + 1.0) * (math.pi * 0.25)
    return math.cos(ang), math.sin(ang)


def mono_pan(x, p=0.0):
    gl, gr = pan_gains(p)
    return np.stack([x * gl, x * gr], axis=1)


def bp(x, lo, hi, order=2):
    lo = max(20.0, lo)
    hi = min(SR * 0.45, hi)
    sos = signal.butter(order, [lo / (SR / 2), hi / (SR / 2)], "band", output="sos")
    return signal.sosfilt(sos, x, axis=0)


def lp(x, fc, order=2):
    return co.butter_filter(x, fc, "low", order)


def hp(x, fc, order=2):
    return co.butter_filter(x, fc, "high", order)


def env_ar(n, atk, rel, curve=1.0):
    e = np.ones(n)
    a = max(1, min(n // 2, int(atk * SR)))
    r = max(1, min(n // 2, int(rel * SR)))
    e[:a] = np.linspace(0.0, 1.0, a) ** curve
    e[-r:] *= np.linspace(1.0, 0.0, r) ** curve
    return e


def sat(x, drive=2.0):
    """Normalised tanh saturation."""
    return np.tanh(x * drive) / math.tanh(drive)


def saw_cyc(ph):
    """Band-limited (PolyBLEP) saw from a cumulative phase array measured in cycles."""
    inc = np.maximum(np.diff(ph, prepend=ph[0] - 1e-3), 1e-7)
    t = ph - np.floor(ph)
    y = 2.0 * t - 1.0
    m1 = t < inc
    tt = t / inc
    y = y - np.where(m1, tt + tt - tt * tt - 1.0, 0.0)
    m2 = t > 1.0 - inc
    tt2 = (t - 1.0) / inc
    y = y - np.where(m2, tt2 * tt2 + tt2 + tt2 + 1.0, 0.0)
    return y


def pulse_cyc(ph, duty):
    p = saw_cyc(ph) - saw_cyc(ph + duty)
    return p - np.mean(p)


def fm_metal(f, n, idx0=4.0, ratio=1.41, decay=22.0):
    t = tvec(n)
    mod = np.sin(TAU * f * ratio * t) * idx0 * np.exp(-t * decay)
    return np.sin(TAU * f * t + mod)


def rng_of(seed):
    return np.random.default_rng(seed)


# --------------------------------------------------------------------------- theory
_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_Q = {"": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 7, 10), "m7": (0, 3, 7, 10), "maj7": (0, 4, 7, 11),
      "m7b5": (0, 3, 6, 10), "sus4": (0, 5, 7), "m9": (0, 3, 7, 10, 14), "dim": (0, 3, 6)}
_RE = re.compile(r"^([A-G][#b]?)(maj7|m7b5|m7|m9|m|7|sus4|dim|)(?:/([A-G][#b]?))?$")


def pc_of(name):
    v = _PC[name[0]]
    if len(name) > 1:
        v += 1 if name[1] == "#" else -1
    return v % 12


def parse_chord(sym):
    m = _RE.match(sym)
    if not m:
        raise ValueError(sym)
    root = pc_of(m.group(1))
    ivs = _Q[m.group(2)]
    bass = pc_of(m.group(3)) if m.group(3) else root
    return root, ivs, bass


def is_minor(sym):
    _, ivs, _ = parse_chord(sym)
    return 3 in ivs


def bass_midi(sym, low=28):
    """Bass root within [low, low+12)."""
    _, _, b = parse_chord(sym)
    return low + ((b - low) % 12)


def voice_lead(sym, prev=None, lo=52, hi=77, center=63):
    """Smooth voice-leading: choose octave placement of each chord tone minimising motion vs. `prev`."""
    root, ivs, _ = parse_chord(sym)
    pcs = sorted({(root + i) % 12 for i in ivs})
    opts = [[m for m in range(lo, hi + 1) if m % 12 == pc] for pc in pcs]
    best, best_c = None, 1e9
    for combo in product(*opts):
        v = sorted(combo)
        span = v[-1] - v[0]
        c = 0.0
        if prev is not None:
            pv = sorted(prev)
            k = min(len(pv), len(v))
            c += sum(abs(a - b) for a, b in zip(v[:k], pv[:k]))
            c += abs(float(np.mean(v)) - float(np.mean(pv))) * 0.5
        c += abs(float(np.mean(v)) - center) * 0.8 + max(0, span - 16) * 2.0 + max(0, 5 - span) * 3.0
        if c < best_c:
            best, best_c = v, c
    return best


def chord_tones(sym, lo, hi):
    root, ivs, _ = parse_chord(sym)
    pcs = {(root + i) % 12 for i in ivs}
    return [m for m in range(lo, hi + 1) if m % 12 in pcs]


def scale_tones(root_pc, intervals, lo, hi):
    pcs = {(root_pc + i) % 12 for i in intervals}
    return [m for m in range(lo, hi + 1) if m % 12 in pcs]


# --------------------------------------------------------------------------- bus tools
def sidechain_env(N, kick_samples, depth=0.65, rel=14.0, length=0.2):
    env = np.ones(N)
    dl = int(length * SR)
    t = np.arange(dl) / SR
    curve = 1.0 - depth * np.exp(-t * rel) * (1.0 - np.exp(-t * 700.0))
    for i in kick_samples:
        i = int(i) % N
        e = min(N, i + dl)
        env[i:e] = np.minimum(env[i:e], curve[:e - i])
    return env


def glue(x, thresh=0.22, ratio=2.2, win_ms=30.0):
    """RMS-window glue compressor (stereo linked)."""
    x = np.asarray(x, dtype=np.float64)
    win = max(8, int(win_ms * 0.001 * SR))
    pw = np.mean(x ** 2, axis=1)
    rms = np.sqrt(np.convolve(pw, np.ones(win) / win, mode="same") + 1e-10)
    g = np.where(rms > thresh, (thresh + (rms - thresh) / ratio) / (rms + 1e-10), 1.0)
    return x * g[:, None]


def room(x, mix=0.2, rt=0.28, seed=7, dark=6500.0):
    """Short stereo room (circular so loops stay seamless)."""
    n = len(x)
    il = int(rt * 2.2 * SR)
    t = np.arange(il) / SR
    env = np.exp(-t * (6.9 / rt)) * (1.0 - np.exp(-t * 400.0))
    rng = rng_of(seed)
    irs = [lp(rng.normal(0, 1, il) * env, dark) for _ in range(2)]
    irs = [i / (np.sqrt(np.sum(i ** 2)) + 1e-9) for i in irs]
    out = np.zeros((n, 2))
    for c in range(2):
        full = signal.fftconvolve(x[:, c].astype(np.float64), irs[c], mode="full")
        y = full[:n].copy()
        tail = full[n:]
        y[:len(tail)] += tail
        out[:, c] = y
    return x + hp(out, 180.0) * mix


def bitcrush(x, bits=10, hold=3):
    q = 2.0 ** (bits - 1)
    y = np.round(x * q) / q
    if hold > 1:
        n = (len(y) // hold) * hold
        y[:n] = np.repeat(y[:n:hold], hold, axis=0)
    return y


def pingpong_delay(x, step_sec, mix=0.24, fb=0.36, taps=5):
    """Tempo-correct dotted-8th (L) / 8th (R) ping-pong delay with circular wrap (seamless loops)."""
    N = len(x)
    dL = int(round(step_sec * 3 * SR)) % N
    dR = int(round(step_sec * 2 * SR)) % N
    wet = np.zeros((N, 2), np.float32)
    gain = fb
    for k in range(1, taps + 1):
        if k % 2 == 1:
            wet[:, 0] += np.roll(x[:, 1], dL * k) * gain
            wet[:, 1] += np.roll(x[:, 0], dR * k) * gain
        else:
            wet[:, 0] += np.roll(x[:, 0], dL * k) * gain
            wet[:, 1] += np.roll(x[:, 1], dR * k) * gain
        gain *= fb
    wet = hp(lp(wet, 3800.0), 280.0)
    return x + wet * mix


def fit_note(m, chord, key_pc, tonic_b2=True):
    """Avoid-note handling: a sustained melody note a semitone above/below a chord tone is moved to that chord tone
    (except the idiomatic Phrygian b2 over the tonic chord)."""
    root, ivs, _ = parse_chord(chord)
    pcs = {(root + i) % 12 for i in ivs}
    pc = m % 12
    if pc in pcs:
        return m
    if tonic_b2 and root == key_pc and pc == (key_pc + 1) % 12:
        return m
    for d in (-1, 1):
        if (pc + d) % 12 in pcs:
            return m + d
    return m


# --------------------------------------------------------------------------- breakbeat kit
def kick_break(vel=1.0, tune=53.0, length=0.30):
    n = int(length * SR)
    t = tvec(n)
    f = tune + 150.0 * np.exp(-t * 58.0) + 26.0 * np.exp(-t * 15.0)
    body = np.sin(TAU * np.cumsum(f) / SR) * np.exp(-t * 12.5)
    click = bp(rng_of(3).normal(0, 1, n), 1800, 7000) * np.exp(-t * 420.0) * 0.28
    thump = np.sin(TAU * 118.0 * t) * np.exp(-t * 55.0) * 0.25
    s = np.tanh((body * 1.15 + thump) * 1.7 + click) * 0.9 * vel
    s *= 1.0 - np.exp(-t * 2800.0)
    return np.stack([s, s], axis=1)


def snare_break(vel=1.0, ghost=False, seed=5, pitch=1.0):
    rng = rng_of(seed)
    n = int((0.13 if ghost else 0.34) * SR)
    t = tvec(n)
    f = (178.0 + 95.0 * np.exp(-t * 62.0)) * pitch
    body = np.sin(TAU * np.cumsum(f) / SR) * np.exp(-t * (46.0 if ghost else 21.0)) * 0.62
    body += np.sin(TAU * 332.0 * pitch * t) * np.exp(-t * 34.0) * 0.18
    wires = [bp(rng.normal(0, 1, n), 1700, 9500) * np.exp(-t * (40.0 if ghost else 17.0)) for _ in range(2)]
    crack = hp(rng.normal(0, 1, n), 3200) * np.exp(-t * 150.0) * 0.34
    rm = lp(rng.normal(0, 1, n), 2600) * np.exp(-t * 9.0) * 0.12
    g = 0.34 if ghost else 1.0
    L = np.tanh((body + wires[0] * 0.62 + crack + rm) * 1.35) * 0.78 * vel * g
    R = np.tanh((body + wires[1] * 0.62 + crack + rm) * 1.35) * 0.78 * vel * g
    L *= 1.0 - np.exp(-t * 3500.0)
    R *= 1.0 - np.exp(-t * 3500.0)
    return np.stack([L, R], axis=1)


def clap(vel=1.0, seed=8, tail=0.22):
    rng = rng_of(seed)
    n = int((tail + 0.05) * SR)
    t = tvec(n)
    out = np.zeros(n)
    for k, off in enumerate((0.0, 0.009, 0.019, 0.031)):
        i = int(off * SR)
        tt = t[:n - i]
        burst = bp(rng.normal(0, 1, n - i), 900, 5200) * np.exp(-tt * (160.0 if k < 3 else 24.0))
        out[i:] += burst * (0.7 if k < 3 else 1.0)
    s = np.stack([out, np.roll(out, 14)], axis=1) * 0.5 * vel
    s *= (1.0 - np.exp(-t * 2500.0))[:, None]
    return s


def tom(f0=110.0, vel=1.0, length=0.38):
    n = int(length * SR)
    t = tvec(n)
    f = f0 * (1.0 + 0.9 * np.exp(-t * 30.0))
    s = np.sin(TAU * np.cumsum(f) / SR) * np.exp(-t * 9.5)
    s += bp(rng_of(11).normal(0, 1, n), 700, 3000) * np.exp(-t * 90.0) * 0.18
    s = np.tanh(s * 1.5) * 0.8 * vel * (1.0 - np.exp(-t * 2500.0))
    return np.stack([s, s], axis=1)


def ride(vel=1.0, seed=21, bell=0.4):
    n = int(0.9 * SR)
    t = tvec(n)
    rng = rng_of(seed)
    ratios = [1.0, 1.452, 1.7, 2.31, 2.78, 3.41, 4.13]
    f0 = 420.0
    s = np.zeros(n)
    for k, r in enumerate(ratios):
        s += np.sin(TAU * f0 * r * t + k) * (0.5 / (1 + 0.25 * k)) * np.exp(-t * (6.5 + 1.1 * k))
    s *= bell
    s += hp(rng.normal(0, 1, n), 6500) * np.exp(-t * 7.5) * 0.28
    s = hp(s, 2800)
    s *= 1.0 - np.exp(-t * 3000.0)
    return mono_pan(s * 0.5 * vel, 0.25)


def rim(vel=1.0):
    n = int(0.08 * SR)
    t = tvec(n)
    s = np.sin(TAU * 1750.0 * t) * np.exp(-t * 110.0) + np.sin(TAU * 520.0 * t) * np.exp(-t * 90.0) * 0.6
    s += hp(rng_of(31).normal(0, 1, n), 4000) * np.exp(-t * 260.0) * 0.3
    return mono_pan(s * 0.45 * vel * (1.0 - np.exp(-t * 3000.0)), -0.1)


# --------------------------------------------------------------------------- hard-techno percussion
def kick_hard(vel=1.0, tune=49.0, length=0.46, drive=3.4):
    """Distorted tuned hard-techno kick: fast pitch fall into a sustained, clipped root tone."""
    n = int(length * SR)
    t = tvec(n)
    f = tune + 260.0 * np.exp(-t * 42.0) + 48.0 * np.exp(-t * 10.0)
    ph = np.cumsum(f) / SR
    body = np.sin(TAU * ph) * np.exp(-t * 6.2)
    body += 0.18 * np.sin(TAU * 2.0 * ph) * np.exp(-t * 12.0)
    s = np.tanh(body * drive) * 0.92
    tail = np.sin(TAU * tune * t) * np.exp(-t * 5.0) * 0.22
    click = hp(rng_of(4).normal(0, 1, n), 2500) * np.exp(-t * 380.0) * 0.30
    click += np.sin(TAU * 3100.0 * t) * np.exp(-t * 520.0) * 0.12
    s = np.tanh((s + tail) * 1.15 + click) * vel
    s *= 1.0 - np.exp(-t * 3200.0)
    r = max(1, int(0.02 * SR))
    s[-r:] *= np.linspace(1, 0, r)
    return np.stack([s, s], axis=1)


def clank(f=520.0, vel=1.0, decay=20.0, length=0.22, pan=0.0, seed=2):
    n = int(length * SR)
    t = tvec(n)
    s = fm_metal(f, n, idx0=5.0, ratio=1.414, decay=decay * 0.6) * np.exp(-t * decay)
    s += hp(rng_of(seed).normal(0, 1, n), 5000) * np.exp(-t * decay * 3.0) * 0.25
    s = hp(s, 300) * 0.4 * vel * (1.0 - np.exp(-t * 3000.0))
    return mono_pan(s, pan)


def janggu(kind="low", vel=1.0, seed=6):
    """Korean hourglass drum: 'low' = gungpyeon (mallet, boomy), 'high' = chaepyeon (stick, snappy)."""
    rng = rng_of(seed)
    if kind == "low":
        n = int(0.55 * SR)
        t = tvec(n)
        f = 82.0 + 58.0 * np.exp(-t * 26.0)
        s = np.sin(TAU * np.cumsum(f) / SR) * np.exp(-t * 7.0)
        s += np.sin(TAU * np.cumsum(f * 1.5) / SR) * np.exp(-t * 14.0) * 0.28
        s += lp(rng.normal(0, 1, n), 700) * np.exp(-t * 32.0) * 0.28
        s = np.tanh(s * 1.4) * 0.85 * vel
    else:
        n = int(0.20 * SR)
        t = tvec(n)
        f = 205.0 + 80.0 * np.exp(-t * 55.0)
        s = np.sin(TAU * np.cumsum(f) / SR) * np.exp(-t * 26.0) * 0.6
        s += bp(rng.normal(0, 1, n), 1400, 6500) * np.exp(-t * 60.0) * 0.55
        s += np.sin(TAU * 1100.0 * t) * np.exp(-t * 150.0) * 0.12
        s = np.tanh(s * 1.3) * 0.7 * vel
    s *= 1.0 - np.exp(-t * 3000.0)
    return mono_pan(s, -0.18 if kind == "low" else 0.2)


def kkwaenggwari(midi=84, vel=1.0, length=0.9, pan=0.3):
    """Small hand-held bronze gong: bright inharmonic partials w/ slow beating."""
    n = int(length * SR)
    t = tvec(n)
    f0 = mtof(midi)
    parts = [(1.0, 1.0, 5.0), (1.48, 0.62, 7.5), (2.13, 0.50, 9.0), (2.79, 0.34, 12.0), (3.55, 0.22, 15.0), (4.9, 0.12, 21.0)]
    sL = np.zeros(n)
    sR = np.zeros(n)
    for r, a, d in parts:
        e = np.exp(-t * d)
        sL += np.sin(TAU * f0 * r * t) * a * e
        sR += np.sin(TAU * (f0 * r + 1.7) * t + 0.7) * a * e
    strike = hp(rng_of(9).normal(0, 1, n), 3500) * np.exp(-t * 180.0) * 0.18
    a = 1.0 - np.exp(-t * 2600.0)
    s = np.stack([(sL + strike) * a, (sR + strike) * a], axis=1) * 0.16 * vel
    gl, gr = pan_gains(pan)
    m = 0.5 * (s[:, 0] + s[:, 1])
    return np.stack([m * gl * 1.2, m * gr * 1.2], axis=1) * 0.6 + s * 0.4


# --------------------------------------------------------------------------- bass voices
def reese(midi, dur, vel=1.0, cutoff=650.0, drive=2.2, detune=0.0065, mov=0.35, sub=0.8, phase_seed=0, accent=0.0, minor=False):
    """Reese bass: slowly beating detuned saws (an octave above the sub) -> moving LPF -> drive."""
    n = max(256, int(dur * SR))
    t = tvec(n)
    f0 = mtof(midi)
    L = np.zeros(n)
    R = np.zeros(n)
    base = 2.0 * f0
    for k, dtn in enumerate((-1.0, -0.45, 0.0, 0.45, 1.0)):
        lfo = 1.0 + 0.5 * np.sin(TAU * mov * t + k * 1.3 + phase_seed)
        f = base * (1.0 + dtn * detune * lfo)
        ph = np.cumsum(f) / SR + 0.173 * k
        o = saw_cyc(ph)
        gl, gr = pan_gains(dtn * 0.5)
        L += o * gl
        R += o * gr
    fc = cutoff * (0.55 + (1.2 + accent) * np.exp(-t * 7.0))
    L = co.time_varying_lpf(L * 0.34, fc, reso=0.30)
    R = co.time_varying_lpf(R * 0.34, fc, reso=0.30)
    L = sat(L, drive)
    R = sat(R, drive)
    if minor:
        # a saw's 5th/10th/20th harmonics sit on the MAJOR third of the root and fight a minor chord: notch them
        for k in (10, 20, 40):
            fk = k * f0
            if fk < SR * 0.42:
                nb, na = signal.iirnotch(fk / (SR / 2), 3.5)
                L = signal.lfilter(nb, na, L)
                R = signal.lfilter(nb, na, R)
    s_sub = np.sin(TAU * f0 * t) * sub
    sub_env = 1.0 - np.exp(-t * 400.0)
    m = 0.5 * (L + R)
    sd = hp(0.5 * (L - R), 300.0)
    mid = hp(m, 55.0) * 0.62 + s_sub * 0.6 * sub_env
    env = env_ar(n, 0.004, 0.014)
    return np.stack([(mid + sd * 0.9) * env, (mid - sd * 0.9) * env], axis=1) * 0.55 * vel


def techno_bass(midi, dur, vel=1.0, cutoff=420.0, drive=2.8):
    """Short, punchy, centred hard-techno rumble/rolling bass (sub + clipped saw)."""
    n = max(256, int(dur * SR))
    t = tvec(n)
    f0 = mtof(midi)
    ph = np.cumsum(np.full(n, f0 * 2.0)) / SR
    s = saw_cyc(ph) * 0.5 + np.sign(np.sin(TAU * ph)) * 0.18
    fc = cutoff * (0.45 + 2.2 * np.exp(-t * 13.0))
    s = sat(co.time_varying_lpf(s, fc, reso=0.42), drive)
    sub = np.sin(TAU * f0 * t)
    env = (1.0 - np.exp(-t * 600.0)) * np.exp(-t * 4.0)
    r = min(n // 2, int(0.012 * SR))
    env[-r:] *= np.linspace(1, 0, r)
    m = (s * 0.5 + sub * 0.75) * env * 0.62 * vel
    return np.stack([m, m], axis=1)


def acid(midi, dur, vel=1.0, accent=False, slide_from=None, cutoff=900.0, reso=0.82, drive=3.0, pan=0.0):
    """TB-303-flavoured acid voice (saw, resonant LPF with accent-boosted envelope, exponential slides)."""
    n = max(256, int(dur * SR))
    t = tvec(n)
    f0 = mtof(midi)
    if slide_from is not None:
        f = f0 * 2.0 ** (((slide_from - midi) * np.exp(-t * 45.0)) / 12.0)
    else:
        f = np.full(n, f0)
    s = saw_cyc(np.cumsum(f) / SR)
    amt = 2.6 if accent else 1.5
    fc = cutoff * (0.35 + amt * np.exp(-t * (8.5 if accent else 12.5)))
    s = co.time_varying_lpf(s, fc, reso=reso)
    s = sat(s, drive * (1.35 if accent else 1.0))
    s = hp(s, 110.0, 2)
    env = (1.0 - np.exp(-t * 900.0)) * np.exp(-t * (1.8 if accent else 3.2))
    r = min(n // 2, int((0.004 if slide_from is None else 0.002) * SR))
    env[-r:] *= np.linspace(1, 0, r)
    return mono_pan(s * env * 0.34 * vel * (1.25 if accent else 1.0), pan)


# --------------------------------------------------------------------------- lead / chord voices
def hoover(midi, dur, vel=1.0, cutoff=3600.0, dive=3.0, pan=0.0, bright=1.0):
    """Mentasm-style rave hoover: 7 PWM saw-pulse voices, downward pitch swoop, drifting detune, resonant LPF."""
    n = max(256, int(dur * SR))
    t = tvec(n)
    f0 = mtof(midi)
    L = np.zeros(n)
    R = np.zeros(n)
    sw = 2.0 ** ((dive * np.exp(-t * 11.0)) / 12.0)
    for k, c in enumerate([-38, -22, -9, 0, 9, 22, 38]):
        drift = 1.0 + 0.45 * np.sin(TAU * (1.9 + 0.35 * k) * t + k)
        f = f0 * sw * 2.0 ** ((c * drift) / 1200.0)
        ph = np.cumsum(f) / SR + 0.11 * k
        duty = 0.5 + 0.32 * np.sin(TAU * (0.55 + 0.13 * k) * t + k * 0.9)
        o = saw_cyc(ph) - saw_cyc(ph + duty)
        gl, gr = pan_gains((k - 3) / 3.4)
        L += o * gl
        R += o * gr
    fc = cutoff * bright * (0.55 + 0.9 * np.exp(-t * 9.0))
    L = co.time_varying_lpf(L * 0.22, fc, reso=0.38)
    R = co.time_varying_lpf(R * 0.22, fc * 1.02, reso=0.38)
    L = hp(sat(L, 2.4), 170.0)
    R = hp(sat(R, 2.4), 170.0)
    env = (1.0 - np.exp(-t * 300.0)) * (0.8 + 0.2 * np.exp(-t * 5.0))
    r = min(n // 2, int(0.02 * SR))
    env[-r:] *= np.linspace(1, 0, r)
    out = np.stack([L * env, R * env], axis=1) * 0.5 * vel
    if pan:
        m = out.mean(axis=1)
        gl, gr = pan_gains(pan)
        out = out * 0.5 + np.stack([m * gl, m * gr], axis=1) * 0.7
    return out


def rave_stab(midis, dur, vel=1.0, cutoff=3000.0, pan=0.0, seed=0):
    """Short detuned supersaw chord stab with plucky filter envelope."""
    n = max(256, int(dur * SR))
    t = tvec(n)
    L = np.zeros(n)
    R = np.zeros(n)
    rng = rng_of(seed)
    for m in midis:
        f0 = mtof(m)
        for d in (-0.012, -0.004, 0.004, 0.012):
            ph = np.cumsum(np.full(n, f0 * (1.0 + d))) / SR + rng.random()
            o = saw_cyc(ph)
            gl, gr = pan_gains(np.clip(d * 55.0 + pan, -1, 1))
            L += o * gl
            R += o * gr
    sc = 0.9 / (len(midis) * 2.0)
    fc = cutoff * (0.22 + 1.5 * np.exp(-t * 13.0))
    L = hp(co.time_varying_lpf(L * sc, fc, reso=0.20), 200.0)
    R = hp(co.time_varying_lpf(R * sc, fc, reso=0.20), 200.0)
    env = (1.0 - np.exp(-t * 700.0)) * np.exp(-t * 5.5)
    r = min(n // 2, int(0.01 * SR))
    env[-r:] *= np.linspace(1, 0, r)
    return np.stack([L * env, R * env], axis=1) * 0.55 * vel


def supersaw_lead(midi, dur, vel=1.0, bright=1.0, octave=False, pan=0.0, vib=0.0045, glide_from=None):
    """Band-limited detuned supersaw lead with delayed vibrato and filter bloom."""
    n = max(256, int(dur * SR))
    t = tvec(n)
    f0 = mtof(midi)
    f = f0 * (1.0 + vib * np.sin(TAU * 5.5 * t) * np.clip((t - 0.09) * 4.0, 0, 1))
    if glide_from is not None:
        f = f * 2.0 ** (((glide_from - midi) * np.exp(-t * 30.0)) / 12.0)
    L = np.zeros(n)
    R = np.zeros(n)
    for d, p in zip((-0.012, -0.0065, 0.0, 0.0065, 0.012), (-0.7, -0.35, 0.0, 0.35, 0.7)):
        ph = np.cumsum(f * (1.0 + d)) / SR + abs(d) * 23.0
        o = saw_cyc(ph)
        if octave:
            o = o * 0.75 + saw_cyc(ph * 2.0) * 0.33
        gl, gr = pan_gains(p + pan * 0.4)
        L += o * gl
        R += o * gr
    fc = (1700.0 + 3600.0 * np.exp(-t * 7.0)) * bright
    L = hp(co.time_varying_lpf(L * 0.27, fc, reso=0.20), 220.0)
    R = hp(co.time_varying_lpf(R * 0.27, fc, reso=0.20), 220.0)
    env = (1.0 - np.exp(-t * 260.0)) * (0.74 + 0.26 * np.exp(-t * 4.0))
    r = min(n // 2, int(0.025 * SR))
    env[-r:] *= np.linspace(1, 0, r)
    return np.stack([L * env, R * env], axis=1) * 0.42 * vel


def screech_lead(midi, dur, vel=1.0, pan=0.0):
    """Hard-rave 'screech': FM-ish clipped saw pair through a high-Q sweeping filter."""
    n = max(256, int(dur * SR))
    t = tvec(n)
    f0 = mtof(midi)
    v = 1.0 + 0.006 * np.sin(TAU * 6.0 * t) * np.clip((t - 0.08) * 5.0, 0, 1)
    ph1 = np.cumsum(f0 * v) / SR
    ph2 = np.cumsum(f0 * v * 1.007) / SR
    s = saw_cyc(ph1) + 0.8 * saw_cyc(ph2)
    s += 0.5 * np.sin(TAU * ph1 * 2 + 2.2 * np.sin(TAU * ph1))
    fc = 1500.0 + 2600.0 * np.exp(-t * 4.0) + 700.0 * np.sin(TAU * 0.9 * t)
    s = co.time_varying_lpf(s * 0.3, fc, reso=0.62)
    s = hp(sat(s, 3.3), 380.0)
    env = (1.0 - np.exp(-t * 250.0)) * (0.8 + 0.2 * np.exp(-t * 3.0))
    r = min(n // 2, int(0.02 * SR))
    env[-r:] *= np.linspace(1, 0, r)
    return mono_pan(s * env * 0.34 * vel, pan)


# --------------------------------------------------------------------------- Korean traditional instrument models
def gayageum(midi, dur, vel=1.0, bend=0.0, vib=0.0, pan=0.0, bright=1.0, pluck_pos=0.17, seed=0):
    """Gayageum (silk-string zither) model: additive inharmonic partials, pluck-position comb, damped release,
    nonghyeon: `bend` semitones below pitch resolving upward in ~60 ms, optional delayed wide vibrato."""
    ring = min(2.6, max(dur, 0.25) + 0.35)
    n = int(ring * SR)
    t = tvec(n)
    f0 = mtof(midi)
    f = f0 * 2.0 ** ((-bend * np.exp(-t * 26.0)) / 12.0)
    if vib:
        f = f * (1.0 + vib * np.sin(TAU * 5.0 * t) * np.clip((t - 0.22) * 4.0, 0, 1))
    ph = np.cumsum(f) / SR
    H = int(max(3, min(18, 9500.0 / f0)))
    s = np.zeros(n)
    rng = rng_of(seed + int(midi * 7))
    for k in range(1, H + 1):
        inh = math.sqrt(1.0 + 0.00013 * k * k)
        a = (1.0 / (k ** 1.1)) * abs(math.sin(math.pi * k * pluck_pos)) * (bright ** (k - 1))
        d = 1.7 + 0.8 * k
        s += np.sin(TAU * ph * k * inh + rng.random() * 6.28) * a * np.exp(-t * d)
    thump = np.sin(TAU * f0 * 0.5 * t) * np.exp(-t * 38.0) * 0.18
    pluck = bp(rng.normal(0, 1, n), 900, 5200) * np.exp(-t * 240.0) * 0.20
    s = s * 0.72 + thump + pluck
    damp = np.where(t > dur, np.exp(-(t - dur) * 16.0), 1.0)
    s *= damp * (1.0 - np.exp(-t * 3000.0))
    return mono_pan(s * 0.5 * vel, pan)


def taepyeongso(midi, dur, vel=1.0, slide=1.0, vib=0.011, pan=0.0, swell=0.0):
    """Taepyeongso / hojeok: nasal double-reed shawm - additive harmonics shaped by two reedy formants,
    scoop-up portamento, delayed wide vibrato and breath noise."""
    n = max(512, int((dur + 0.06) * SR))
    t = tvec(n)
    f0 = mtof(midi)
    f = f0 * 2.0 ** ((-slide * np.exp(-t * 32.0)) / 12.0)
    f = f * (1.0 + vib * np.sin(TAU * 5.3 * t) * np.clip((t - 0.15) * 4.5, 0, 1))
    ph = np.cumsum(f) / SR
    H = int(max(4, min(36, 11000.0 / f0)))
    s = np.zeros(n)
    for h in range(1, H + 1):
        fh = h * f0
        formant = (1.0 * math.exp(-((math.log2(fh / 980.0)) / 0.55) ** 2)
                   + 0.85 * math.exp(-((math.log2(fh / 2250.0)) / 0.45) ** 2) + 0.10)
        s += np.sin(TAU * ph * h + 0.4 * h) * (formant / (h ** 0.55))
    s /= (H ** 0.5) * 0.9
    breath = bp(rng_of(int(midi)).normal(0, 1, n), 1800, 5200) * 0.045
    trem = 1.0 + 0.05 * np.sin(TAU * 6.2 * t)
    env = (1.0 - np.exp(-t * 85.0)) * (0.82 + 0.18 * np.exp(-t * 2.5) + swell * np.clip(t * 1.2, 0, 1))
    r = min(n // 2, int(0.05 * SR))
    env[-r:] *= np.linspace(1, 0, r)
    s = sat((s + breath) * env * trem, 1.2)
    return mono_pan(hp(s, 160.0) * 0.5 * vel, pan)


def daegeum(midi, dur, vel=1.0, slide=0.6, vib=0.006, pan=0.0):
    """Daegeum bamboo transverse flute: breathy sine-dominant tone, chiff attack, and the cheong (reed
    membrane) buzz hiss riding the upper partials."""
    n = max(512, int((dur + 0.08) * SR))
    t = tvec(n)
    f0 = mtof(midi)
    f = f0 * 2.0 ** ((-slide * np.exp(-t * 20.0)) / 12.0)
    f = f * (1.0 + vib * np.sin(TAU * 4.8 * t) * np.clip((t - 0.2) * 3.0, 0, 1))
    ph = np.cumsum(f) / SR
    s = np.sin(TAU * ph) + 0.30 * np.sin(TAU * 2 * ph + 0.3) + 0.14 * np.sin(TAU * 3 * ph) + 0.06 * np.sin(TAU * 4 * ph)
    rng = rng_of(int(midi) + 91)
    breath = bp(rng.normal(0, 1, n), f0 * 1.5, f0 * 5.0) * 0.20
    cheong = bp(rng.normal(0, 1, n), 4200, 9000) * 0.12 * (0.5 + 0.5 * np.abs(np.sin(TAU * ph)))
    chiff = bp(rng.normal(0, 1, n), f0 * 2, f0 * 6) * np.exp(-t * 28.0) * 0.5
    env = (1.0 - np.exp(-t * 26.0)) * (0.85 + 0.15 * np.sin(TAU * 3.4 * t + 1.0))
    r = min(n // 2, int(0.07 * SR))
    env[-r:] *= np.linspace(1, 0, r)
    s = (s * 0.5 + breath + cheong + chiff) * env
    return mono_pan(s * 0.5 * vel, pan)


def saenghwang(midis, dur, vel=1.0, cutoff=3800.0):
    """Saenghwang (free-reed mouth-organ) cluster pad: nasal pulse-saw voices, wide L/R detune, slow breathing."""
    n = max(1024, int(dur * SR))
    t = tvec(n)
    L = np.zeros(n)
    R = np.zeros(n)
    for i, m in enumerate(midis):
        f0 = mtof(m)
        for d, p in ((-0.0045, -0.7), (0.0045, 0.7)):
            ph = np.cumsum(np.full(n, f0 * (1.0 + d))) / SR + 0.31 * i
            o = pulse_cyc(ph, 0.2 + 0.05 * math.sin(i)) * 0.6 + saw_cyc(ph) * 0.4
            gl, gr = pan_gains(p)
            L += o * gl
            R += o * gr
    sc = 0.5 / max(1, len(midis))
    breathe = 1.0 + 0.10 * np.sin(TAU * 0.23 * t + 0.4)
    L = hp(lp(L * sc * breathe, cutoff), 170.0)
    R = hp(lp(R * sc * breathe, cutoff * 1.04), 170.0)
    env = env_ar(n, min(0.45, dur * 0.3), min(0.6, dur * 0.35), 1.3)
    return np.stack([L * env, R * env], axis=1) * vel


# --------------------------------------------------------------------------- FX
def riser(dur, f0=400.0, f1=11000.0, vel=1.0, tonal=None, seed=3):
    n = int(dur * SR)
    rng = rng_of(seed)
    fc = np.geomspace(f0, f1, n)
    nz = np.stack([co.time_varying_lpf(rng.normal(0, 1, n), fc, reso=0.5),
                   co.time_varying_lpf(rng.normal(0, 1, n), fc * 1.03, reso=0.5)], axis=1)
    env = (np.arange(n) / n) ** 2.2
    out = nz * env[:, None] * 0.16
    if tonal:
        fr = mtof(tonal) * 2.0 ** (2.0 * np.arange(n) / n)
        s = co.time_varying_lpf(saw_cyc(np.cumsum(fr) / SR), fc * 0.6, reso=0.3) * env * 0.11
        out += np.stack([s, s], axis=1)
    out *= np.clip(np.arange(n)[::-1] / (0.01 * SR), 0, 1)[:, None]
    return out * (0.45 / (np.abs(out).max() + 1e-9)) * vel


def downlifter(dur=1.6, vel=1.0, seed=4):
    n = int(dur * SR)
    fc = np.geomspace(9000, 300, n)
    nz = co.time_varying_lpf(rng_of(seed).normal(0, 1, n), fc, reso=0.45)
    tt = np.arange(n) / SR
    s = nz * np.exp(-tt * 2.2) * (1.0 - np.exp(-tt * 200.0))
    s = s * (0.4 / (np.abs(s).max() + 1e-9)) * vel
    return np.stack([s, np.roll(s, 40)], axis=1)


def impact(vel=1.0, tune=36.0, length=1.4):
    """Cinematic sub drop + noise burst for section hits."""
    n = int(length * SR)
    t = tvec(n)
    f = tune + 60.0 * np.exp(-t * 6.0)
    sub = np.sin(TAU * np.cumsum(f) / SR) * np.exp(-t * 2.6) * np.clip(t * 600, 0, 1)
    nz = lp(rng_of(12).normal(0, 1, n), 2500) * np.exp(-t * 6.0) * 0.22
    s = (sub * 0.7 + nz) * vel
    return np.stack([s, np.roll(s, 30)], axis=1)


def reverse_swell(x, vel=1.0):
    y = x[::-1]
    return y * (np.linspace(0, 1, len(y)) ** 1.7)[:, None] * vel


def tuned_snare(key_pc, seed=5):
    """Snare whose tonal shell sits on the key's tonic (nearest to ~178 Hz) instead of an arbitrary pitch."""
    midi = 50 + ((key_pc - 50) % 12)
    return snare_break(1.0, seed=seed, pitch=mtof(midi) / 178.0)


def tuned_toms(tonic):
    """Four toms outlining the minor/major triad around the tonic (5th below, 3rd below, tonic, 5th below tonic)."""
    return [tom(mtof(m), 1.0) for m in (tonic - 5, tonic - 9, tonic - 12, tonic - 17)]


def tuned_clanks(tonic):
    return [clank(mtof(tonic + 12 + o), 1.0, pan=p, seed=i) for i, (o, p) in enumerate(((0, -0.4), (7, 0.4), (12, 0.1)))]


def master_loop(x, target_rms_db=-13.5, pad_s=1.5):
    """Mastering v2 chain applied to a wrap-padded copy (tail + body + head) and cropped back, so every filter,
    compressor and limiter state is continuous across the loop point -> sample-accurate seamless loop
    (no seam crossfade needed: the buses are already circular)."""
    L = int(pad_s * SR)
    x = np.asarray(x, dtype=np.float64)
    padded = np.concatenate([x[-L:], x, x[:L]], axis=0)
    out = co.master_chain(padded, target_rms_db=target_rms_db)
    return out[L:-L]
