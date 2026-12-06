"""
Immortal Blades Tournament — Studio Soundtrack & Combat SFX Synthesizer / Mixer / Masterer
Track: "Sanctum of Immortal Blades (Crimson Pulse)"
Format: 44,100 Hz, 16-bit Stereo PCM WAV (seamless loop with circular reverb/delay wrap)
Tempo: 138 BPM, 80 bars (~139.13s)
Style: Breakbeat / Progressive Techno / Hard Techno / Trance (Daft Punk, Frank Klepacki,
       Lazerhawk, Sonic Mayhem / Quake III, Tekken 6, Payday 2 Assault, Touhou rhythmic craft)
Theory: D Minor with Korean Gyemyeonjo / Harmonic Minor / Baroque counterpoint + deliberate
        key modulation to F Minor in the Bridge (Bars 41-56) with A7 dominant pivot back to Dm.
"""
import math
import os
import wave
import numpy as np
from scipy import signal

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
AUDIO_DIR = os.path.join(ROOT, "assets", "audio")
SFX_DIR = os.path.join(AUDIO_DIR, "sfx")

SR = 44100
BPM = 138.0
BEAT_SEC = 60.0 / BPM
BAR_SEC = BEAT_SEC * 4.0
STEP_SEC = BEAT_SEC / 4.0  # 16th note
NUM_BARS = 80
TOTAL_STEPS = NUM_BARS * 16
TOTAL_SAMPLES = int(round(NUM_BARS * BAR_SEC * SR))


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def save_wav_16bit_stereo(path: str, stereo: np.ndarray, sr: int = SR):
    """Write float stereo [-1..1] shape (N, 2) to crisp 16-bit PCM WAV."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    clipped = np.clip(stereo, -0.999, 0.999)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def save_flac_16bit_stereo(path: str, stereo: np.ndarray, sr: int = SR):
    """Lossless 16-bit FLAC (keeps the 300 MB repo budget); pygame.mixer streams it natively."""
    import soundfile as sf
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, np.clip(stereo, -0.999, 0.999).astype(np.float32), sr, subtype="PCM_16", format="FLAC")


def butter_filter(sig: np.ndarray, cutoff_hz: float, btype: str = "low", order: int = 2) -> np.ndarray:
    nyq = SR * 0.5
    wc = np.clip(cutoff_hz / nyq, 0.0005, 0.985)
    b, a = signal.butter(order, wc, btype=btype)
    if sig.ndim == 2:
        return np.stack([signal.lfilter(b, a, sig[:, 0]), signal.lfilter(b, a, sig[:, 1])], axis=1)
    return signal.lfilter(b, a, sig)


def time_varying_lpf(mono: np.ndarray, cutoff_arr: np.ndarray, reso: float = 0.25) -> np.ndarray:
    """Fast chunked resonant 2-pole low-pass filter for expressive analog synth sweeps!"""
    n = len(mono)
    out = np.zeros(n, dtype=np.float64)
    blk = 256
    nyq = SR * 0.5
    zi = np.zeros(2, dtype=np.float64)
    q = 0.707 + reso * 3.8
    for i in range(0, n, blk):
        j = min(n, i + blk)
        fc = float(np.clip(cutoff_arr[i], 65.0, nyq * 0.88))
        w0 = 2.0 * math.pi * fc / SR
        cw = math.cos(w0)
        sw = math.sin(w0)
        alpha = sw / (2.0 * q)
        b0 = (1.0 - cw) * 0.5
        b1 = 1.0 - cw
        b2 = (1.0 - cw) * 0.5
        a0 = 1.0 + alpha
        a1 = -2.0 * cw
        a2 = 1.0 - alpha
        b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
        a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
        y, zi = signal.lfilter(b, a, mono[i:j], zi=zi)
        out[i:j] = y
    return out


def mix_add(buf: np.ndarray, start_idx: int, chunk: np.ndarray, wrap: bool = True):
    """Add stereo chunk into stereo buffer with seamless circular loop wrap."""
    N = len(buf)
    L = len(chunk)
    s = start_idx % N if wrap else start_idx
    if not wrap and s >= N:
        return
    if s + L <= N:
        buf[s:s + L] += chunk
    elif wrap:
        first = N - s
        buf[s:N] += chunk[:first]
        rem = L - first
        buf[:min(rem, N)] += chunk[first:first + min(rem, N)]
    else:
        buf[s:N] += chunk[:N - s]


def pan_mono(mono: np.ndarray, pan: float = 0.0) -> np.ndarray:
    """Equal-power stereo panning (-1 = left, 0 = center, +1 = right)."""
    ang = (np.clip(pan, -1.0, 1.0) + 1.0) * (math.pi * 0.25)
    return np.stack([mono * math.cos(ang), mono * math.sin(ang)], axis=1)


# ---------- Studio Drum & Percussion Synthesizers ----------

def synth_kick(vel: float = 1.0, punch: float = 1.0) -> np.ndarray:
    """Hard-techno / Daft Punk punchy centered 909+sub kick."""
    dur = int(0.36 * SR)
    t = np.arange(dur, dtype=np.float64) / SR
    # Fast pitch sweep 195Hz -> 48Hz -> 38Hz
    freq = 40.0 + 165.0 * np.exp(-t * 36.0) + 28.0 * np.exp(-t * 9.0)
    phase = 2.0 * math.pi * np.cumsum(freq) / SR
    body = np.sin(phase) * np.exp(-t * 8.2)
    # Crisp transient click
    click = np.sin(2.0 * math.pi * 2400.0 * t) * np.exp(-t * 280.0) * 0.42 * punch
    noise_atk = np.random.default_rng(1).normal(0, 1, dur) * np.exp(-t * 240.0) * 0.14
    s = np.tanh((body * 1.45 + click + noise_atk) * (1.15 * punch)) * 0.92 * vel
    s *= (1.0 - np.exp(-t * 1600.0))  # click-free attack
    return np.stack([s, s], axis=1)  # Strictly centered mono!


def synth_snare(vel: float = 1.0, tight: bool = False, seed: int = 10) -> np.ndarray:
    """Aggressive breakbeat / industrial snare with tonal body + crisp resonant wire snap."""
    rng = np.random.default_rng(seed)
    dur = int((0.18 if tight else 0.28) * SR)
    t = np.arange(dur, dtype=np.float64) / SR
    # Tonal shell pitch drop 260Hz -> 165Hz
    f = 162.0 + 115.0 * np.exp(-t * 48.0)
    body = np.sin(2.0 * math.pi * np.cumsum(f) / SR) * np.exp(-t * (22.0 if tight else 14.0)) * 0.72
    noise = rng.normal(0.0, 1.0, dur)
    wire = butter_filter(noise, 1450.0, "high", 2) * np.exp(-t * (26.0 if tight else 12.5)) * 0.85
    crack = butter_filter(noise, 3800.0, "high", 2) * np.exp(-t * 95.0) * 0.48
    s = np.tanh((body + wire + crack) * 1.25) * 0.76 * vel
    # Subtle stereo width on wire only, centered body
    wire_r = butter_filter(rng.normal(0.0, 1.0, dur), 1600.0, "high", 2) * np.exp(-t * (26.0 if tight else 12.5)) * 0.25 * vel
    return np.stack([s + wire_r * 0.25, s - wire_r * 0.25], axis=1)


def synth_hihat(vel: float = 1.0, open_hh: bool = False, pan: float = 0.15, seed: int = 20) -> np.ndarray:
    """Metallic 808/909 + industrial breakbeat cymbal hi-hat."""
    rng = np.random.default_rng(seed)
    dur = int((0.26 if open_hh else 0.065) * SR)
    t = np.arange(dur, dtype=np.float64) / SR
    # Classic metallic inharmonic square-wave cluster + bright filtered noise
    ratios = [205.3, 304.4, 369.6, 522.7, 540.0, 800.0]
    metal = np.zeros(dur, dtype=np.float64)
    for r in ratios:
        metal += np.sign(np.sin(2.0 * math.pi * r * 10.5 * t))
    metal *= (1.0 / len(ratios)) * 0.45
    noise = rng.normal(0, 1, dur) * 0.70
    hp = butter_filter(metal + noise, 6200.0, "high", 2)
    env = np.exp(-t * (9.5 if open_hh else 58.0)) * (1.0 - np.exp(-t * 2200.0))
    return pan_mono(hp * env * 0.36 * vel, pan)


def synth_crash(vel: float = 0.85) -> np.ndarray:
    rng = np.random.default_rng(99)
    dur = int(1.95 * SR)
    t = np.arange(dur, dtype=np.float64) / SR
    nl = butter_filter(rng.normal(0, 1, dur), 4200.0, "high", 2)
    nr = butter_filter(rng.normal(0, 1, dur), 4500.0, "high", 2)
    env = np.exp(-t * 1.9) * (1.0 - np.exp(-t * 450.0))
    return np.stack([nl * env, nr * env], axis=1) * 0.32 * vel


def synth_temple_bell(midi_note: int = 50, vel: float = 0.85) -> np.ndarray:
    """Atmospheric Korean cast-bronze temple bell (Beomjong) with warm beating inharmonic partials!"""
    dur = int(3.4 * SR)
    t = np.arange(dur, dtype=np.float64) / SR
    f0 = midi_to_hz(midi_note)
    # Authentic Korean bell partial ratios + signature slow beat (*Maeknori* pulsing!)
    partials = [(1.0, 1.0, 0.75), (2.01, 0.52, 1.15), (2.76, 0.36, 1.8), (4.07, 0.24, 2.6), (5.43, 0.14, 3.8)]
    L = np.zeros(dur, dtype=np.float64)
    R = np.zeros(dur, dtype=np.float64)
    beat = 0.82 + 0.18 * np.sin(2.0 * math.pi * 2.15 * t)
    for mult, amp, dec in partials:
        env = np.exp(-t * dec) * (1.0 - np.exp(-t * 320.0))
        L += np.sin(2.0 * math.pi * f0 * mult * t) * amp * env
        R += np.sin(2.0 * math.pi * (f0 * mult + 0.65) * t + 0.4) * amp * env
    # Soft mallet strike
    mallet = np.sin(2.0 * math.pi * f0 * 3.2 * t) * np.exp(-t * 55.0) * 0.35
    return np.stack([(L + mallet) * beat, (R + mallet) * beat], axis=1) * 0.28 * vel


# ---------- Expressive Warm Detuned Synth Voices ----------

import ost_voices as _ov

def polyblep_saw(phase: np.ndarray) -> np.ndarray:
    """True band-limited PolyBLEP analog sawtooth oscillator in [-1..1] (zero aliasing)."""
    return _ov.saw_cyc(phase)


def synth_bass_note(midi: float, dur_s: float, vel: float = 1.0, cutoff: float = 900.0, acid: float = 0.0, reso: float = 0.35) -> np.ndarray:
    """Centered analog-warm locked groove bass (sub sine + detuned saw/square + resonant filter envelope)."""
    n = max(64, int(dur_s * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(midi)
    # Slight warm analog pitch settle
    f_t = f0 * (1.0 + 0.008 * np.exp(-t * 85.0))
    ph1 = np.cumsum(f_t) / SR
    ph2 = np.cumsum(f_t * 1.0045) / SR
    ph_sub = np.cumsum(f_t * 0.5) / SR

    saw = 0.55 * polyblep_saw(ph1) + 0.45 * polyblep_saw(ph2)
    sq = np.sign(np.sin(2.0 * math.pi * ph1)) * 0.28
    sub = np.sin(2.0 * math.pi * ph_sub) * 0.72

    # Snappy filter envelope
    f_env = cutoff * (0.35 + 1.85 * np.exp(-t * (11.0 if acid > 0.3 else 16.0)))
    if acid > 0.0:
        raw = saw * 0.85 + sq * 0.45
        filt = time_varying_lpf(raw, f_env * (1.0 + acid * 1.4), reso=min(0.86, reso + acid * 0.45))
        filt = np.tanh(filt * (1.6 + acid * 1.3))
    else:
        filt = time_varying_lpf(saw + sq, f_env, reso=reso)
        filt = np.tanh(filt * 1.25)

    amp_env = (1.0 - np.exp(-t * 420.0)) * np.exp(-t * 3.8)
    rel = min(n, int(0.015 * SR))
    amp_env[-rel:] *= np.linspace(1.0, 0.0, rel)
    mono = (sub * 0.58 + filt * 0.65) * amp_env * 0.58 * vel
    return np.stack([mono, mono], axis=1)  # Bass strictly centered!


def synth_lead_note(
    midi: float,
    dur_s: float,
    vel: float = 1.0,
    bright: float = 1.0,
    octave_layer: bool = False,
    pan: float = 0.0,
    mode: str = "supersaw",
) -> np.ndarray:
    """
    Expressive Daft Punk / Lazerhawk / Touhou supersaw + FM blade lead OR Korean bowed Haegeum-synth!
    Warm detuned stereo oscillators, subtle pitch vibrato, filter envelope, click-free ADSR.
    """
    n = max(64, int(dur_s * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(midi)
    # Expressive vibrato blooming slightly after attack
    vib_depth = 0.0045 if mode == "supersaw" else 0.012
    vib = 1.0 + vib_depth * np.sin(2.0 * math.pi * 5.6 * t) * np.clip((t - 0.07) * 5.0, 0.0, 1.0)
    f_t = f0 * vib

    if mode == "haegeum":
        # Bowed Korean modal bridge voice: warm expressive FM-formant tone with slide-in!
        slide = 1.0 - 0.035 * np.exp(-t * 28.0)
        ph = np.cumsum(f_t * slide) / SR
        mod = np.sin(2.0 * math.pi * ph * 2.0) * (1.4 + 0.6 * np.sin(2.0 * math.pi * 4.5 * t))
        sig = np.sin(2.0 * math.pi * ph + mod) * 0.65 + polyblep_saw(ph) * 0.25
        filt = time_varying_lpf(sig, np.full(n, 2400.0 * bright), reso=0.35)
        env = (1.0 - np.exp(-t * 22.0)) * np.exp(-t * 1.1)
        rel = min(n, int(0.03 * SR))
        env[-rel:] *= np.linspace(1.0, 0.0, rel)
        return pan_mono(filt * env * 0.42 * vel, pan)

    # 5-voice detuned stereo supersaw + subtle crisp FM blade shimmer!
    detunes = [-0.011, -0.005, 0.0, 0.005, 0.011]
    pans = [-0.65, -0.32, 0.0, 0.32, 0.65]
    L = np.zeros(n, dtype=np.float64)
    R = np.zeros(n, dtype=np.float64)
    for dt, pn in zip(detunes, pans):
        ph = np.cumsum(f_t * (1.0 + dt)) / SR + abs(dt) * 17.0
        osc = polyblep_saw(ph)
        if octave_layer:
            osc = osc * 0.72 + polyblep_saw(ph * 2.0) * 0.34
        ang = (np.clip(pn + pan * 0.4, -1.0, 1.0) + 1.0) * (math.pi * 0.25)
        L += osc * math.cos(ang)
        R += osc * math.sin(ang)
    L *= 0.26
    R *= 0.26
    # Subtle FM glassy blade transient
    ph0 = np.cumsum(f_t) / SR
    fm = np.sin(2.0 * math.pi * ph0 + 1.8 * np.exp(-t * 18.0) * np.sin(2.0 * math.pi * ph0 * 3.0)) * 0.24
    L += fm
    R += fm

    fc_arr = (1600.0 + 3600.0 * np.exp(-t * 7.5)) * bright
    L = time_varying_lpf(L, fc_arr, reso=0.22)
    R = time_varying_lpf(R, fc_arr, reso=0.22)
    # High-pass to keep bass lane spotless
    L = butter_filter(L, 210.0, "high", 2)
    R = butter_filter(R, 210.0, "high", 2)

    env = (1.0 - np.exp(-t * 240.0)) * (0.72 + 0.28 * np.exp(-t * 4.5))
    rel = min(n, int(0.025 * SR))
    env[-rel:] *= np.linspace(1.0, 0.0, rel)
    return np.stack([L * env, R * env], axis=1) * 0.38 * vel


def synth_arp_pluck(midi: float, dur_s: float, vel: float = 0.7, cutoff: float = 2200.0, pan: float = 0.0) -> np.ndarray:
    """Crisp Baroque/Touhou/Klepacki rhythmic 16th-note metallic synth pluck."""
    n = max(64, int(dur_s * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(midi)
    ph1 = f0 * t
    ph2 = f0 * 1.003 * t
    raw = 0.55 * polyblep_saw(ph1) + 0.45 * np.sign(np.sin(2.0 * math.pi * ph2)) * 0.55
    fc = np.clip(cutoff * (0.28 + 1.6 * np.exp(-t * 24.0)), 250.0, 9500.0)
    sig = time_varying_lpf(raw, fc, reso=0.38)
    sig = butter_filter(sig, 240.0, "high", 2)
    env = (1.0 - np.exp(-t * 500.0)) * np.exp(-t * 11.5)
    rel = min(n, int(0.012 * SR))
    env[-rel:] *= np.linspace(1.0, 0.0, rel)
    return pan_mono(sig * env * 0.32 * vel, pan)


def synth_wide_pad_chord(midi_notes: list, dur_s: float, vel: float = 0.55, cutoff: float = 1650.0) -> np.ndarray:
    """Lush wide-stereo Gothic cathedral synth string/choir pad (wide stereo image!)."""
    n = max(128, int(dur_s * SR))
    t = np.arange(n, dtype=np.float64) / SR
    L = np.zeros(n, dtype=np.float64)
    R = np.zeros(n, dtype=np.float64)
    for idx, m in enumerate(midi_notes):
        f0 = midi_to_hz(m)
        for det, side in [(-0.009, -0.85), (-0.003, -0.35), (0.003, 0.35), (0.009, 0.85)]:
            lfo = 1.0 + 0.002 * np.sin(2.0 * math.pi * (0.35 + idx * 0.11) * t + det * 90)
            ph = np.cumsum(f0 * (1.0 + det) * lfo) / SR
            osc = polyblep_saw(ph) * 0.65 + np.sin(2.0 * math.pi * ph) * 0.35
            ang = (side + 1.0) * (math.pi * 0.25)
            L += osc * math.cos(ang)
            R += osc * math.sin(ang)
    scale = 0.14 / max(1, len(midi_notes))
    L = butter_filter(butter_filter(L * scale, cutoff, "low", 2), 190.0, "high", 2)
    R = butter_filter(butter_filter(R * scale, cutoff * 1.06, "low", 2), 190.0, "high", 2)
    # Smooth swell fade-in/out
    atk = min(n // 3, int(0.45 * SR))
    rel = min(n // 3, int(0.55 * SR))
    env = np.ones(n, dtype=np.float64)
    env[:atk] = np.linspace(0.0, 1.0, atk) ** 1.3
    env[-rel:] = np.linspace(1.0, 0.0, rel) ** 1.3
    return np.stack([L * env, R * env], axis=1) * vel


# ---------- Studio Effects Sends (Ping-Pong Delay, Hall Reverb, Sidechain, Mastering) ----------

def apply_pingpong_delay(stereo: np.ndarray, mix: float = 0.24, fb: float = 0.36) -> np.ndarray:
    """Tempo-synced dotted-8th L / 8th R ping-pong stereo delay with circular loop wrap!"""
    N = len(stereo)
    dL = int(round(STEP_SEC * 3 * SR))  # dotted 8th
    dR = int(round(STEP_SEC * 2 * SR))  # 8th
    wet = np.zeros_like(stereo)
    tap = stereo.copy()
    gain = fb
    for k in range(1, 6):
        shiftL = (dL * k) % N
        shiftR = (dR * k) % N
        if k % 2 == 1:
            wet[:, 0] += np.roll(tap[:, 1], shiftL) * gain
            wet[:, 1] += np.roll(tap[:, 0], shiftR) * gain
        else:
            wet[:, 0] += np.roll(tap[:, 0], shiftL) * gain
            wet[:, 1] += np.roll(tap[:, 1], shiftR) * gain
        gain *= fb
    wet = butter_filter(butter_filter(wet, 3600.0, "low", 2), 280.0, "high", 2)
    return stereo + wet * mix


def apply_cathedral_reverb(stereo: np.ndarray, mix: float = 0.22) -> np.ndarray:
    """Lush wide stereo cathedral reverb via circular FFT convolution with decaying stereo noise IR!"""
    rng = np.random.default_rng(2026)
    ir_len = int(1.65 * SR)
    t = np.arange(ir_len, dtype=np.float64) / SR
    env = np.exp(-t * 3.1) * (1.0 - np.exp(-t * 90.0))
    ir_l = butter_filter(rng.normal(0, 1, ir_len) * env, 4600.0, "low", 2)
    ir_r = butter_filter(rng.normal(0, 1, ir_len) * env, 4300.0, "low", 2)
    # Normalize IR energy
    ir_l /= (np.sqrt(np.sum(ir_l ** 2)) + 1e-9)
    ir_r /= (np.sqrt(np.sum(ir_r ** 2)) + 1e-9)

    N = len(stereo)
    # Circular convolution wraps the reverb tail smoothly back into Bar 1 -> 100% SEAMLESS LOOP!
    pad_n = 1 << (N - 1).bit_length()
    # Exact circular convolution length N using rfft(N) directly (fast enough in numpy/scipy for 6.1M samples!)
    wet = np.zeros_like(stereo)
    for ch, ir in enumerate([ir_l, ir_r]):
        H = np.fft.rfft(ir, n=N)
        X = np.fft.rfft(stereo[:, ch], n=N)
        wet[:, ch] = np.fft.irfft(X * H, n=N)
    wet = butter_filter(wet, 240.0, "high", 2)
    return stereo + wet * mix


def build_sidechain_envelope(kick_steps: list) -> np.ndarray:
    """Smooth Daft Punk / Lazerhawk rhythmic ducking envelope triggered by every kick hit."""
    env = np.ones(TOTAL_SAMPLES, dtype=np.float64)
    duck_len = int(0.19 * SR)
    t = np.arange(duck_len, dtype=np.float64) / SR
    curve = 1.0 - 0.62 * np.exp(-t * 16.0) * (1.0 - np.exp(-t * 600.0))
    for st in kick_steps:
        idx = int(round(st * STEP_SEC * SR)) % TOTAL_SAMPLES
        end = min(TOTAL_SAMPLES, idx + duck_len)
        env[idx:end] = np.minimum(env[idx:end], curve[:end - idx])
    return env



def _stereo_widen_bus(bus: np.ndarray, delay_ms: float = 10.5, width: float = 1.38) -> np.ndarray:
    """Studio Haas/mid-side stereo spread on melodic & pad buses (high-passed >180 Hz so bass stays locked mono)."""
    d = int(round(delay_ms * 0.001 * SR))
    hi = np.stack([butter_filter(bus[:, c], 180.0, "high", 2) for c in range(2)], axis=1)
    lo = bus - hi
    hi_w = np.stack([hi[:, 0], np.roll(hi[:, 1], d)], axis=1)
    m = 0.5 * (hi_w[:, 0] + hi_w[:, 1])
    sd = 0.5 * (hi_w[:, 0] - hi_w[:, 1]) * width
    return lo + np.stack([m + sd, m - sd], axis=1)


def master_chain(master: np.ndarray, target_rms_db: float = -12.8) -> np.ndarray:
    """Studio Mastering v3 (Daft Punk / Lazerhawk / Frank Klepacki standard):
    wrap-padded zero-click loop processing, tight sub control, mud carve, rich mid/hi-mid
    harmonic clarity, controlled silk air, strict <150 Hz mono bass, lush stereo highs,
    analog bus saturation, musical glue compression, and -0.80 dBFS look-ahead limiter."""
    from scipy.ndimage import maximum_filter1d
    n = len(master)
    pad = int(1.5 * SR)
    x = np.concatenate([master[-pad:], master, master[:pad]], axis=0)

    # 1. Subsonic DC/rumble filter (30 Hz) + gentle sub taming below 68 Hz so melodic mids & punch breathe!
    x = butter_filter(x, 30.0, "high", 2)
    sub = np.stack([butter_filter(x[:, c], 68.0, "low", 2) for c in range(2)], axis=1)
    x = x - 0.22 * sub

    # 2. Surgical low-mid mud carve (210-380 Hz) + rich melodic mid/hi-mid presence (500-3800 Hz) + subtle silk air
    mud = _ov.bp(x, 210.0, 380.0, 2)
    pres = _ov.bp(x, 500.0, 3800.0, 2)
    hi_tame = np.stack([butter_filter(x[:, c], 11500.0, "high", 2) for c in range(2)], axis=1)
    x = x - 0.24 * mud + 0.42 * pres - 0.22 * hi_tame

    # 3. Mid/Side studio imaging: rock-solid mono below 155 Hz (<0.02 side/mid), lush wide stereo above 180 Hz!
    m = 0.5 * (x[:, 0] + x[:, 1])
    sd = 0.5 * (x[:, 0] - x[:, 1])
    sd_hi = butter_filter(sd, 175.0, "high", 3)
    sd = sd_hi * 1.08
    x = np.stack([m + sd, m - sd], axis=1)

    # 4. Warm analog bus saturation + RMS glue compression
    x = np.tanh(x * 0.72) / 0.70
    win = int(0.032 * SR)
    rms = np.sqrt(np.convolve(np.mean(x ** 2, axis=1), np.ones(win) / win, mode="same") + 1e-10)
    thresh, ratio = 0.28, 2.1
    x *= np.where(rms > thresh, (thresh + (rms - thresh) / ratio) / (rms + 1e-10), 1.0)[:, None]

    # 5. Slice exact wrap-padded loop window -> 100% sample-continuous click-free loop seam!
    x = x[pad:pad + n]
    x -= x.mean(axis=0, keepdims=True)
    cur = float(np.sqrt(np.mean(x ** 2)))
    x *= (10 ** (target_rms_db / 20.0)) / (cur + 1e-9)

    # 6. Transparent wrap-aware look-ahead peak limiter (ceiling -0.80 dBFS)
    ceil = 0.912
    for _ in range(2):
        pk = maximum_filter1d(np.max(np.abs(x), axis=1), size=int(0.004 * SR), mode="wrap")
        g = np.minimum(1.0, ceil / (pk + 1e-9))
        k = int(0.003 * SR) | 1
        g = np.convolve(np.pad(g, (k // 2, k // 2), mode="wrap"), np.hanning(k) / np.hanning(k).sum(), mode="valid")
        x = x * np.minimum(1.0, g)[:, None]
    # Tiny 64-sample cosine seam blend guarantees <0.03 sample step with zero audible click
    xf = 64
    f_c = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, xf)))[:, None]
    x[:xf] = x[-xf:] * (1.0 - f_c) + x[:xf] * f_c
    return np.clip(x, -ceil, ceil)


def add_transition_fx(fx_bus: np.ndarray, bars, bar_sec: float, crash: np.ndarray):
    """Reverse-crash swells + pitch-dropping sub impacts landing on the downbeat of structural bars."""
    for bar in bars:
        pos = int(round(bar * bar_sec * SR))
        rev = crash[::-1] * np.linspace(0.0, 1.0, len(crash))[:, None] ** 1.6
        mix_add(fx_bus, pos - len(rev), rev * 0.55)
        n = int(0.95 * SR)
        t = np.arange(n) / SR
        f = 38.0 + 52.0 * np.exp(-t * 7.0)
        ph = 2 * np.pi * np.cumsum(f) / SR
        imp = np.sin(ph) * np.exp(-t * 3.2) * np.clip(t * 400, 0, 1) * 0.55
        mix_add(fx_bus, pos, np.stack([imp, imp], axis=1))


def compose_main_soundtrack():
    print("[OST] Composing 'Sanctum of Immortal Blades (Crimson Pulse)' — 138 BPM, 80 bars, 44.1kHz Stereo...")
    rng = np.random.default_rng(138)

    drums_bus = np.zeros((TOTAL_SAMPLES, 2), dtype=np.float64)
    bass_bus = np.zeros((TOTAL_SAMPLES, 2), dtype=np.float64)
    lead_bus = np.zeros((TOTAL_SAMPLES, 2), dtype=np.float64)
    arp_bus = np.zeros((TOTAL_SAMPLES, 2), dtype=np.float64)
    pad_bus = np.zeros((TOTAL_SAMPLES, 2), dtype=np.float64)
    fx_bus = np.zeros((TOTAL_SAMPLES, 2), dtype=np.float64)

    # Chord Progressions per 4-bar / 8-bar section!
    # Bars 0..7   (Intro, D minor):      Dm | Dm | Bb | A7 | Dm | Gm | Bb | A7
    # Bars 8..23  (Sec A, D minor):      Dm | Bb | C  | A7 (x4, variation on bar 15/23)
    # Bars 24..39 (Sec B, Rave Drive):   Dm | F  | Gm | A7 | Bb | C  | Gm | A7 (x2)
    # Bars 40..55 (Bridge MODULATION -> F MINOR!!): Fm | Db | Eb | C7 | Fm | Bbm | Db | C7 -> Fm | Db | Eb | C7 | Bbm | Gm7b5 | A7 | A7
    # Bars 56..71 (Sec C Climax, Dm):    Dm | Bb | C  | Dm | Gm | F  | Bb | A7 (x2 — heroic reharmonisation!)
    # Bars 72..79 (Outro Loop Bridge):   Dm | Bb | Gm | A7 | Dm | Dm | Bb | A7
    CHORD_VOICINGS = {
        "Dm":    ([50, 57, 62, 65, 69], 38),
        "Bb":    ([46, 53, 58, 62, 65], 34),
        "C":     ([48, 55, 60, 64, 67], 36),
        "A7":    ([45, 52, 57, 61, 67], 33),
        "Gm":    ([43, 50, 55, 58, 62], 43),
        "F":     ([41, 48, 53, 57, 60], 41),
        # Modulated F Minor palette!
        "Fm":    ([41, 48, 53, 56, 60], 41),
        "Db":    ([37, 44, 49, 53, 56], 37),
        "Eb":    ([39, 46, 51, 55, 58], 39),
        "C7":    ([48, 55, 60, 64, 70], 36),
        "Bbm":   ([46, 53, 58, 61, 65], 34),
        "Gm7b5": ([43, 49, 53, 58, 62], 43),
    }
    prog = (
        ["Dm", "Dm", "Bb", "A7", "Dm", "Gm", "Bb", "A7"]                                # Bars 0..7   Intro
        + ["Dm", "Bb", "C", "A7", "Dm", "Bb", "Gm", "A7"] * 2                           # Bars 8..23  Sec A
        + ["Dm", "F", "Gm", "A7", "Bb", "C", "Gm", "A7"] * 2                            # Bars 24..39 Sec B
        + ["Fm", "Db", "Eb", "C7", "Fm", "Bbm", "Db", "C7",                             # Bars 40..47 Bridge (F min!)
           "Fm", "Db", "Eb", "C7", "Bbm", "Gm7b5", "A7", "A7"]                          # Bars 48..55 Bridge Build -> A7 pivot!
        + ["Dm", "Bb", "C", "Dm", "Gm", "F", "Bb", "A7"] * 2                            # Bars 56..71 Sec C Climax
        + ["Dm", "Bb", "Gm", "A7", "Dm", "Dm", "Bb", "A7"]                              # Bars 72..79 Outro -> Loop
    )
    assert len(prog) == NUM_BARS

    # Pre-render reusable drum voices for crisp performance + slight velocity/timing humanization
    kick_steps_all = []
    bell_dm = synth_temple_bell(50, vel=0.90)
    bell_fm = synth_temple_bell(53, vel=0.92)
    crash_hit = synth_crash(0.90)

    # 1. DRUMS & PERCUSSION (Humanized micro-timing ±6ms, velocity grooves, breakbeat fills!)
    for bar in range(NUM_BARS):
        is_intro = bar < 8
        is_sec_a = 8 <= bar < 24
        is_sec_b = 24 <= bar < 40
        is_br_down = 40 <= bar < 48
        is_br_build = 48 <= bar < 56
        is_climax = 56 <= bar < 72
        is_outro = bar >= 72

        bar_step0 = bar * 16

        # Sacred Korean Temple Bell hits at structural landmarks!
        if bar in (0, 4, 8, 24, 56, 72):
            mix_add(fx_bus, int(bar_step0 * STEP_SEC * SR), bell_dm)
        elif bar in (40, 48):
            mix_add(fx_bus, int(bar_step0 * STEP_SEC * SR), bell_fm)

        # Crash cymbals on major phrase transitions
        if bar in (8, 16, 24, 32, 40, 48, 56, 64, 72):
            mix_add(drums_bus, int(bar_step0 * STEP_SEC * SR), crash_hit * (0.65 if is_br_down else 1.0))

        for s in range(16):
            g_step = bar_step0 + s
            # Humanized micro-timing jitter (slightly looser on hi-hats/ghost snares, tight on kick!)
            hum_ms = rng.uniform(-0.004, 0.004) if s % 4 != 0 else rng.uniform(-0.0012, 0.0012)
            # Subtle 16th-note groove swing on off-16ths
            swing = 0.008 if (s % 2 == 1) else 0.0
            sample_pos = int(round((g_step * STEP_SEC + hum_ms + swing) * SR))

            # KICK PATTERN: Driving 4-on-the-floor + syncopated breakbeat kicks!
            play_kick = False
            k_vel = 1.0
            if is_sec_a or is_sec_b or is_climax:
                if s in (0, 4, 8, 12):
                    play_kick = True
                    k_vel = 1.0 if s in (0, 8) else 0.94
                elif (is_sec_b or is_climax) and s == 14 and (bar % 2 == 1):
                    play_kick = True
                    k_vel = 0.76  # Syncopated rave/breakbeat pickup!
            elif is_br_build:
                # Half-time aggressive Quake III / Payday 2 assault stomp -> accelerating build on bars 54-55!
                if bar < 54 and s in (0, 6, 10):
                    play_kick = True
                    k_vel = 0.96 if s == 0 else 0.80
                elif bar == 54 and s in (0, 4, 8, 12):
                    play_kick = True
                elif bar == 55 and s in (0, 2, 4, 6, 8, 10, 12, 14):
                    play_kick = True
                    k_vel = 0.72 + 0.03 * s
            elif is_intro and bar >= 4:
                if s in (0, 8):
                    play_kick = True
                    k_vel = 0.62 + 0.07 * (bar - 4)
            elif is_outro:
                if s in (0, 4, 8, 12) and bar < 78:
                    play_kick = True
                    k_vel = 0.88 - 0.06 * (bar - 72)

            if play_kick:
                mix_add(drums_bus, sample_pos, synth_kick(k_vel, punch=1.15 if is_climax else 1.0))
                kick_steps_all.append(g_step)

            # BREAKBEAT SNARE + GHOST NOTES + TRANSITION FILLS!
            play_snare = False
            sn_vel = 0.0
            sn_tight = False
            if is_sec_a or is_sec_b or is_climax or (is_outro and bar < 78):
                if s in (4, 12):
                    play_snare, sn_vel = True, 0.95
                elif s in (7, 9, 15) and (bar % 2 == 1 or is_climax):
                    # Classic Amen/breakbeat ghost snare syncopation!
                    play_snare, sn_vel, sn_tight = True, 0.42 if s != 15 else 0.56, True
            elif is_br_build:
                if bar < 54 and s == 8:
                    play_snare, sn_vel = True, 1.0
                elif bar == 55 and s >= 8:
                    play_snare, sn_vel, sn_tight = True, 0.55 + 0.05 * (s - 8), True
            elif is_intro and bar == 7 and s >= 10:
                play_snare, sn_vel, sn_tight = True, 0.45 + 0.08 * (s - 10), True

            # Energetic breakbeat roll fill at end of every 8-bar phrase!
            if (bar % 8 == 7) and not is_br_down and s in (11, 13, 14, 15):
                play_snare, sn_vel, sn_tight = True, 0.52 + 0.11 * (s - 11), True

            if play_snare:
                mix_add(drums_bus, sample_pos, synth_snare(sn_vel, tight=sn_tight, seed=1000 + g_step))

            # HI-HATS (16th-note humanized shimmer + offbeat open rave hats!)
            if not is_br_down:
                if s % 4 == 2 and (is_sec_a or is_sec_b or is_climax or is_outro):
                    # Driving techno open offbeat hat
                    mix_add(drums_bus, sample_pos, synth_hihat(0.74 if is_climax else 0.58, open_hh=True, pan=0.22, seed=2000 + g_step))
                elif (is_sec_b or is_climax or is_sec_a or (is_intro and bar >= 2)):
                    hv = (0.48 if s % 2 == 0 else 0.28) * (0.5 + 0.5 * (bar / 8.0) if is_intro else 1.0)
                    pan_h = -0.25 if s % 2 == 0 else 0.28
                    mix_add(drums_bus, sample_pos, synth_hihat(hv, open_hh=False, pan=pan_h, seed=3000 + g_step))

    # 2. LOCKED ROLLING BASSLINE + TB-303 ACID LINE + WIDE GOTHIC PADS + HYPNOTIC KLEPACKI OSTINATO!
    for bar in range(NUM_BARS):
        cname = prog[bar]
        voicing, root_m = CHORD_VOICINGS[cname]
        bar_pos = int(round(bar * BAR_SEC * SR))

        # Wide Cathedral Stereo Pads (all sections except tight percussion cuts)
        pad_cut = 1100.0
        pad_vel = 0.50
        if bar < 8:
            pad_cut = 650.0 + bar * 140.0
            pad_vel = 0.56
        elif 40 <= bar < 56:
            pad_cut = 1650.0 + (bar - 40) * 110.0  # Rich blooming F-minor bridge!
            pad_vel = 0.72
        elif 56 <= bar < 72:
            pad_cut = 2300.0
            pad_vel = 0.60
        elif bar >= 72:
            pad_cut = 1650.0 - (bar - 72) * 125.0
            pad_vel = 0.48
        mix_add(pad_bus, bar_pos, synth_wide_pad_chord(voicing, BAR_SEC * 1.06, vel=pad_vel, cutoff=pad_cut))

        # Locked Groove 16th-Note Rolling Bassline (Daft Punk / Lazerhawk / Klepacki pulse!)
        if not (40 <= bar < 48):
            # Syncopated pumping octave bass pattern
            bass_pat = [
                (0, 0, 1.0), (2, 12, 0.72), (3, 0, 0.85),
                (5, 0, 0.78), (6, 12, 0.88), (8, 0, 0.96),
                (10, 7, 0.76), (11, 0, 0.84), (13, 12, 0.80), (14, 10, 0.86)
            ]
            acid_amt = 0.65 if (24 <= bar < 40 or 56 <= bar < 72) else (0.28 if bar >= 48 else 0.12)
            base_cut = 680.0 + (bar % 8) * 115.0 if bar < 8 else (1150.0 + 480.0 * math.sin(bar * 0.45))
            if bar >= 72:
                base_cut = 1250.0 - (bar - 72) * 95.0
            for st_off, semi, bvel in bass_pat:
                pos = int(round((bar * 16 + st_off) * STEP_SEC * SR))
                note_m = root_m + semi
                # Brief intro build ramp
                v_mul = (0.42 + 0.08 * bar) if bar < 8 else (1.0 - 0.08 * (bar - 72) if bar >= 72 else 1.0)
                mix_add(bass_bus, pos, synth_bass_note(note_m, STEP_SEC * 1.35, vel=bvel * v_mul, cutoff=base_cut, acid=acid_amt))

        # Hypnotic Frank Klepacki / Touhou Baroque 16th-Note Counter-Arpeggio!
        if bar < 8 or (24 <= bar < 40) or (48 <= bar < 80):
            arp_notes = [voicing[0] + 12, voicing[2] + 12, voicing[3] + 12, voicing[4] + 12, voicing[3] + 12, voicing[2] + 12, voicing[1] + 12, voicing[4] + 12]
            arp_cut = 820.0 + bar * 260.0 if bar < 8 else (2400.0 + 1100.0 * math.sin(bar * 0.65))
            if bar >= 72:
                arp_cut = 2600.0 - (bar - 72) * 240.0
            for s in range(16):
                if s % 2 == 0 or (24 <= bar < 40) or (56 <= bar < 72):
                    m = arp_notes[s % len(arp_notes)]
                    pan_a = math.sin((bar * 16 + s) * 0.55) * 0.58
                    vel_a = (0.68 if s % 4 == 0 else 0.44) * (0.55 if bar < 8 else 0.85)
                    pos = int(round((bar * 16 + s) * STEP_SEC * SR))
                    mix_add(arp_bus, pos, synth_arp_pluck(m, STEP_SEC * 1.4, vel=vel_a, cutoff=arp_cut, pan=pan_a))

    # 3. MEMORABLE LEAD MELODY — MOTIF X (Korean Gyemyeonjo + Baroque Gothic Anthem!)
    # Returns in 3 distinct evolving forms across Section A, Section B, Modulated F-Minor Bridge, and Climax C!
    # Format: (step_offset_within_8bar_phrase, midi_note, dur_in_steps, velocity)
    # 8 bars = 128 sixteenth steps
    motif_dm_a = [
        # Bar 1-2 (Dm -> Bb): Iconic soaring rhythmic opening hook!
        (0, 74, 3, 1.0), (3, 77, 3, 0.92), (6, 79, 2, 0.88), (8, 81, 4, 1.0), (12, 79, 2, 0.85), (14, 77, 2, 0.84),
        (16, 74, 6, 0.96), (22, 72, 2, 0.82), (24, 70, 4, 0.92), (28, 74, 4, 0.90),
        # Bar 3-4 (C -> A7): Dramatic harmonic-minor C# tension turn!
        (32, 76, 3, 0.95), (35, 79, 3, 0.92), (38, 77, 2, 0.88), (40, 76, 4, 0.94), (44, 74, 2, 0.86), (46, 72, 2, 0.84),
        (48, 73, 6, 1.0), (54, 76, 2, 0.88), (56, 81, 6, 0.98), (62, 79, 2, 0.85),
        # Bar 5-6 (Dm -> Bb): Higher soaring answer!
        (64, 81, 3, 1.0), (67, 84, 3, 0.95), (70, 81, 2, 0.90), (72, 79, 4, 0.95), (76, 77, 2, 0.88), (78, 74, 2, 0.86),
        (80, 77, 6, 0.96), (86, 79, 2, 0.88), (88, 82, 4, 1.0), (92, 81, 4, 0.92),
        # Bar 7-8 (Gm -> A7): Fast Baroque/Touhou descending cascade into cadence!
        (96, 79, 2, 0.94), (98, 77, 2, 0.88), (100, 76, 2, 0.86), (102, 74, 2, 0.88),
        (104, 79, 4, 0.96), (108, 77, 2, 0.88), (110, 76, 2, 0.86),
        (112, 73, 4, 0.98), (116, 76, 2, 0.90), (118, 79, 2, 0.92), (120, 81, 6, 1.0),
    ]

    # Modulated F-Minor Expressive Korean Haegeum-Synth Solo Variation (Bars 40-47, +3 semitones + lyrical ornamentation!)
    motif_fm_bridge = [
        (0, 77, 4, 0.95), (4, 80, 4, 0.90), (8, 82, 4, 0.94), (12, 84, 4, 1.0),
        (16, 80, 6, 0.92), (22, 79, 2, 0.82), (24, 77, 6, 0.90), (30, 75, 2, 0.84),
        (32, 79, 4, 0.94), (36, 82, 4, 0.92), (40, 80, 4, 0.90), (44, 79, 4, 0.88),
        (48, 76, 8, 0.98), (56, 79, 4, 0.90), (60, 84, 4, 0.96),
        (64, 84, 4, 1.0), (68, 87, 4, 0.96), (72, 84, 4, 0.92), (76, 82, 4, 0.90),
        (80, 80, 6, 0.95), (86, 82, 2, 0.88), (88, 85, 4, 1.0), (92, 84, 4, 0.94),
        (96, 80, 4, 0.92), (100, 79, 4, 0.88), (104, 77, 4, 0.90), (108, 75, 4, 0.88),
        (112, 76, 6, 0.98), (118, 79, 2, 0.90), (120, 84, 8, 1.0),
    ]

    # Section C Climax Heroic Octaved Variation (Bars 56-71 — soaring triumphant blade duel climax!)
    motif_climax = [
        (0, 86, 3, 1.0), (3, 89, 3, 0.96), (6, 88, 2, 0.92), (8, 86, 4, 0.98), (12, 84, 2, 0.90), (14, 81, 2, 0.88),
        (16, 82, 6, 1.0), (22, 84, 2, 0.90), (24, 86, 4, 0.98), (28, 81, 4, 0.92),
        (32, 84, 3, 0.96), (35, 86, 3, 0.95), (38, 88, 2, 0.94), (40, 84, 4, 0.96), (44, 81, 4, 0.92),
        (48, 86, 8, 1.0), (56, 84, 4, 0.94), (60, 81, 4, 0.92),
        (64, 79, 3, 0.96), (67, 82, 3, 0.94), (70, 86, 2, 0.96), (72, 84, 4, 0.98), (76, 81, 4, 0.92),
        (80, 81, 3, 0.95), (83, 84, 3, 0.96), (86, 88, 2, 0.94), (88, 89, 6, 1.0), (94, 86, 2, 0.90),
        (96, 86, 2, 0.96), (98, 84, 2, 0.92), (100, 82, 2, 0.92), (102, 81, 2, 0.90),
        (104, 82, 4, 0.98), (108, 81, 2, 0.92), (110, 79, 2, 0.90),
        (112, 81, 4, 1.0), (116, 85, 4, 1.0), (120, 88, 4, 1.0), (124, 85, 4, 0.96),
    ]

    # Place Lead Sections!
    # Sec A part 2 (Bars 16..23): First statement of Motif X
    for st, m, dur, vel in motif_dm_a:
        pos = int(round((16 * 16 + st) * STEP_SEC * SR))
        mix_add(lead_bus, pos, synth_lead_note(m, dur * STEP_SEC * 0.96, vel=vel * 0.92, bright=1.0, octave_layer=False))

    # Sec B (Bars 24..39): High-energy octaved Motif X + bright filter opening
    for rep, start_bar in enumerate([24, 32]):
        for st, m, dur, vel in motif_dm_a:
            pos = int(round((start_bar * 16 + st) * STEP_SEC * SR))
            mix_add(lead_bus, pos, synth_lead_note(m, dur * STEP_SEC * 0.95, vel=vel * (0.95 + 0.05 * rep), bright=1.18, octave_layer=(rep == 1)))

    # Bridge Part 1 (Bars 40..47): Expressive Korean Haegeum-synth modulated to F minor!
    for st, m, dur, vel in motif_fm_bridge:
        pos = int(round((40 * 16 + st) * STEP_SEC * SR))
        mix_add(lead_bus, pos, synth_lead_note(m, dur * STEP_SEC * 1.05, vel=vel * 1.05, bright=1.05, mode="haegeum"))

    # Bridge Part 2 (Bars 48..55): Soaring supersaw build in F minor -> dominant A7 tension!
    for st, m, dur, vel in motif_fm_bridge:
        if st >= 96:
            # Pivot gracefully onto A7 harmonic minor tension leading straight into Climax D minor!
            m_piv = [79, 77, 76, 73, 76, 79, 81, 85][((st - 96) // 4) % 8]
            m = m_piv
        pos = int(round((48 * 16 + st) * STEP_SEC * SR))
        mix_add(lead_bus, pos, synth_lead_note(m, dur * STEP_SEC * 0.96, vel=vel, bright=0.85 + 0.45 * (st / 128.0), octave_layer=True))

    # Section C Climax (Bars 56..71): Heroic reharmonized Climax Motif X (2 thrilling 8-bar waves!)
    for start_bar in (56, 64):
        for st, m, dur, vel in motif_climax:
            pos = int(round((start_bar * 16 + st) * STEP_SEC * SR))
            mix_add(lead_bus, pos, synth_lead_note(m, dur * STEP_SEC * 0.95, vel=vel * 1.04, bright=1.28, octave_layer=True))

    # 4. TRANSITION NOISE RISERS & SWEEPS (Clear section transitions!)
    for target_bar in (8, 24, 40, 56):
        riser_len = int(2.0 * BAR_SEC * SR)
        t_r = np.arange(riser_len, dtype=np.float64) / SR
        noise_l = rng.normal(0, 1, riser_len)
        noise_r = rng.normal(0, 1, riser_len)
        fc_r = 250.0 + 6800.0 * ((t_r / (2.0 * BAR_SEC)) ** 2.2)
        rl = time_varying_lpf(noise_l, fc_r, reso=0.55)
        rr = time_varying_lpf(noise_r, fc_r * 1.03, reso=0.55)
        env_r = ((t_r / (2.0 * BAR_SEC)) ** 2.0) * np.clip((riser_len - np.arange(riser_len)) / 600.0, 0, 1)
        start_pos = int(round((target_bar - 2) * BAR_SEC * SR))
        mix_add(fx_bus, start_pos, np.stack([rl * env_r, rr * env_r], axis=1) * 0.16)

    add_transition_fx(fx_bus, (8, 24, 40, 56, 72), BAR_SEC, crash_hit)

    # 5. STUDIO MIXING: SIDECHAIN, STEREO SENDS (DELAY + CATHEDRAL REVERB), EQ & BUS COMPRESSION!
    print("[OST] Applying tempo-synced stereo ping-pong delay, circular cathedral reverb, sidechain & mastering...")
    sc_env = build_sidechain_envelope(kick_steps_all)[:, None]
    bass_bus *= (0.42 + 0.58 * sc_env)
    pad_bus *= (0.38 + 0.62 * sc_env)
    arp_bus *= (0.65 + 0.35 * sc_env)

    # Studio stereo widening, room drums, & tempo-exact ping-pong delay sends!
    lead_st = _stereo_widen_bus(lead_bus, delay_ms=4.5, width=1.10)
    pad_st = _stereo_widen_bus(pad_bus, delay_ms=9.0, width=1.22)
    arp_st = _stereo_widen_bus(arp_bus, delay_ms=3.5, width=1.08)
    drums_room = _ov.room(drums_bus, mix=0.14, rt=0.26, seed=138, dark=6800.0)

    lead_wet = _ov.pingpong_delay(lead_st, STEP_SEC, mix=0.25, fb=0.36, taps=5)
    arp_wet = _ov.pingpong_delay(arp_st, STEP_SEC, mix=0.20, fb=0.28, taps=4)

    reverb_send = pad_st * 0.75 + lead_wet * 0.48 + arp_wet * 0.28 + fx_bus * 0.62
    reverb_ret = apply_cathedral_reverb(reverb_send, mix=0.34) - reverb_send

    master = (
        drums_room * 0.86
        + bass_bus * 0.70
        + lead_wet * 1.04
        + arp_wet * 0.78
        + pad_st * 0.72
        + fx_bus * 0.65
        + reverb_ret * 0.62
    )
    master = master_chain(master, target_rms_db=-12.8)

    out_wav = os.path.join(AUDIO_DIR, "ost_crimson_sanctum.flac")
    save_flac_16bit_stereo(out_wav, master, SR)
    rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(master ** 2))) + 1e-9)
    print(f"[OST] Saved {out_wav} ({TOTAL_SAMPLES / SR:.2f}s, 44.1kHz 16-bit stereo, RMS {rms_db:.1f} dBFS, Peak {20*math.log10(float(np.max(np.abs(master)))):.2f} dBFS)")


# ---------- Studio Combat SFX Bank (12 crisp 44.1kHz stereo WAVs) ----------

def build_combat_sfx():
    print("[SFX] Synthesizing 12 combat & UI sound effects...")
    rng = np.random.default_rng(777)

    def make_whoosh(dur_s, f_start, f_end, gain=0.8):
        n = int(dur_s * SR)
        t = np.arange(n, dtype=np.float64) / SR
        nl = rng.normal(0, 1, n)
        nr = rng.normal(0, 1, n)
        fc = f_start + (f_end - f_start) * (t / dur_s)
        wl = time_varying_lpf(nl, fc, reso=0.55)
        wr = time_varying_lpf(nr, fc * 1.05, reso=0.55)
        env = np.sin(np.pi * (t / dur_s)) ** 1.4
        return np.stack([wl * env, wr * env], axis=1) * gain

    # 1. Light & Heavy Blade Swings
    save_wav_16bit_stereo(os.path.join(SFX_DIR, "swing_light.wav"), make_whoosh(0.16, 4200, 950, 0.72))
    sw_h = make_whoosh(0.28, 3200, 420, 0.85)
    t_sh = np.arange(len(sw_h)) / SR
    steel_ring = np.sin(2 * math.pi * 1680 * t_sh) * np.exp(-t_sh * 18) * 0.14
    sw_h[:, 0] += steel_ring
    sw_h[:, 1] += steel_ring * 0.9
    save_wav_16bit_stereo(os.path.join(SFX_DIR, "swing_heavy.wav"), np.tanh(sw_h))

    # 2. Light & Heavy Slash Hits (Visceral Samurai Shodown / DMC blade impact!)
    for name, dur_s, body_f, gain in [("hit_slash_light.wav", 0.22, 160.0, 0.85), ("hit_slash_heavy.wav", 0.36, 110.0, 0.95)]:
        n = int(dur_s * SR)
        t = np.arange(n, dtype=np.float64) / SR
        punch = np.sin(2 * math.pi * np.cumsum(body_f + 220 * np.exp(-t * 40)) / SR) * np.exp(-t * 14) * 0.9
        slice_n = butter_filter(rng.normal(0, 1, n), 1800, "high", 2) * np.exp(-t * 18) * 0.8
        clang = (np.sin(2 * math.pi * 2140 * t) + 0.6 * np.sin(2 * math.pi * 3420 * t)) * np.exp(-t * 22) * 0.35
        sig = np.tanh((punch + slice_n + clang) * 1.4) * gain
        save_wav_16bit_stereo(os.path.join(SFX_DIR, name), np.stack([sig, sig * 0.96], axis=1))

    # 3. Steel Guard Clang + Mandala Chime
    n = int(0.32 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    freqs = [980, 1480, 2320, 3190, 4410]
    L = sum(np.sin(2 * math.pi * f * t) * np.exp(-t * (10 + i * 3)) for i, f in enumerate(freqs)) * 0.28
    R = sum(np.sin(2 * math.pi * (f * 1.008) * t) * np.exp(-t * (10 + i * 3)) for i, f in enumerate(freqs)) * 0.28
    imp = butter_filter(rng.normal(0, 1, n), 2400, "high", 2) * np.exp(-t * 70) * 0.55
    save_wav_16bit_stereo(os.path.join(SFX_DIR, "guard_clang.wav"), np.tanh(np.stack([L + imp, R + imp], axis=1) * 1.2) * 0.85)

    # 4. Baek Yeon-hwa Cast-Bronze Temple Bell Toll
    save_wav_16bit_stereo(os.path.join(SFX_DIR, "bell_toll.wav"), np.tanh(synth_temple_bell(57, vel=1.4) * 1.35) * 0.88)

    # 5. Yoon Seol-rin Frost-Moon Crystal Piercer
    n = int(0.38 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    wh = make_whoosh(0.38, 6200, 1400, 0.65)
    ice = (np.sin(2 * math.pi * 2637 * t) + 0.7 * np.sin(2 * math.pi * 3951 * t) + 0.5 * np.sin(2 * math.pi * 5274 * t)) * np.exp(-t * 9.5) * 0.30
    wh[:, 0] += ice
    wh[:, 1] += ice * np.cos(t * 24)
    save_wav_16bit_stereo(os.path.join(SFX_DIR, "frost_lance.wav"), np.tanh(wh * 1.25) * 0.85)

    # 6. Dash Whoosh
    save_wav_16bit_stereo(os.path.join(SFX_DIR, "dash_whoosh.wav"), make_whoosh(0.18, 2200, 520, 0.70))

    # 7. Overdrive Super Flash
    n = int(0.75 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    f_sw = 240.0 + 1850.0 * (1.0 - np.exp(-t * 5.5))
    shimmer = np.sin(2 * math.pi * np.cumsum(f_sw) / SR) * np.exp(-t * 3.8) * 0.55
    boom = np.sin(2 * math.pi * np.cumsum(140 * np.exp(-t * 7) + 42) / SR) * np.exp(-t * 4.5) * 0.78
    chime = (np.sin(2 * math.pi * 1174.7 * t) + np.sin(2 * math.pi * 1760.0 * t)) * np.exp(-t * 4.2) * 0.32
    s = np.tanh((shimmer + boom + chime) * 1.2) * 0.90
    save_wav_16bit_stereo(os.path.join(SFX_DIR, "super_flash.wav"), np.stack([s, s], axis=1))

    # 8. Dramatic KO Oriental Gong
    save_wav_16bit_stereo(os.path.join(SFX_DIR, "ko_gong.wav"), np.tanh(synth_temple_bell(43, vel=1.8) * 1.55) * 0.92)

    # 9. Menu Move & Menu Confirm
    for fname, freqs, dur_s in [("menu_move.wav", [880.0, 1318.5], 0.08), ("menu_confirm.wav", [587.3, 880.0, 1174.7, 1760.0], 0.24)]:
        n = int(dur_s * SR)
        t = np.arange(n, dtype=np.float64) / SR
        s = sum(np.sin(2 * math.pi * f * t) * np.exp(-t * (28 if dur_s < 0.1 else 10)) for f in freqs) / len(freqs)
        s *= (1.0 - np.exp(-t * 1400))
        save_wav_16bit_stereo(os.path.join(SFX_DIR, fname), np.stack([s, s], axis=1) * 0.65)
    print(f"[SFX] All 12 combat & UI SFX saved in {SFX_DIR}")


if __name__ == "__main__":
    compose_main_soundtrack()
    build_combat_sfx()
