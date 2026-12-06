"""
Immortal Blades Tournament - OST kit #5: techno-first sound design + a small bus mixer.

* Pure NumPy/SciPy synthesis (no samples).  Builds on ost_voices (PolyBLEP oscillators, acid/hoover/reese, drum kit).
* New voices: deep progressive kick, metallic 909-style hats, shaker, techno snare, FM e-piano / FM bell, supersaw
  chord/lead/pad (unison, stereo spread, filter envelopes), trance gate, brass-synth stab, pluck + pluck bass, sub bass,
  hard-techno rumble, distorted power-chord "chug" riff, siren, breath-free soft lead.
* "techno-first" replacements for the traditional-instrument voices of the older tracks (gayageum -> synth pluck,
  taepyeongso -> supersaw lead, daegeum -> soft synth lead, saenghwang -> synth pad, janggu -> toms, kkwaenggwari ->
  FM metal ping, temple bell -> FM chime) via `techno_first_patch()`.
* Mixer: per-bus gain, kick side-chain, tempo-synced ping-pong delay, stereo widening, reverb send, parallel drum
  grit - all circular so loops stay seamless.
"""
import gc
import math
import os
import sys

import numpy as np
from scipy import signal

sys.path.insert(0, os.path.dirname(__file__))
import compose_ost as co  # noqa: E402
import ost_voices as v  # noqa: E402

SR = co.SR
TAU = 2.0 * math.pi
mtof = co.midi_to_hz
tvec, mono_pan, rng_of, sat, env_ar = v.tvec, v.mono_pan, v.rng_of, v.sat, v.env_ar
lp, hp, bp = v.lp, v.hp, v.bp


def _fade(s, ms=3.0):
    """Short click-free fade-in/out on a (n,) or (n,2) array."""
    n = len(s)
    a = max(1, min(n // 2, int(ms * 0.001 * SR)))
    r = np.ones(n)
    r[:a] = np.linspace(0, 1, a)
    r[-a:] *= np.linspace(1, 0, a)
    return s * (r[:, None] if s.ndim == 2 else r)


def _stereo(m, pan=0.0):
    return mono_pan(m, pan)


# ------------------------------------------------------------------------------------------------ drums
def kick_deep(tune=52.0, length=0.55, vel=1.0, drive=2.0, click=0.5, sweep=190.0, body_decay=7.5):
    """Progressive/techno kick: exponential pitch fall (190 -> tune), long sine body, clipped warmth, short click."""
    n = int(length * SR)
    t = tvec(n)
    f = tune + (sweep - tune) * np.exp(-t * 38.0) + 22.0 * np.exp(-t * 9.0)
    ph = np.cumsum(f) / SR
    body = np.sin(TAU * ph) * np.exp(-t * body_decay)
    body += 0.12 * np.sin(TAU * 2 * ph) * np.exp(-t * 16.0)
    s = np.tanh(body * drive) / math.tanh(drive)
    ck = hp(rng_of(4).normal(0, 1, n), 2200) * np.exp(-t * 420.0) * 0.22 * click
    ck += np.sin(TAU * 2800.0 * t) * np.exp(-t * 600.0) * 0.10 * click
    s = (s * 0.9 + ck) * vel * (1.0 - np.exp(-t * 3500.0))
    return _stereo(_fade(s, 6.0))


def hat(open_=False, vel=1.0, seed=1, bright=1.0, pan=0.0):
    """808/909-style hat: six inharmonic pulse oscillators + noise, high-passed."""
    n = int((0.34 if open_ else 0.085) * SR)
    t = tvec(n)
    s = np.zeros(n)
    for f0 in (205.3, 304.4, 369.6, 522.7, 540.0, 800.0):
        s += v.pulse_cyc(f0 * 2.6 * t, 0.5)
    s = hp(s / 6.0, 6200 * bright, 3) * 0.7 + hp(rng_of(seed).normal(0, 1, n), 7600) * 0.35
    s *= np.exp(-t * (13.0 if open_ else 62.0)) * (1.0 - np.exp(-t * 4000.0))
    return _stereo(_fade(s * 0.5 * vel, 2.0), pan)


def shaker(vel=1.0, seed=2, pan=0.2):
    n = int(0.1 * SR)
    t = tvec(n)
    s = bp(rng_of(seed).normal(0, 1, n), 4800, 11000) * np.sin(np.pi * np.clip(t / 0.09, 0, 1)) ** 1.5
    return _stereo(s * 0.55 * vel, pan)


def snare_techno(vel=1.0, tune=190.0, seed=3, snap=1.0, length=0.30):
    n = int(length * SR)
    t = tvec(n)
    rng = rng_of(seed)
    f = tune * (1.0 + 0.8 * np.exp(-t * 70.0))
    body = np.sin(TAU * np.cumsum(f) / SR) * np.exp(-t * 24.0) * 0.7
    nz = bp(rng.normal(0, 1, n), 1800, 9500) * np.exp(-t * 19.0) * 0.8
    nz += hp(rng.normal(0, 1, n), 5000) * np.exp(-t * 90.0) * 0.4 * snap
    s = np.tanh((body + nz) * 1.4) * 0.75 * vel * (1.0 - np.exp(-t * 3500.0))
    return np.stack([s, np.roll(s, 22)], axis=1)


def metal_ping(midi=84, vel=1.0, decay=14.0, length=0.5, pan=0.3):
    n = int(length * SR)
    t = tvec(n)
    s = v.fm_metal(mtof(midi), n, idx0=3.0, ratio=2.76, decay=decay) * np.exp(-t * decay * 0.6)
    return _stereo(_fade(s * 0.4 * vel, 2.0), pan)


def reverse_crash(crash, vel=0.6):
    return v.reverse_swell(crash, vel)


# ------------------------------------------------------------------------------------------------ melodic voices
def epiano_fm(midi, dur, vel=1.0, pan=0.0, bright=1.0, tine=1.0):
    """DX-style electric piano: 1:1 FM 'tine' with decaying index + 14:1 'tine click' + soft body, slight stereo chorus."""
    n = max(512, int(dur * SR) + int(0.25 * SR))
    t = tvec(n)
    f0 = mtof(midi)
    outs = []
    for k, dt in enumerate((-0.0012, 0.0012)):
        f = f0 * (1.0 + dt)
        mod = np.sin(TAU * f * t) * (1.2 + 2.8 * bright * vel) * np.exp(-t * 3.2)
        mod2 = np.sin(TAU * f * 14.0 * t) * 0.35 * tine * np.exp(-t * 38.0)
        car = np.sin(TAU * f * t + mod + mod2)
        car += 0.25 * np.sin(TAU * 2 * f * t + 0.5 * mod) * np.exp(-t * 5.0)
        outs.append(car * np.exp(-t * 2.4))
    s = np.stack(outs, axis=1) * 0.5
    rel = np.ones(n)
    d = int(dur * SR)
    r = max(1, min(n - d, int(0.2 * SR)))
    rel[d:d + r] = np.linspace(1, 0, r) ** 1.5
    rel[d + r:] = 0.0
    s = s * rel[:, None] * (1.0 - np.exp(-t * 1500.0))[:, None]
    g = vel * 0.55
    gl, gr = v.pan_gains(pan)
    return s * np.array([gl, gr]) * 1.4142 * g


def fm_bell(midi, dur=1.2, vel=1.0, pan=0.0, ratio=3.5):
    n = int(max(dur, 0.3) * SR)
    t = tvec(n)
    f = mtof(midi)
    idx = 2.4 * np.exp(-t * 4.0)
    s = np.sin(TAU * f * t + idx * np.sin(TAU * f * ratio * t)) * np.exp(-t * 3.0)
    s += 0.35 * np.sin(TAU * f * 2.0 * t + 0.6 * idx * np.sin(TAU * f * 1.0 * t)) * np.exp(-t * 5.0)
    s *= 1.0 - np.exp(-t * 2500.0)
    return _stereo(_fade(s * 0.42 * vel, 8.0), pan)


def pluck_synth(midi, dur, vel=1.0, pan=0.0, cutoff=3200.0, decay=9.0, bright=1.0, detune=0.004, pw=0.0):
    """Analogue-style pluck: detuned saw pair (+ optional PWM) -> resonant LPF with fast filter envelope."""
    n = max(256, int(dur * SR))
    t = tvec(n)
    f = mtof(midi)
    s = np.zeros(n)
    for k, d in enumerate((-detune, detune)):
        s += v.saw_cyc(np.cumsum(np.full(n, f * (1 + d))) / SR + 0.31 * k)
    if pw:
        s += pw * v.pulse_cyc(np.cumsum(np.full(n, f * 0.5)) / SR, 0.35)
    fc = cutoff * bright * (0.18 + 2.0 * np.exp(-t * decay * 1.3))
    s = co.time_varying_lpf(s * 0.32, fc, reso=0.28)
    s *= np.exp(-t * decay * 0.55) * (1.0 - np.exp(-t * 900.0))
    return _stereo(_fade(s * vel * 0.9, 4.0), pan)


def soft_lead(midi, dur, vel=1.0, pan=0.0, vib=0.006, glide_from=None, bright=1.0):
    """Clean synth lead (sine + triangle-ish harmonics, delayed vibrato, light breath), a flute/whistle-like hook voice."""
    n = max(512, int(dur * SR))
    t = tvec(n)
    f = np.full(n, mtof(midi))
    if glide_from is not None:
        g = np.exp(-t * 28.0)
        f = f * (mtof(glide_from) / mtof(midi)) ** g
    vd = np.clip((t - 0.12) / 0.2, 0, 1)
    f = f * (1.0 + vib * vd * np.sin(TAU * 5.3 * t))
    ph = np.cumsum(f) / SR
    s = np.sin(TAU * ph) + 0.38 * bright * np.sin(TAU * 2 * ph) + 0.16 * bright * np.sin(TAU * 3 * ph) + 0.06 * np.sin(TAU * 4 * ph)
    s += bp(rng_of(int(midi)).normal(0, 1, n), 2500, 7000) * 0.025
    s *= env_ar(n, 0.02, 0.09)
    return _stereo(s * 0.34 * vel, pan)


def super_voice(midis, dur, vel=1.0, cutoff=4200.0, pan=0.0, spread=0.7, atk=0.01, rel=0.12, voices=5, detune=0.011,
                env_amt=1.6, env_rate=7.0, reso=0.25, seed=0, drift=True):
    """Unison supersaw chord/lead: `voices` detuned PolyBLEP saws per note spread across the stereo field, LPF + filter env."""
    if not hasattr(midis, "__iter__"):
        midis = [midis]
    n = max(512, int(dur * SR))
    t = tvec(n)
    L = np.zeros(n)
    R = np.zeros(n)
    rng = rng_of(seed + 17)
    for m in midis:
        f0 = mtof(m)
        for k in range(voices):
            pos = (k / (voices - 1) - 0.5) * 2.0 if voices > 1 else 0.0
            f = f0 * (1.0 + pos * detune)
            if drift:
                f = f * (1.0 + 0.0009 * np.sin(TAU * (0.35 + 0.1 * k) * t + rng.uniform(0, 6.28)))
            o = v.saw_cyc(np.cumsum(np.full(n, f) if np.isscalar(f) else f) / SR + rng.uniform(0, 1))
            gl, gr = v.pan_gains(pos * spread)
            L += o * gl
            R += o * gr
    sc = 0.2 / math.sqrt(len(midis) * voices / 3.0)
    fc = cutoff * (0.5 + env_amt * np.exp(-t * env_rate))
    L = co.time_varying_lpf(L * sc, fc, reso=reso)
    R = co.time_varying_lpf(R * sc, fc, reso=reso)
    e = env_ar(n, atk, rel)
    gl, gr = v.pan_gains(pan)
    return np.stack([L * e * gl * 1.41, R * e * gr * 1.41], axis=1) * vel


def lush_pad(midis, dur, vel=0.5, cutoff=1800.0, atk=0.35, rel=0.5, seed=0, sweep=0.0):
    """Warm, slow supersaw pad (3 detuned saws per note) with gentle filter bloom."""
    n = int(dur * SR)
    t = tvec(n)
    cut = cutoff * (1.0 + sweep * np.sin(math.pi * np.clip(t / max(dur, 1e-3), 0, 1)))
    out = np.zeros((n, 2))
    sub = super_voice(midis, dur, 1.0, cutoff=14000.0, voices=3, detune=0.007, atk=atk, rel=rel, env_amt=0.0, seed=seed, spread=0.9)
    # re-filter with the bloom curve (time-varying) for movement
    for c in range(2):
        out[:, c] = co.time_varying_lpf(sub[:, c] * 1.0, cut, reso=0.12)
    return out * vel


def trance_gate(x, step_sec, pattern, depth=0.9, smooth_ms=4.0, phase_samples=0):
    """Rhythmic gate (pattern of 16ths, 1/0) applied to a stereo chunk that starts on a bar line."""
    n = len(x)
    stp = int(round(step_sec * SR))
    g = np.zeros(n)
    for i in range(0, n, stp):
        g[i:i + stp] = pattern[(i // stp) % len(pattern)]
    k = max(3, int(smooth_ms * 0.001 * SR)) | 1
    g = np.convolve(g, np.ones(k) / k, mode="same")
    return x * ((1 - depth) + depth * g)[:, None]


def brass_stab(midis, dur, vel=1.0, cutoff=3400.0, pan=0.0, seed=0, atk=0.012):
    """Synth-brass stab: fat unison saws, filter 'blat' envelope (opens then closes), slight pitch scoop up."""
    n = max(512, int(dur * SR))
    t = tvec(n)
    fc = cutoff * (0.25 + 1.9 * (1 - np.exp(-t * 90.0)) * np.exp(-t * 7.0))
    out = super_voice(midis, dur, 1.0, cutoff=cutoff, pan=pan, voices=4, detune=0.006, atk=atk, rel=0.05, env_amt=0.0, seed=seed, spread=0.5)
    for c in range(2):
        out[:, c] = co.time_varying_lpf(out[:, c], fc, reso=0.2)
    out *= (0.35 + 0.65 * np.exp(-t * 3.0))[:, None]
    return out * vel * 0.9


def sub_bass(midi, dur, vel=1.0, drive=1.6):
    n = max(256, int(dur * SR))
    t = tvec(n)
    f = mtof(midi)
    s = np.sin(TAU * f * t) + 0.18 * np.sin(TAU * 2 * f * t) * np.exp(-t * 6.0)
    s = np.tanh(s * drive) / math.tanh(drive)
    env = env_ar(n, 0.004, 0.02) * (0.85 + 0.15 * np.exp(-t * 8.0))
    return _stereo(s * env * 0.7 * vel)


def pluck_bass(midi, dur, vel=1.0, cutoff=700.0, decay=10.0, drive=2.2):
    """Rolling progressive/trance bass: saw+square through a plucky LPF with a fat sine sub underneath (mono)."""
    n = max(256, int(dur * SR))
    t = tvec(n)
    f = mtof(midi)
    ph = np.cumsum(np.full(n, f)) / SR
    s = v.saw_cyc(ph) * 0.55 + v.pulse_cyc(ph, 0.5) * 0.25
    fc = cutoff * (0.35 + 2.4 * np.exp(-t * decay))
    s = sat(co.time_varying_lpf(s, fc, reso=0.35), drive)
    sub = np.sin(TAU * f * t)
    m = (s * 0.5 + sub * 0.8) * env_ar(n, 0.003, 0.012) * vel * 0.65
    return np.stack([m, m], axis=1)


def rumble(midi, dur, vel=1.0):
    """Hard-techno 'rumble': the decaying, saturated reverb-tail of a kick, tuned to the key (mono, sub/low-mid)."""
    n = max(512, int(dur * SR))
    t = tvec(n)
    f = mtof(midi)
    s = np.sin(TAU * np.cumsum(f * (1.0 + 0.35 * np.exp(-t * 18.0))) / SR) * np.exp(-t * 4.2)
    s = np.tanh(s * 3.0) * 0.6
    s = lp(s + 0.15 * np.sin(TAU * 2 * f * t) * np.exp(-t * 6.0), 420.0, 2)
    return _stereo(_fade(s * vel * 0.8, 4.0))


def chug(midi, dur, vel=1.0, fifth=True, cutoff=2600.0, drive=6.0, mute=14.0, pan=0.0):
    """Distorted power-chord 'guitar-synth' stab for the industrial/Quake-style riffs: root + fifth + octave saws,
    heavy saturation, cabinet-ish band-limit and a palm-mute decay."""
    n = max(256, int(dur * SR))
    t = tvec(n)
    f = mtof(midi)
    s = np.zeros(n)
    parts = [(1.0, 1.0), (1.4983, 0.8 if fifth else 0.0), (2.0, 0.7)]
    for r, g in parts:
        if g == 0.0:
            continue
        for d in (-0.003, 0.003):
            s += g * v.saw_cyc(np.cumsum(np.full(n, f * r * (1 + d))) / SR)
    s = np.tanh(s * 0.45 * drive) / math.tanh(drive * 0.45 * 2)
    s = lp(hp(s, 90.0), cutoff * (0.55 + 0.6 * vel), 2)
    s *= np.exp(-t * mute) * 0.55 + 0.45 * env_ar(n, 0.002, 0.03)
    s = _fade(s, 2.0)
    return _stereo(s * vel * 0.55, pan)


def siren(f0, f1, dur, vel=1.0, pan=0.0, wobble=0.0):
    n = int(dur * SR)
    t = tvec(n)
    f = np.geomspace(f0, f1, n) * (1.0 + wobble * np.sin(TAU * 6.0 * t))
    s = v.saw_cyc(np.cumsum(f) / SR)
    s = co.time_varying_lpf(s * 0.4, np.full(n, 3500.0), reso=0.35)
    return _stereo(s * env_ar(n, 0.05, 0.2) * vel * 0.5, pan)


def noise_hit(vel=1.0, length=0.5, lo=300.0, hi=9000.0, decay=7.0, seed=9):
    n = int(length * SR)
    t = tvec(n)
    s = bp(rng_of(seed).normal(0, 1, n), lo, hi) * np.exp(-t * decay) * (1.0 - np.exp(-t * 3000.0))
    return np.stack([s, np.roll(s, 31)], axis=1) * 0.3 * vel


def fm_chime(midi=60, vel=0.8):
    """Short FM chime for section markers (replaces the old temple bell - glassy, not 'exotic')."""
    return fm_bell(midi + 12, 2.2, vel, 0.0, ratio=2.01) + 0.6 * fm_bell(midi + 19, 2.2, vel * 0.8, 0.0, ratio=3.5)


# ------------------------------------------------------------------------------------------------ techno-first patch
def techno_first_patch(trad_gain=0.55):
    """Replace the traditional-instrument voices of the older tracks with synth equivalents at the same pitch/length,
    so the soundtrack is techno first (the folk palette is no longer the identity of the sound)."""

    def gayageum(midi, dur, vel=1.0, bend=0.0, vib=0.0, pan=0.0, bright=1.0, pluck_pos=0.17, seed=0):
        gf = midi - bend if bend else None
        out = pluck_synth(midi, max(dur, 0.25), vel * 0.8, pan, cutoff=3600.0, decay=7.0, bright=bright, detune=0.0045)
        return out

    def taepyeongso(midi, dur, vel=1.0, slide=1.0, vib=0.011, pan=0.0, swell=0.0):
        return super_voice([midi], max(dur, 0.1), vel * 0.62, cutoff=3300.0, pan=pan, spread=0.5, atk=0.012, rel=0.06,
                           voices=5, detune=0.008, env_amt=1.1, env_rate=4.0, reso=0.3, seed=int(midi))

    def daegeum(midi, dur, vel=1.0, slide=0.6, vib=0.006, pan=0.0):
        return soft_lead(midi, max(dur, 0.1), vel * 0.9, pan, vib=0.006)

    def saenghwang(midis, dur, vel=1.0, cutoff=3800.0):
        return lush_pad(list(midis), dur, vel * 0.7, cutoff=cutoff * 0.7, atk=0.18, rel=0.35)

    def janggu(kind="low", vel=1.0, seed=6):
        return v.tom(96.0 if kind == "low" else 172.0, vel * 0.9, 0.3)

    def kkwaenggwari(midi=84, vel=1.0, length=0.9, pan=0.3):
        return metal_ping(midi, vel * 0.8, 16.0, min(length, 0.5), pan)

    def temple_bell(midi_note=50, vel=0.85):
        return fm_chime(midi_note, vel)

    v.gayageum, v.taepyeongso, v.daegeum, v.saenghwang, v.janggu, v.kkwaenggwari = (
        gayageum, taepyeongso, daegeum, saenghwang, janggu, kkwaenggwari)
    co.synth_temple_bell = temple_bell


# ------------------------------------------------------------------------------------------------ mixer
class Mixer:
    """Bus mixer with kick side-chain, ping-pong delay, widening and reverb send.  Everything is circular."""

    def __init__(self, nbars, bpm, buses, rev_mix=0.3):
        self.bpm, self.beat = bpm, 60.0 / bpm
        self.bar, self.step = self.beat * 4, self.beat / 4
        self.nbars = nbars
        self.N = int(round(nbars * self.bar * SR))
        self.B = {k: v.new_bus(self.N) for k in buses}
        self.kicks = []
        self.rev_mix = rev_mix

    def pos(self, bar, st, jit=0.0):
        return int(round(((bar * 16 + st) * self.step + jit) * SR))

    def put(self, bus, at, chunk, g=1.0):
        co.mix_add(self.B[bus], at, chunk * g)

    def kick(self, at, chunk, g=1.0):
        co.mix_add(self.B["kick"], at, chunk * g)
        self.kicks.append(at)

    def render(self, cfg, drum_buses=("drums",), drum_crush=0.22, room_mix=0.2, room_rt=0.24, glue_thresh=0.2, seed=13):
        """cfg: bus -> dict(g=gain, sc=sidechain depth, dly=(mix, fb) or None, wide=bool, rev=send amount, sat=drive)."""
        N = self.N
        master = np.zeros((N, 2), np.float64)
        send = np.zeros((N, 2), np.float64)
        sc_deep = v.sidechain_env(N, self.kicks, depth=1.0, rel=12.0, length=0.22)   # depth 1.0 curve; scaled per bus
        for name in list(self.B.keys()):
            bus = self.B.pop(name)
            c = cfg.get(name, {})
            if name in drum_buses:
                d = bus.astype(np.float64)
                wet = v.room(d, mix=room_mix, rt=room_rt, seed=seed)
                if drum_crush:
                    wet += hp(v.bitcrush(d * 1.2, bits=9, hold=4), 600.0) * drum_crush
                del d
                wet = v.glue(wet, thresh=glue_thresh, ratio=2.4)
                master += wet * c.get("g", 0.9)
                send += wet * c.get("rev", 0.1)
                del wet
                continue
            x = bus
            sc = c.get("sc", 0.0)
            if sc:
                x = x * (1.0 - sc * (1.0 - sc_deep))[:, None].astype(np.float32)
            if c.get("hp"):
                x = hp(x, c["hp"], 2).astype(np.float32)
            if c.get("lp"):
                x = lp(x, c["lp"], 2).astype(np.float32)
            if c.get("sat"):
                x = (np.tanh(x * c["sat"]) / math.tanh(c["sat"])).astype(np.float32)
            if c.get("dly"):
                x = v.pingpong_delay(x, self.step, mix=c["dly"][0], fb=c["dly"][1])
            if c.get("wide"):
                x = co._stereo_widen_bus(x, c.get("wide_ms", 10.5), c.get("wide_w", 1.3))
            master += x * c.get("g", 0.7)
            if c.get("rev"):
                send += x * c["rev"]
            del x, bus
            gc.collect()
        ret = co.apply_cathedral_reverb(send, mix=self.rev_mix) - send
        master += ret * 0.55
        return master


def humanize(rng, ms=1.5):
    return float(rng.normal(0, ms * 0.001))


def make_phrase(M, rng, prog, key_pc_fn, ton_fn):
    """Return phrase(bus, cells, b0, inst, ...) which writes melody cells (step, semitone offset, length in steps) into the
    mixer, humanised, with avoid-note fitting of sustained notes against the chord of the bar they fall in."""
    nb = len(prog)

    def phrase(bus, cells, b0, inst, vmul=1.0, stretch=1, base=None, pan=0.0, tail=0.97, fit=True):
        for st, off, dur in cells:
            st, dur = st * stretch, dur * stretch
            bar, s = b0 + st // 16, st % 16
            if bar >= nb:
                continue
            m = (base if base is not None else ton_fn(bar)) + off
            if fit and dur >= 2:
                m = v.fit_note(m, prog[bar], key_pc_fn(bar))
            vel = vmul * (0.9 + 0.1 * rng.random())
            M.put(bus, M.pos(bar, s, rng.normal(0, 0.0012)), inst(m, dur * M.step * tail, vel, pan), 1.0)
    return phrase
