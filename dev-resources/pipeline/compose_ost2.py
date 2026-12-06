"""
Immortal Blades Tournament — Track 2: "Obsidian Moonrise (Frost Pulse)".
150 BPM, 72 bars (1:55), progressive techno-trance / hard-techno, A minor -> C minor break -> B minor lift -> A minor loop.
Used for the Title / Character Select / Versus menus; loops seamlessly.

Sections: Intro (8) | A (16) | B "rave drive" (16) | Break in C minor (8, haegeum lead) |
          Climax in B minor (16, key lift + octave leads) | Outro (8, pivot via E7 back to A minor, loops).
Humanised timing/velocity, side-chained pads/bass/arps, ping-pong delay, cathedral reverb, mastering v2.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import compose_ost as co

SR = co.SR
BPM = 150.0
BEAT = 60.0 / BPM
BAR = BEAT * 4
STEP = BEAT / 4
NBARS = 72
N = int(round(NBARS * BAR * SR))

CH = {  # name: (voicing, bass midi)
    "Am": ([57, 60, 64, 69, 72], 33), "F": ([53, 57, 60, 65, 69], 41), "G": ([55, 59, 62, 67, 71], 43),
    "E7": ([52, 56, 59, 62, 64], 40), "C": ([55, 60, 64, 67, 72], 36), "Dm": ([53, 57, 62, 65, 69], 38),
    "Cm": ([55, 60, 63, 67, 72], 36), "Ab": ([56, 60, 63, 68, 72], 32), "Bb": ([53, 58, 62, 65, 70], 34),
    "G7": ([55, 59, 62, 65, 71], 43), "Bm": ([54, 59, 62, 66, 71], 35), "Em": ([55, 59, 64, 67, 71], 40),
    "F#7": ([54, 58, 61, 64, 68], 42),
}
PROG = (
    ["Am", "Am", "F", "G", "Am", "Am", "F", "E7"]
    + (["Am", "F", "G", "Am", "Am", "F", "Dm", "E7"] * 2)
    + (["F", "G", "Am", "C", "F", "G", "E7", "E7"] * 2)
    + ["Cm", "Ab", "Bb", "G7", "Cm", "Ab", "Bb", "G7"]
    + (["Bm", "G", "Em", "F#7", "Bm", "G", "Em", "F#7"] * 2)[:15] + ["E7"]
    + ["Am", "F", "G", "E7", "Am", "F", "E7", "E7"]
)
assert len(PROG) == NBARS, len(PROG)

# lead motif (steps within 2 bars, semitone offset from key root A4=69, duration in steps)
M1 = [(0, 0, 3), (4, 3, 2), (6, 5, 2), (8, 7, 4), (14, 5, 2), (16, 3, 3), (20, 2, 2), (22, 0, 2), (24, -2, 4), (28, 0, 2), (30, 2, 2)]
M2 = [(0, 7, 3), (4, 10, 2), (6, 12, 2), (8, 14, 4), (14, 12, 2), (16, 10, 3), (20, 9, 2), (22, 7, 2), (24, 5, 3), (28, 7, 1), (29, 9, 1), (30, 10, 2)]
M3 = [(0, 0, 6), (8, 3, 4), (12, 5, 4), (16, 7, 8), (24, 5, 4), (28, 3, 4)]  # slow break melody


def section(bar):
    if bar < 8: return "intro"
    if bar < 24: return "A"
    if bar < 40: return "B"
    if bar < 48: return "break"
    if bar < 64: return "climax"
    return "outro"


def key_off(bar):
    s = section(bar)
    return 3 if s == "break" else (2 if s == "climax" else 0)


def compose():
    print("[OST2] composing Obsidian Moonrise ...", flush=True)
    rng = np.random.default_rng(150)
    z = lambda: np.zeros((N, 2), np.float64)
    drums, bass, lead, arp, pad, fx, perc = z(), z(), z(), z(), z(), z(), z()
    kick = co.synth_kick(1.0, 1.15)
    clap = co.synth_snare(0.95, tight=True, seed=31)
    hat_c = co.synth_hihat(0.55, False, 0.2, seed=41)
    hat_o = co.synth_hihat(0.7, True, -0.2, seed=42)
    crash = co.synth_crash(0.9)
    bell = co.synth_temple_bell(57, 0.85)
    bell_c = co.synth_temple_bell(60, 0.85)
    kick_steps = []

    for bar in range(NBARS):
        sec = section(bar)
        b0 = bar * 16
        chord, root = PROG[bar], None
        voicing, bass_root = CH[chord]
        ko = key_off(bar)
        pos = lambda st, jit=0.0: int(round((b0 + st) * STEP * SR + jit * SR))
        if bar in (0, 8, 24, 48, 64):
            co.mix_add(fx, pos(0), bell_c if sec == "break" else bell)
        if bar in (8, 24, 40, 48, 64):
            co.mix_add(drums, pos(0), crash * 0.9)

        # ---- drums
        kick_on = not (sec == "break" and bar < 47) and not (sec == "intro" and bar < 2)
        for st in range(16):
            j = rng.normal(0, 0.003)
            v = 0.9 + rng.uniform(-0.06, 0.06)
            if kick_on and st % 4 == 0:
                co.mix_add(drums, pos(st, max(0, j)), kick * v)
                kick_steps.append(b0 + st)
            if sec != "break" or bar == 47:
                if st in (4, 12) and (sec != "intro" or bar >= 4):
                    co.mix_add(drums, pos(st, j), clap * (0.85 + rng.uniform(-0.05, 0.05)))
                if st % 4 == 2:
                    co.mix_add(drums, pos(st, j), hat_o * (0.55 + 0.1 * rng.random()))
                elif sec in ("B", "climax") or (sec == "A" and bar >= 16):
                    co.mix_add(drums, pos(st, j), hat_c * (0.38 + 0.25 * ((st % 2) == 1) + 0.08 * rng.random()))
            else:
                if st % 4 == 2:
                    co.mix_add(drums, pos(st, j), hat_c * 0.35)
        # rolling fill on the last bar of each 8
        if bar % 8 == 7 and sec != "outro":
            for k in range(8):
                co.mix_add(drums, pos(8 + k, rng.normal(0, 0.002)), clap * (0.35 + 0.08 * k))

        # ---- bass: rolling off-beat 16ths (kick-locked)
        if sec != "intro" or bar >= 4:
            if sec != "break":
                for st in range(16):
                    if st % 4 == 0:
                        continue
                    oct_up = 12 if st in (6, 14) and sec in ("B", "climax") else 0
                    note = bass_root + ko * (1 if bass_root + ko < 46 else 0) + oct_up
                    vel = 0.78 + 0.12 * (st % 4 == 2) + rng.uniform(-0.05, 0.05)
                    co.mix_add(bass, pos(st), co.synth_bass_note(note, STEP * 1.5, vel=vel, cutoff=700 + 900 * (sec in ("B", "climax")) + 500 * np.sin(bar / 4.0), acid=0.35 if sec in ("B", "climax") else 0.15))
            else:
                co.mix_add(bass, pos(0), co.synth_bass_note(bass_root + ko, BAR * 0.95, vel=0.8, cutoff=420, acid=0.0))

        # ---- pad (wide) every bar
        pad_vel = {"intro": 0.45, "A": 0.5, "B": 0.52, "break": 0.7, "climax": 0.58, "outro": 0.5}[sec]
        co.mix_add(pad, pos(0), co.synth_wide_pad_chord([n_ + ko for n_ in voicing], BAR * 1.08, vel=pad_vel, cutoff=1500 + 900 * (sec in ("climax", "break"))))

        # ---- arps: 16th pluck patterns
        if sec in ("A", "B", "climax", "break", "outro") and not (sec == "A" and bar < 12):
            pat = [0, 2, 4, 2, 1, 3, 4, 3, 0, 2, 4, 2, 1, 3, 2, 4]
            if sec == "break":
                pat = [0, 1, 2, 3, 4, 3, 2, 1] * 2
            for st in range(16):
                if sec == "break" and st % 2:
                    continue
                m = voicing[pat[st] % len(voicing)] + 12 + ko
                vel = 0.40 + 0.18 * (st % 4 == 0) + rng.uniform(-0.04, 0.04) + (0.08 if sec == "climax" else 0)
                co.mix_add(arp, pos(st, rng.normal(0, 0.002)), co.synth_arp_pluck(m, STEP * 1.5, vel=vel, cutoff=1800 + 1400 * (sec in ("B", "climax")), pan=-0.5 if st % 2 else 0.5))

        # ---- lead motif (2-bar phrases)
        if bar % 2 == 0:
            if sec == "A" and bar >= 16:
                events, mode, ol, vm = M1, "supersaw", False, 0.8
            elif sec == "B":
                events, mode, ol, vm = (M1 if (bar // 2) % 2 == 0 else M2), "supersaw", True, 0.9
            elif sec == "break":
                events, mode, ol, vm = M3, "haegeum", False, 0.85
            elif sec == "climax":
                events, mode, ol, vm = (M2 if (bar // 2) % 2 == 0 else M1), "supersaw", True, 1.0
            elif sec == "outro" and bar < 68:
                events, mode, ol, vm = M3, "haegeum", False, 0.7
            else:
                events = None
            if events is not None:
                for st, off, dur in events:
                    midi = 69 + off + ko
                    co.mix_add(lead, pos(st, rng.normal(0, 0.002)), co.synth_lead_note(midi, dur * STEP * 0.97, vel=vm * (0.9 + 0.1 * rng.random()), bright=1.1, octave_layer=ol, mode=mode))

        # ---- risers into section changes
        if bar in (6, 22, 38, 46, 62):
            ln = int(2 * BAR * SR)
            noise = rng.normal(0, 1, (ln, 2))
            fc = np.linspace(500, 11000, ln)
            L_ = co.time_varying_lpf(noise[:, 0], fc, reso=0.5)
            R_ = co.time_varying_lpf(noise[:, 1], fc * 1.03, reso=0.5)
            env = (np.arange(ln) / ln) ** 2.0
            co.mix_add(fx, int(round(bar * BAR * SR)), np.stack([L_ * env, R_ * env], axis=1) * 0.15)

    co.add_transition_fx(fx, (8, 24, 40, 48, 64), BAR, crash)

    # side-chain
    env = np.ones(N)
    dl = int(0.17 * SR)
    t = np.arange(dl) / SR
    curve = 1.0 - 0.64 * np.exp(-t * 15.0) * (1.0 - np.exp(-t * 600.0))
    for st in kick_steps:
        i = int(round(st * STEP * SR)) % N
        e = min(N, i + dl)
        env[i:e] = np.minimum(env[i:e], curve[:e - i])
    sc = env[:, None]
    bass *= 0.45 + 0.55 * sc
    pad *= 0.36 + 0.64 * sc
    arp *= 0.62 + 0.38 * sc

    import ost_voices as _ov
    # Tempo-exact 150 BPM ping-pong delay (fixes 138 BPM drift!), lush stereo spread, balanced mid/hi-mid lead clarity!
    lead_st = co._stereo_widen_bus(lead, delay_ms=4.5, width=1.12)
    pad_st = co._stereo_widen_bus(pad, delay_ms=9.0, width=1.24)
    arp_st = co._stereo_widen_bus(arp, delay_ms=3.5, width=1.10)
    drums_room = _ov.room(drums, mix=0.14, rt=0.24, seed=150, dark=7000.0)

    lead_w = _ov.pingpong_delay(lead_st, STEP, mix=0.26, fb=0.38, taps=5)
    arp_w = _ov.pingpong_delay(arp_st, STEP, mix=0.22, fb=0.30, taps=4)
    send = pad_st * 0.74 + lead_w * 0.50 + arp_w * 0.30 + fx * 0.60
    ret = co.apply_cathedral_reverb(send, mix=0.34) - send
    master = (
        drums_room * 0.86
        + bass * 0.68
        + lead_w * 1.14
        + arp_w * 0.88
        + pad_st * 0.78
        + fx * 0.64
        + ret * 0.64
    )
    master = co.master_chain(master, target_rms_db=-12.8)
    out = os.path.join(co.AUDIO_DIR, "ost_obsidian_moonrise.flac")
    co.save_flac_16bit_stereo(out, master, SR)
    rms = 20 * math.log10(float(np.sqrt(np.mean(master ** 2))) + 1e-9)
    print(f"[OST2] saved {out} ({N / SR:.1f}s, RMS {rms:.1f} dBFS, peak {20 * math.log10(float(np.max(np.abs(master)))):.2f} dBFS)", flush=True)


if __name__ == "__main__":
    compose()
