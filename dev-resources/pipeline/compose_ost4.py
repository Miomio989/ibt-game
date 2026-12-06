"""
Immortal Blades Tournament - Track 4: "Black Lotus Descent"  (hard techno / rave / techno-trance).

160 BPM, straight 16ths, 96 bars (2:24).  G minor -> Eb major breakdown (flute + gayageum, snare-roll build) ->
semitone key-lift to G# minor via Eb7 (V7 of the new key) -> A7 - D7 - Gm descent (circle of fifths) back to the
loop point.
  Intro (8) | A "ritual" (16) | B "rave" (16) | Breakdown (16, Eb major) | Climax (24, G# minor) | Outro (16)
Tuned distorted kick + reverb "rumble", rolling off-beat bass, TB-303 acid line, Mentasm-style hoover hook (4-bar
question/answer) that returns as supersaw+screech and as a daegeum lullaby, tresillo rave stabs, taepyeongso
counter-melody, gayageum / janggu / kkwaenggwari ritual layer, industrial clanks, risers and impacts.
Usage:  python compose_ost4.py   ->  assets/audio/ost_black_lotus.flac
"""
import gc
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import compose_ost as co
import ost_voices as v

SR = co.SR
BPM = 160.0
BEAT = 60.0 / BPM
BAR = BEAT * 4
STEP = BEAT / 4
NBARS = 96
N = int(round(NBARS * BAR * SR))

PROG = (
    ["Gm", "Gm", "Gm", "Gm", "Gm", "Gm", "Eb", "D7"]                                                  # intro
    + ["Gm", "Gm", "Eb", "F", "Gm", "Gm", "Ab", "D7"] + ["Gm", "Eb", "F", "Gm", "Gm", "Eb", "Ab", "D7"]  # A
    + ["Gm", "Cm", "Eb", "F", "Gm", "Cm", "Ab", "D7"] + ["Eb", "F", "Gm", "Gm", "Eb", "F", "Ab", "D7"]    # B
    + ["Eb", "Bb", "Cm", "Ab", "Eb", "Bb", "Ab", "Bb"] + ["Eb", "Bb", "Cm7", "Abmaj7", "Fm7", "Bb", "Bb", "Eb7"]  # breakdown
    + ["G#m", "G#m", "E", "F#", "G#m", "G#m", "A", "D#7"] + ["G#m", "E", "F#", "G#m", "G#m", "E", "A", "D#7"]
    + ["E", "F#", "G#m", "G#m", "E", "F#", "A", "A7"]                                                    # climax
    + ["D7", "Gm", "Gm", "Eb", "F", "Gm", "Ab", "D7"] + ["Gm", "Gm", "Eb", "F", "Gm", "Gm", "Eb", "D7"]   # outro
)
assert len(PROG) == NBARS, len(PROG)

# hook (hoover riff): 4 bars = question (2) + answer (2); (step in 64, semitones above tonic, length in steps)
M1 = [(0, 7, 3), (3, 7, 1), (4, 10, 2), (6, 7, 2), (8, 5, 3), (11, 3, 1), (12, 5, 2), (14, 3, 2),
      (16, 7, 3), (19, 7, 1), (20, 10, 2), (22, 12, 2), (24, 10, 3), (27, 7, 1), (28, 5, 2), (30, 3, 2),
      (32, 7, 3), (35, 7, 1), (36, 10, 2), (38, 12, 2), (40, 15, 3), (43, 12, 1), (44, 10, 2), (46, 7, 2),
      (48, 5, 3), (51, 3, 1), (52, 5, 2), (54, 3, 2), (56, 0, 6), (62, -2, 2)]
# Eb-major lullaby (cells of 2 bars, 32 steps)
M3A = [(0, 7, 6), (6, 4, 2), (8, 2, 4), (12, 4, 4), (16, 7, 8), (24, 9, 4), (28, 7, 4)]
M3B = [(0, 9, 6), (6, 7, 2), (8, 4, 4), (12, 7, 4), (16, 12, 8), (24, 11, 4), (28, 9, 4)]
M3C = [(0, 7, 2), (2, 9, 2), (4, 12, 2), (6, 14, 2), (8, 16, 2), (10, 19, 2), (12, 16, 4), (16, 19, 8)]

SEC_BOUNDS = [(0, "intro"), (8, "A"), (24, "B"), (40, "break"), (56, "climax"), (80, "outro")]
SEC_START = dict((n, b) for b, n in SEC_BOUNDS)


def section(bar):
    s = "intro"
    for b, name in SEC_BOUNDS:
        if bar >= b:
            s = name
    return s


def key_info(bar):
    s = section(bar)
    if s == "break":
        return 3, 63
    if s == "climax":
        return 8, 68
    return 7, 67


def spos(bar, st, jit=0.0):
    return int(round(((bar * 16 + st) * STEP + jit) * SR))


# acid 16-step patterns: step -> (interval symbol, accent, slide)
ACID_A = {0: ("r", 0, 0), 2: ("r", 0, 0), 3: ("o", 1, 0), 5: ("r", 0, 0), 7: ("b7", 0, 1), 8: ("r", 0, 0), 10: ("f", 1, 1),
          12: ("r", 0, 0), 13: ("o", 0, 0), 15: ("t", 1, 1)}
ACID_B = {0: ("r", 1, 0), 1: ("r", 0, 0), 3: ("o", 0, 1), 4: ("b7", 0, 0), 6: ("r", 0, 0), 7: ("f", 1, 1), 8: ("r", 0, 0),
          9: ("r", 0, 0), 11: ("o", 1, 0), 12: ("b7", 0, 1), 14: ("f", 0, 0), 15: ("o", 1, 1)}
STAB_TRES = [(0, 0.9), (3, 0.75), (6, 0.85), (8, 0.8), (11, 0.7), (14, 0.85)]
GA_A = [0, None, 2, None, 1, None, 3, 2, None, 1, None, 2, 3, None, 2, None]
GA_B = [0, 2, 1, 3, 2, 4, 3, 5, 4, 2, 3, 1, 2, 0, 1, 2]


def compose():
    print("[OST4] composing Black Lotus Descent ...", flush=True)
    rng = np.random.default_rng(160)
    B = {k: v.new_bus(N) for k in ("kick", "drums", "bass", "lead", "gaya", "pad", "stab", "perc", "fx", "acid")}
    kick_g = v.kick_hard(1.0, tune=49.0)
    kick_gs = v.kick_hard(1.0, tune=51.9)
    snares = {t: v.tuned_snare(k, seed=15) for t, k in ((67, 7), (68, 8), (63, 3))}
    clapx = v.clap(1.0, seed=18)
    hat_c = [co.synth_hihat(0.6, False, 0.25, seed=51), co.synth_hihat(0.6, False, -0.2, seed=53)]
    hat_o = [co.synth_hihat(0.85, True, -0.25, seed=52), co.synth_hihat(0.85, True, 0.25, seed=54)]
    crash = co.synth_crash(0.9)
    toms_by = {t: v.tuned_toms(t) for t in (67, 68, 63)}
    clanks_by = {t: v.tuned_clanks(t) for t in (67, 68, 63)}
    bells = {"Gm": co.synth_temple_bell(55, 0.85), "Eb": co.synth_temple_bell(51, 0.85), "G#m": co.synth_temple_bell(56, 0.85)}
    jlow, jhigh = v.janggu("low"), v.janggu("high")
    kkw = v.kkwaenggwari(86)
    rimx = v.rim(1.0)
    imp = v.impact(0.95, tune=33.0)
    kick_samples = []
    voicings, pv = [], None
    for c in PROG:
        pv = v.voice_lead(c, pv, lo=53, hi=76, center=62)
        voicings.append(pv)

    def put(bus, at, chunk, g=1.0):
        co.mix_add(B[bus], at, chunk * g)

    def kick_at(bar, st, vel, jit=0.0, tune_hi=False):
        at = spos(bar, st, jit)
        put("kick", at, kick_gs if tune_hi else kick_g, vel)
        kick_samples.append(at)

    for bar in range(NBARS):
        sec = section(bar)
        chord = PROG[bar]
        key_pc, tonic = key_info(bar)
        vc = voicings[bar]
        b8 = bar % 8
        sb = SEC_START[sec]
        P = lambda st, jit=0.0: spos(bar, st, jit)
        fill = b8 == 7 and sec != "break"
        snare, toms, clanks = snares[tonic], toms_by[tonic], clanks_by[tonic]
        hi_key = sec == "climax"
        rb = v.bass_midi(chord, 28)
        minor = v.is_minor(chord)
        third = 3 if minor else 4
        iv_map = {"r": 0, "t": third, "f": 7, "b7": 10, "o": 12}

        # ---------------------------------------------------------------- section markers
        if bar in (0, 8, 24, 40, 56, 80):
            tag = "Eb" if sec == "break" else ("G#m" if sec == "climax" else "Gm")
            put("fx", P(0), bells[tag], 0.9)
        if bar in (8, 24, 40, 56, 80):
            put("drums", P(0), crash, 0.85)
            put("fx", P(0), imp, 0.85)
        if bar in (7, 23, 39, 55, 79, 95):
            rev = v.reverse_swell(crash, 0.6)
            put("fx", spos(bar + 1, 0) - len(rev), rev)
        if bar in (6, 22, 38, 54, 78, 94):
            put("fx", P(0), v.riser(2 * BAR, 500, 11500, 1.0, tonal=tonic - 24, seed=bar), 1.0)
        if bar == 52:
            put("fx", P(0), v.riser(4 * BAR, 400, 12000, 1.0, tonal=tonic - 24, seed=5), 1.0)
        if bar in (24, 56):
            put("fx", P(0), v.downlifter(2.0, 0.6), 1.0)

        # ---------------------------------------------------------------- drums
        if sec == "intro":
            kick_on = bar >= 2
        elif sec == "break":
            kick_on = False
        else:
            kick_on = True
        if kick_on:
            for st in (0, 4, 8, 12):
                if fill and st >= 12:
                    continue
                if sec == "intro" and bar == 7 and st >= 8:
                    continue
                j = max(0.0, rng.normal(0, 0.0015))
                kick_at(bar, st, (1.0 if st == 0 else 0.93) * (0.96 + rng.uniform(-0.03, 0.03)), j, hi_key)
        if sec == "break" and 48 <= bar < 52:
            for st in (0, 8):
                kick_at(bar, st, 0.62 + 0.06 * (bar - 48), 0.0)
        # hats: 16ths + off-beat open hat
        hats_on = (sec in ("A", "B", "climax", "outro")) or (sec == "intro" and bar >= 4) or (sec == "break" and 48 <= bar < 52)
        if hats_on and not (sec == "break" and False):
            for st in range(16):
                j = rng.normal(0, 0.0015)
                if st % 4 == 2:
                    put("drums", P(st, j), hat_o[(st // 4) % 2], (0.85 if sec != "intro" else 0.55) + 0.10 * rng.random())
                elif st % 2 == 1:
                    put("drums", P(st, j), hat_c[st % 2], (0.50 + 0.14 * (st % 4 == 3)) * (0.85 + 0.3 * rng.random()))
                elif sec in ("B", "climax") and st % 4 == 0:
                    put("drums", P(st, j), hat_c[0], 0.34)
        # clap + snare backbeat
        clap_on = (sec in ("A", "B", "climax", "outro")) or (sec == "intro" and bar >= 6)
        if sec == "A" and bar < 12:
            clap_on = False
        if sec == "outro" and bar >= 88:
            clap_on = bar < 91
        if clap_on:
            for st in (4, 12):
                if fill and st >= 12:
                    continue
                j = rng.normal(0, 0.0015)
                put("drums", P(st, j), clapx, 0.80 + 0.1 * rng.random())
                put("drums", P(st, j), snare, 0.55 if sec in ("B", "climax") else 0.4)
        # rim shots / clanks / ritual percussion
        if sec in ("B", "climax"):
            for st in (5, 13):
                put("perc", P(st, rng.normal(0, 0.001)), rimx, 0.55)
            put("perc", P(3), clanks[bar % 3], 0.6)
            put("perc", P(11), clanks[(bar + 1) % 3], 0.5)
            if bar % 4 == 0:
                put("perc", P(0), kkw, 0.7)
                put("perc", P(0), jlow, 0.7)
            if not fill:
                put("perc", P(14), jhigh, 0.55)
                put("perc", P(7), jhigh, 0.4)
        elif sec == "A" and bar >= 16:
            put("perc", P(3), clanks[bar % 3], 0.4)
            put("perc", P(10), jhigh, 0.4)
            if bar % 4 == 0:
                put("perc", P(0), jlow, 0.65)
        elif sec == "intro" and bar >= 2:
            if bar % 2 == 0:
                put("perc", P(0), jlow, 0.6)
            put("perc", P(10), jhigh, 0.35)
        elif sec == "break":
            if bar < 52:
                put("perc", P(0), jlow, 0.7)
                if bar % 2 == 1:
                    put("perc", P(8), jhigh, 0.4)
                    put("perc", P(14), jhigh, 0.3)
        elif sec == "outro" and bar < 88:
            put("perc", P(3), clanks[bar % 3], 0.35)
            if bar % 4 == 0:
                put("perc", P(0), jlow, 0.6)
        # breakdown build: accelerating snare roll bars 52..55
        if sec == "break" and bar >= 52:
            k = bar - 52
            spacing = (4, 2, 1, 0.5)[k]
            t_cur = 0.0
            while t_cur < 16:
                if bar == 55 and t_cur >= 14:
                    break
                g = (k * 16 + t_cur) / 64.0
                at = int(round(spos(bar, 0) + t_cur * STEP * SR))
                put("drums", at, snare, 0.25 + 0.75 * g)
                if spacing >= 2 and int(t_cur) % 4 == 0:
                    kick_at(bar, int(t_cur), 0.8 + 0.15 * g)
                t_cur += spacing
        # fills on the last bar of each 8 (A/B/climax/outro/intro)
        if fill:
            for k in range(8):
                st = 8 + k
                if sec in ("B", "climax") and k >= 4:
                    put("drums", P(st), toms[k - 4], 0.9)
                else:
                    put("drums", P(st, rng.normal(0, 0.001)), snare, 0.3 + 0.09 * k)
            if sec in ("B", "climax") and bar in (39, 79):
                for k in range(8):
                    put("drums", int(round(spos(bar, 12) + k * STEP * 0.5 * SR)), snare, 0.3 + 0.08 * k)

        # ---------------------------------------------------------------- bass
        bass_on = sec in ("A", "B", "climax", "outro") or (sec == "intro" and bar >= 4)
        if sec == "outro" and bar >= 92:
            bass_on = True
        if bass_on and not (fill and False):
            rolling = sec in ("B", "climax") or (sec == "A" and bar >= 16) or (sec == "outro" and bar < 88)
            cut = 380 + 260 * math.sin(bar / 2.7) + (260 if sec in ("B", "climax") else 0)
            steps = [s for s in range(16) if s % 4 != 0] if rolling else [2, 6, 10, 14]
            if sec == "intro":
                steps = [2, 6, 10, 14]
            for st in steps:
                if fill and st >= 12:
                    continue
                up = 12 if (rolling and st in (7, 15)) and sec in ("B", "climax") else 0
                dur = STEP * (0.92 if rolling else 1.9)
                vel = 0.84 + 0.10 * (st % 4 == 2) + rng.uniform(-0.04, 0.04)
                put("bass", P(st), v.techno_bass(rb + up, dur, vel, cutoff=cut), 1.0)

        # ---------------------------------------------------------------- pads
        pad_vel = {"intro": 0.45, "A": 0.42, "B": 0.46, "break": 0.65, "climax": 0.52, "outro": 0.46}[sec]
        put("pad", P(0), co.synth_wide_pad_chord(vc, BAR * 1.08, vel=pad_vel, cutoff=1400 + 800 * (sec in ("climax", "break")) + 400 * math.sin(bar / 4.0)), 1.0)
        if sec in ("intro", "break", "outro") and bar % 2 == 0:
            put("pad", P(0), v.saenghwang(vc if sec == "break" else [m + 12 for m in vc], BAR * 2.05, 0.55 if sec == "break" else 0.4, cutoff=3500), 1.0)

        # ---------------------------------------------------------------- acid (303)
        acid_on = (sec == "A" and bar >= 12) or sec in ("B", "climax") or (sec == "outro" and bar < 88)
        if acid_on and not fill:
            pat = ACID_B if (sec in ("B", "climax") and bar % 2 == 1) else ACID_A
            prev = None
            fc = 620 + 520 * (0.5 + 0.5 * math.sin(bar / 2.3)) + (350 if sec == "climax" else 0)
            for st in range(16):
                if st not in pat:
                    continue
                sym, acc, sl = pat[st]
                midi = rb + 12 + iv_map[sym]
                dur = STEP * (1.35 if sl else 0.95)
                put("acid", P(st), v.acid(midi, dur, 0.8, accent=bool(acc), slide_from=prev if sl else None, cutoff=fc, pan=0.12), 1.0)
                prev = midi

        # ---------------------------------------------------------------- gayageum
        tones = v.chord_tones(chord, 64, 90)
        if (sec == "intro") or (sec == "break" and bar < 52) or (sec == "outro" and bar >= 88) or (sec == "A" and bar >= 16 and bar % 4 >= 2):
            pat = GA_B if sec in ("break", "outro") else GA_A
            gv = 0.75 if sec != "intro" else 0.7
            for st in range(16):
                idx = pat[st]
                if idx is None:
                    continue
                if sec == "intro" and bar < 2 and st % 2:
                    continue
                m = tones[idx % len(tones)]
                if m > 91:
                    m -= 12
                vel = gv * (0.55 + 0.35 * (st % 4 == 0) + 0.12 * (st % 4 == 2) + rng.uniform(-0.05, 0.05))
                put("gaya", P(st, rng.normal(0, 0.0015)), v.gayageum(m, STEP * 2.6, vel, bend=1.0 if (st == 0 and bar % 4 == 0) else 0.0,
                                                                      pan=-0.35 if st % 2 else 0.35, seed=bar), 1.0)
        if sec == "A" and b8 == 0 and bar >= 8:
            put("gaya", P(0), v.gayageum(79, BAR * 0.9, 0.6, bend=2.0, vib=0.012), 0.8)

        # ---------------------------------------------------------------- stabs (tresillo)
        if sec in ("B", "climax") and not fill:
            for st, vel in STAB_TRES:
                put("stab", P(st, rng.normal(0, 0.0015)), v.rave_stab([m + 12 for m in vc[:4]], STEP * 1.5, vel * 0.8,
                                                                      cutoff=2900 + 700 * (sec == "climax"), pan=0.3 * (1 if st % 6 else -1), seed=bar * 11 + st), 1.0)
        elif sec == "outro" and 80 <= bar < 88 and b8 % 2 == 0 and not fill:
            for st, vel in STAB_TRES[::2]:
                put("stab", P(st), v.rave_stab([m + 12 for m in vc[:4]], STEP * 1.5, vel * 0.55, cutoff=2300, seed=bar * 11 + st), 1.0)

        # ---------------------------------------------------------------- leads
        def play(cells, inst, base, vmul=1.0, span=64, pan=0.0):
            ph = ((bar - sb) * 16) % span
            for st, off, dur in cells:
                if not (ph <= st < ph + 16):
                    continue
                st -= ph
                m = base + off
                if dur >= 2:
                    m = v.fit_note(m, chord, key_pc)
                vel = vmul * (0.9 + 0.1 * rng.random())
                at = P(st, rng.normal(0, 0.0015))
                d = dur * STEP * 0.95
                if inst == "hoo":
                    put("lead", at, v.hoover(m, d, vel, dive=3.0 if dur >= 2 else 1.5, pan=pan), 1.0)
                elif inst == "scr":
                    put("lead", at, v.screech_lead(m, d, vel, pan=pan), 1.0)
                elif inst == "ss":
                    put("lead", at, v.supersaw_lead(m, d, vel, bright=1.15, octave=True, pan=pan), 1.0)
                elif inst == "tae":
                    put("lead", at, v.taepyeongso(m, d, vel, slide=1.0 if dur >= 3 else 0.5, pan=pan, swell=0.1 if dur >= 4 else 0.0), 1.0)
                else:
                    put("lead", at, v.daegeum(m, d, vel, slide=0.5 if dur >= 3 else 0.2, pan=pan), 1.0)

        if not fill:
            if sec == "A" and bar >= 16:
                play(M1, "hoo", tonic - 12, 0.78)
            elif sec == "B":
                play(M1, "hoo", tonic - 12, 0.85)
                play(M1, "ss", tonic, 0.6)
                if bar >= 32:
                    play(M1, "tae", tonic, 0.55)
            elif sec == "break":
                if bar < 52:
                    play([M3A, M3B, M3A, M3B][(bar - 40) // 2 % 4] if bar < 48 else [M3A, M3B][(bar - 48) // 2 % 2], "dae", tonic, 0.95, span=32)
                elif bar < 54:
                    play(M3C, "ss", tonic, 0.8, span=32)
            elif sec == "climax":
                play(M1, "hoo", tonic - 12, 0.85)
                play(M1, "scr", tonic, 0.62)
                play(M1, "ss", tonic + 12, 0.45)
            elif sec == "outro" and 82 <= bar < 88:
                play(M1, "dae", tonic, 0.7)
        if sec == "climax" and bar % 2 == 0 and not fill:
            put("lead", P(0), v.taepyeongso(vc[-1] + 12, BAR * 1.9, 0.5, slide=2.0, vib=0.014, pan=0.4, swell=0.25), 0.8)
        if sec == "intro" and bar == 6:
            play(M1, "dae", tonic, 0.5, span=64)

    # ------------------------------------------------------------------ bus processing (memory-lean)
    print("[OST4] mixing ...", flush=True)
    kick_env = v.sidechain_env(N, kick_samples, depth=0.70, rel=11.0, length=0.17)
    sc = kick_env[:, None].astype(np.float32)
    master = np.zeros((N, 2), np.float32)
    send = np.zeros((N, 2), np.float32)

    def add(dst, x, g):
        dst += (np.asarray(x, dtype=np.float32) * np.float32(g))

    # reverb "rumble" tail of the kick: low-passed, side-chained so it blooms between hits
    kb = B["kick"].astype(np.float64)
    rum = co.apply_cathedral_reverb(kb, mix=1.0) - kb
    rum = v.hp(v.lp(rum, 210.0, 4), 32.0)
    rum *= np.minimum(1.0, 1.6 * (1.0 - (1.0 - kick_env)[:, None]) ** 2)
    add(master, rum, 0.5)
    del kb, rum
    add(master, B.pop("kick"), 1.0)
    gc.collect()
    B["bass"] *= (0.40 + 0.60 * sc)
    add(master, B.pop("bass"), 0.88)
    B["acid"] *= (0.62 + 0.38 * sc)
    acid_w = v.pingpong_delay(B.pop("acid"), STEP, mix=0.20, fb=0.34)
    add(master, acid_w, 0.72)
    add(send, acid_w, 0.25)
    del acid_w
    B["pad"] *= (0.32 + 0.68 * sc)
    add(master, B["pad"], 0.58)
    add(send, B.pop("pad"), 0.7)
    B["stab"] *= (0.38 + 0.62 * sc)
    stab_w = v.pingpong_delay(B.pop("stab"), STEP, mix=0.16, fb=0.30)
    add(master, stab_w, 0.52)
    add(send, stab_w, 0.3)
    del stab_w
    B["gaya"] *= (0.70 + 0.30 * sc)
    gaya_w = v.pingpong_delay(B.pop("gaya"), STEP, mix=0.22, fb=0.34)
    add(master, gaya_w, 0.72)
    add(send, gaya_w, 0.5)
    del gaya_w
    B["lead"] *= (0.78 + 0.22 * sc)
    lead_w = v.pingpong_delay(B.pop("lead"), STEP, mix=0.28, fb=0.38)
    add(master, lead_w, 0.76)
    add(send, lead_w, 0.5)
    del lead_w, sc
    add(master, B["perc"], 0.8)
    add(send, B.pop("perc"), 0.35)
    add(master, B["fx"], 0.7)
    add(send, B.pop("fx"), 0.6)
    gc.collect()

    # drums: intro filter sweep (bars 4-8), short room, crushed parallel, glue
    d = B.pop("drums").astype(np.float64)
    seg = int(8 * BAR * SR)
    cut = np.concatenate([np.full(int(4 * BAR * SR), 900.0), np.geomspace(900.0, 18000.0, seg - int(4 * BAR * SR))])
    for c in range(2):
        d[:seg, c] = co.time_varying_lpf(d[:seg, c], cut, reso=0.35)
    wet = v.room(d, mix=0.22, rt=0.24, seed=13)
    wet += v.hp(v.bitcrush(d * 1.2, bits=9, hold=4), 600.0) * 0.22
    del d
    wet = v.glue(wet, thresh=0.20, ratio=2.4)
    add(master, wet, 0.90)
    del wet
    gc.collect()
    ret = co.apply_cathedral_reverb(send.astype(np.float64), mix=0.32) - send
    del send
    add(master, ret, 0.5)
    del ret, B
    gc.collect()
    master = v.master_loop(master, target_rms_db=-12.2)
    out = os.path.join(co.AUDIO_DIR, "ost_black_lotus.flac")
    co.save_flac_16bit_stereo(out, master, SR)
    rms = 20 * math.log10(float(np.sqrt(np.mean(master ** 2))) + 1e-9)
    pk = 20 * math.log10(float(np.max(np.abs(master))) + 1e-9)
    print(f"[OST4] saved {out}  ({N / SR:.1f}s, RMS {rms:.1f} dBFS, peak {pk:.2f} dBFS)", flush=True)


if __name__ == "__main__":
    compose()
