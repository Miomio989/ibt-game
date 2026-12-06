"""
Immortal Blades Tournament - Track 3: "Jade Serpent Breaks"  (breakbeat / progressive breaks / rave).

130 BPM, 72 bars (2:13), swung 16ths.  E Phrygian-minor -> G major bridge -> F# minor key-lift climax ->
F#m7b5 - B7 pivot back to E minor (loops seamlessly into the intro).
  Intro (8)  | A (16) "serpent riddle" | B (16) "rave drive" | Bridge (8, G major, daegeum + saenghwang) |
  Climax (16, +2 semitone lift, taepyeongso + octave supersaw) | Outro (8, turnaround)
Lead hook (taepyeongso shawm -> supersaw -> daegeum) returns transformed in every section.
Ghost-note breakbeat, humanised timing/velocity, Reese bass locked to the kick, gayageum nonghyeon riffs,
janggu / kkwaenggwari layers, side-chained pads/stabs, tempo-synced ping-pong delay, cathedral reverb, mastering v2.
Usage:  python compose_ost3.py   ->  assets/audio/ost_jade_serpent.flac
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import compose_ost as co
import ost_voices as v

SR = co.SR
BPM = 130.0
BEAT = 60.0 / BPM
BAR = BEAT * 4
STEP = BEAT / 4
NBARS = 72
N = int(round(NBARS * BAR * SR))
SWING = 0.15 * STEP

PROG = (
    ["Em", "Em", "Em", "Em", "C", "D", "F", "B7"]                                   # intro
    + ["Em", "Em", "C", "D", "Em", "Em", "F", "B7"] + ["Em", "C", "D", "Em", "Am", "C", "F", "B7"]   # A
    + ["C", "D", "Em", "G", "C", "D", "F", "B7"] + ["C", "D", "Em", "G", "Am", "F", "D", "B7"]       # B
    + ["G", "D", "Em7", "Cmaj7", "G", "D", "Am7", "C#7"]                           # bridge (G major)
    + ["F#m", "D", "E", "F#m", "F#m", "G", "E", "C#7"] + ["F#m", "D", "A", "E", "F#m", "D", "Bm", "F#m"]  # climax
    + ["F#m7b5", "B7", "Em", "Em", "C", "D", "F", "B7"]                             # outro
)
assert len(PROG) == NBARS, len(PROG)

# lead motif cells: (step in 2 bars, semitone offset from tonic, length in steps)
M1 = [(0, 0, 2), (3, 0, 1), (4, 3, 2), (6, 5, 2), (8, 7, 4), (12, 5, 1), (13, 3, 1), (14, 0, 2),
      (16, 1, 3), (19, 0, 1), (20, -2, 2), (22, 0, 2), (24, -5, 4), (28, -2, 2), (30, 0, 2)]
M2 = [(0, 7, 2), (3, 7, 1), (4, 10, 2), (6, 12, 2), (8, 13, 4), (12, 12, 1), (13, 10, 1), (14, 7, 2),
      (16, 10, 3), (19, 7, 1), (20, 5, 2), (22, 3, 2), (24, 0, 4), (28, 3, 2), (30, 7, 2)]
M3A = [(0, 0, 6), (6, 4, 2), (8, 7, 4), (12, 9, 2), (14, 7, 2), (16, 4, 6), (22, 2, 2), (24, 4, 4), (28, 2, 2), (30, 0, 2)]
M3B = [(0, 9, 6), (6, 7, 2), (8, 11, 4), (12, 12, 2), (14, 11, 2), (16, 9, 6), (22, 7, 2), (24, 4, 4), (28, 7, 2), (30, 2, 2)]
M3C = [(0, 7, 2), (2, 9, 2), (4, 11, 2), (6, 12, 2), (8, 14, 2), (10, 16, 2), (12, 19, 4), (16, 19, 8), (24, 18, 8)]

SEC_BOUNDS = [(0, "intro"), (8, "A"), (24, "B"), (40, "bridge"), (48, "climax"), (64, "outro")]


def section(bar):
    s = "intro"
    for b, name in SEC_BOUNDS:
        if bar >= b:
            s = name
    return s


def key_info(bar):
    s = section(bar)
    if s == "bridge":
        return 7, 67      # G major, tonic MIDI (G4)
    if s == "climax":
        return 6, 66      # F# minor
    return 4, 64          # E minor


def spos(bar, st, jit=0.0, swing=True):
    sw = SWING if (swing and st % 2 == 1) else 0.0
    return int(round(((bar * 16 + st) * STEP + sw + jit) * SR))


# drum pattern cells: kick / snare / ghost-snare steps (per bar)
FUNK = [
    dict(k=[(0, 1.0), (7, 0.55), (10, 0.95)], s=[(4, 1.0), (12, 1.0)], g=[(2, 0.30), (9, 0.38), (15, 0.5)]),
    dict(k=[(0, 1.0), (3, 0.55), (10, 0.95), (13, 0.5)], s=[(4, 1.0), (12, 1.0)], g=[(7, 0.5), (11, 0.32), (14, 0.42), (15, 0.5)]),
]
DRIVE = [
    dict(k=[(0, 1.0), (6, 0.8), (10, 0.95)], s=[(4, 1.0), (12, 1.0)], g=[(7, 0.45), (9, 0.4), (15, 0.5)]),
    dict(k=[(0, 1.0), (3, 0.6), (10, 0.95), (14, 0.7)], s=[(4, 1.0), (12, 1.0)], g=[(7, 0.45), (11, 0.35), (15, 0.5)]),
]
HALF = [dict(k=[(0, 1.0), (10, 0.7)], s=[(8, 1.0)], g=[(14, 0.3)]),
        dict(k=[(0, 1.0), (6, 0.6), (11, 0.6)], s=[(8, 1.0)], g=[(15, 0.3)])]

BASS_PATS = [
    [(0, 3, 0), (3, 1, 12), (6, 2, 0), (10, 4, 0), (14, 2, 10)],
    [(0, 3, 0), (3, 1, 0), (7, 1, 12), (10, 3, 0), (13, 1, 0), (14, 2, 7)],
]
STAB_B = [(0, 0.9), (3, 0.7), (6, 0.8), (10, 0.9), (13, 0.6)]
STAB_C = [(2, 0.8), (6, 0.9), (10, 0.8), (14, 0.9)]
GA_A = [0, None, 2, None, 1, None, 3, 2, None, 1, None, 2, 3, None, 2, None]
GA_B = [0, 2, 1, 3, 2, 4, 3, 5, 4, 2, 3, 1, 2, 0, 1, 2]
GA_C = [0, 2, 4, 2, 3, 5, 4, 2, 0, 2, 4, 6, 5, 4, 3, 2]


def compose():
    print("[OST3] composing Jade Serpent Breaks ...", flush=True)
    rng = np.random.default_rng(130)
    B = {k: v.new_bus(N) for k in ("kick", "drums", "bass", "lead", "gaya", "pad", "stab", "perc", "fx")}
    kick = v.kick_break(1.0, tune=53.0)
    snares = {t: (v.tuned_snare(k, 5), v.tuned_snare(k, 6)) for t, k in ((64, 4), (67, 7), (66, 6))}
    ghosts = [v.snare_break(1.0, ghost=True, seed=40 + i) for i in range(3)]
    clapx = v.clap(1.0)
    hat_c = [co.synth_hihat(0.6, False, 0.2, seed=41), co.synth_hihat(0.6, False, -0.15, seed=43)]
    hat_o = co.synth_hihat(0.8, True, -0.2, seed=42)
    ride = v.ride(1.0)
    crash = co.synth_crash(0.9)
    toms_by = {t: v.tuned_toms(t) for t in (64, 67, 66)}
    bell_e, bell_c = co.synth_temple_bell(52, 0.85), co.synth_temple_bell(55, 0.85)
    jlow, jhigh = v.janggu("low"), v.janggu("high")
    kkw = v.kkwaenggwari(88)
    imp = v.impact(0.9, tune=34.0)
    kick_samples = []
    prev_voicing = None
    voicings = []
    for c in PROG:
        prev_voicing = v.voice_lead(c, prev_voicing, lo=53, hi=76, center=62)
        voicings.append(prev_voicing)

    def put(bus, st_sample, chunk, g=1.0):
        co.mix_add(B[bus], st_sample, chunk * g)

    for bar in range(NBARS):
        sec = section(bar)
        chord = PROG[bar]
        key_pc, tonic = key_info(bar)
        snare, snare_b = snares[tonic]
        toms = toms_by[tonic]
        vc = voicings[bar]
        b8 = bar % 8
        fill = (b8 == 7 and sec != "bridge") or (sec == "bridge" and b8 >= 6)
        turn = b8 >= 6                      # turnaround bars: no lead, fills / risers instead
        P = lambda st, jit=0.0, sw=True: spos(bar, st, jit, sw)

        # --------------------------------------------------------------- section markers
        if bar in (0, 8, 24, 48, 64):
            put("fx", P(0, 0, False), bell_c if sec == "climax" else bell_e, 0.9)
        if bar == 40:
            put("fx", P(0, 0, False), bell_c, 0.9)
        if bar in (8, 24, 40, 48, 64):
            put("drums", P(0, 0, False), crash, 0.85)
            put("fx", P(0, 0, False), imp, 0.8)
        if bar in (7, 23, 39, 47, 63, 71):      # reverse crash swell landing on the next downbeat
            rev = v.reverse_swell(crash, 0.6)
            put("fx", spos(bar + 1, 0, 0, False) - len(rev), rev)
        # --------------------------------------------------------------- drums
        if sec == "intro":
            cell = FUNK[bar % 2]
            kick_on, snare_on, hats_on = bar >= 4, bar >= 6, bar >= 4
        elif sec == "bridge":
            cell, kick_on, snare_on, hats_on = HALF[bar % 2], b8 < 6, b8 < 6, True
        elif sec in ("climax",):
            cell, kick_on, snare_on, hats_on = DRIVE[bar % 2], True, True, True
        elif sec == "B":
            cell, kick_on, snare_on, hats_on = DRIVE[bar % 2], True, True, True
        elif sec == "outro":
            cell, kick_on, snare_on, hats_on = FUNK[bar % 2], True, bar >= 66, True
        else:
            cell, kick_on, snare_on, hats_on = FUNK[bar % 2], True, True, True
        in_fill = fill
        for st, vel in cell["k"]:
            if not kick_on or (in_fill and st >= 8 and sec != "bridge"):
                continue
            if sec == "intro" and bar < 6 and st not in (0, 10):
                continue
            j = max(0.0, rng.normal(0, 0.002))
            put("kick", P(st, j), kick, vel * (0.92 + rng.uniform(-0.05, 0.05)))
            kick_samples.append(P(st, j))
        if snare_on:
            for st, vel in cell["s"]:
                if in_fill and st >= 8 and sec != "bridge":
                    continue
                j = rng.normal(0, 0.0025)
                sn = snare if st == 4 else snare_b
                put("drums", P(st, j), sn, vel * (0.9 + rng.uniform(-0.05, 0.05)))
                if sec in ("B", "climax"):
                    put("drums", P(st, j), clapx, 0.45)
            for st, vel in cell["g"]:
                if in_fill and st >= 8 and sec != "bridge":
                    continue
                put("drums", P(st, rng.normal(0, 0.002)), ghosts[(st + bar) % 3], vel * (0.85 + 0.3 * rng.random()))
        # hats / ride
        if hats_on:
            for st in range(16):
                j = rng.normal(0, 0.002)
                hv = 0.5 if st % 4 == 0 else (0.42 if st % 4 == 2 else 0.26)
                if sec in ("A", "outro", "intro") and st % 2:
                    continue
                if sec == "bridge" and st % 2:
                    continue
                if sec == "intro":
                    hv *= 0.5 + 0.12 * (bar - 4)
                if sec == "bridge":
                    hv *= 0.6
                if st in ((14,) if sec in ("A", "outro") else (6, 14)) and sec != "bridge" and sec != "intro":
                    put("drums", P(st, j), hat_o, 0.55 + 0.1 * rng.random())
                    continue
                put("drums", P(st, j), hat_c[st % 2], hv * (0.9 + 0.2 * rng.random()))
            if sec == "climax":
                for st in (2, 6, 10, 14):
                    put("drums", P(st, rng.normal(0, 0.002)), ride, 0.55 + 0.1 * rng.random())
        # fills (snare roll + toms) on the last bar of each 8
        if in_fill:
            if sec == "bridge":
                n_roll = 8 if b8 == 6 else 16
                for k in range(n_roll):
                    stp = (8 + k * (8 / n_roll)) if b8 == 6 else (k * (16 / n_roll))
                    put("drums", int(round(spos(bar, 0, 0, False) + stp * STEP * SR)), ghosts[k % 3] if k % 2 else snare_b,
                        (0.25 + 0.75 * k / n_roll) * 0.9)
            else:
                for k in range(8):
                    st = 8 + k
                    vel = 0.35 + 0.075 * k
                    if sec in ("B", "climax") and k >= 4:
                        put("drums", P(st, 0, False), toms[k - 4], 0.85)
                    else:
                        put("drums", P(st, rng.normal(0, 0.0015)), snare_b, vel)
                if b8 == 7 and sec in ("A", "B", "climax") and (bar in (23, 39) or sec == "climax"):
                    for k in range(8):  # 32nd-note stutter on the final beat
                        put("drums", int(round(spos(bar, 12, 0, False) + k * STEP * 0.5 * SR)), ghosts[k % 3], 0.35 + 0.08 * k)
                put("kick", P(8, 0, False), kick, 0.95)
                kick_samples.append(P(8, 0, False))
                if sec in ("B", "climax"):
                    put("kick", P(10, 0, False), kick, 0.85)
                    kick_samples.append(P(10, 0, False))

        # --------------------------------------------------------------- ethnic percussion
        if sec in ("B", "climax"):
            if not turn or b8 == 6:
                for st, kind, vel in ((0, "low", 0.8), (3, "high", 0.55), (8, "low", 0.6), (11, "high", 0.6), (14, "high", 0.5)):
                    put("perc", P(st, rng.normal(0, 0.002)), jlow if kind == "low" else jhigh, vel * (0.9 + 0.2 * rng.random()))
            if bar % 2 == 0:
                put("perc", P(0, 0, False), kkw, 0.7)
            if bar % 2 == 1 and not turn:
                put("perc", P(8, 0, False), kkw, 0.45)
        elif sec == "A" and bar >= 16:
            for st, kind, vel in ((6, "high", 0.4), (14, "high", 0.35)):
                put("perc", P(st, rng.normal(0, 0.002)), jhigh, vel)
            if bar % 4 == 0:
                put("perc", P(0, 0, False), jlow, 0.6)
        elif sec == "bridge" and not turn:
            put("perc", P(0, 0, False), jlow, 0.65)
            put("perc", P(8, 0, False), jhigh, 0.4)
        elif sec == "intro" and bar >= 4:
            put("perc", P(0, 0, False), jlow, 0.55)

        # --------------------------------------------------------------- bass
        rb = v.bass_midi(chord, 28)
        minor = v.is_minor(chord)
        if sec in ("A", "B", "climax", "outro"):
            pat = BASS_PATS[bar % 2]
            cutoff = 560 + 380 * math.sin(bar / 3.0) + (520 if sec in ("B", "climax") else 0)
            for st, ln, iv in pat:
                if iv == 10 and not (v.is_minor(chord) or "7" in chord):
                    iv = 12                                   # b7 only over minor / dominant chords
                if iv == 7 and sec == "A" and bar < 12:
                    iv = 0
                vel = 0.82 + 0.12 * (st % 4 == 2) + rng.uniform(-0.05, 0.05)
                put("bass", P(st), v.reese(rb + iv, ln * STEP * 0.96, vel, cutoff=cutoff,
                                           detune=0.0065 + 0.002 * (sec == "climax"), mov=0.3 + 0.1 * (bar % 4),
                                           phase_seed=bar, accent=0.6 * (st == 0), minor=minor))
        if sec == "intro" and bar >= 4:
            put("bass", P(0, 0, False), v.reese(rb, BAR * 1.0, 0.75, cutoff=240 + 70 * (bar - 4), detune=0.004, mov=0.2, phase_seed=bar), 0.9)
        if sec == "bridge":
            put("bass", P(0, 0, False), v.reese(rb + 12 if b8 == 7 else rb, BAR * 0.98, 0.78, cutoff=300, detune=0.003,
                                                mov=0.15, phase_seed=bar, sub=1.0), 0.9)

        # --------------------------------------------------------------- pads
        pad_vel = {"intro": 0.42, "A": 0.46, "B": 0.5, "bridge": 0.62, "climax": 0.58, "outro": 0.48}[sec]
        put("pad", P(0, 0, False), co.synth_wide_pad_chord(vc, BAR * 1.08, vel=pad_vel, cutoff=1500 + 900 * (sec in ("climax", "bridge")) + 400 * math.sin(bar / 5.0)))
        if sec in ("intro", "bridge", "outro") and bar % 2 == 0:
            put("pad", P(0, 0, False), v.saenghwang([m + 12 for m in vc] if sec != "bridge" else vc, BAR * 2.05, 0.5 if sec == "bridge" else 0.4, cutoff=3600))

        # --------------------------------------------------------------- gayageum
        tones = v.chord_tones(chord, 64, 90)
        if sec in ("intro", "A", "B", "climax", "outro") and not (sec == "intro" and bar < 1):
            if sec == "intro":
                pat, gv = (GA_A, 0.7) if bar < 4 else (GA_B, 0.65)
            elif sec == "A":
                pat, gv = (GA_A, 0.8) if bar < 16 else (GA_B, 0.75)
            elif sec == "B":
                pat, gv = GA_B, 0.8
            elif sec == "climax":
                pat, gv = GA_C, 0.82
            else:
                pat, gv = GA_A, 0.7
            if turn and b8 == 7 and sec in ("A", "B", "climax"):  # fast ascending run into next section
                for k in range(8):
                    m = tones[min(len(tones) - 1, k)]
                    put("gaya", P(8 + k, rng.normal(0, 0.0015)), v.gayageum(m, STEP * 1.6, 0.55 + 0.05 * k, bend=0.6 if k % 4 == 0 else 0.0, pan=-0.5 + k * 0.14), 1.0)
                pat = [p if i < 8 else None for i, p in enumerate(pat)]
            for st in range(16):
                idx = pat[st]
                if idx is None:
                    continue
                m = tones[idx % len(tones)] + (12 if idx >= len(tones) else 0)
                if m > 91:
                    m -= 12
                vel = gv * (0.55 + 0.35 * (st % 4 == 0) + 0.12 * (st % 4 == 2) + rng.uniform(-0.05, 0.05))
                bend = 1.0 if (st == 0 and bar % 4 == 0) else 0.0
                put("gaya", P(st, rng.normal(0, 0.002)), v.gayageum(m, STEP * 2.6, vel, bend=bend, pan=-0.35 if st % 2 else 0.35, seed=bar), 1.0)
        if sec == "bridge" and not turn:
            for st in (0, 4, 8, 12):
                m = tones[(st // 4 * 2) % len(tones)]
                put("gaya", P(st, rng.normal(0, 0.002)), v.gayageum(m - 12 if m > 78 else m, STEP * 4, 0.7, pan=0.3 * (1 if st % 8 == 0 else -1), vib=0.006), 1.0)
        if sec == "A" and b8 == 0 and bar >= 8:   # nonghyeon opening gesture
            put("gaya", P(0, 0, False), v.gayageum(76, BAR * 0.9, 0.6, bend=2.0, vib=0.012, pan=0.0), 0.8)

        # --------------------------------------------------------------- stabs
        if sec in ("B", "climax") and not turn:
            for st, vel in (STAB_B if sec == "B" else STAB_C):
                put("stab", P(st, rng.normal(0, 0.002)), v.rave_stab([m + 12 for m in vc[:4]], STEP * 1.4, vel * 0.75, cutoff=2800 + 800 * (sec == "climax"), pan=0.25 * (1 if st % 6 else -1), seed=bar * 7 + st), 1.0)

        # --------------------------------------------------------------- lead (2-bar phrases, silent on turnaround bars)
        def play(cells, inst, base, vmul=1.0, octv=False, pan=0.0):
            lo_st = 16 * (bar % 2)
            for st, off, dur in cells:
                if not (lo_st <= st < lo_st + 16):
                    continue
                st -= lo_st
                m = base + off
                if dur >= 2:
                    m = v.fit_note(m, chord, key_pc)
                vel = vmul * (0.88 + 0.12 * rng.random())
                at = P(st, rng.normal(0, 0.002))
                if inst == "tae":
                    put("lead", at, v.taepyeongso(m, dur * STEP * 0.97, vel, slide=1.0 if dur >= 3 else 0.5, pan=pan,
                                                  swell=0.1 if dur >= 4 else 0.0), 1.0)
                elif inst == "ss":
                    put("lead", at, v.supersaw_lead(m, dur * STEP * 0.97, vel, bright=1.1, octave=octv, pan=pan), 1.0)
                else:
                    put("lead", at, v.daegeum(m, dur * STEP * 0.99, vel, slide=0.5 if dur >= 3 else 0.2, pan=pan), 1.0)

        if not turn:
            if sec == "A" and bar >= 16:
                play(M1, "tae", tonic, 0.85)
            elif sec == "B":
                cells = M1 if ((bar // 2) % 2 == 0) else M2
                play(cells, "tae", tonic, 0.75)
                play(cells, "ss", tonic, 0.8, octv=True)
            elif sec == "bridge":
                play([M3A, M3B, M3A, M3C][(bar - 40) // 2], "dae", tonic, 0.95)
            elif sec == "climax":
                cells = M2 if ((bar // 2) % 2 == 0) else M1
                play(cells, "ss", tonic, 0.95, octv=True)
                play(cells, "tae", tonic, 0.7)
            elif sec == "outro" and bar >= 66:
                play(M1, "dae", tonic, 0.75)
            elif sec == "intro" and bar == 4:
                play(M1, "dae", tonic + 12, 0.5)
        # counter-line: sustained taepyeongso notes with scoop-in during the climax
        if sec == "climax" and bar % 2 == 0 and not turn:
            m = vc[-1] + 12
            put("lead", P(0, 0, False), v.taepyeongso(m, BAR * 1.9, 0.5, slide=2.0, vib=0.014, pan=0.4, swell=0.25), 0.8)
        # bridge: last 2 bars -> tonal riser into the key lift
        if bar in (6, 22, 38, 46, 62):
            ln = 2 * BAR
            put("fx", P(0, 0, False), v.riser(ln, 500, 11000, 1.0, tonal=tonic - 24, seed=bar), 1.0)
        if bar == 70:
            put("fx", P(0, 0, False), v.riser(2 * BAR, 500, 10000, 0.9, tonal=40, seed=71), 1.0)
        if bar in (24, 48):
            put("fx", P(0, 0, False), v.downlifter(1.8, 0.6), 1.0)

    # ------------------------------------------------------------------ bus processing (memory-lean: one float32 accumulator)
    import gc
    print("[OST3] mixing ...", flush=True)
    kick_env = v.sidechain_env(N, kick_samples, depth=0.62, rel=14.0, length=0.2)
    sc = kick_env[:, None].astype(np.float32)
    del kick_env
    master = np.zeros((N, 2), np.float32)
    send = np.zeros((N, 2), np.float32)

    def add(dst, x, g):
        dst += (np.asarray(x, dtype=np.float32) * np.float32(g))

    add(master, B.pop("kick"), 1.0)
    B["bass"] *= (0.5 + 0.5 * sc)
    add(master, B.pop("bass"), 0.9)
    B["pad"] *= (0.34 + 0.66 * sc)
    add(master, B["pad"], 0.6)
    add(send, B.pop("pad"), 0.7)
    B["stab"] *= (0.42 + 0.58 * sc)
    stab_w = v.pingpong_delay(B.pop("stab"), STEP, mix=0.16, fb=0.30)
    add(master, stab_w, 0.5)
    add(send, stab_w, 0.3)
    del stab_w
    B["gaya"] *= (0.70 + 0.30 * sc)
    gaya_w = v.pingpong_delay(B.pop("gaya"), STEP, mix=0.22, fb=0.34)
    add(master, gaya_w, 0.75)
    add(send, gaya_w, 0.5)
    del gaya_w, sc
    lead_w = v.pingpong_delay(B.pop("lead"), STEP, mix=0.30, fb=0.40)
    add(master, lead_w, 0.78)
    add(send, lead_w, 0.5)
    del lead_w
    add(master, B["perc"], 0.8)
    add(send, B.pop("perc"), 0.35)
    add(master, B["fx"], 0.7)
    add(send, B.pop("fx"), 0.6)
    gc.collect()

    # drums: filter-sweep the intro break, short room, bit-crushed parallel grit, glue
    d = B.pop("drums").astype(np.float64)
    seg = int(8 * BAR * SR)
    cut = np.geomspace(550.0, 18000.0, seg)
    for c in range(2):
        d[:seg, c] = co.time_varying_lpf(d[:seg, c], cut, reso=0.35)
    wet = v.room(d, mix=0.30, rt=0.30, seed=11)
    wet += v.hp(v.bitcrush(d * 1.2, bits=9, hold=4), 500.0) * 0.14
    del d
    wet = v.glue(wet, thresh=0.20, ratio=2.4)
    add(master, wet, 0.92)
    del wet
    gc.collect()

    ret = co.apply_cathedral_reverb(send.astype(np.float64), mix=0.34) - send
    del send
    add(master, ret, 0.55)
    del ret, B
    gc.collect()
    master = v.master_loop(master, target_rms_db=-13.3)
    out = os.path.join(co.AUDIO_DIR, "ost_jade_serpent.flac")
    co.save_flac_16bit_stereo(out, master, SR)
    rms = 20 * math.log10(float(np.sqrt(np.mean(master ** 2))) + 1e-9)
    pk = 20 * math.log10(float(np.max(np.abs(master))) + 1e-9)
    print(f"[OST3] saved {out}  ({N / SR:.1f}s, RMS {rms:.1f} dBFS, peak {pk:.2f} dBFS)", flush=True)


if __name__ == "__main__":
    compose()
