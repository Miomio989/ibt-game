"""
Immortal Blades Tournament - Track 8: "Aurora Gate"  (techno-trance / euphoric progressive trance).

138 BPM, 88 bars (2:33).  B minor -> D major Canon-progression breakdown (D A Bm F#m G D G A) that closes on G#7 ->
whole-step lift to C# minor (the A that precedes G#7 is also VI of C# minor) -> the outro Em - G - A - F#7 -> Bm
brings the loop home (F#7 = V7 of B minor).
  Intro (8) | A "ignition" (16) | B "anthem" (16, IV-I-V-vi) | Break "canon" (16, D major) | Climax (24, C# minor) | Outro (8)
Hook (4 bars, 3+3+2 trance rhythm): B B A F# A B | D D B G ... the classic rising-and-falling gate melody, then an
"anthem" (B section) over G - D - A - Bm, then a slow Canon-sequence lead in the break, and finally the hook an octave
up, doubled in unison supersaws.  Rolling off-beat bass, 16th plucks, trance-gated supersaw pad, 3+3+2 chord stabs,
snare-roll build with white-noise riser, humanised, side-chained, mastered by Mastering v4.
Usage:  python compose_ost8.py   ->  assets/audio/ost_aurora_gate.flac
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import compose_ost as co
import ost_kit5 as k
import ost_master4 as m4
import ost_voices as v

BPM, NBARS = 138.0, 88
M = k.Mixer(NBARS, BPM, ["kick", "drums", "bass", "arp", "lead", "pad", "stab", "perc", "fx", "ep"], rev_mix=0.34)
BAR, STEP, N = M.bar, M.step, M.N

PROG = (["Bm", "Bm", "G", "G", "Bm", "Bm", "G", "A"]                                                    # intro
        + ["Bm", "G", "D", "A"] * 2 + ["Bm", "G", "Em", "F#7"] * 2                                      # A
        + ["G", "D", "A", "Bm"] * 2 + ["Em", "Bm", "G", "A"] * 2                                        # B
        + ["D", "A", "Bm", "F#m", "G", "D", "G", "A"] + ["D", "A", "Bm", "F#m", "G", "D", "A", "G#7"]    # break (Canon)
        + ["C#m", "A", "E", "B"] * 2 + ["C#m", "A", "F#m", "G#7"] * 2 + ["A", "E", "F#m", "G#7", "C#m", "A", "B", "B"]  # climax
        + ["C#m", "A", "E", "B", "Em", "G", "A", "F#7"])                                                # outro
assert len(PROG) == NBARS, len(PROG)
SEC = [(0, "intro"), (8, "A"), (24, "B"), (40, "break"), (56, "climax"), (80, "outro")]


def section(bar):
    s = "intro"
    for b, n in SEC:
        if bar >= b:
            s = n
    return s


def key_pc(bar):
    sec = section(bar)
    if sec == "break":
        return 2
    if sec == "climax" or (sec == "outro" and bar < 84):
        return 1
    return 11


def TON(bar):
    return {2: 74, 1: 73, 11: 71}[key_pc(bar)]


TH = [(0, 12, 3), (3, 12, 3), (6, 10, 2), (8, 7, 3), (11, 10, 1), (12, 12, 4),
      (16, 15, 3), (19, 15, 3), (22, 12, 2), (24, 12, 3), (27, 10, 1), (28, 7, 4),
      (32, 15, 3), (35, 15, 3), (38, 14, 2), (40, 12, 3), (43, 14, 1), (44, 15, 4),
      (48, 14, 3), (51, 14, 3), (54, 12, 2), (56, 10, 6), (62, 7, 2)]                       # Bm G D A
TA3 = [(32, 12, 3), (35, 12, 3), (38, 8, 2), (40, 12, 4), (44, 8, 4), (48, 11, 3), (51, 11, 3), (54, 14, 2), (56, 14, 6), (62, 11, 2)]   # Em | F#7
TB = [(0, 12, 6), (6, 10, 2), (8, 8, 4), (12, 12, 4), (16, 15, 6), (22, 14, 2), (24, 12, 4), (28, 10, 4),
      (32, 14, 6), (38, 12, 2), (40, 10, 4), (44, 14, 4), (48, 15, 6), (54, 14, 2), (56, 12, 6), (62, 10, 2)]   # G D A Bm
TB2 = [(0, 12, 6), (6, 10, 2), (8, 7, 4), (12, 12, 4), (16, 15, 6), (22, 14, 2), (24, 12, 4), (28, 15, 4),
       (32, 15, 6), (38, 12, 2), (40, 8, 4), (44, 12, 4), (48, 14, 6), (54, 12, 2), (56, 10, 4), (60, 14, 4)]   # Em Bm G A
BK = [(0, 12, 6), (6, 11, 2), (8, 9, 4), (12, 7, 4), (16, 9, 6), (22, 7, 2), (24, 4, 4), (28, 2, 4),
      (32, 4, 6), (38, 5, 2), (40, 7, 4), (44, 9, 4), (48, 11, 6), (54, 9, 2), (56, 7, 4), (60, 4, 4),
      (64, 5, 6), (70, 7, 2), (72, 9, 4), (76, 12, 4), (80, 11, 6), (86, 9, 2), (88, 7, 4), (92, 4, 4),
      (96, 5, 4), (100, 9, 4), (104, 12, 4), (108, 9, 4), (112, 11, 8), (120, 9, 4), (124, 7, 4)]   # D A Bm F#m G D G A (base D5)

rng = np.random.default_rng(138)
phrase = k.make_phrase(M, rng, PROG, key_pc, TON)
GATE = [1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0]
STAB = [0, 3, 6, 8, 11, 14]


def compose():
    print("[OST8] composing Aurora Gate ...", flush=True)
    kick_b = k.kick_deep(61.7, length=0.42, drive=2.8, body_decay=9.5, sweep=230.0, click=0.7)
    kick_c = k.kick_deep(69.3, length=0.42, drive=2.8, body_decay=9.5, sweep=240.0, click=0.7)
    clapx = v.clap(1.0, seed=20, tail=0.28)
    snare = k.snare_techno(1.0, tune=200.0, seed=4)
    hat_c = [k.hat(False, 1.0, seed=91, pan=-0.2), k.hat(False, 1.0, seed=93, pan=0.25)]
    hat_o = [k.hat(True, 1.0, seed=92, pan=0.25), k.hat(True, 1.0, seed=94, pan=-0.25)]
    crash = co.synth_crash(0.95)
    imp = v.impact(0.9, tune=34.0)
    chime = k.fm_chime(59, 0.7)
    rim = v.rim(1.0)
    voicings, pv = [], None
    for c in PROG:
        pv = v.voice_lead(c, pv, lo=54, hi=77, center=63)
        voicings.append(pv)

    for bar in range(NBARS):
        sec, chord, vc = section(bar), PROG[bar], voicings[bar]
        ton, kpc = TON(bar), key_pc(bar)
        P = lambda st, jit=0.0: M.pos(bar, st, jit)
        b8 = bar % 8
        fill = b8 == 7 and sec != "break"
        rb = v.bass_midi(chord, 30)
        kk = kick_c if kpc == 1 else kick_b

        if bar in (0, 8, 24, 40, 56, 80):
            M.put("fx", P(0), chime, 0.8)
        if bar in (8, 24, 56):
            M.put("drums", P(0), crash, 0.9)
            M.put("fx", P(0), imp, 0.85)
        if bar in (40, 80):
            M.put("drums", P(0), crash, 0.55)
        if bar in (7, 23, 39, 55, 79):
            rev = k.reverse_crash(crash, 0.7)
            M.put("fx", P(0) + int(BAR * co.SR) - len(rev), rev)
        if bar in (6, 22, 38, 78):
            M.put("fx", P(0), v.riser(2 * BAR, 500, 12500, 1.0, tonal=ton - 36, seed=bar), 0.9)
        if bar == 52:
            M.put("fx", P(0), v.riser(4 * BAR, 400, 13000, 1.0, tonal=ton - 36, seed=5), 1.0)
        if bar in (24, 56):
            M.put("fx", P(0), v.downlifter(2.0, 0.6), 1.0)

        # ---- drums
        if sec == "break":
            if bar >= 52:
                for st in (0, 4, 8, 12):
                    if bar == 55 and st >= 8:
                        continue
                    M.kick(P(st), kk, 0.55 + 0.1 * (bar - 52) + 0.06 * (st == 0))
            elif bar >= 48:
                M.kick(P(0), kk, 0.7)
        else:
            for st in (0, 4, 8, 12):
                if fill and st == 12 and sec != "outro":
                    continue
                if sec == "outro" and bar == 87 and st >= 8:
                    continue
                M.kick(P(st, max(0.0, rng.normal(0, 0.001))), kk, (1.0 if st == 0 else 0.95) * (0.97 + rng.uniform(-0.03, 0.03)))
        hats_on = sec in ("A", "B", "climax", "outro") or (sec == "intro" and bar >= 2) or (sec == "break" and bar >= 52)
        if hats_on:
            for st in range(16):
                j = rng.normal(0, 0.0012)
                if st % 4 == 2:
                    M.put("drums", P(st, j), hat_o[(st // 4) % 2], 0.92 + 0.08 * rng.random())
                elif st % 2 == 1 and (sec in ("B", "climax") or (sec == "A" and bar >= 16)):
                    M.put("drums", P(st, j), hat_c[st % 2], (0.36 + 0.12 * (st % 4 == 3)) * (0.85 + 0.3 * rng.random()))
        clap_on = (sec == "A" and bar >= 12) or sec in ("B", "climax") or (sec == "outro" and bar < 86)
        if clap_on:
            for st in (4, 12):
                if fill and st == 12:
                    continue
                M.put("drums", P(st, rng.normal(0, 0.001)), clapx, 0.8 + 0.1 * rng.random())
                if sec in ("B", "climax"):
                    M.put("drums", P(st), snare, 0.3)
        if sec in ("B", "climax") and not fill:
            M.put("perc", P(7 if bar % 2 else 15), rim, 0.4)
        if sec == "break" and bar >= 52:
            kb = bar - 52
            spacing = (4, 2, 1, 0.5)[kb]
            t_cur = 0.0
            while t_cur < 16:
                if bar == 55 and t_cur >= 14:
                    break
                g = (kb * 16 + t_cur) / 64.0
                M.put("drums", int(round(P(0) + t_cur * STEP * co.SR)), snare, 0.22 + 0.78 * g)
                t_cur += spacing
        if fill and sec in ("A", "B", "climax", "intro", "outro"):
            for q in range(8):
                M.put("drums", P(8 + q, rng.normal(0, 0.001)), snare, 0.25 + 0.08 * q)

        # ---- rolling off-beat bass
        bass_on = sec in ("A", "B", "climax", "outro") or (sec == "intro" and bar >= 4)
        if bass_on:
            cut = 560 + 280 * math.sin(bar / 3.3) + (320 if sec in ("B", "climax") else 0)
            steps = [2, 3, 6, 7, 10, 11, 14, 15] if (sec != "intro" and sec != "outro" or bar < 84) else [2, 6, 10, 14]
            for st in steps:
                if fill and st >= 12:
                    continue
                up = 12 if (st in (3, 11) and sec in ("B", "climax")) else 0
                M.put("bass", P(st), k.pluck_bass(rb + up, STEP * 0.92, 0.82 + 0.1 * (st % 4 == 2) + rng.uniform(-0.04, 0.04), cutoff=cut, decay=11.0), 1.0)

        # ---- pad: gated supersaw in B / climax, long and warm elsewhere
        pad_v = {"intro": 0.44, "A": 0.42, "B": 0.44, "break": 0.62, "climax": 0.50, "outro": 0.44}[sec]
        pad = k.lush_pad(vc, BAR * 1.08, pad_v, cutoff=1700 + 1000 * (sec in ("break", "climax")), atk=0.4, rel=0.5, seed=bar, sweep=0.5)
        if sec in ("B", "climax") and bar % 8 >= 4:
            pad = k.trance_gate(pad, STEP, GATE, depth=0.9) * 1.25
        M.put("pad", P(0), pad, 1.0)

        # ---- 16th plucks
        tones = v.chord_tones(chord, 59, 92)
        if sec in ("A", "B", "climax", "outro") or (sec == "intro" and bar >= 4) or (sec == "break" and (bar % 2 == 0)):
            pat = [0, 2, 4, 2, 1, 3, 5, 3, 2, 4, 6, 4, 3, 5, 7, 5] if bar % 2 == 0 else [0, 1, 2, 4, 3, 2, 4, 5, 4, 3, 5, 6, 5, 4, 3, 2]
            fcut = 2000 + 1800 * (0.5 + 0.5 * math.sin(bar / 2.2)) + (900 if sec == "climax" else 0)
            for st in range(16):
                if (sec in ("intro", "break")) and st % 2:
                    continue
                m = tones[pat[st] % len(tones)]
                if m > 90:
                    m -= 12
                vel = (0.36 if sec != "climax" else 0.44) * (0.62 + 0.38 * (st % 4 == 0) + 0.15 * (st % 4 == 2) + rng.uniform(-0.05, 0.05))
                M.put("arp", P(st, rng.normal(0, 0.001)), k.pluck_synth(m, STEP * 1.6, vel, pan=-0.4 if st % 2 else 0.4, cutoff=fcut, decay=13.0), 1.0)

        # ---- 3+3+2 supersaw chord stabs
        if (sec in ("B", "climax") and not fill) or (sec == "A" and bar >= 16 and not fill):
            for i, st in enumerate(STAB):
                if sec == "A" and i % 2:
                    continue
                M.put("stab", P(st, rng.normal(0, 0.001)), k.super_voice([m + 12 for m in vc[:4]], STEP * 1.7, (0.8 if sec != "A" else 0.6) * (0.95 if i % 3 == 0 else 0.8),
                                                                       cutoff=3200 + 600 * (sec == "climax"), pan=0.25 * (1 if i % 2 else -1), env_amt=2.0, env_rate=14.0, voices=5, detune=0.012, seed=bar * 9 + i, rel=0.04), 1.0)

    # ---- melodic material
    sv = lambda m, d, vel, pan: k.super_voice([m], d, vel * 0.8, cutoff=5400, pan=pan, spread=0.6, voices=7, detune=0.012, env_amt=1.1, env_rate=3.0, atk=0.008, rel=0.08, seed=int(m))
    sv2 = lambda m, d, vel, pan: k.super_voice([m, m + 12], d, vel * 0.55, cutoff=6400, pan=pan, spread=0.85, voices=7, detune=0.013, env_amt=1.1, env_rate=3.0, atk=0.008, rel=0.08, seed=int(m) + 2)
    ep = lambda m, d, vel, pan: k.epiano_fm(m, d, vel * 0.5, pan, bright=1.0)
    bl = lambda m, d, vel, pan: k.fm_bell(m, max(d, 0.5), vel * 0.7, pan)
    sl = lambda m, d, vel, pan: k.soft_lead(m, d, vel, pan, vib=0.006)
    phrase("ep", TH[:12], 6, bl, 0.35, base=71, pan=0.2)
    phrase("ep", TH, 12, ep, 0.6, base=71, pan=-0.2)
    for b0 in (16, 20):
        phrase("lead", TH[:12], b0, bl, 0.5, base=71, pan=0.3)
        phrase("lead", TA3, b0, bl, 0.5, base=71, pan=0.3)
        phrase("ep", TH[:12], b0, ep, 0.75, base=71, pan=-0.2)
        phrase("ep", TA3, b0, ep, 0.75, base=71, pan=-0.2)
    for b0 in (24, 28):
        phrase("lead", TB, b0, sv, 0.85, base=71, pan=0.0)
    for b0 in (32, 36):
        phrase("lead", TB2, b0, sv2 if b0 == 36 else sv, 0.88, base=71, pan=0.0)
    phrase("lead", BK, 40, sl, 0.72, base=74, pan=0.0, tail=0.99)
    phrase("lead", BK, 40, bl, 0.33, base=86, pan=0.35)
    phrase("lead", BK, 48, sv, 0.66, base=74, pan=0.0, tail=0.99)
    for b0 in (56, 60):
        phrase("lead", TH, b0, sv2, 0.9, base=73, pan=0.0)
    for b0 in (64, 68):
        phrase("lead", TB, b0, sv2, 0.9, base=73, pan=0.0)
    for b0 in (72,):
        phrase("lead", TH, b0, sv2, 0.92, base=73, pan=0.0)
    phrase("lead", TB2, 80, sl, 0.6, base=73, pan=0.0)
    phrase("lead", TH[:12], 84, bl, 0.5, base=71, pan=0.2)

    print("[OST8] mixing ...", flush=True)
    cfg = {
        "kick": dict(g=1.0), "drums": dict(g=0.92, rev=0.12), "bass": dict(g=0.92, sc=0.7, hp=34),
        "arp": dict(g=0.62, sc=0.35, dly=(0.30, 0.38), wide=True, rev=0.32),
        "lead": dict(g=0.82, sc=0.25, dly=(0.28, 0.38), wide=True, rev=0.42), "ep": dict(g=0.72, sc=0.2, dly=(0.22, 0.34), wide=True, rev=0.38),
        "pad": dict(g=0.60, hp=120, sc=0.7, wide=True, rev=0.70), "stab": dict(g=0.52, sc=0.5, dly=(0.22, 0.32), wide=True, rev=0.30),
        "perc": dict(g=0.6, rev=0.2), "fx": dict(g=0.72, rev=0.5),
    }
    mix = M.render(cfg, drum_crush=0.18, glue_thresh=0.2)
    out = m4.master(mix, target_lufs=-11.5, eq_strength=0.55, width=1.14, air_db=1.6)
    dst = os.path.join(co.AUDIO_DIR, "ost_aurora_gate.flac")
    m4.save_flac(dst, out, seed=8)
    print(f"[OST8] saved {dst}  ({N / co.SR:.1f}s)", flush=True)


if __name__ == "__main__":
    compose()
