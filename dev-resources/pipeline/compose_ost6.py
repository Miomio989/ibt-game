"""
Immortal Blades Tournament - Track 6: "Hellgate Protocol"  (hard techno / industrial).

148 BPM, 80 bars (2:10).  F# Phrygian-minor -> semitone lift to G minor for the final assault -> Gm - Eb - Cm - D(+)
-> the outro slides Gm - Eb - C#7 - F#m, so the C#7 (V7 of the home key) pulls the loop back to the intro.
  Intro (8) | A "riff" (16) | B "assault" (16) | Break "gate" (8, heartbeat + sirens) | Final (24, G minor) | Outro (8)
Distorted tuned kick, sidechained "rumble" bass on the off-beats, rolling 16th techno bass, a chugging distorted
power-chord riff (a Phrygian b2/b3 gallop that follows the chord roots), TB-303 acid, a brass-hit + screech-lead motif
(question / answer, 4 bars) that returns as hoover-style supersaw in the final, industrial clanks, gated noise,
sirens, risers and impacts.  Aggressive but never harsh: tuned snares, mastered by Mastering v4.
Usage:  python compose_ost6.py   ->  assets/audio/ost_hellgate_protocol.flac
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

BPM, NBARS = 148.0, 80
M = k.Mixer(NBARS, BPM, ["kick", "drums", "bass", "rumble", "riff", "lead", "pad", "acid", "perc", "fx", "stab"], rev_mix=0.34)
BAR, STEP, N = M.bar, M.step, M.N

PROG = (["F#m"] * 7 + ["C#7"]                                                                    # intro
        + (["F#m"] * 3 + ["G"] + ["F#m"] * 2 + ["D", "C#7"]) * 2                                  # A
        + ["F#m", "D", "A", "E"] * 2 + ["Bm", "G", "D", "C#7"] * 2                                # B
        + ["F#m", "D", "F#m", "D", "Bm", "G", "C#7", "C#7"]                                       # break
        + ["Gm", "Gm", "Eb", "D"] * 2 + ["Gm", "Cm", "Eb", "D"] * 2 + ["Gm", "Eb", "Cm", "D", "Gm", "Gm", "Eb", "D"]  # final
        + ["Gm", "Gm", "Eb", "Eb", "Cm", "Cm", "Eb", "C#7"])                                      # outro
assert len(PROG) == NBARS, len(PROG)
SEC = [(0, "intro"), (8, "A"), (24, "B"), (40, "break"), (48, "final"), (72, "outro")]


def section(bar):
    s = "intro"
    for b, n in SEC:
        if bar >= b:
            s = n
    return s


hi_key = lambda bar: section(bar) in ("final", "outro") and bar < 79
key_pc = lambda bar: 7 if hi_key(bar) else 6
TON = lambda bar: 67 if hi_key(bar) else 66

# riff over 2 bars: (step, semitones above the chord root, length)  - Phrygian gallop
RIFF = [(0, 0, 2), (2, 0, 1), (3, 0, 1), (5, 0, 1), (6, 0, 1), (8, 0, 2), (10, 0, 1), (11, 0, 1), (13, 3, 1), (14, 1, 1), (15, 0, 1),
        (16, 0, 2), (18, 0, 1), (19, 0, 1), (21, 0, 1), (22, 0, 1), (24, 5, 2), (26, 3, 2), (28, 1, 2), (30, 0, 2)]
# motif (4 bars): question (2 bars) + answer (2 bars), offsets from the tonic
H1 = [(0, 0, 3), (3, 1, 1), (4, 0, 2), (6, -2, 2), (8, 0, 3), (11, 3, 1), (12, 1, 2), (14, 0, 2),
      (16, 7, 3), (19, 6, 1), (20, 3, 2), (22, 1, 2), (24, 0, 6), (30, -2, 2),
      (32, 0, 3), (35, 1, 1), (36, 0, 2), (38, -2, 2), (40, 0, 3), (43, 3, 1), (44, 5, 2), (46, 7, 2),
      (48, 10, 4), (52, 8, 2), (54, 7, 2), (56, 6, 4), (60, 7, 4)]
BRK = [(0, 12, 16), (16, 13, 16), (32, 12, 16), (48, 15, 8), (56, 13, 8), (64, 12, 16), (80, 10, 16), (96, 11, 14)]  # slow siren-like line

rng = np.random.default_rng(148)
phrase = k.make_phrase(M, rng, PROG, key_pc, TON)


def compose():
    print("[OST6] composing Hellgate Protocol ...", flush=True)
    kick_f = v.kick_hard(1.0, tune=46.25)
    kick_g = v.kick_hard(1.0, tune=49.0)
    snares = {t: k.snare_techno(1.0, tune=mtof_) for t, mtof_ in ((66, 174.0), (67, 185.0))}
    clapx = v.clap(1.0, seed=18)
    hat_c = [k.hat(False, 1.0, seed=71, pan=-0.2, bright=1.1), k.hat(False, 1.0, seed=73, pan=0.2, bright=1.1)]
    hat_o = [k.hat(True, 1.0, seed=72, pan=0.25), k.hat(True, 1.0, seed=74, pan=-0.25)]
    crash = co.synth_crash(0.95)
    imp = v.impact(0.95, tune=31.0)
    toms = {t: v.tuned_toms(t) for t in (66, 67)}
    clanks = {t: v.tuned_clanks(t) for t in (66, 67)}
    chime = k.fm_chime(54, 0.6)
    voicings, pv = [], None
    for c in PROG:
        pv = v.voice_lead(c, pv, lo=50, hi=74, center=60)
        voicings.append(pv)

    for bar in range(NBARS):
        sec, chord, vc = section(bar), PROG[bar], voicings[bar]
        ton, kpc, hk = TON(bar), key_pc(bar), hi_key(bar)
        P = lambda st, jit=0.0: M.pos(bar, st, jit)
        b8 = bar % 8
        fill = b8 == 7 and sec != "break"
        rb = v.bass_midi(chord, 28)
        minor = v.is_minor(chord)
        kk = kick_g if hk else kick_f
        snare, tm, cl = snares[ton], toms[ton], clanks[ton]

        # ---- transitions
        if bar in (0, 8, 24, 40, 48, 72):
            M.put("fx", P(0), chime, 0.8)
        if bar in (8, 24, 48):
            M.put("drums", P(0), crash, 0.9)
            M.put("fx", P(0), imp, 0.9)
        if bar in (7, 23, 39, 47, 71, 79):
            rev = k.reverse_crash(crash, 0.7)
            M.put("fx", P(0) + int(BAR * co.SR) - len(rev), rev)
        if bar in (6, 22, 38, 46, 70, 78):
            M.put("fx", P(0), v.riser(2 * BAR, 500, 12500, 1.0, tonal=ton - 24, seed=bar), 1.0)
        if bar in (24, 48):
            M.put("fx", P(0), v.downlifter(2.0, 0.6), 1.0)
        if bar in (40, 44):
            M.put("fx", P(0), k.siren(260, 1100, 4 * BAR, 0.7, pan=0.0, wobble=0.015), 1.0)
        if bar == 42:
            M.put("fx", P(0), k.siren(1100, 330, 4 * BAR, 0.5, pan=0.0, wobble=0.02), 1.0)

        # ---- drums
        kick_on = sec == "intro" or sec in ("A", "B", "final", "outro")
        if kick_on:
            for st in (0, 4, 8, 12):
                if fill and st >= 12:
                    continue
                if sec == "intro" and bar == 7 and st >= 8:
                    continue
                M.kick(P(st, max(0.0, rng.normal(0, 0.0012))), kk, (1.0 if st == 0 else 0.94) * (0.97 + rng.uniform(-0.03, 0.03)))
        if sec == "break":                                   # heartbeat pulse, tightening into a roll
            if bar < 44:
                M.kick(P(0), kk, 0.7)
                M.kick(P(6), kk, 0.5)
            elif bar < 46:
                for st in (0, 4, 8, 12):
                    M.kick(P(st), kk, 0.6)
            else:
                for st in (0, 4, 8, 12):
                    M.kick(P(st), kk, 0.7 + 0.05 * (bar - 46))
                for q in range(16 if bar == 47 else 8):
                    M.put("drums", int(round(P(0) + q * STEP * co.SR * (1 if bar == 47 else 2))), snare, 0.2 + 0.8 * (q / (16 if bar == 47 else 8)) * (0.5 + 0.5 * (bar == 47)))
        hats_on = sec in ("A", "B", "final", "outro") or (sec == "intro" and bar >= 4) or (sec == "break" and bar >= 46)
        if hats_on:
            for st in range(16):
                j = rng.normal(0, 0.0012)
                if st % 4 == 2:
                    M.put("drums", P(st, j), hat_o[(st // 4) % 2], 0.9 + 0.1 * rng.random())
                elif sec in ("B", "final") and st % 2 == 1:
                    M.put("drums", P(st, j), hat_c[st % 2], (0.45 + 0.15 * (st % 4 == 3)) * (0.85 + 0.3 * rng.random()))
        clap_on = (sec == "A" and bar >= 16) or sec in ("B", "final") or (sec == "outro" and bar < 76)
        if clap_on:
            for st in (4, 12):
                if fill and st == 12:
                    continue
                M.put("drums", P(st, rng.normal(0, 0.0012)), clapx, 0.8 + 0.1 * rng.random())
                M.put("drums", P(st), snare, 0.55 if sec in ("B", "final") else 0.4)
        if sec in ("B", "final"):
            M.put("perc", P(3), cl[bar % 3], 0.55)
            M.put("perc", P(11), cl[(bar + 1) % 3], 0.45)
            if not fill:
                M.put("perc", P(14), k.metal_ping(90 + (bar % 3) * 2, 0.7, 20.0, 0.25), 0.8)
        elif sec == "A" and bar >= 16:
            M.put("perc", P(3), cl[bar % 3], 0.35)
        if fill and sec in ("A", "B", "final", "outro"):
            for q in range(8):
                if sec in ("B", "final") and q >= 4:
                    M.put("drums", P(8 + q), tm[q - 4], 0.9)
                else:
                    M.put("drums", P(8 + q, rng.normal(0, 0.001)), snare, 0.3 + 0.09 * q)

        # ---- rumble (off-beat, kick-tail) + rolling techno bass
        if (sec in ("A", "B", "final", "outro")) or (sec == "intro" and bar >= 4):
            for st in (2, 6, 10, 14):
                if fill and st >= 12:
                    continue
                M.put("rumble", P(st), k.rumble(rb + 12, STEP * 3.4, 0.85 + 0.1 * (st % 8 == 2)), 1.0)
        if sec in ("B", "final") or (sec == "A" and bar >= 16):
            for st in [s for s in range(16) if s % 4 != 0]:
                if fill and st >= 12:
                    continue
                up = 12 if st in (7, 15) and sec in ("B", "final") else 0
                M.put("bass", P(st), v.techno_bass(rb + 12 + up, STEP * 0.9, 0.72 + rng.uniform(-0.04, 0.04) + 0.1 * (st % 4 == 2),
                                                  cutoff=380 + 260 * math.sin(bar / 2.7) + (260 if sec in ("B", "final") else 0)), 1.0)

        # ---- pad / drone
        pad_v = {"intro": 0.40, "A": 0.34, "B": 0.34, "break": 0.62, "final": 0.40, "outro": 0.40}[sec]
        M.put("pad", P(0), k.lush_pad(vc, BAR * 1.1, pad_v, cutoff=900 + 500 * (sec in ("break", "final")) + 300 * math.sin(bar / 3.0), atk=0.6, rel=0.6, seed=bar, sweep=0.6), 1.0)

        # ---- chugging riff (follows chord roots, Phrygian b2 over the G bars)
        if sec in ("A", "B", "final") and (sec != "A" or bar >= 12) and not (b8 == 7 and sec == "A"):
            ph = (bar - SEC[[s for _, s in SEC].index(sec)][0]) % 2
            for st, off, dur in RIFF:
                if not (ph * 16 <= st < ph * 16 + 16):
                    continue
                if fill and st - ph * 16 >= 12 and sec != "A":
                    continue
                m = rb + 12 + off
                M.put("riff", P(st - ph * 16, rng.normal(0, 0.001)), k.chug(m, dur * STEP * 0.93, (0.9 if sec != "A" else 0.7) * (0.9 + 0.1 * rng.random()),
                                                                           cutoff=2300 + 600 * (sec == "final"), pan=0.0), 1.0)
        elif sec == "break" and bar < 46 and bar % 2 == 0:       # slow, heavy power-chord swells
            M.put("riff", P(0), k.chug(rb + 12, BAR * 1.9, 0.75, mute=2.2, cutoff=1800), 1.0)
        elif sec == "outro" and bar < 78:
            M.put("riff", P(0), k.chug(rb + 12, STEP * 3, 0.7), 1.0)
            M.put("riff", P(8), k.chug(rb + 12, STEP * 3, 0.6), 1.0)

        # ---- acid
        if (sec == "B" and bar >= 28) or sec == "final":
            pat = {0: (0, 1, 0), 2: (0, 0, 0), 3: (12, 1, 0), 5: (0, 0, 0), 7: (10, 0, 1), 8: (0, 0, 0), 10: (7, 1, 1), 12: (0, 0, 0), 13: (12, 0, 0), 15: (3 if minor else 4, 1, 1)}
            if bar % 2:
                pat = {0: (0, 1, 0), 1: (0, 0, 0), 3: (12, 0, 1), 4: (10, 0, 0), 6: (0, 0, 0), 7: (7, 1, 1), 9: (0, 0, 0), 11: (12, 1, 0), 12: (10, 0, 1), 14: (7, 0, 0), 15: (12, 1, 1)}
            prev = None
            fc = 700 + 500 * (0.5 + 0.5 * math.sin(bar / 2.1)) + (400 if sec == "final" else 0)
            for st in range(16):
                if st not in pat or (fill and st >= 12):
                    continue
                iv, acc, sl = pat[st]
                midi = rb + 12 + iv
                M.put("acid", P(st), v.acid(midi, STEP * (1.35 if sl else 0.95), 0.75, accent=bool(acc), slide_from=prev if sl else None, cutoff=fc, pan=0.15), 1.0)
                prev = midi

        # ---- brass hits on the downbeat of motif bars + off-beat stab
        if sec in ("B", "final") and b8 % 4 == 0:
            M.put("stab", P(0), k.brass_stab([m + 12 for m in vc[:3]], STEP * 3, 0.9, cutoff=3200, seed=bar), 1.0)
        if sec in ("B", "final") and not fill:
            for st, vel in ((3, 0.7), (6, 0.8), (14, 0.75)):
                M.put("stab", P(st, rng.normal(0, 0.0012)), v.rave_stab([m + 12 for m in vc[:4]], STEP * 1.4, vel * 0.8, cutoff=2900 + 600 * (sec == "final"),
                                                                       pan=0.3 * (1 if st % 6 else -1), seed=bar * 11 + st), 1.0)

    # ---- motif (brass-hit + screech question/answer)
    brass = lambda m, d, vel, pan: k.brass_stab([m, m + 7], d, vel * 0.9, cutoff=3400, pan=pan, seed=int(m))
    scr = lambda m, d, vel, pan: v.screech_lead(m, d, vel * 0.7, pan)
    hoo = lambda m, d, vel, pan: v.hoover(m, d, vel * 0.8, pan=pan)
    sv = lambda m, d, vel, pan: k.super_voice([m, m + 12], d, vel * 0.55, cutoff=5600, pan=pan, spread=0.8, voices=5, detune=0.012, env_amt=1.2, env_rate=3.0, atk=0.01, rel=0.06, seed=int(m))
    sl = lambda m, d, vel, pan: k.soft_lead(m, d, vel, pan, vib=0.004, bright=1.3)
    for b0 in (16, 20):
        phrase("lead", H1, b0, brass, 0.75, base=54, pan=0.0)
    for b0 in (24, 28):
        phrase("lead", H1, b0, brass, 0.8, base=54, pan=0.0)
        phrase("lead", H1, b0, scr, 0.7, base=66, pan=0.15)
    for b0 in (32, 36):
        phrase("lead", H1, b0, hoo, 0.75, base=66, pan=0.0)
        phrase("lead", H1, b0, brass, 0.6, base=54, pan=0.0)
    phrase("lead", BRK, 40, sl, 0.55, base=57 - 12, pan=0.2, tail=0.99)
    for b0 in (48, 52, 56, 60):
        phrase("lead", H1, b0, sv, 0.85, base=67, pan=0.0)
        phrase("lead", H1, b0, brass, 0.7, base=55, pan=0.0)
    for b0 in (64, 68):
        phrase("lead", H1, b0, scr, 0.8, base=67, pan=0.1)
        phrase("lead", H1, b0, hoo, 0.6, base=55, pan=-0.1)
    phrase("lead", H1[:9], 72, brass, 0.6, base=55, pan=0.0)

    print("[OST6] mixing ...", flush=True)
    cfg = {
        "kick": dict(g=1.0), "drums": dict(g=0.88, rev=0.10), "bass": dict(g=0.72, sc=0.75, hp=38),
        "rumble": dict(g=0.62, sc=0.85, sat=1.6, hp=34), "riff": dict(g=0.62, hp=170, sc=0.45, wide=True, wide_w=1.15, rev=0.12, dly=(0.14, 0.3)),
        "lead": dict(g=0.78, sc=0.22, dly=(0.26, 0.38), wide=True, rev=0.38), "pad": dict(g=0.5, hp=140, sc=0.6, wide=True, rev=0.65),
        "acid": dict(g=0.52, sc=0.4, dly=(0.2, 0.34), wide=True, rev=0.22), "perc": dict(g=0.62, rev=0.22),
        "fx": dict(g=0.72, rev=0.5), "stab": dict(g=0.55, sc=0.4, dly=(0.2, 0.3), wide=True, rev=0.28),
    }
    mix = M.render(cfg, drum_crush=0.30, glue_thresh=0.18)
    out = m4.master(mix, target_lufs=-10.8, eq_strength=0.75, width=1.06, tape=0.18, sub_trim_db=-1.0,
                    static_eq=[("peak", 240.0, -2.0, 0.8), ("peak", 110.0, -1.2, 1.0)])
    dst = os.path.join(co.AUDIO_DIR, "ost_hellgate_protocol.flac")
    m4.save_flac(dst, out, seed=6)
    print(f"[OST6] saved {dst}  ({N / co.SR:.1f}s)", flush=True)


if __name__ == "__main__":
    compose()
