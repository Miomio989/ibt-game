"""
Immortal Blades Tournament - Track 7: "Neon Pursuit"  (breakbeat / big-beat / synthwave-driven).

132 BPM, 80 bars (2:25).  D minor -> F minor (relative-major lift through C7, the V7 of F minor that is also the VII of
D minor) -> the outro walks Fm - Db - Ab - Eb - Bb - Gm - Em7b5 - A7 (ii-dim / V7 turnaround) back into D minor.
  Intro (8) | A "chase" (16) | B "pursuit" (16, Gm-Dm-Bb-A7) | Bridge (8, half-time) | Final (24, F minor) | Outro (8)
A programmed two-bar breakbeat (syncopated kick, backbeat snare, ghost notes, swung hats, ride, fills with 32nd snare
stutters), a 16th-note analogue arpeggio (the "Lazerhawk" engine), octave-jumping Reese bass, synth-brass stabs on
a Klepacki-style syncopation, a trance-gated string pad, TB-303 acid, and a dotted-rhythm 80s lead hook (4 bars over
i - VI - III - VII) that is whispered on bells, played by a saw lead, answered an octave up and finally doubled.
Usage:  python compose_ost7.py   ->  assets/audio/ost_neon_pursuit.flac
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

BPM, NBARS = 132.0, 80
M = k.Mixer(NBARS, BPM, ["kick", "drums", "bass", "arp", "lead", "pad", "stab", "perc", "fx", "acid"], rev_mix=0.30)
BAR, STEP, N = M.bar, M.step, M.N

PROG = (["Dm", "Dm", "Bb", "Bb", "Dm", "Dm", "Gm", "A7"]                                      # intro
        + ["Dm", "Bb", "F", "C"] * 2 + ["Dm", "Bb", "Gm", "A7"] * 2                           # A
        + ["Gm", "Dm", "Bb", "A7"] * 2 + ["Bb", "C", "Dm", "A7"] * 2                          # B
        + ["Bb", "F", "Gm", "Dm", "Bb", "C", "C", "C7"]                                       # bridge
        + ["Fm", "Db", "Ab", "Eb"] * 2 + ["Fm", "Db", "Bbm", "C7"] * 2 + ["Fm", "Db", "Ab", "Eb", "Fm", "Db", "Bbm", "C7"]  # final
        + ["Fm", "Db", "Ab", "Eb", "Bb", "Gm", "Em7b5", "A7"])                                # outro
assert len(PROG) == NBARS, len(PROG)
SEC = [(0, "intro"), (8, "A"), (24, "B"), (40, "bridge"), (48, "final"), (72, "outro")]


def section(bar):
    s = "intro"
    for b, n in SEC:
        if bar >= b:
            s = n
    return s


hi = lambda bar: section(bar) in ("final", "outro")
key_pc = lambda bar: 5 if hi(bar) else 2
TON = lambda bar: 65 if hi(bar) else 62

H1 = [(0, 7, 3), (3, 5, 1), (4, 7, 2), (6, 10, 2), (8, 12, 4), (12, 10, 2), (14, 7, 2),
      (16, 8, 3), (19, 7, 1), (20, 8, 2), (22, 12, 2), (24, 15, 4), (28, 12, 2), (30, 8, 2),
      (32, 15, 3), (35, 14, 1), (36, 15, 2), (38, 19, 2), (40, 19, 4), (44, 17, 2), (46, 15, 2),
      (48, 14, 4), (52, 12, 2), (54, 10, 2), (56, 7, 8)]                                       # Dm | Bb | F | C
H2 = [(0, 8, 4), (4, 12, 2), (6, 15, 2), (8, 17, 4), (12, 15, 2), (14, 12, 2),
      (16, 14, 4), (20, 12, 2), (22, 15, 2), (24, 19, 4), (28, 17, 2), (30, 15, 2),
      (32, 15, 4), (36, 12, 2), (38, 8, 2), (40, 12, 4), (44, 15, 4),
      (48, 19, 4), (52, 17, 2), (54, 14, 2), (56, 11, 4), (60, 14, 2), (62, 17, 2)]            # Gm | Dm | Bb | A7
H3 = [(0, 15, 6), (6, 14, 2), (8, 12, 4), (12, 15, 4), (16, 17, 6), (22, 15, 2), (24, 14, 4), (28, 12, 4),
      (32, 12, 6), (38, 14, 2), (40, 15, 4), (44, 17, 4), (48, 19, 4), (52, 17, 2), (54, 15, 2), (56, 14, 8)]  # Bb C Dm A7 tune-up
BRG = [(0, 12, 16), (16, 15, 16), (32, 14, 16), (48, 12, 16), (64, 15, 16), (80, 14, 8), (88, 12, 8), (96, 10, 14)]

rng = np.random.default_rng(132)
phrase = k.make_phrase(M, rng, PROG, key_pc, TON)

KICK = [[0, 3, 10], [0, 3, 6, 10, 11]]
SNR = [[4, 12], [4, 12]]
GHOST = [[7, 15], [1, 9, 15]]
ARP = [[0, 1, 2, 3, 4, 3, 2, 1, 0, 2, 4, 5, 4, 2, 1, 3], [0, 2, 4, 2, 3, 5, 3, 4, 2, 4, 6, 4, 5, 3, 4, 2]]
GATE = [1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1]


def compose():
    print("[OST7] composing Neon Pursuit ...", flush=True)
    kick_a, kick_b = v.kick_break(1.0, 53.0), v.kick_break(1.0, 58.0)
    sn = {2: v.tuned_snare(2, seed=15), 5: v.tuned_snare(5, seed=16)}
    gh = v.snare_break(1.0, ghost=True, seed=9)
    clapx = v.clap(1.0, seed=19)
    hat_c = [k.hat(False, 1.0, seed=81, pan=-0.2), k.hat(False, 1.0, seed=83, pan=0.25)]
    hat_o = k.hat(True, 1.0, seed=82, pan=0.2)
    rides = [v.ride(1.0, seed=21, bell=0.4), v.ride(1.0, seed=22, bell=0.6)]
    shk = [k.shaker(1.0, seed=90 + i, pan=0.3 if i % 2 else -0.3) for i in range(2)]
    crash = co.synth_crash(0.9)
    imp = v.impact(0.85, tune=36.0)
    toms = {t: v.tuned_toms(t) for t in (62, 65)}
    chime = k.fm_chime(62, 0.7)
    voicings, pv = [], None
    for c in PROG:
        pv = v.voice_lead(c, pv, lo=53, hi=76, center=62)
        voicings.append(pv)

    for bar in range(NBARS):
        sec, chord, vc = section(bar), PROG[bar], voicings[bar]
        ton, kpc, hk = TON(bar), key_pc(bar), hi(bar)
        P = lambda st, jit=0.0: M.pos(bar, st, jit)
        b8, par = bar % 8, bar % 2
        fill = b8 == 7 and sec != "bridge"
        rb = v.bass_midi(chord, 31)
        minor = v.is_minor(chord)
        kk, snare = (kick_b if hk else kick_a), sn[kpc]
        swing = 0.07 * STEP

        if bar in (0, 8, 24, 40, 48, 72):
            M.put("fx", P(0), chime, 0.8)
        if bar in (8, 24, 48):
            M.put("drums", P(0), crash, 0.85)
            M.put("fx", P(0), imp, 0.85)
        if bar in (7, 23, 39, 47, 71, 79):
            rev = k.reverse_crash(crash, 0.65)
            M.put("fx", P(0) + int(BAR * co.SR) - len(rev), rev)
        if bar in (6, 22, 38, 46, 70, 78):
            M.put("fx", P(0), v.riser(2 * BAR, 450, 11500, 1.0, tonal=ton - 24, seed=bar), 0.9)
        if bar in (24, 48):
            M.put("fx", P(0), v.downlifter(2.0, 0.55), 1.0)

        # ---------------- breakbeat
        half = sec == "bridge"
        drums_on = sec != "intro" or bar >= 1
        if half:
            M.kick(P(0), kk, 0.95)
            if bar >= 44:
                M.kick(P(6), kk, 0.7)
            M.put("drums", P(8, rng.normal(0, 0.0012)), snare, 0.9)
            for st in range(0, 16, 2):
                M.put("drums", P(st, rng.normal(0, 0.001)), hat_c[(st // 2) % 2], 0.4 + 0.1 * (st % 4 == 0))
        elif drums_on:
            for st in KICK[par]:
                if fill and st >= 10 and sec != "outro":
                    continue
                M.kick(P(st, max(0.0, rng.normal(0, 0.0012))), kk, (1.0 if st == 0 else 0.86) * (0.96 + rng.uniform(-0.04, 0.04)))
            if sec != "intro" or bar >= 4:
                for st in SNR[par]:
                    if fill and st == 12:
                        continue
                    M.put("drums", P(st, rng.normal(0, 0.0012)), snare, 0.92 + 0.08 * rng.random())
                    if sec in ("B", "final"):
                        M.put("drums", P(st), clapx, 0.42)
                for st in GHOST[par]:
                    M.put("drums", P(st, rng.normal(0, 0.0015)), gh, 0.55 + 0.25 * rng.random())
            for st in range(0, 16, 2):
                sw = swing if (st % 4 == 2) else 0.0
                if st == 14 and par == 0:
                    M.put("drums", P(st, sw), hat_o, 0.85)
                elif sec != "intro" or bar >= 2:
                    M.put("drums", P(st, sw + rng.normal(0, 0.001)), hat_c[(st // 2) % 2], (0.62 if st % 4 == 0 else 0.46) * (0.88 + 0.24 * rng.random()))
            if sec in ("B", "final"):
                for st in range(1, 16, 2):
                    M.put("drums", P(st, swing * 0.6 + rng.normal(0, 0.001)), shk[st % 2], 0.30 * (0.8 + 0.4 * rng.random()))
                M.put("drums", P(0), rides[par], 0.4)
                M.put("drums", P(8), rides[1 - par], 0.35)
        if fill:                                              # breakbeat fill: snare stutter + toms
            tm = toms[ton]
            for q in range(4):
                M.put("drums", P(10 + q, rng.normal(0, 0.001)), snare, 0.45 + 0.1 * q)
            for q in range(4):
                M.put("drums", int(round(P(14) + q * STEP * 0.5 * co.SR)), snare, 0.7 + 0.08 * q)
            if sec in ("B", "final"):
                for q in range(3):
                    M.put("perc", P(8 + 2 * q), tm[q], 0.8)
        if half and bar >= 44:                                # build roll
            for q in range(8 * (bar - 43)):
                M.put("drums", int(round(P(8) + q * STEP * co.SR * (8.0 / (8 * (bar - 43))))), snare, 0.25 + 0.6 * q / (8 * (bar - 43)))

        # ---------------- bass: syncopated octave bass (A) / Reese (B, final)
        if sec in ("A", "B", "final", "outro") or (sec == "intro" and bar >= 4):
            if sec in ("B", "final"):
                for st, dur in ((0, 6), (6, 2), (8, 4), (12, 4)):
                    if fill and st >= 12:
                        continue
                    up = 12 if st == 6 and par else 0
                    M.put("bass", P(st), v.reese(rb + up, STEP * dur * 0.96, 0.85, cutoff=560 + 260 * math.sin(bar / 3.0), minor=minor, phase_seed=bar), 1.0)
            else:
                pat = [0, 3, 6, 10, 12, 14] if par == 0 else [0, 3, 6, 8, 11, 14]
                for st in pat:
                    if fill and st >= 10:
                        continue
                    up = 12 if st in (6, 14) else 0
                    M.put("bass", P(st), k.pluck_bass(rb + up, STEP * 1.7, 0.9, cutoff=640 + 200 * math.sin(bar / 2.5), decay=8.0), 1.0)

        # ---------------- pad (gated in B / final)
        pad_v = {"intro": 0.42, "A": 0.40, "B": 0.46, "bridge": 0.62, "final": 0.5, "outro": 0.44}[sec]
        pad = k.lush_pad(vc, BAR * 1.08, pad_v, cutoff=1700 + 800 * (sec in ("bridge", "final")) + 350 * math.sin(bar / 4.0), atk=0.4, rel=0.5, seed=bar, sweep=0.5)
        if sec in ("B", "final") and bar % 4 >= 2:
            pad = k.trance_gate(pad, STEP, GATE, depth=0.85)
        M.put("pad", P(0), pad, 1.0)

        # ---------------- arpeggio (the Lazerhawk engine)
        tones = v.chord_tones(chord, 57, 90)
        arp_on = sec in ("A", "B", "final", "outro") or (sec == "intro" and bar >= 2) or (sec == "bridge" and bar < 46 and bar % 2 == 0)
        if arp_on:
            fcut = 1900 + 1700 * (0.5 + 0.5 * math.sin(bar / 2.4)) + (800 if sec == "final" else 0)
            for st in range(16):
                if sec in ("bridge",) and st % 2:
                    continue
                m = tones[ARP[par][st] % len(tones)]
                if m > 90:
                    m -= 12
                vel = (0.38 if sec != "final" else 0.46) * (0.62 + 0.38 * (st % 4 == 0) + 0.15 * (st % 4 == 2) + rng.uniform(-0.05, 0.05))
                M.put("arp", P(st, rng.normal(0, 0.001)), k.pluck_synth(m, STEP * 1.6, vel, pan=-0.4 if st % 2 else 0.4, cutoff=fcut, decay=13.0, pw=0.4), 1.0)

        # ---------------- brass stabs (Klepacki syncopation) + acid
        if sec in ("B", "final") and not fill:
            for st, vel in ((0, 0.9), (3, 0.75), (6, 0.8)) if par == 0 else ((0, 0.9), (3, 0.7), (10, 0.8)):
                M.put("stab", P(st, rng.normal(0, 0.001)), k.brass_stab([m + 12 for m in vc[:4]], STEP * 1.8, vel * (0.95 if sec == "final" else 0.85), cutoff=3000 + 500 * (sec == "final"),
                                                                      pan=0.2 * (1 if st % 6 else -1), seed=bar * 5 + st), 1.0)
        if sec == "B" and bar >= 32 or sec == "final":
            pat = {0: (0, 1, 0), 3: (12, 0, 0), 6: (0, 1, 1), 8: (10, 0, 0), 10: (0, 0, 0), 12: (7, 1, 1), 14: (12, 0, 0)}
            prev = None
            for st in sorted(pat):
                if fill and st >= 10:
                    continue
                iv, acc, sl = pat[st]
                midi = rb + 12 + iv
                M.put("acid", P(st), v.acid(midi, STEP * (1.6 if sl else 1.0), 0.7, accent=bool(acc), slide_from=prev if sl else None,
                                           cutoff=800 + 600 * (0.5 + 0.5 * math.sin(bar / 2.2)), pan=-0.15), 1.0)
                prev = midi

    # ---------------- the hook
    sl = lambda m, d, vel, pan: k.super_voice([m], d, vel * 0.75, cutoff=4800, pan=pan, spread=0.45, voices=5, detune=0.008, env_amt=1.0, env_rate=3.0, atk=0.012, rel=0.1, seed=int(m))
    sl2 = lambda m, d, vel, pan: k.super_voice([m, m + 12], d, vel * 0.55, cutoff=6000, pan=pan, spread=0.8, voices=5, detune=0.011, env_amt=1.2, env_rate=3.0, atk=0.01, rel=0.08, seed=int(m) + 1)
    bl = lambda m, d, vel, pan: k.fm_bell(m, max(d, 0.5), vel * 0.75, pan)
    ep = lambda m, d, vel, pan: k.epiano_fm(m, d, vel * 0.55, pan)
    softl = lambda m, d, vel, pan: k.soft_lead(m, d, vel, pan, vib=0.005)
    phrase("lead", H1[:12], 6, bl, 0.4, base=74, pan=0.25)
    for b0 in (12, 16, 20):
        phrase("lead", H1, b0, bl if b0 == 12 else ep, 0.7, base=62 + 12, pan=0.2)
    for b0 in (8, 12):
        phrase("lead", H1[:9], b0, ep, 0.3, base=62 + 12, pan=-0.3)
    for b0 in (24, 28):
        phrase("lead", H2, b0, sl, 0.85, base=62, pan=0.0)
    phrase("lead", H1, 32, sl, 0.85, base=62, pan=0.0)
    phrase("lead", H3, 36, sl2, 0.9, base=62, pan=0.0)
    phrase("lead", BRG, 40, softl, 0.7, base=62 + 12 - 12, pan=0.0, tail=0.99)
    phrase("lead", BRG, 40, bl, 0.35, base=62 + 24, pan=0.3)
    for b0 in (48, 52):
        phrase("lead", H1, b0, sl2, 0.9, base=65, pan=0.0)
    for b0 in (56, 60):
        phrase("lead", H2, b0, sl2, 0.9, base=65, pan=0.0)
    phrase("lead", H1, 64, sl2, 0.92, base=65, pan=0.0)
    phrase("lead", H3, 68, sl2, 0.92, base=65, pan=0.0)
    phrase("lead", H1[:12], 72, sl, 0.6, base=65, pan=0.0)
    phrase("lead", H1[:9], 76, bl, 0.5, base=65 + 12, pan=0.2)

    print("[OST7] mixing ...", flush=True)
    cfg = {
        "kick": dict(g=1.0), "drums": dict(g=0.95, rev=0.10),
        "bass": dict(g=0.92, sc=0.55, hp=34), "arp": dict(g=0.62, sc=0.30, dly=(0.30, 0.38), wide=True, rev=0.30),
        "lead": dict(g=0.80, sc=0.20, dly=(0.26, 0.36), wide=True, rev=0.40),
        "pad": dict(g=0.56, hp=130, sc=0.45, wide=True, rev=0.65), "stab": dict(g=0.56, sc=0.35, dly=(0.2, 0.3), wide=True, rev=0.25),
        "perc": dict(g=0.62, rev=0.2), "fx": dict(g=0.72, rev=0.5), "acid": dict(g=0.48, sc=0.35, dly=(0.2, 0.34), wide=True, rev=0.2),
    }
    mix = M.render(cfg, drum_crush=0.22, glue_thresh=0.2, room_mix=0.24)
    out = m4.master(mix, target_lufs=-11.5, eq_strength=0.6, width=1.12, static_eq=[("peak", 250.0, -1.2, 0.9)])
    dst = os.path.join(co.AUDIO_DIR, "ost_neon_pursuit.flac")
    m4.save_flac(dst, out, seed=7)
    print(f"[OST7] saved {dst}  ({N / co.SR:.1f}s)", flush=True)


if __name__ == "__main__":
    compose()
