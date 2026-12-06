"""
Immortal Blades Tournament - Track 5: "Neon Meridian"  (progressive techno).

124 BPM, straight 16ths, 88 bars (2:50).  A minor -> F major / Em7 break (the hook augmented to half speed) ->
whole-step key lift to B minor through F#7 (V7 of the new key) -> the outro walks down B minor - G - Em - A major;
that A major shares its root with the loop's A minor, so the loop closes through a mode-mixture "tierce" turn.
  Intro (8) | A "signal" (16) | B "meridian" (16, Andalusian i-VII-VI-V hook) | Break (16) | Climax (24, B minor) | Outro (8)
Hook (4+4 bars): an arching stepwise line (E - D - C - D - E, F - E - D - C, ...) that is first whispered on an FM
e-piano, then sung by a soft synth lead over the Andalusian cadence, augmented in the break and finally doubled in
supersaws a whole step higher.  Everything else is groove: deep tuned kick, rolling plucked bass locked to the kick
side-chain, hypnotic 16th arpeggio with moving filter, dub-techno chord stabs, humanised timing / velocity.
Usage:  python compose_ost5.py   ->  assets/audio/ost_neon_meridian.flac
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

BPM, NBARS = 124.0, 88
M = k.Mixer(NBARS, BPM, ["kick", "drums", "bass", "arp", "lead", "pad", "stab", "perc", "fx", "ep"], rev_mix=0.30)
BAR, STEP, N = M.bar, M.step, M.N

PROG = (["Am", "Am", "F", "F", "C", "G", "Am", "E7"]                                                 # intro
        + ["Am", "F", "C", "G"] * 2 + ["Am", "F", "Dm", "E7"] * 2                                      # A
        + ["Am", "G", "F", "E7"] * 3 + ["Dm", "G", "C", "E7"]                                          # B
        + ["Fmaj7", "G", "Em7", "Am7", "Fmaj7", "G", "Dm7", "Em7"]                                     # break 1
        + ["Fmaj7", "G", "Em7", "Am7", "Dm7", "Dm7", "Em7", "F#7"]                                     # break 2
        + ["Bm", "G", "D", "A"] * 2 + ["Bm", "A", "G", "F#7"] * 2 + ["Em", "Bm", "G", "F#7", "Em", "G", "A", "A"]   # climax
        + ["Bm", "G", "D", "A", "Bm", "G", "Em", "A"])                                                 # outro
assert len(PROG) == NBARS, len(PROG)
SEC = [(0, "intro"), (8, "A"), (24, "B"), (40, "break"), (56, "climax"), (80, "outro")]


def section(bar):
    s = "intro"
    for b, n in SEC:
        if bar >= b:
            s = n
    return s


def key_pc(bar):
    return 11 if section(bar) in ("climax", "outro") else 9


TON = lambda bar: 71 if section(bar) in ("climax", "outro") else 69

# ------------------------------------------------------------------ the hook (offsets from the tonic, steps in a 16-step bar grid)
MA1 = [(0, 7, 6), (6, 5, 2), (8, 3, 4), (12, 5, 2), (14, 7, 2), (16, 8, 6), (22, 7, 2), (24, 5, 4), (28, 3, 4)]     # Am | F
MA2 = [(32, 7, 4), (36, 10, 4), (40, 12, 4), (44, 10, 4), (48, 14, 6), (54, 12, 2), (56, 10, 4), (60, 5, 4)]       # C | G
MA3 = [(32, 12, 4), (36, 10, 2), (38, 8, 2), (40, 5, 4), (44, 8, 4), (48, 11, 4), (52, 14, 4), (56, 17, 4), (60, 14, 2), (62, 11, 2)]  # Dm | E7
MB = [(0, 12, 4), (4, 10, 2), (6, 7, 2), (8, 12, 6), (14, 14, 2), (16, 14, 6), (22, 12, 2), (24, 10, 4), (28, 14, 4),
      (32, 12, 6), (38, 10, 2), (40, 8, 4), (44, 12, 4), (48, 11, 4), (52, 14, 4), (56, 17, 4), (60, 14, 2), (62, 11, 2)]   # Am G F E7
MC = [(0, 12, 6), (6, 10, 2), (8, 8, 4), (12, 12, 4), (16, 14, 6), (22, 12, 2), (24, 10, 4), (28, 14, 4),
      (32, 15, 6), (38, 14, 2), (40, 10, 4), (44, 7, 4), (48, 11, 6), (54, 14, 2), (56, 17, 4), (60, 14, 4)]               # Dm G C E7
MD = [(0, 12, 6), (6, 10, 2), (8, 8, 4), (12, 12, 4), (16, 15, 6), (22, 14, 2), (24, 12, 4), (28, 10, 4),
      (32, 15, 6), (38, 12, 2), (40, 10, 4), (44, 8, 4), (48, 11, 6), (54, 14, 2), (56, 17, 4), (60, 14, 4),
      (64, 12, 6), (70, 10, 2), (72, 8, 4), (76, 12, 4), (80, 15, 6), (86, 12, 2), (88, 10, 4), (92, 8, 4),
      (96, 10, 6), (102, 14, 2), (104, 17, 8), (112, 14, 14)]                                                             # Em Bm G F#7 | Em G A A

rng = np.random.default_rng(124)


def phrase(bus, cells, b0, inst, vmul=1.0, stretch=1, base=None, pan=0.0, tail=0.97, fit=True):
    for st, off, dur in cells:
        st, dur = st * stretch, dur * stretch
        bar, s = b0 + st // 16, st % 16
        if bar >= NBARS:
            continue
        m = (base if base is not None else TON(bar)) + off
        if fit and dur >= 2:
            m = v.fit_note(m, PROG[bar], key_pc(bar))
        vel = vmul * (0.9 + 0.1 * rng.random())
        M.put(bus, M.pos(bar, s, rng.normal(0, 0.0012)), inst(m, dur * STEP * tail, vel, pan), 1.0)


def compose():
    print("[OST5] composing Neon Meridian ...", flush=True)
    kick = k.kick_deep(52.0)
    kick_hi = k.kick_deep(58.0)
    hat_c = [k.hat(False, 1.0, seed=51, pan=-0.2), k.hat(False, 1.0, seed=53, pan=0.25)]
    hat_o = [k.hat(True, 1.0, seed=52, pan=0.25), k.hat(True, 1.0, seed=54, pan=-0.25)]
    shk = [k.shaker(1.0, seed=60 + i, pan=0.3 if i % 2 else -0.3) for i in range(2)]
    clap = v.clap(1.0, seed=18)
    snare = k.snare_techno(1.0, tune=185.0)
    rim = v.rim(1.0)
    crash = co.synth_crash(0.9)
    imp = v.impact(0.8, tune=33.0)
    toms = {t: v.tuned_toms(t) for t in (69, 71)}
    chime = k.fm_chime(57, 0.7)
    voicings, pv = [], None
    for c in PROG:
        pv = v.voice_lead(c, pv, lo=53, hi=76, center=62)
        voicings.append(pv)

    for bar in range(NBARS):
        sec, chord, vc = section(bar), PROG[bar], voicings[bar]
        ton, kpc = TON(bar), key_pc(bar)
        P = lambda st, jit=0.0: M.pos(bar, st, jit)
        b8 = bar % 8
        fill = (b8 == 7) and sec not in ("break",)
        rb = v.bass_midi(chord, 28)
        minor = v.is_minor(chord)
        kk = kick_hi if sec in ("climax", "outro") and sec == "climax" else kick

        # ------------------------------------------------ section markers / transitions
        if bar in (0, 8, 24, 40, 56, 80):
            M.put("fx", P(0), chime, 0.8)
        if bar in (24, 56):
            M.put("fx", P(0), imp, 0.85)
            M.put("drums", P(0), crash, 0.8)
        if bar in (8, 40, 80):
            M.put("drums", P(0), crash, 0.55)
        if bar in (23, 39, 55, 79):
            rev = k.reverse_crash(crash, 0.7)
            M.put("fx", P(0) + int(BAR * co.SR) - len(rev), rev)
        if bar in (22, 38, 78):
            M.put("fx", P(0), v.riser(2 * BAR, 500, 12000, 1.0, tonal=ton - 24, seed=bar), 0.9)
        if bar == 52:
            M.put("fx", P(0), v.riser(4 * BAR, 400, 12500, 1.0, tonal=ton - 24, seed=5), 1.0)
        if bar in (8, 24, 56):
            M.put("fx", P(0), v.downlifter(2.0, 0.55), 1.0)

        # ------------------------------------------------ drums
        if sec == "break":
            if 48 <= bar < 52:
                M.kick(P(0), kk, 0.7)
            elif bar >= 52:
                for st in (0, 4, 8, 12):
                    if bar == 55 and st >= 8:
                        continue
                    M.kick(P(st, 0.0), kk, 0.55 + 0.1 * (bar - 52) + 0.08 * (st == 0))
        else:
            for st in (0, 4, 8, 12):
                if fill and st == 12 and sec != "outro":
                    continue
                if sec == "outro" and bar == 87 and st >= 8:
                    continue
                vel = (1.0 if st == 0 else 0.94) * (0.97 + rng.uniform(-0.03, 0.03))
                M.kick(P(st, max(0.0, rng.normal(0, 0.001))), kk, vel)
        hats_on = sec in ("A", "B", "climax", "outro") or (sec == "intro" and bar >= 4) or (sec == "break" and bar >= 48)
        if hats_on:
            for st in range(16):
                j = rng.normal(0, 0.0012)
                if st % 4 == 2:
                    M.put("drums", P(st, j), hat_o[(st // 4) % 2], (0.9 if sec != "intro" else 0.6) + 0.08 * rng.random())
                elif sec in ("B", "climax") and st % 2 == 1:
                    M.put("drums", P(st, j), hat_c[st % 2], (0.38 + 0.12 * (st % 4 == 3)) * (0.85 + 0.3 * rng.random()))
        if (sec == "A" and bar >= 12) or sec in ("B", "climax", "outro"):
            for st in range(16):
                if st % 4 == 2:
                    continue
                M.put("drums", P(st, rng.normal(0, 0.0012)), shk[st % 2], (0.30 if st % 4 else 0.22) * (0.8 + 0.4 * rng.random()))
        clap_on = (sec == "A" and bar >= 16) or sec in ("B", "climax") or (sec == "outro" and bar < 86)
        if clap_on:
            for st in (4, 12):
                if fill and st == 12:
                    continue
                M.put("drums", P(st, rng.normal(0, 0.0012)), clap, 0.75 + 0.1 * rng.random())
                if sec in ("B", "climax"):
                    M.put("drums", P(st), snare, 0.28)
        if sec in ("B", "climax"):
            for st in (7, 15) if bar % 2 == 0 else (5, 15):
                M.put("perc", P(st, rng.normal(0, 0.001)), rim, 0.45)
            tt = toms[ton]
            for st, ti in ((3, 0), (10, 1), (14, 2)):
                if not fill:
                    M.put("perc", P(st), tt[(ti + bar) % 4], 0.38)
        if sec == "break" and bar >= 52:                    # accelerating snare build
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

        # ------------------------------------------------ bass
        bass_on = (sec in ("A", "B", "climax", "outro")) or (sec == "intro" and bar >= 2)
        if sec == "outro" and bar >= 86:
            bass_on = True
        if bass_on:
            rolling = sec in ("B", "climax") or (sec == "A" and bar >= 16) or (sec == "outro" and bar < 84)
            cut = 520 + 260 * math.sin(bar / 3.1) + (300 if sec in ("B", "climax") else 0)
            steps = [s for s in range(16) if s % 4 != 0] if rolling else [2, 6, 10, 14]
            for st in steps:
                if fill and st >= 12:
                    continue
                up = 12 if (rolling and st in (7, 15) and sec in ("B", "climax")) else 0
                dur = STEP * (0.9 if rolling else 1.7)
                vel = 0.84 + (0.1 if st % 4 == 2 else 0) + rng.uniform(-0.04, 0.04)
                M.put("bass", P(st), k.pluck_bass(rb + up, dur, vel, cutoff=cut, decay=11.0 if rolling else 7.0), 1.0)

        # ------------------------------------------------ pad
        pv_ = {"intro": 0.46, "A": 0.40, "B": 0.42, "break": 0.60, "climax": 0.46, "outro": 0.44}[sec]
        pad = k.lush_pad(vc, BAR * 1.1, pv_, cutoff=1500 + 900 * (sec in ("break", "climax")) + 400 * math.sin(bar / 4.0), atk=0.5, rel=0.7, seed=bar, sweep=0.5)
        M.put("pad", P(0), pad, 1.0)
        if sec == "break" and bar % 2 == 0:
            M.put("pad", P(0), k.lush_pad([m + 12 for m in vc], BAR * 2.1, 0.30, cutoff=3200, atk=0.9, rel=1.0, seed=bar + 5), 1.0)

        # ------------------------------------------------ arpeggio
        tones = v.chord_tones(chord, 57, 90)
        arp_on = (sec == "A" and bar >= 8) or sec in ("B", "climax", "outro") or (sec == "break" and bar % 2 == 0 and bar >= 44) or (sec == "intro" and bar >= 6)
        if arp_on and not (fill and False):
            pat = [0, 2, 4, 2, 1, 3, 5, 3, 2, 4, 6, 4, 3, 5, 7, 5] if bar % 2 == 0 else [0, 2, 1, 3, 2, 4, 3, 5, 4, 2, 5, 3, 6, 4, 3, 1]
            dense = sec in ("B", "climax") or (sec == "A" and bar >= 16)
            fcut = 1700 + 1500 * (0.5 + 0.5 * math.sin(bar / 2.6)) + (900 if sec == "climax" else 0)
            for st in range(16):
                if not dense and st % 2:
                    continue
                m = tones[pat[st] % len(tones)]
                if m > 88:
                    m -= 12
                vel = (0.34 if sec != "climax" else 0.42) * (0.65 + 0.35 * (st % 4 == 0) + 0.15 * (st % 4 == 2) + rng.uniform(-0.05, 0.05))
                M.put("arp", P(st, rng.normal(0, 0.0012)), k.pluck_synth(m, STEP * 1.7, vel, pan=-0.35 if st % 2 else 0.35, cutoff=fcut, decay=12.0), 1.0)

        # ------------------------------------------------ dub-techno chord stabs
        if (sec in ("B", "climax") and not fill) or (sec == "outro" and bar < 84 and b8 % 2 == 0):
            for st, vel in ((3, 0.8), (10, 0.7)) if bar % 2 == 0 else ((6, 0.75), (11, 0.7)):
                M.put("stab", P(st, rng.normal(0, 0.0012)), v.rave_stab([m + 12 for m in vc[:4]], STEP * 1.6, vel * (0.8 if sec == "outro" else 0.95),
                                                                        cutoff=2700 + 600 * (sec == "climax"), pan=0.25 * (1 if st % 2 else -1), seed=bar * 7 + st), 1.0)

    # ------------------------------------------------ melodic material (hook)
    ep = lambda m, d, vel, pan: k.epiano_fm(m, d, vel * 0.55, pan, bright=0.9)
    sl = lambda m, d, vel, pan: k.soft_lead(m, d, vel, pan, vib=0.005)
    bellf = lambda m, d, vel, pan: k.fm_bell(m, max(d, 0.5), vel * 0.8, pan)
    sv = lambda m, d, vel, pan: k.super_voice([m], d, vel * 0.8, cutoff=5200, pan=pan, spread=0.6, voices=5, detune=0.009, env_amt=1.2, env_rate=3.0, atk=0.01, rel=0.08, seed=int(m))
    sv_oct = lambda m, d, vel, pan: k.super_voice([m, m + 12], d, vel * 0.55, cutoff=6200, pan=pan, spread=0.8, voices=5, detune=0.01, env_amt=1.2, env_rate=3.0, atk=0.01, rel=0.08, seed=int(m) + 3)

    # intro whisper
    phrase("ep", MA1[:5], 6, bellf, 0.35, pan=0.2)
    # A: epiano plays the hook, then the E7-turnaround version
    phrase("ep", MA1, 12, ep, 0.62, pan=-0.1)
    phrase("ep", MA2, 12, ep, 0.62, pan=-0.1)
    for b0 in (16, 20):
        phrase("ep", MA1, b0, ep, 0.78, pan=-0.1)
        phrase("ep", MA3, b0, ep, 0.78, pan=-0.1)
        phrase("lead", MA1, b0, bellf, 0.45, pan=0.35)
        phrase("lead", MA3, b0, bellf, 0.45, pan=0.35)
    # B: soft lead sings the Andalusian answer, e-piano shadows an octave lower, motif C closes the section
    for b0 in (24, 28):
        phrase("lead", MB, b0, sl, 0.80, pan=0.05)
        phrase("ep", MB, b0, ep, 0.55, base=57, pan=-0.3)
    phrase("lead", MB, 32, sv, 0.70, pan=0.05)
    phrase("ep", MB, 32, ep, 0.55, base=57, pan=-0.3)
    phrase("lead", MC, 36, sv, 0.72, pan=0.05)
    phrase("ep", MC, 36, ep, 0.55, base=57, pan=-0.3)
    # break: hook augmented to half speed (soft lead + bell echo)
    phrase("lead", MA1 + MA2, 40, sl, 0.70, stretch=2, pan=0.0, tail=0.99)
    phrase("lead", MA1 + MA2, 40, bellf, 0.40, stretch=2, pan=0.4, base=81)
    phrase("lead", MA1 + MA3, 48, sl, 0.75, stretch=2, pan=0.0, tail=0.99)
    phrase("lead", MA1 + MA3, 48, bellf, 0.42, stretch=2, pan=-0.4, base=81)
    # climax (B minor): hook in supersaws + octave, Andalusian answer, then the long closing line
    for b0 in (56, 60):
        phrase("lead", MA1 + MA2, b0, sv_oct, 0.85, pan=0.0)
        phrase("ep", MA1 + MA2, b0, ep, 0.5, base=83, pan=0.4)
    for b0 in (64, 68):
        phrase("lead", MB, b0, sv_oct, 0.88, pan=0.0)
        phrase("ep", MB, b0, ep, 0.5, base=83, pan=-0.4)
    phrase("lead", MD, 72, sv_oct, 0.90, pan=0.0)
    phrase("ep", MD, 72, ep, 0.5, base=83, pan=0.4)
    # outro: hook fades in bells
    phrase("lead", MA1 + MA2, 80, sl, 0.55, pan=0.0)
    phrase("lead", MA1[:7], 84, bellf, 0.45, pan=0.2)

    print("[OST5] mixing ...", flush=True)
    cfg = {
        "kick": dict(g=1.0), "drums": dict(g=0.92, rev=0.10),
        "bass": dict(g=0.95, sc=0.65), "arp": dict(g=0.62, sc=0.35, dly=(0.30, 0.38), wide=True, rev=0.30),
        "lead": dict(g=0.80, sc=0.22, dly=(0.26, 0.36), wide=True, rev=0.40), "ep": dict(g=0.75, sc=0.2, dly=(0.22, 0.34), wide=True, rev=0.38),
        "pad": dict(g=0.62, sc=0.55, wide=True, rev=0.65), "stab": dict(g=0.55, sc=0.4, dly=(0.22, 0.32), wide=True, rev=0.28),
        "perc": dict(g=0.62, rev=0.18), "fx": dict(g=0.72, rev=0.50),
    }
    mix = M.render(cfg)
    out = m4.master(mix, target_lufs=-11.5, eq_strength=0.5, width=1.12)
    dst = os.path.join(co.AUDIO_DIR, "ost_neon_meridian.flac")
    m4.save_flac(dst, out, seed=5)
    print(f"[OST5] saved {dst}  ({N / co.SR:.1f}s)", flush=True)


if __name__ == "__main__":
    compose()
