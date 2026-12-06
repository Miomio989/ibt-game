"""
Immortal Blades Tournament - Mastering v4 ("loop-safe broadcast-grade game-music master").

Used by every OST track (new compositions and the remastered older ones) so the whole soundtrack sits at the same
loudness, tonal balance and stereo image.  Everything is circular: the signal is wrap-padded before any filter /
compressor runs and cropped afterwards, and the final limiter uses wrap-around windows, so the loop point is
sample-continuous (no crossfade, no click).

Chain
  1  DC / sub-rumble high-pass (28 Hz) and optional sub trim
  2  Auto "match EQ": long-term spectrum (1/3-octave) vs. a hard-techno reference slope -> smooth linear-phase FIR
     correction (bounded +-3.5 dB, strength-scaled) + preset static EQ moves (RBJ biquads)
  3  3-band multiband compressor (zero-phase complementary crossovers at 120 Hz / 2.8 kHz, control-rate detector,
     soft knee, attack / release per band)
  4  Harmonic exciter (>5 kHz) + gentle tape-style saturation
  5  Mid/Side: mono bass below 150 Hz, controllable width above, side high-shelf "air"
  6  Soft-clipper + 4x-oversampled look-ahead true-peak limiter, iterated to hit the loudness target (ITU-R BS.1770
     integrated LUFS, gated) with a ceiling of -1.0 dBTP
  7  TPDF dither to 16 bit
  (optional `pre_lufs` normalises hot raw mixes to a nominal level first so the dynamics stages behave consistently)

QC helpers (lufs, true_peak_db, ltas_bands) are shared with ost_analyze.py.
"""
import math

import numpy as np
from scipy import signal
from scipy.ndimage import minimum_filter1d

SR = 44100


# --------------------------------------------------------------------------------------------- biquad helpers
def _rbj(kind, f0, gain_db=0.0, q=0.707):
    """RBJ cookbook biquad -> one SOS row (a0 normalised)."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * f0 / SR
    cw, sw = math.cos(w0), math.sin(w0)
    al = sw / (2.0 * q)
    if kind == "peak":
        b = [1 + al * A, -2 * cw, 1 - al * A]
        a = [1 + al / A, -2 * cw, 1 - al / A]
    elif kind == "lowshelf":
        sq = 2.0 * math.sqrt(A) * al
        b = [A * ((A + 1) - (A - 1) * cw + sq), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - sq)]
        a = [(A + 1) + (A - 1) * cw + sq, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sq]
    elif kind == "highshelf":
        sq = 2.0 * math.sqrt(A) * al
        b = [A * ((A + 1) + (A - 1) * cw + sq), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sq)]
        a = [(A + 1) - (A - 1) * cw + sq, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sq]
    elif kind == "highpass":
        b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
        a = [1 + al, -2 * cw, 1 - al]
    elif kind == "lowpass":
        b = [(1 - cw) / 2, 1 - cw, (1 - cw) / 2]
        a = [1 + al, -2 * cw, 1 - al]
    else:
        raise ValueError(kind)
    b = np.array(b) / a[0]
    a = np.array(a) / a[0]
    return np.concatenate([b, a])


def _sos(rows):
    return np.array(rows, dtype=np.float64)


# --------------------------------------------------------------------------------------------- metering
def lufs(x):
    """Integrated loudness (ITU-R BS.1770-4, K-weighted, 400 ms blocks / 75 % overlap, -70 abs + -10 rel gates)."""
    x = np.asarray(x, dtype=np.float64)
    sos = _sos([_rbj("highshelf", 1681.9744509555319, 3.999843853973347, 0.7071752369554196),
                _rbj("highpass", 38.13547087613982, 0.0, 0.5003270373253953)])
    z = signal.sosfilt(sos, x, axis=0) ** 2
    blk, hop = int(0.4 * SR), int(0.1 * SR)
    cs = np.concatenate([np.zeros((1, z.shape[1])), np.cumsum(z, axis=0)])
    idx = np.arange(0, len(z) - blk + 1, hop)
    ms = (cs[idx + blk] - cs[idx]) / blk
    p = ms.sum(axis=1)
    l_b = -0.691 + 10.0 * np.log10(p + 1e-12)
    keep = l_b > -70.0
    if not keep.any():
        return -70.0
    rel = -0.691 + 10.0 * np.log10(p[keep].mean() + 1e-12) - 10.0
    keep &= l_b > rel
    return float(-0.691 + 10.0 * np.log10(p[keep].mean() + 1e-12))


def _peak_envelope_os(x, os=4, chunk=1 << 20):
    """Per-sample inter-sample (4x oversampled) peak magnitude, circular, chunked to keep memory low."""
    n = len(x)
    pk = np.empty(n)
    guard = 96
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        ix = np.arange(i - guard, j + guard) % n
        up = signal.resample_poly(x[ix], os, 1, axis=0)
        m = np.abs(up).max(axis=1).reshape(-1, os).max(axis=1)
        pk[i:j] = m[guard:guard + (j - i)]
    return pk


def true_peak_db(x):
    return float(20.0 * np.log10(_peak_envelope_os(np.asarray(x, dtype=np.float64)).max() + 1e-12))


_BANDS = [31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150,
          4000, 5000, 6300, 8000, 10000, 12500, 16000]


def ltas_bands(x, nperseg=16384):
    """Long-term average spectrum (power-density dB) at 1/3-octave centres."""
    mono = np.asarray(x, dtype=np.float64).mean(axis=1)
    f, p = signal.welch(mono, SR, nperseg=nperseg, noverlap=nperseg // 2)
    out = []
    for c in _BANDS:
        lo, hi = c / 2 ** (1 / 6), c * 2 ** (1 / 6)
        m = (f >= lo) & (f < hi)
        out.append(10.0 * np.log10(p[m].mean() + 1e-16) if m.any() else -160.0)
    return np.array(_BANDS), np.array(out)


# --------------------------------------------------------------------------------------------- EQ
def auto_match_eq(x, slope_db_oct=-4.6, strength=0.55, max_db=3.5, max_boost_air=2.0):
    """Correction curve (freq, dB) pulling the long-term spectrum toward a hard-techno reference slope, anchored on
    the 150 Hz - 8 kHz median so the overall level does not matter."""
    fc, lv = ltas_bands(x)
    ref = slope_db_oct * np.log2(fc / 1000.0)
    sel = (fc >= 150) & (fc <= 8000)
    off = np.median(lv[sel] - ref[sel])
    diff = lv - (ref + off)
    corr = -strength * diff
    corr = np.where(fc < 100, np.minimum(corr, 0.0), corr)       # sub/bass: only trim, the kick carries it
    corr = np.where(fc >= 10000, np.minimum(corr, max_boost_air), corr)
    corr = np.clip(corr, -max_db, max_db)
    corr = np.convolve(np.pad(corr, 2, mode="edge"), np.array([0.1, 0.2, 0.4, 0.2, 0.1]), mode="valid")
    return fc, corr


def fir_from_curve(fc, gain_db, taps=4097, nfft=1 << 14):
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    g = np.interp(np.log2(np.maximum(f, 1.0)), np.log2(fc), gain_db, left=gain_db[0], right=gain_db[-1])
    h = np.fft.fftshift(np.fft.irfft(10.0 ** (g / 20.0), nfft))
    c = nfft // 2
    return h[c - taps // 2:c + taps // 2 + 1] * np.hanning(taps)


def apply_fir(x, h):
    return np.stack([signal.oaconvolve(x[:, c], h, mode="same") for c in range(x.shape[1])], axis=1)


# --------------------------------------------------------------------------------------------- dynamics
def _gain_smooth(gr_db, hop_ms, att_ms, rel_ms):
    a = math.exp(-hop_ms / att_ms)
    r = math.exp(-hop_ms / rel_ms)
    out = np.empty_like(gr_db)
    s = 0.0
    for i, g in enumerate(gr_db.tolist()):
        s = a * s + (1 - a) * g if g < s else r * s + (1 - r) * g
        out[i] = s
    return out


def compress_band(b, thr_db, ratio, att_ms, rel_ms, makeup_db=0.0, knee_db=6.0, hop=64):
    """Feed-forward stereo-linked RMS/peak hybrid compressor with a control-rate detector."""
    n = len(b)
    nf = n // hop
    rms = np.sqrt((b[:nf * hop] ** 2).mean(axis=1).reshape(nf, hop).mean(axis=1) + 1e-12)
    pk = np.abs(b[:nf * hop]).max(axis=1).reshape(nf, hop).max(axis=1)
    lvl = 20.0 * np.log10(0.6 * rms * 1.41 + 0.4 * pk + 1e-9)
    over = lvl - thr_db
    k = knee_db
    sl = 1 - 1 / ratio
    gr = np.where(over <= -k / 2, 0.0, np.where(over >= k / 2, -over * sl, -((over + k / 2) ** 2) / (2 * k) * sl))
    gs = _gain_smooth(gr, hop / SR * 1000.0, att_ms, rel_ms) + makeup_db
    cen = np.arange(nf) * hop + hop / 2
    g = 10.0 ** (np.interp(np.arange(n), cen, gs) / 20.0)
    return b * g[:, None], float(-gs.min() + makeup_db)


def split3(x, f1=120.0, f2=2800.0):
    """Zero-phase complementary 3-band split (|LP|^2 + |HP|^2 = 1 for Butterworth -> exact reconstruction)."""
    s1 = signal.butter(2, f1 / (SR / 2), "low", output="sos")
    s2 = signal.butter(2, f2 / (SR / 2), "high", output="sos")
    lo = signal.sosfiltfilt(s1, x, axis=0)
    hi = signal.sosfiltfilt(s2, x, axis=0)
    return lo, x - lo - hi, hi


# --------------------------------------------------------------------------------------------- limiter
def soft_clip(x, ceil=1.0, knee=0.62):
    a = np.abs(x)
    y = np.where(a > knee, knee + (ceil - knee) * np.tanh((a - knee) / (ceil - knee)), a)
    return np.sign(x) * y


def _smooth_min(g, w):
    g = minimum_filter1d(g, size=w, mode="wrap")
    win = np.hanning(w + 2)[1:-1]
    win /= win.sum()
    gp = np.concatenate([g[-w:], g, g[:w]])
    return np.convolve(gp, win, mode="same")[w:-w]


def limiter(x, ceil_db=-1.2, look_ms=4.0):
    """Look-ahead, 4x-oversampled, circular peak limiter (min-filter + Hann smoothing never overshoots).  A second,
    24 ms stage is blended in so heavy reduction does not modulate the bass cycle by cycle."""
    ceil = 10.0 ** (ceil_db / 20.0)
    need = np.minimum(1.0, ceil / (_peak_envelope_os(x) + 1e-12))
    g_fast = _smooth_min(need, int(look_ms * 0.001 * SR) | 1)
    g_slow = _smooth_min(need, int(0.024 * SR) | 1)
    gg = np.minimum(g_fast, 0.5 * (g_fast + g_slow))
    return x * gg[:, None]


# --------------------------------------------------------------------------------------------- master
DEFAULT = dict(
    target_lufs=-11.5, ceil_db=-1.0, eq_strength=0.55, eq_slope=-4.6, static_eq=(), sub_trim_db=0.0,
    width=1.10, air_db=1.2, exciter=0.07, tape=0.10,
    mb_low=(-19.0, 2.4, 22.0, 140.0, 0.0), mb_mid=(-21.0, 1.9, 14.0, 110.0, 0.0), mb_high=(-27.0, 2.2, 5.0, 70.0, 0.0),
    pre_lufs=None, pad_s=2.0, verbose=True,
)


def master(x, **kw):
    """Master a circular (loop) stereo float array.  Returns float64 (N, 2) with true-peak <= ceiling."""
    p = dict(DEFAULT)
    p.update(kw)
    say = print if p["verbose"] else (lambda *a, **k: None)
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    in_l = lufs(x)
    say(f"   input level {in_l:.1f} LUFS" + (f" -> normalised to {p['pre_lufs']} LUFS before dynamics" if p["pre_lufs"] is not None else ""))
    if p["pre_lufs"] is not None:      # dynamics thresholds are level-dependent: always feed them the same nominal level
        x = x * 10.0 ** ((p["pre_lufs"] - in_l) / 20.0)
    pad = int(p["pad_s"] * SR)
    xp = np.concatenate([x[-pad:], x, x[:pad]], axis=0)
    x = None

    # 1. rumble filter (+ sub trim)
    rows = [_rbj("highpass", 28.0, 0.0, 0.707)]
    if p["sub_trim_db"]:
        rows.append(_rbj("lowshelf", 60.0, p["sub_trim_db"], 0.7))
    xp = signal.sosfilt(_sos(rows), xp, axis=0)

    # 2. match EQ + static moves
    if p["eq_strength"] > 0:
        fc, corr = auto_match_eq(xp[pad:-pad], p["eq_slope"], p["eq_strength"])
        say("   match-EQ  " + " ".join(f"{int(f)}:{c:+.1f}" for f, c in zip(fc, corr) if abs(c) >= 0.8))
        xp = apply_fir(xp, fir_from_curve(fc, corr))
    if p["static_eq"]:
        xp = signal.sosfilt(_sos([_rbj(k, f, g, q) for k, f, g, q in p["static_eq"]]), xp, axis=0)

    # 3. multiband compression
    lo, mid, hi = split3(xp)
    xp = None
    lo, gl = compress_band(lo, *p["mb_low"])
    mid, gm = compress_band(mid, *p["mb_mid"])
    hi, gh = compress_band(hi, *p["mb_high"])
    say(f"   multiband max GR  low {gl:.1f} dB | mid {gm:.1f} dB | high {gh:.1f} dB")

    # 4. exciter (new harmonics above 5 kHz derived from the highs) + tape-style saturation on the sum
    ex = np.tanh(hi * 3.0 + 0.15 * hi ** 2) / 3.0 - hi
    ex = signal.sosfilt(_sos([_rbj("highpass", 5200.0, 0.0, 0.707)]), ex, axis=0)
    xp = lo + mid + hi + ex * p["exciter"] * 6.0
    lo = mid = hi = ex = None
    if p["tape"] > 0:
        d = 1.0 + p["tape"] * 2.5
        xp = np.tanh(xp * d) / d

    # 5. mid/side
    m = 0.5 * (xp[:, 0] + xp[:, 1])
    s = 0.5 * (xp[:, 0] - xp[:, 1])
    hp = _sos([_rbj("highpass", 150.0, 0.0, 0.707), _rbj("highpass", 150.0, 0.0, 0.707)])
    s = signal.sosfilt(hp, s) * p["width"]
    if p["air_db"]:
        s = signal.sosfilt(_sos([_rbj("highshelf", 6500.0, p["air_db"], 0.7)]), s)
        m = signal.sosfilt(_sos([_rbj("highshelf", 9000.0, p["air_db"] * 0.5, 0.7)]), m)
    xp = np.stack([m + s, m - s], axis=1)
    m = s = None

    # crop to the exact loop, remove DC
    x = xp[pad:pad + n]
    xp = None
    x = x - x.mean(axis=0, keepdims=True)

    # 6. loudness-targeted soft-clip + limiter loop
    ceil_db = p["ceil_db"]
    g = 10.0 ** ((p["target_lufs"] - lufs(x)) / 20.0)
    y = x
    for it in range(5):
        y = limiter(soft_clip(x * g, 10.0 ** ((ceil_db + 1.5) / 20.0)), ceil_db - 0.15)
        L = lufs(y)
        err = p["target_lufs"] - L
        say(f"   limiter pass {it + 1}: {L:.2f} LUFS (target {p['target_lufs']})")
        if abs(err) < 0.12:
            break
        g *= 10.0 ** (err * 0.9 / 20.0)
    tp = true_peak_db(y)
    if tp > ceil_db + 0.02:
        y = limiter(y, ceil_db - 0.15 - (tp - ceil_db))
        tp = true_peak_db(y)
    say(f"   final {lufs(y):.2f} LUFS | true-peak {tp:.2f} dBTP | sample-peak {20 * np.log10(np.abs(y).max()):.2f} dBFS")
    return y


def dither_int16(y, seed=1):
    rng = np.random.default_rng(seed)
    tp = (rng.random(y.shape) - rng.random(y.shape)) / 32768.0
    return np.clip(np.round((y + tp) * 32767.0), -32768, 32767).astype(np.int16)


def save_flac(path, y, seed=1):
    import os
    import soundfile as sf
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sf.write(path, dither_int16(y, seed), SR, subtype="PCM_16", format="FLAC")
