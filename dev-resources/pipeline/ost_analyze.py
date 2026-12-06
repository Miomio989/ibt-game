"""
QC tool for rendered OST tracks:  python ost_analyze.py <track.flac> [bpm] [bars_per_section ...] [--png out.png]
Reports loudness per section, spectral balance, stereo image, DC, clipping, loop-seam continuity and
saves a spectrogram/waveform overview PNG (dev-only, not shipped in the game).
"""
import sys

import os

import numpy as np
import soundfile as sf
from scipy import signal

sys_path_fix = os.path.dirname(os.path.abspath(__file__))
if sys_path_fix not in sys.path:
    sys.path.insert(0, sys_path_fix)
import ost_master4 as m4  # noqa: E402  (shared BS.1770 loudness / true-peak meters)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = args[0]
    bpm = float(args[1]) if len(args) > 1 else 130.0
    png = None
    if "--png" in sys.argv:
        png = sys.argv[sys.argv.index("--png") + 1]
        args = [a for a in args if a != png]
    x, sr = sf.read(path, dtype="float64")
    n = len(x)
    bar = 240.0 / bpm
    mono = x.mean(axis=1)
    print(f"file {path}: {n / sr:.1f}s  {sr} Hz  {x.shape[1]} ch  bars={n / sr / bar:.2f}")
    print(f"peak {20 * np.log10(np.abs(x).max()):.2f} dBFS | RMS {20 * np.log10(np.sqrt((x ** 2).mean())):.2f} dBFS | "
          f"crest {20 * np.log10(np.abs(x).max() / np.sqrt((x ** 2).mean())):.1f} dB | DC L/R {x[:, 0].mean():+.5f}/{x[:, 1].mean():+.5f}")
    il, tp = m4.lufs(x), m4.true_peak_db(x)
    print(f"integrated {il:.2f} LUFS | true-peak {tp:.2f} dBTP | PLR {tp - il:.1f} dB | samples at >=0.999: {(np.abs(x) >= 0.999).sum()}")
    seam = np.abs(x[0] - x[-1]).max()
    typical = np.abs(np.diff(x, axis=0)).mean()
    print(f"loop seam |x[0]-x[-1]| = {seam:.4f}  (mean sample step {typical:.4f})")
    # stereo
    m, s = 0.5 * (x[:, 0] + x[:, 1]), 0.5 * (x[:, 0] - x[:, 1])
    sos = signal.butter(4, 150 / (sr / 2), "low", output="sos")
    sl = signal.sosfilt(sos, s)
    ml = signal.sosfilt(sos, m)
    print(f"correlation L/R {np.corrcoef(x[:, 0], x[:, 1])[0, 1]:.3f} | side/mid RMS {np.sqrt((s ** 2).mean() / (m ** 2).mean()):.3f} | "
          f"<150 Hz side/mid {np.sqrt((sl ** 2).mean() / (ml ** 2).mean()):.3f}")
    # spectral balance
    f, p = signal.welch(mono, sr, nperseg=8192)
    bands = [(20, 60, "sub"), (60, 150, "bass"), (150, 400, "low-mid"), (400, 1500, "mid"), (1500, 5000, "hi-mid"),
             (5000, 10000, "presence"), (10000, 20000, "air")]
    tot = p[(f >= 20) & (f < 20000)].sum()
    print("band energy %: " + " | ".join(f"{nm} {100 * p[(f >= lo) & (f < hi)].sum() / tot:4.1f}" for lo, hi, nm in bands))
    fc, lv = m4.ltas_bands(x)
    sel = (fc >= 150) & (fc <= 8000)
    ref = -4.6 * np.log2(fc / 1000.0)
    dev = lv - ref - np.median(lv[sel] - ref[sel])
    print("tonal deviation vs techno reference slope (dB): " + " ".join(f"{int(c)}:{d:+.0f}" for c, d in zip(fc, dev) if c in (40, 63, 100, 250, 500, 1000, 2000, 4000, 8000, 12500, 16000)))
    # per-8-bar section RMS
    sec = int(8 * bar * sr)
    print("RMS per 8 bars (dBFS): " + " ".join(f"{20 * np.log10(np.sqrt((x[i:i + sec] ** 2).mean()) + 1e-9):.1f}" for i in range(0, n - sec // 2, sec)))
    if png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(16, 8), gridspec_kw={"height_ratios": [1, 3]})
        t = np.arange(0, n, 200) / sr
        ax[0].plot(t, mono[::200], lw=0.4)
        ax[0].set_xlim(0, n / sr)
        for b in range(0, int(n / sr / bar) + 1, 8):
            ax[0].axvline(b * bar, color="r", lw=0.5)
            ax[1].axvline(b * bar, color="w", lw=0.4)
        ff, tt, S = signal.spectrogram(mono, sr, nperseg=2048, noverlap=1024)
        ax[1].pcolormesh(tt, ff, 10 * np.log10(S + 1e-12), vmin=-110, vmax=-30, shading="auto")
        ax[1].set_yscale("symlog", linthresh=200)
        ax[1].set_ylim(30, 20000)
        plt.tight_layout()
        plt.savefig(png, dpi=70)
        print("saved", png)


if __name__ == "__main__":
    main()
