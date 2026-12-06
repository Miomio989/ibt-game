"""
Immortal Blades Tournament - OST remaster driver (v0.00.0.6).

Re-renders the four original tracks from their composer scripts (same notes, same seeds, same structure) with
  * Mastering v4 instead of the v2/v3 chain  (match-EQ, multiband dynamics, exciter, M/S, true-peak limiter, LUFS target)
  * the "techno-first" voice patch: the traditional-instrument models (gayageum, taepyeongso, daegeum, saenghwang,
    janggu, kkwaenggwari, temple bell, haegeum lead) are replaced by synth equivalents (pluck, supersaw, soft lead,
    pad, toms, FM metal, FM chime) at the same pitches/rhythms, so the soundtrack's identity is techno, not folk-exotic.
Usage:  python remaster_ost.py crimson|obsidian|jade|lotus|all
"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PRESETS = {   # track -> (module, file, master kwargs)
    "crimson": ("compose_ost", "ost_crimson_sanctum.flac", dict(target_lufs=-11.5, eq_strength=0.6, width=1.10)),
    "obsidian": ("compose_ost2", "ost_obsidian_moonrise.flac", dict(target_lufs=-12.0, eq_strength=0.6, width=1.14, air_db=1.5)),
    "jade": ("compose_ost3", "ost_jade_serpent.flac", dict(target_lufs=-11.5, eq_strength=0.6, width=1.12,
                                                            static_eq=[("peak", 250.0, -1.0, 0.9)])),
    "lotus": ("compose_ost4", "ost_black_lotus.flac", dict(target_lufs=-10.8, eq_strength=0.7, width=1.06, tape=0.16,
                                                          static_eq=[("peak", 240.0, -1.5, 0.8)])),
}


def run_one(name):
    import compose_ost as co
    import ost_kit5 as k
    import ost_master4 as m4
    import ost_voices as v
    mod, fname, kw = PRESETS[name]
    k.techno_first_patch()

    orig_lead = co.synth_lead_note

    def lead(midi, dur_s, vel=1.0, bright=1.0, octave_layer=False, pan=0.0, mode="supersaw"):
        if mode == "haegeum":
            return k.soft_lead(midi, max(dur_s, 0.1), vel * 0.95, pan, vib=0.007, bright=1.1)
        return orig_lead(midi, dur_s, vel, bright, octave_layer, pan, mode)
    co.synth_lead_note = lead

    raw = f"/tmp/ibt_raw_{name}.npy"

    def stash(x, target_rms_db=None, **_):
        # stage 1 only renders the raw (un-mastered) mix; mastering runs afterwards in a fresh, memory-free process
        import numpy as np
        np.save(raw, np.asarray(x, dtype=np.float32))
        return x
    co.master_chain = stash
    v.master_loop = stash
    co.save_flac_16bit_stereo = lambda path, st, sr=co.SR: None
    m = __import__(mod)
    print(f"[remaster] {name} -> {fname}", flush=True)
    if name == "crimson":
        m.compose_main_soundtrack()
    else:
        m.compose()


def master_one(name):
    import numpy as np
    import compose_ost as co
    import ost_master4 as m4
    mod, fname, kw = PRESETS[name]
    x = np.load(f"/tmp/ibt_raw_{name}.npy")
    print(f"[remaster] mastering {name}  (input {m4.lufs(x):.2f} LUFS)", flush=True)
    y = m4.master(x, pre_lufs=-14.0, **kw)
    del x
    m4.save_flac(os.path.join(co.AUDIO_DIR, fname), y, seed={"crimson": 1, "obsidian": 2, "jade": 3, "lotus": 4}[name])
    os.remove(f"/tmp/ibt_raw_{name}.npy")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which == "all":
        for n in PRESETS:      # separate processes for render and master keep peak memory low
            subprocess.check_call([sys.executable, __file__, n])
            subprocess.check_call([sys.executable, __file__, "master", n])
    elif which == "master":
        master_one(sys.argv[2])
    else:
        run_one(which)
