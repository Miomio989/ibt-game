"""
Build the motion data (JSON + BVH) and QC report for both fighters.
Usage: python3 build_motion.py [--char baek_yeonhwa|yoon_seolrin|all] [--only anim,anim] [--sheet out.png] [--no-secondary]
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from motion_core import Rig, Solver
import motion_kit as mk
import motion_chars as mc

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MOTION_DIR = os.path.join(ROOT, "dev-resources", "motion")


def build_char(cid, only=None, secondary=True, verbose=True):
    rig = Rig(os.path.join(ROOT, "dev-resources", "models", cid, "skeleton_rig.json"))
    sol = Solver(rig)
    ch = mc.make_char(cid, sol)
    out = {}
    for fn in mc.BUILDERS[cid]:
        a = fn(ch)
        if only and a.name not in only:
            continue
        t0 = time.time()
        frames = mk.build_anim(rig, sol, a, secondary=secondary)
        m, W = mk.qc_anim(rig, a, frames)
        if a.active:
            tip = [mk.weapon_tip(frames[i], cid, rig) for i in range(a.active[0], a.active[1] + 1)]
            fw = max(float(t[2] * np.cos(np.radians(0)) ) for t in tip)
            m["active_tip_forward_m"] = round(max(t[2] - frames[a.active[0]]["root_pos"][2] for t in tip), 2)
            m["active_tip_height_m"] = [round(min(t[1] for t in tip), 2), round(max(t[1] for t in tip), 2)]
        out[a.name] = (a, frames, m, W)
        if verbose:
            print(f"[{cid}] {a.name:16s} {a.n:2d}f@{a.fps} {time.time() - t0:4.1f}s  warn={W}", flush=True)
    return rig, out


def write_all(cid, rig, out):
    d = os.path.join(MOTION_DIR, cid)
    for name, (a, frames, m, W) in out.items():
        mk.save_motion(rig, a, frames, d, cid)
    qc = {n: dict(frames=v[0].n, fps=v[0].fps, metrics={k: (float(x) if isinstance(x, (np.floating, np.integer)) else x) for k, x in v[2].items()}, warnings=v[3]) for n, v in out.items()}
    json.dump(qc, open(os.path.join(d, "qc.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--char", default="all")
    ap.add_argument("--only", default="")
    ap.add_argument("--sheet", default="")
    ap.add_argument("--frames", default="")
    ap.add_argument("--no-secondary", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    ids = ["baek_yeonhwa", "yoon_seolrin"] if a.char == "all" else [a.char]
    only = set(a.only.split(",")) if a.only else None
    for cid in ids:
        rig, out = build_char(cid, only, not a.no_secondary)
        if not a.no_write:
            write_all(cid, rig, out)
        if a.sheet:
            import motion_view as mv, char_models as cm
            char = getattr(cm, "build_" + cid)()
            rows = []
            for name, (an, frames, m, W) in out.items():
                doc = json.load(open(os.path.join(MOTION_DIR, cid, name + ".json"))) if not a.no_write else None
                n = an.n
                idx = [int(round(i * (n - 1) / 7.0)) for i in range(8)] if not a.frames else [int(x) for x in a.frames.split(",")]
                rows.append(mv.render_frames(char, doc, idx, out=None, cols=len(idx)))
            from PIL import Image
            sheet = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)))
            y = 0
            for r in rows:
                sheet.paste(r, (0, y)); y += r.height
            sheet.save(a.sheet.replace(".png", f"_{cid}.png"))
