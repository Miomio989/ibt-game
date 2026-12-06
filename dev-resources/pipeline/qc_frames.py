"""QC helper: render arbitrary (character, state, frame) samples at game scale and build a zoomable contact sheet.

Usage: python3 qc_frames.py --char kang_yeseul --pick idle:0,attack_heavy:6 [--zoom 2] [--yaw 72] [--out /tmp/qc.png]
       python3 qc_frames.py --char all --random 6 --seed 3
Frames are rendered with exactly the same camera/lighting/finish as bake_v2 so what you see is what ships.
"""
import argparse, json, os, random, sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(__file__))
import bake_v2 as bv
import char_models as cm


def frame_job(cid, st, fi):
    doc = bv._load_motion_doc(cid, st)
    data = doc["data"]; n = len(data); fi = fi % n
    f = data[fi]; fp = data[max(0, fi - 1)]
    pose = {b: tuple(v) for b, v in f["rot"].items()}
    root = f["root"]
    roff = (0.0, float(root[1]) - 0.90, 0.0)
    yaw = bv.YAW_R + float(f["heading"])
    dz = float(root[2]) - float(fp["root"][2]); dy = float(root[1]) - float(fp["root"][1])
    mvec = tuple(np.clip([-dz * 3.8, -dy * 3.2, 0.0], -0.55, 0.55).tolist())
    return pose, roff, yaw, bv.expr_from_motion(doc, fi), mvec, n


def render_sample(char, st, fi, yaw_override=None):
    pose, roff, yaw, expr, mvec, n = frame_job(char.char_id, st, fi)
    if yaw_override is not None:
        yaw = yaw_override
    bv.shrink_faces(char, 512)
    im = bv.render_canvas(char, pose, roff, yaw, expr, motion_vec=mvec)
    crop, _, _ = bv.crop_frame(im)
    return bv.finish(crop)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--char", default="all")
    ap.add_argument("--pick", default="")
    ap.add_argument("--random", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--zoom", type=float, default=1.0)
    ap.add_argument("--yaw", type=float, default=None)
    ap.add_argument("--out", default="/tmp/qc.png")
    a = ap.parse_args()
    ids = list(bv.PORTRAIT_SPECS.keys()) if a.char == "all" else a.char.split(",")
    states = [s for g in bv.SHEET_GROUPS.values() for s in g]
    rnd = random.Random(a.seed)
    tiles = []
    for cid in ids:
        char = getattr(cm, "build_" + cid)()
        picks = []
        if a.pick:
            for p in a.pick.split(","):
                s, f = p.split(":"); picks.append((s, int(f)))
        for _ in range(a.random):
            s = rnd.choice(states); picks.append((s, rnd.randrange(0, 32)))
        for s, f in picks:
            im = render_sample(char, s, f, a.yaw)
            if a.zoom != 1.0:
                im = im.resize((int(im.width * a.zoom), int(im.height * a.zoom)), Image.Resampling.LANCZOS)
            tiles.append((f"{cid}:{s}:{f}", im))
        del char
    H = max(t[1].height for t in tiles) + 22
    W = sum(t[1].width + 8 for t in tiles)
    sheet = Image.new("RGBA", (W, H), (58, 50, 72, 255))
    x = 0
    d = ImageDraw.Draw(sheet)
    for name, im in tiles:
        sheet.alpha_composite(im, (x, H - im.height)); d.text((x + 2, 2), name, fill=(240, 220, 150, 255)); x += im.width + 8
    sheet.convert("RGB").save(a.out)
    print("saved", a.out, sheet.size)


if __name__ == "__main__":
    main()
