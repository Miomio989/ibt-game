"""QC helper: close-up head/bust render of a character from several yaw angles (hair-cap, bangs, ponytail inspection).
Usage: python3 headshot.py song_haeun seo_jiyeon [--out /tmp/heads.png]"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from PIL import Image
import bake_v2 as bv, char_models as cm, engine3d as e3d

def head_views(char, yaws=(0, 55, 130, 180), size=420, oh=0.52, cy=1.56):
    e3d.TEX_MAX = 512
    tiles = []
    for y in yaws:
        im = char.render(bv.tpose(char), width=size, height=size, ssaa=2, global_yaw_deg=float(y),
                         cam_pos=(0.0, cy, 6.0), cam_target=(0.0, cy, 0.0), ortho_height=oh,
                         key_dir=(0.58, 0.50, 0.64), key_color=(1.01, 0.97, 0.94), rim_dir=(-0.6, 0.45, -0.7),
                         rim_color=bv.RIM_COLORS.get(char.char_id, (0.86, 0.88, 1.0)),
                         sky_fill=(0.34, 0.32, 0.48), ground_fill=(0.38, 0.25, 0.22), outline_scale=0.5)
        bg = Image.new("RGBA", (size, size), (40, 34, 56, 255)); bg.alpha_composite(bv.finish(im)); tiles.append(bg)
    return tiles

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "/tmp/heads.png"
    args = [a for a in args if a != out]
    rows = [head_views(getattr(cm, "build_" + c)()) for c in args]
    W = Image.new("RGB", (420 * 4, 420 * len(rows)))
    for r, row in enumerate(rows):
        for i, t in enumerate(row): W.paste(t.convert("RGB"), (i * 420, r * 420))
    W.save(out); print("saved", out)
