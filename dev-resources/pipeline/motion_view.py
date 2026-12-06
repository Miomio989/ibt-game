"""Quick contact-sheet viewer for motion data (low-res renders) - dev tool."""
import os, sys, json
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(__file__))
import engine3d as e3d
import char_models as cm

W, H = 330, 400
PPM_V = 200.0


def render_frames(char, doc, frames_idx, yaw=68.0, out=None, cols=8, label=True, ssaa=1):
    ims = []
    for fi in frames_idx:
        f = doc["data"][fi]
        pose = {b: tuple(v) for b, v in f["rot"].items()}
        root = f["root"]
        roff = (0.0, root[1] - 0.9, 0.0)
        im = char.render(pose, width=W, height=H, ssaa=ssaa, root_offset=roff, global_yaw_deg=yaw + f["heading"],
                         cam_pos=(0.0, 0.95, 5.0), cam_target=(0.0, 0.95, 0.0), ortho_height=H / PPM_V,
                         key_dir=(0.5, 0.72, 0.65), outline_scale=0.7)
        bg = Image.new("RGBA", (W, H), (58, 54, 70, 255))
        gy = int(H / 2 + 0.95 * PPM_V)
        ImageDraw.Draw(bg).line([(0, gy), (W, gy)], fill=(120, 110, 100, 255))
        bg.alpha_composite(im)
        if label:
            ImageDraw.Draw(bg).text((6, 4), f"{doc['name']} f{fi}", fill=(255, 220, 140, 255))
        ims.append(bg.convert("RGB"))
    rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * W, rows * H))
    for i, im in enumerate(ims):
        sheet.paste(im, ((i % cols) * W, (i // cols) * H))
    if out:
        sheet.save(out)
    return sheet
