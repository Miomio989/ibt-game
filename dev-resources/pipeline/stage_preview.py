"""Composite one in-game view of a layered stage (parallax layers at a given camera X) -> visual-preview/.
Mirrors game/stage_vfx.py draw order exactly: layers back->front (+ additive/alpha overlay sheets), emitters drawn
right after the layer they are attached to, then the foreground layer.  Works for the v1 (braziers) and v2 (emitters)
stage.json formats.   usage: python stage_preview.py <stage_id> <out.png> [cam_x]"""
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
W, H = 1366, 768


def _paste(out, im, x, y):
    out.alpha_composite(im, (x, y)) if (x >= 0 and y >= 0 and x + im.width <= W and y + im.height <= H) else _clip_paste(out, im, x, y)


def _clip_paste(out, im, x, y):
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + im.width), min(H, y + im.height)
    if x1 <= x0 or y1 <= y0:
        return
    out.alpha_composite(im.crop((x0 - x, y0 - y, x1 - x, y1 - y)), (x0, y0))


def compose(sid="lotus_rose_sanctum", cam_x=None):
    sd = os.path.join(ROOT, "assets", "stages", sid)
    meta = json.load(open(os.path.join(sd, "stage.json")))
    rng = meta["stage_width"] - W
    cam_x = rng * 0.5 if cam_x is None else cam_x
    out = Image.new("RGBA", (W, H), (0, 0, 0, 255))
    emitters = list(meta.get("emitters", []))
    for b in meta.get("braziers", []):
        emitters.append(dict(anim="flames", layer_parallax=b["layer_parallax"], x=b["x"], y=b["y"], scale=b["scale"], after="row"))

    def sheet(name):
        a = meta["animated"][name]
        sh = Image.open(os.path.join(sd, a["file"])).convert("RGBA")
        fw, fh = sh.width // a["cols"], sh.height // a["rows"]
        return sh.crop((0, 0, fw, fh))

    def draw_emitters(after):
        for k, e in enumerate(emitters):
            if e.get("after", "row") != after:
                continue
            f = sheet(e["anim"])
            f = f.resize((max(1, int(f.width * e["scale"])), max(1, int(f.height * e["scale"]))))
            wl = int(W + rng * e["layer_parallax"]) + 2
            x = int(e["x"] * wl - cam_x * e["layer_parallax"])
            _paste(out, f, x - f.width // 2, int(e["y"]) - f.height + 6)

    for L in meta["layers"]:
        if "file" in L:
            im = Image.open(os.path.join(sd, L["file"])).convert("RGBA")
            _paste(out, im, int(-cam_x * L["parallax"]), L.get("y", 0))
        elif "anim" in L:
            fr = sheet(L["anim"])
            fr = fr.resize((int(fr.width * L["scale"]), int(fr.height * L["scale"])))
            base = np.asarray(out).astype(np.float32)
            ov = np.asarray(fr).astype(np.float32)
            x0, y0 = int((rng / 2 - cam_x) * L["parallax"] + (W - ov.shape[1]) / 2), L.get("y", 0)
            if x0 < 0:
                ov = ov[:, -x0:]
                x0 = 0
            h, w = min(ov.shape[0], H - y0), min(ov.shape[1], W - x0)
            if h > 0 and w > 0:
                if L.get("blend", "add") == "add" and L.get("premult"):
                    base[y0:y0 + h, x0:x0 + w, :3] += ov[:h, :w, :3] * L.get("alpha", 0.7)
                elif L.get("blend", "add") == "add":     # legacy v1 sheets (stage 1 god-rays)
                    base[y0:y0 + h, x0:x0 + w, :3] += ov[:h, :w, :3] * (ov[:h, :w, 3:] / 255.0) * L.get("alpha", 0.7)
                else:
                    a = (ov[:h, :w, 3:] / 255.0) * L.get("alpha", 0.7)
                    base[y0:y0 + h, x0:x0 + w, :3] = base[y0:y0 + h, x0:x0 + w, :3] * (1 - a) + ov[:h, :w, :3] * a
            out = Image.fromarray(np.clip(base, 0, 255).astype("uint8"), "RGBA")
        draw_emitters(L["id"])
    fg = meta["foreground"]
    fim = Image.open(os.path.join(sd, fg["file"])).convert("RGBA")
    _paste(out, fim, int(-cam_x * fg["parallax"]), 0)
    return out.convert("RGB")


if __name__ == "__main__":
    cam = float(sys.argv[3]) if len(sys.argv) > 3 else None
    compose(sys.argv[1], cam).save(sys.argv[2], optimize=True)
