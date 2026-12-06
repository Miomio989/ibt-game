"""Composite one in-game view of the layered stage (parallax layers at a given camera X) -> visual-preview/."""
import json, os, sys
from PIL import Image
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SD = os.path.join(ROOT, "assets", "stages", "lotus_rose_sanctum")


def compose(cam_x=None):
    meta = json.load(open(os.path.join(SD, "stage.json")))
    rng = meta["stage_width"] - 1366
    cam_x = rng * 0.5 if cam_x is None else cam_x
    out = Image.new("RGBA", (1366, 768), (0, 0, 0, 255))
    for L in meta["layers"]:
        if "file" in L:
            im = Image.open(os.path.join(SD, L["file"])).convert("RGBA")
            out.alpha_composite(im, (int(-cam_x * L["parallax"]), L.get("y", 0))) if False else out.paste(im, (int(-cam_x * L["parallax"]), L.get("y", 0)), im)
        elif L.get("blend") == "add":
            a = meta["animated"][L["anim"]]
            sh = Image.open(os.path.join(SD, a["file"])).convert("RGBA")
            fw, fh = sh.width // a["cols"], sh.height // a["rows"]
            fr = sh.crop((0, 0, fw, fh)).resize((int(fw * L["scale"]), int(fh * L["scale"])))
            import numpy as np
            base = np.asarray(out).astype(np.float32)
            ov = np.asarray(fr).astype(np.float32)
            x0, y0 = int((rng / 2 - cam_x) * L["parallax"] + (1366 - ov.shape[1]) / 2), L.get("y", 0)
            if x0 < 0:
                ov = ov[:, -x0:]; x0 = 0
            h, w = min(ov.shape[0], 768 - y0), min(ov.shape[1], 1366 - x0)
            if h > 0 and w > 0:
                base[y0:y0 + h, x0:x0 + w, :3] += ov[:h, :w, :3] * (ov[:h, :w, 3:] / 255.0) * L["alpha"]
            out = Image.fromarray(np.clip(base, 0, 255).astype("uint8"), "RGBA")
    fl = Image.open(os.path.join(SD, "anim_flames.png")).convert("RGBA")
    fw = fl.width // 8
    for b in meta["braziers"]:
        w_layer = int(1366 + rng * b["layer_parallax"]) + 2
        x = int(b["x"] * w_layer - cam_x * b["layer_parallax"])
        f = fl.crop((0, 0, fw, fl.height)); sc = b["scale"]
        f = f.resize((int(fw * sc), int(fl.height * sc)))
        out.alpha_composite(f, (x - f.width // 2, int(b["y"]) - f.height)) if 0 <= x - f.width // 2 < 1366 - f.width else None
    fg = meta["foreground"]
    fim = Image.open(os.path.join(SD, fg["file"])).convert("RGBA")
    out.paste(fim, (int(-cam_x * fg["parallax"]), 0), fim)
    return out.convert("RGB")


if __name__ == "__main__":
    cam = float(sys.argv[2]) if len(sys.argv) > 2 else None
    compose(cam).save(sys.argv[1], optimize=True)
