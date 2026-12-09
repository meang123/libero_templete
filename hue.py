"""Hue rotation of object textures and the coloured copies of LIBERO object assets (research R5, D-157).

Only the hue moves; saturation and value (so the printed text and pictures) stay. numpy + Pillow, Python 3.8 syntax.
"""

import os
import re
import shutil
from typing import List, Tuple

import numpy as np


def rgb_to_hsv(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = img.astype(np.float64) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    v = rgb.max(-1)
    c = v - rgb.min(-1)
    s = np.where(v > 0, c / np.where(v > 0, v, 1), 0.0)
    safe_c = np.where(c > 0, c, 1)
    h = np.where(v == r, ((g - b) / safe_c) % 6, np.where(v == g, (b - r) / safe_c + 2, (r - g) / safe_c + 4))
    h = np.where(c > 0, h / 6.0, 0.0)
    return h, s, v


def hsv_to_rgb(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    i = np.floor(h * 6).astype(int) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    choices = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]
    rgb = np.zeros(h.shape + (3,))
    for k, (rr, gg, bb) in enumerate(choices):
        m = i == k
        rgb[..., 0] = np.where(m, rr, rgb[..., 0])
        rgb[..., 1] = np.where(m, gg, rgb[..., 1])
        rgb[..., 2] = np.where(m, bb, rgb[..., 2])
    return np.clip(np.round(rgb * 255), 0, 255).astype(np.uint8)


def rotate_hue(img: np.ndarray, degrees: float) -> np.ndarray:
    """Rotates the hue of an RGB (or RGBA, alpha kept) uint8 image."""
    if degrees % 360 == 0:
        return img.copy()
    rgb = img[..., :3]
    h, s, v = rgb_to_hsv(rgb)
    out = hsv_to_rgb((h + degrees / 360.0) % 1.0, s, v)
    if img.shape[-1] == 4:
        out = np.concatenate([out, img[..., 3:]], axis=-1)
    return out


def texture_files(xml_text: str) -> List[str]:
    return re.findall(r'<texture[^>]*\bfile="([^"]+)"', xml_text)


def make_hue_asset(src_dir: str, src_name: str, dst_dir: str, dst_name: str, degrees: float) -> str:
    """Copies `src_dir` to `dst_dir`, renames `<src_name>.xml` to `<dst_name>.xml`, rotates the hue of its textures.

    Returns the new XML path. Writing is deterministic: same input, same bytes.
    """
    from PIL import Image

    if os.path.exists(dst_dir) and not os.path.isfile(os.path.join(dst_dir, dst_name + ".xml")):
        shutil.rmtree(dst_dir)  # left incomplete by something else; this function only ever renames a full copy in
    tmp = "{}.tmp{}".format(dst_dir, os.getpid())  # per process: parallel builds may make the same asset
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    shutil.copytree(src_dir, tmp)
    os.rename(os.path.join(tmp, src_name + ".xml"), os.path.join(tmp, dst_name + ".xml"))
    xml_text = open(os.path.join(tmp, dst_name + ".xml"), encoding="utf-8").read()
    files = texture_files(xml_text)
    if not files:
        raise ValueError("{} has no texture file to recolour".format(src_dir))
    for rel in files:
        path = os.path.join(tmp, rel)
        with Image.open(path) as im:
            mode = "RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB"
            arr = np.asarray(im.convert(mode))
        Image.fromarray(rotate_hue(arr, degrees), mode).save(path, format="PNG", optimize=False)
    try:
        os.rename(tmp, dst_dir)
    except OSError:
        if not os.path.isfile(os.path.join(dst_dir, dst_name + ".xml")):
            raise
        shutil.rmtree(tmp)  # another process finished the same asset first; its bytes are the same (deterministic)
    return os.path.join(dst_dir, dst_name + ".xml")
