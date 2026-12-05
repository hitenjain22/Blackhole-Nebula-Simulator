"""Quick CPU views of the nebula layers (render/nebula_layers.py): straight rays, no gas, no
gravity, the ball a white dot; columns = the opening camera, the camera at 4 s, swung 30 and 60
degrees round the ball; rows = variants (LayersConfig overrides as JSON).

    uv run python scripts/layers_views.py OUT.png 'label|{"width": 700, "spacing": 1500}' ...
"""

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from nebula.render import nebula_layers as NL
from nebula.render.backdrop import clear_look
from nebula.render.director import STAR_SETTINGS, Shot, _sample
from nebula.render.shot_render import backdrop_config

ROOT = Path(__file__).resolve().parents[1]
s = Shot.load(str(ROOT / "configs/shots/full_story_slow.toml"))
bc = backdrop_config({**STAR_SETTINGS, **s.stars})
_, pos, look, vfov, _ = _sample(s, np.array([0.0, 4.0]), {})
E = pos[0]
BLOB = np.array([5000.0, 0.0, 0.0])
W, H = 400, 225


def rot_about(p, c, deg):
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return c + R @ (p - c)


cams = [
    ("opening t=0", E, look[0], vfov[0]),
    ("camera at 4 s", pos[1], look[1], vfov[1]),
    ("swung 30 deg", rot_about(E, BLOB, -30), look[0], vfov[0]),
    ("swung 60 deg", rot_about(E, BLOB, -60), rot_about(look[0], BLOB, -60), vfov[0]),
]


def basis(cam, lk, fov):
    f = lk - cam
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    return f, r, np.cross(r, f), np.tan(np.radians(fov) / 2)


def dirs_for(cam, lk, fov):
    f, r, u, th = basis(cam, lk, fov)
    X, Y = np.meshgrid(((np.arange(W) + 0.5) / W * 2 - 1) * th * W / H,
                       (1 - (np.arange(H) + 0.5) / H * 2) * th)  # fmt: skip
    d = f + X[..., None] * r + Y[..., None] * u
    return (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3)


def march(lay, cam, d):
    ds = lay.width / 12
    light, T = np.zeros((len(d), 3)), np.ones(len(d))
    t_max = np.linalg.norm(cam - lay.eye) + NL.rho_max(lay)
    for t in np.arange(0.0, t_max, ds):
        f = NL.sample_many(lay, cam + (t + ds / 2) * d)
        a = f[:, 3] * ds
        fac = np.where(a > 1e-12, -np.expm1(-a) / np.maximum(a, 1e-300), 1.0)
        light += (T * ds * fac)[:, None] * f[:, :3]
        T *= np.exp(-a)
    return light


fin = NL.finish_constants(bc, 1.0, bc.clarity if bc.clarity > 0 else 1.0)
rows = []
for spec in sys.argv[2:]:
    lab, js = spec.split("|", 1)
    lc = dataclasses.replace(NL.LayersConfig(eye=tuple(E), blob=tuple(BLOB)),
                             **json.loads(js))  # fmt: skip
    lay = NL.bake(bc, lc)
    row = []
    for name, c, lk, fov in cams:
        light = march(lay, c, dirs_for(c, lk, fov))
        y = clear_look(light / fin.k1, fin.clarity) / fin.k2 * 0.6
        y = y / (1 + y)
        im = Image.fromarray((np.clip(y, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
                             .reshape(H, W, 3))  # fmt: skip
        f, r, u, th = basis(c, lk, fov)
        b = BLOB - c
        z = b @ f
        px = ((b @ r) / z / (th * W / H) + 1) / 2 * W
        py = (1 - (b @ u) / z / th) / 2 * H
        dr = ImageDraw.Draw(im)
        dr.ellipse([px - 2, py - 2, px + 2, py + 2], fill=(255, 255, 255))
        dr.text((6, 4), f"{lab} | {name}", fill=(255, 255, 0))
        row.append(np.asarray(im))
        print("  ", lab, name, flush=True)
    rows.append(np.concatenate(row, 1))
Image.fromarray(np.concatenate(rows, 0)).save(sys.argv[1])
print("wrote", sys.argv[1])
