"""Quick CPU prototype views of the 3D nebula (straight rays through the field evaluated
directly: no bake, no gas, no gravity; the blob a white dot) from the opening camera, the camera
at 4 s and a 30-degree swing; rows = variants (VolumeConfig overrides as JSON).

    uv run python scripts/nebula_views.py OUT.png 'label|{"arm": 1, "arm_wobble": 0.5}' ...

~1-2 min per row at 400 x 225 (NUMBA_NUM_THREADS=3 nice -n 10).
"""

import dataclasses
import json
import sys

import numpy as np
from PIL import Image, ImageDraw

from nebula.render import nebula_volume as NV
from nebula.render.backdrop import LUMA, clear_look
from nebula.render.director import STAR_SETTINGS, Shot, _sample
from nebula.render.shot_render import backdrop_config

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[1])
s = Shot.load(ROOT + "/configs/shots/full_story_vol.toml")
bc = backdrop_config({**STAR_SETTINGS, **s.stars})
_, pos, look, vfov, _ = _sample(s, np.array([0.0, 4.0]), {})
E = pos[0]
W, H = 400, 225


def rot_about(p, c, deg):
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return c + R @ (p - c)


cams = [
    ("opening t=0", E, look[0], vfov[0]),
    ("camera at 4 s", pos[1], look[1], vfov[1]),
    ("swung 30 deg", rot_about(E, look[0], -30), look[0], vfov[0]),
]


def basis(cam, lk, fov):
    f = lk - cam
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return f, r, u, np.tan(np.radians(fov) / 2)


def dirs_for(cam, lk, fov):
    f, r, u, th = basis(cam, lk, fov)
    X, Y = np.meshgrid(
        ((np.arange(W) + 0.5) / W * 2 - 1) * th * W / H, (1 - (np.arange(H) + 0.5) / H * 2) * th
    )
    d = f + X[..., None] * r + Y[..., None] * u
    return (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3)


def march(cam, d, vc, gm, ds=30.0):
    light = np.zeros((len(d), 3))
    T = np.ones(len(d))
    for t in np.arange(0, 22000, ds):
        f = NV.field_fast(cam + (t + ds / 2) * d, bc, vc) / gm.length
        a = f[:, 3] * ds
        fac = np.where(a > 1e-12, -np.expm1(-a) / np.maximum(a, 1e-300), 1.0)
        light += (T * ds * fac)[:, None] * f[:, :3]
        T *= np.exp(-a)
    return light


rows = []
for spec in sys.argv[2:]:
    lab, js = spec.split("|", 1)
    vc = dataclasses.replace(
        NV.VolumeConfig(eye=tuple(E)),
        **{k: (tuple(v) if isinstance(v, list) else v) for k, v in json.loads(js).items()},
    )
    gm = NV.geometry(bc, vc)
    imgs = [march(c, dirs_for(c, lk, fov), vc, gm) for _, c, lk, fov in cams]
    k1 = np.percentile(imgs[0] @ LUMA, 99.5)
    k2 = np.percentile(clear_look(imgs[0] / k1, 1.3) @ LUMA, 99.5)
    row = []
    for (name, c, lk, fov), light in zip(cams, imgs, strict=True):
        y = clear_look(light / k1, 1.3) / k2 * 0.6
        y = y / (1 + y)
        im = Image.fromarray(
            (np.clip(y, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8).reshape(H, W, 3)
        )
        f, r, u, th = basis(c, lk, fov)
        b = gm.blob - c
        z = b @ f
        px = ((b @ r) / z / (th * W / H) + 1) / 2 * W
        py = (1 - (b @ u) / z / th) / 2 * H
        dr = ImageDraw.Draw(im)
        dr.ellipse([px - 2, py - 2, px + 2, py + 2], fill=(255, 255, 255))
        dr.text((6, 4), f"{lab} | {name}", fill=(255, 255, 0))
        row.append(np.asarray(im))
    rows.append(np.concatenate(row, 1))
    print("done", lab, flush=True)
Image.fromarray(np.concatenate(rows, 0)).save(sys.argv[1])
print("wrote", sys.argv[1])
