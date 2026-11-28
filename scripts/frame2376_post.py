"""Frame 2376 for posting (Hiten 2026-11-27): the black hole and gas as rendered (he liked the
ungraded one: "looks the least fake"), the background with the clarity grade (he liked the
top-left nebula arm in the medium version). A hand-drawn soft mask, as in photo editing:
graded above the upper gas stream (top-left cloud, top sky) and in the empty sky at the
bottom right. Curves in 960 x 540 coordinates, scaled to the picture.

    uv run python scripts/frame2376_post.py RAW.png GRADED.png OUT.png [sheet.png]
"""

import sys

import imageio.v3 as iio
import numpy as np

raw = iio.imread(sys.argv[1])[..., :3].astype(float)
graded = iio.imread(sys.argv[2])[..., :3].astype(float)
h, w = raw.shape[:2]
s = h / 540.0
x = np.arange(w) / s
y = np.arange(h)[:, None] / s
FEATHER = 40.0  # px at 960 wide


def ramp(d):
    t = np.clip(d / FEATHER + 0.5, 0.0, 1.0)
    return t * t * (3 - 2 * t)  # smoothstep


top = np.interp(x, [0, 150, 250, 320, 400, 960], [215, 190, 140, 80, 40, 30])
bottom = np.interp(x, [560, 650, 750, 960], [560, 430, 340, 290])
m = np.maximum(ramp(top[None, :] - y), ramp(y - bottom[None, :]))[..., None]
out = raw * (1 - m) + graded * m
iio.imwrite(sys.argv[3], np.round(out).astype(np.uint8))
if len(sys.argv) > 4:  # the mask edge drawn in yellow, for checking
    ov = out.copy()
    ov[np.abs(m[..., 0] - 0.5) < 0.02] = [255, 255, 0]
    iio.imwrite(sys.argv[4], np.round(ov).astype(np.uint8))
print(f"wrote {sys.argv[3]}")
