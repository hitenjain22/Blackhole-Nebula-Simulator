"""Clarity grade on a finished still (render/clarity.py; Hiten 2026-11-27: frame 2376 for posting).

uv run python scripts/still_clarity.py IN.png OUT.png [strength=0.6] [contrast=0.3]
"""

import sys

import imageio.v3 as iio

from nebula.render.clarity import clarity

args = [a for a in sys.argv[1:] if "=" not in a]
opts = {k: float(v) for k, v in (a.split("=", 1) for a in sys.argv[1:] if "=" in a)}
img = iio.imread(args[0])[..., :3]
iio.imwrite(args[1], clarity(img, opts.get("strength", 0.6), opts.get("contrast", 0.3)))
print(f"wrote {args[1]}")
