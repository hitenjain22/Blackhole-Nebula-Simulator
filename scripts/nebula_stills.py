"""Full-frame stills of the 3D-nebula trial shot with overrides, side by side (columns = options,
rows = times), all with the same exposure: the approved render's per-frame exposure plus the
vol1 clip's probe correction (outputs/checks/clips/full_story_vol_vol1/exposure_stops.json), so
stills match the clips.

    uv run python scripts/nebula_stills.py OUT.png 0,3,5 'label|{"stars": {...}, "vol": {...}}' ...

"stars" overrides [stars] (backdrop_* = the nebula recipe), "vol" overrides [nebula_volume],
"hii" overrides [nebula_hii] (Nebula v2).
Shot: SHOT env var or configs/shots/full_story_vol.toml. Run heavy jobs with
NUMBA_NUM_THREADS=3 nice -n 5 (a 4-thread Numba job froze the Mac's display once, AI_LOG).
"""

import dataclasses
import json
import os
import sys
import time
from pathlib import Path

import imageio.v2 as iio
import numpy as np
from PIL import Image, ImageDraw

import nebula.render.shot_render as SR
from nebula.render.director import Shot, Timeline, plan_frames

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "outputs/renders/final_story_v1_final1080p_20261120-031806"
e = json.loads((FINAL / "exposures.json").read_text())["full_story"]
times = [float(t) for t in sys.argv[2].split(",")]
cols = []
for spec in sys.argv[3:]:
    label, js = spec.split("|", 1)
    ov = json.loads(js)
    shot = Shot.load(ROOT / os.environ.get("SHOT", "configs/shots/full_story_vol.toml"))
    shot = dataclasses.replace(
        shot,
        stars={**shot.stars, **ov.get("stars", {})},
        nebula_volume={**shot.nebula_volume, **ov.get("vol", {})},
        nebula_hii={**(shot.nebula_hii or {}), **ov.get("hii", {})},
    )
    tl = Timeline.from_sources(shot.sources, ROOT / "runs")
    plan = plan_frames(shot, tl)
    r = SR.ShotRenderer(shot, plan, tl, width=640, height=360, n_sub=1)
    ea = np.asarray(e[2], float)
    ea = np.concatenate([ea, np.full(max(0, len(plan.video_t) - len(ea)), ea[-1])])
    # the vol1 clip's probe correction (shot_clip.py), so stills match the clip's exposure
    stops = json.loads(
        (ROOT / "outputs/checks/clips/full_story_vol_vol1/exposure_stops.json").read_text()
    )
    pt = np.arange(0.0, 14.5, 1.0)[: len(stops)]
    ea = ea + np.interp(np.arange(len(ea)) / shot.fps, pt, stops)
    r.base, r.adapt = SR.Exposure(*e[:2]), ea
    col = []
    for t in times:
        i = int(round(t * shot.fps))
        t0 = time.time()
        img = r.frame(i)
        print(label, "t", t, round(time.time() - t0, 1), "s", flush=True)
        im = Image.fromarray(img)
        ImageDraw.Draw(im).text((6, 4), f"{label}  t={t:g}s", fill=(255, 255, 0))
        col.append(np.asarray(im))
        iio.imwrite(ROOT / f"outputs/checks/looks/volopt_{label.split()[0]}_t{t:g}.png", img)
    cols.append(np.concatenate(col, 0))
    del r
iio.imwrite(sys.argv[1], np.concatenate(cols, 1))
print("wrote", sys.argv[1])
