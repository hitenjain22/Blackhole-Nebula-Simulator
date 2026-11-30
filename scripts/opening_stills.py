"""Full-frame stills of the opening for look checks, side by side (Hiten: full frames, not
crops), runnable without the approved final render's exposure file (e.g. on a cloud machine
with only a stand-in run, scripts/synthetic_opening_run.py).

    uv run python scripts/opening_stills.py SHOT TIMES WIDTH TAG "name:toml" ... \
        [--source=RUN] [--swing=DEG,DEG,...]

TIMES: video seconds, comma-separated. Each version is a TOML snippet merged onto the shot
([nebula], [stars], [nebula3d], [[nebula_keys]], [[exposure]]; tables are merged key by key);
"now:" (empty) is the shot as it is. --source=RUN: draw every frame from runs/RUN (the shot's
own [[sources]] replaced; its days must cover the frames). --swing: extra rows with the camera
swung by these azimuth angles (degrees) about its look-at point, for parallax checks.

Exposure, the same rule for every version so the comparison is fair: the shot's automatic
exposure (strength from [auto_exposure]) applied to each frame's own probe, relative to a base
set by the first version's first frame (gas: auto_gas_exposure at the shot's percentile and
level; stars: auto_star_exposure), plus the shot's [[exposure]] stops.

Writes outputs/checks/looks/<tag>_sheet.png (rows = times x swings, columns = versions,
labelled) and each picture as <tag>_<row>_<version>.png.
"""

from __future__ import annotations

import dataclasses
import gc
import sys
import time
import tomllib
from pathlib import Path

import imageio.v2 as iio
import numpy as np
from PIL import Image, ImageDraw

import nebula.render.shot_render as SR
from nebula.render.director import CODE_DAY, Shot, Timeline, plan_frames
from nebula.render.gas_frames import auto_gas_exposure, auto_star_exposure

ROOT = Path(__file__).resolve().parents[1]
MERGE = ("nebula", "stars", "nebula3d", "tear", "gas", "disc")
LISTS = ("nebula_keys", "exposure")


def parse(argv):
    flags = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in argv if a.startswith("--")}
    rest = [a for a in argv if not a.startswith("--")]
    times = [float(v) for v in rest[1].split(",")]
    versions = [(v.split(":", 1)[0], tomllib.loads(v.split(":", 1)[1].replace("\\n", "\n")))
                for v in rest[4:]]  # fmt: skip
    swings = [0.0] + [float(v) for v in flags.get("--swing", "").split(",") if v]
    return Path(rest[0]), times, int(rest[2]), rest[3], versions, flags.get("--source"), swings


def version_shot(base: Shot, v: dict, source: str | None) -> Shot:
    changes = {}
    for k in MERGE:
        if k in v:
            changes[k] = {**(getattr(base, k) or {}), **v[k]}
    for k in LISTS:
        if k in v:
            changes[k] = v[k]
    if source:  # the stand-in run: cut the shot where its days end
        changes["sources"] = [{"run": source}]
        last = float(np.load(sorted((ROOT / "runs" / source / "snapshots").glob("snap_*.npz"))
                             [-1])["t"]) / CODE_DAY  # fmt: skip
        keys = [k for k in base.time if float(k["day"]) <= last + 1e-9]
        end = float(keys[-1]["t"])
        changes["time"] = keys
        changes["camera"] = [k for k in base.camera if float(k["t"]) <= end] or base.camera[:1]
        changes["duration"] = end
        for k in LISTS:  # keyed lists end with the cut (the first key always kept)
            ks = changes.get(k, getattr(base, k)) or []
            changes[k] = [q for j, q in enumerate(ks) if j == 0 or float(q["t"]) <= end] or None
        changes["camera_roll"] = changes["camera_speed"] = None  # windows past the cut
        changes["fade_out"] = 0.0
    shot = dataclasses.replace(base, **changes)
    shot.validate()
    return shot


def swung(plan, deg: float):
    """The plan with every camera position turned by deg about the vertical through its
    look-at point (the parallax check: the far painted sky stays, near gas slides)."""
    if deg == 0.0:
        return plan
    a = np.radians(deg)
    rot = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    pos = plan.look_at + (plan.position - plan.look_at) @ rot.T
    return dataclasses.replace(plan, position=pos)


def label(img: np.ndarray, text: str) -> np.ndarray:
    im = Image.fromarray(img)
    ImageDraw.Draw(im).text((6, 4), text, fill=(255, 255, 255))
    return np.asarray(im)


def main() -> None:
    shot_path, times, width, tag, versions, source, swings = parse(sys.argv[1:])
    height = width * 9 // 16
    base = Shot.load(shot_path)
    out = ROOT / "outputs/checks/looks"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    ref = None  # (gas, stars) base exposure: first version, first frame, no swing
    for sw in swings:
        for t in times:
            row = []
            for name, v in versions:
                shot = version_shot(base, v, source)
                tl = Timeline.from_sources(shot.sources, ROOT / "runs")
                plan = swung(plan_frames(shot, tl), sw)
                i = min(int(round(t * shot.fps)), len(plan.video_t) - 1)
                r = SR.ShotRenderer(shot, plan, tl, width=width, height=height, n_sub=1)
                t0 = time.perf_counter()
                probe = r.picture(i)
                gas = auto_gas_exposure(r._gas_level(probe), SR.GAS_PERCENTILE, SR.GAS_LEVEL)
                if ref is None:
                    ref = (gas, auto_star_exposure(r._stars(probe)))
                strength = float((shot.auto_exposure or {}).get("strength", 0.9))
                r.base = SR.Exposure(*ref)
                r.adapt = np.full(len(plan.video_t), strength * np.log2(gas / ref[0]))
                img = r.frame(i)
                txt = f"{name}  t={t:g}s  swing {sw:+g}deg"
                iio.imwrite(out / f"{tag}_t{t:g}_s{sw:+g}_{name}.png", img)
                row.append(label(img, txt))
                print(f"{txt}: {time.perf_counter() - t0:.0f} s", flush=True)
                del r, probe
                gc.collect()  # one renderer's GPU textures at a time (8 GB machines)
            rows.append(np.concatenate(row, axis=1))
    sheet = np.concatenate(rows, axis=0)
    iio.imwrite(out / f"{tag}_sheet.png", sheet)
    print(f"wrote outputs/checks/looks/{tag}_sheet.png")


if __name__ == "__main__":
    main()
