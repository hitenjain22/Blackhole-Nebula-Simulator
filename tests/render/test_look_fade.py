"""Look cheats of 2026-11-27 (march.look_fade; gas_march.wgsl haze_weight x near_weight):
the thin-gas haze cut and the fade of gas and surface disc near the camera. Rule 2: GPU vs
CPU with both on, on the real snapshot of test 13 and on the surface disc of
test_gpu_disc_surface; and the fades must really change the picture."""

import dataclasses

import numpy as np
import pytest

from nebula.physics.colour import chroma_lut
from nebula.render.bent_rays import render_reference_colour
from nebula.render.camera import Camera
from nebula.render.colour_data import load_cmf
from nebula.render.gpu_march import OUT_COLOUR, render_gas, upload_scene
from nebula.render.inner_disc import disc_surface
from nebula.render.march import RelativisticBlackbody, look_fade
from tests.helpers import check
from tests.render.test_gpu_colour import (
    REAL_CAM,
    REAL_KAPPA,
    REAL_RUN,
    REAL_SNAP,
    _away_from_shadow_edge,
    _compare,
)
from tests.render.test_gpu_disc_surface import FEED, _empty


@pytest.fixture(scope="module")
def lut():
    lam, cmf = load_cmf()
    return chroma_lut(1e3, 1e8, 4096, lam, cmf)


def test_look_fade_values():
    check("both off: weight 1", 1.0, look_fade(1e-12, 0.1))
    check("haze: at the cut, 1", 1.0, look_fade(2e-8, 1e3, haze_cut=2e-8))
    check("haze: at a tenth of the cut, 0", 0.0, look_fade(2e-9, 1e3, haze_cut=2e-8))
    check("haze: halfway (0.55 cut), 1/2", 0.5, look_fade(1.1e-8, 1e3, haze_cut=2e-8),
          rtol=1e-12)  # fmt: skip
    check("near: within 0.4 near_fade, 0", 0.0, look_fade(1.0, 8.0, near_fade=20.0))
    check("near: beyond near_fade, 1", 1.0, look_fade(1.0, 20.0, near_fade=20.0))
    check("near: at 0.7 near_fade, 1/2", 0.5, look_fade(1.0, 14.0, near_fade=20.0), rtol=1e-12)
    check("both: product", 0.25, look_fade(1.1e-8, 14.0, 2e-8, 20.0), rtol=1e-12)


def test_gas_fades_gpu_matches_cpu(lut):
    """Test 13's real snapshot (thermal opacity) with the haze cut at 3% of the densest gas
    and near_fade 120 round the camera at r 61, so both remove much of the light (its light
    comes from the dense torus: a cut at the median cell density or near_fade 40-60 removed
    under 1%, testing nothing): GPU vs CPU within 1e-3 (as test 13)."""
    if not (REAL_RUN / "snapshots" / f"snap_{REAL_SNAP:05d}.npz").exists():
        pytest.skip(f"run {REAL_RUN.name} not on this machine")
    from nebula.render.snapshot_scene import snapshot_textures

    textures, _ = snapshot_textures(REAL_RUN, REAL_SNAP)
    rho = np.concatenate([np.asarray(t.rho, float).ravel() for t in textures])
    cut = 0.03 * float(rho.max())
    base = RelativisticBlackbody(kappa=REAL_KAPPA, r_cam=float(np.linalg.norm(REAL_CAM.position)),
                                 log_t=lut[0], log_chroma=lut[1], opacity="thermal")  # fmt: skip
    model = dataclasses.replace(base, haze_cut=cut, near_fade=120.0,
                                cam_pos=tuple(REAL_CAM.position))  # fmt: skip
    gpu, timings = render_gas(REAL_CAM, upload_scene(textures, model), n_sub=1,
                              out_mode=OUT_COLOUR)  # fmt: skip
    plain, _ = render_gas(REAL_CAM, upload_scene(textures, base), n_sub=1, out_mode=OUT_COLOUR)
    pixels = [(i, j) for j in range(1, 64, 4) for i in range(2, 64, 4)]
    _compare("haze cut + near fade", REAL_CAM, textures, model, pixels, gpu)
    check("fades: GPU every pixel finite", True, bool(np.all(np.isfinite(gpu))))
    check("fades: slowest tile < 1 s", True, timings.max < 1.0)
    dim = float(gpu[..., 3].sum() / plain[..., 3].sum())
    print(f"    light kept with the fades: {dim:.3f}")
    check("fades really change the picture (light kept < 0.9)", True, dim < 0.9)


def test_disc_near_fade_gpu_matches_cpu(lut):
    """The surface disc seen nearly edge-on from r 58 (test_gpu_disc_surface), near_fade 60:
    the disc near the camera fades; GPU vs CPU within 1e-3 where lit (near_fade 60: at 30
    only 3% of the disc's light was near enough to fade)."""
    disc = disc_surface(FEED, r_in=6.0, r_ref=50.0, r_taper=(40.0, 55.0), stripes=0.3,
                        tau=0.8, t_stripes=0.1, fine_rings=0.3)  # fmt: skip
    pos = (58.0, 0.0, 6.0)
    cam = Camera(position=pos, vfov_deg=70.0, width=40, height=28)
    base = RelativisticBlackbody(kappa=1.0, r_cam=float(np.linalg.norm(pos)), log_t=lut[0],
                                 log_chroma=lut[1], opacity="thermal", disc=disc)  # fmt: skip
    model = dataclasses.replace(base, near_fade=60.0, cam_pos=pos)
    tex = [_empty()]
    gpu, _ = render_gas(cam, upload_scene(tex, model), n_sub=1, out_mode=OUT_COLOUR)
    plain, _ = render_gas(cam, upload_scene(tex, base), n_sub=1, out_mode=OUT_COLOUR)
    pixels = [(i, j) for j in range(1, 28, 2) for i in range(1, 40, 2)]
    rows = np.array([p[1] for p in pixels])
    cols = np.array([p[0] for p in pixels])
    cpu = render_reference_colour(cam, tex, model, pixels=pixels)
    g, c = gpu[rows, cols, :4].astype(float), cpu[rows, cols, :4]
    total = c[:, 3]
    sel = _away_from_shadow_edge(cam, cols, rows) & (total >= 1e-3 * total.max())
    check("disc near fade: lit pixels (>= 20)", True, sel.sum() >= 20)
    for k, ch in enumerate(("X", "Y", "Z", "bolometric")):
        rel = np.abs(g[sel, k] - c[sel, k]) / c[sel, k]
        check(f"disc near fade: {ch} GPU vs CPU ({sel.sum()} px)", np.zeros(sel.sum()), rel,
              atol=1e-3)  # fmt: skip
    dim = float(gpu[..., 3].sum() / plain[..., 3].sum())
    print(f"    disc light kept with the near fade: {dim:.3f}")
    check("disc near fade really changes the picture (light kept < 0.95)", True, dim < 0.95)


def test_fade_settings(tmp_path):
    from nebula.render.director import NEBULA_SETTINGS, Shot, ShotError
    from nebula.render.shot_render import line_look_knobs

    check("haze_cut off by default", 0.0, NEBULA_SETTINGS["haze_cut"])
    check("near_fade off by default", 0.0, NEBULA_SETTINGS["near_fade"])
    knobs = set(line_look_knobs(dict(NEBULA_SETTINGS)))
    check("fades are not line-look knobs", False, bool({"haze_cut", "near_fade"} & knobs))
    src = open("configs/shots/full_story_loop.toml").read()
    f = tmp_path / "s.toml"
    f.write_text(src.replace("[nebula]\n", "[nebula]\nhaze_cut = -1.0\n", 1))
    with pytest.raises(ShotError, match="haze_cut and near_fade"):
        Shot.load(f)


def test_frame_model_carries_the_fades(tmp_path):
    """Glue: ShotRenderer.model_at hands each frame's fade settings and camera position to the
    model (a first version read plan.pos, which does not exist: the unit tests above built
    the model directly and missed it; AI_LOG 2026-11-27)."""
    from pathlib import Path

    from nebula.render.director import Shot, Timeline, plan_frames
    from nebula.render.shot_render import ShotRenderer

    runs = Path(__file__).resolve().parents[2] / "runs"
    import re

    src = open("configs/shots/full_story_loop.toml").read()
    src = re.sub(r"(?m)^(haze_cut|near_fade) = .*\n", "", src)  # the shot may set them already
    f = tmp_path / "s.toml"
    f.write_text(src.replace("[nebula]\n", "[nebula]\nhaze_cut = 1e-8\nnear_fade = 25.0\n", 1))
    shot = Shot.load(f)
    try:
        tl = Timeline.from_sources(shot.sources, runs)
    except Exception as err:  # the story's runs are not on this machine
        pytest.skip(f"story runs missing: {err}")
    plan = plan_frames(shot, tl)
    r = ShotRenderer(shot, plan, tl, width=32, height=18, sky=object())
    i = 2400
    m = r.model_at(i)
    check("frame model: haze_cut from [nebula]", 1e-8, m.haze_cut, rtol=1e-12)
    check("frame model: near_fade from [nebula]", 25.0, m.near_fade, rtol=1e-12)
    check("frame model: camera position of the frame", plan.position[i], np.asarray(m.cam_pos),
          atol=0.0)  # fmt: skip
