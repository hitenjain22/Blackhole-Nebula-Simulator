"""The colour arc (Hiten 2026-11-24): [[nebula_keys]] change colour settings over the video,
and the display-step blue grade (render/tone.py blue_grade, gas_frames.compose_colour)."""

import dataclasses

import numpy as np
import pytest

from nebula.render.director import NEBULA_SETTINGS, Shot, ShotError, nebula_at
from nebula.render.gas_frames import blue_grade_target
from nebula.render.shot_render import line_look_knobs
from nebula.render.tone import blue_grade, luminance
from tests.helpers import check


def _shot(keys, nebula=None):
    s = Shot.load("configs/shots/full_story.toml")
    neb = {"recipe": 1, "agx": 1, "n_sat": 3e13, "t_fade": 3e4, "fade_power": 3.0,
           "drama": 0.2, "blue": 0.0} if nebula is None else nebula  # fmt: skip
    return dataclasses.replace(s, colour="true", opacity="thermal", nebula=neb, nebula_keys=keys)


def test_nebula_at_follows_the_keys():
    keys = [{"t": 10.0, "blue": 0.0, "drama": 0.2}, {"t": 60.0, "blue": 0.4},
            {"t": 100.0, "blue": 0.95, "drama": 0.0}]  # fmt: skip
    s = _shot(keys)
    s.validate()
    check("before the first key: its value", 0.0, nebula_at(s, 0.0)["blue"])
    check("at the keys", [0.0, 0.4, 0.95], [nebula_at(s, t)["blue"] for t in (10, 60, 100)],
          atol=1e-12)  # fmt: skip
    check("after the last key: its value", 0.95, nebula_at(s, 108.0)["blue"], atol=1e-12)
    b = [nebula_at(s, t)["blue"] for t in np.linspace(10, 100, 200)]
    check("monotone keys -> monotone values (no overshoot)", True, bool(np.all(np.diff(b) >= 0)))
    check("a setting keyed twice: between them", True, 0.0 < nebula_at(s, 50.0)["drama"] < 0.2)
    check("unkeyed settings keep [nebula]", 3e4, nebula_at(s, 50.0)["t_fade"])
    check("default-only settings", NEBULA_SETTINGS["gain"], nebula_at(s, 50.0)["gain"])


def test_nebula_keys_checked():
    for keys, msg in (([{"t": 5.0, "recipe": 0}], "can't change"),
                      ([{"t": 5.0, "blue": 1.5}], "blue"),
                      ([{"t": 5.0, "blue": 0.1}, {"t": 4.0, "blue": 0.2}], "increase"),
                      ([{"t": 5.0, "wobble": 1.0}], "unknown")):  # fmt: skip
        with pytest.raises(ShotError, match=msg):
            _shot(keys).validate()
    with pytest.raises(ShotError, match="needs a \\[nebula\\]"):
        dataclasses.replace(_shot([{"t": 1.0, "blue": 0.1}]), nebula=None).validate()


def test_line_look_knobs_leave_display_settings_out():
    knobs = line_look_knobs({**NEBULA_SETTINGS, "blue": 0.5, "agx": 1})
    check("display settings not in the line look", set(), {"blue", "agx", "saturation",
          "bloom", "punchy"} & set(knobs))  # fmt: skip
    check("switches as int", (int, int), (type(knobs["recipe"]), type(knobs["variety_octaves"])))


def test_blue_grade():
    rng = np.random.default_rng(4)
    rgb = rng.uniform(0.0, 3.0, (300, 3))
    tgt = blue_grade_target()
    check("target has luminance 1", 1.0, float(luminance(tgt)), atol=1e-12)
    check("target is blue-white (B > G > R)", True, bool(tgt[2] > tgt[1] > tgt[0]))
    g = blue_grade(rgb, 0.6, tgt)
    check("blue grade keeps each pixel's luminance", luminance(rgb), luminance(g), rtol=1e-12)
    check("amount 0 = unchanged", rgb, blue_grade(rgb, 0.0, tgt), atol=0.0)
    full = blue_grade(rgb, 1.0, tgt)
    check("amount 1 = the target colour everywhere", np.zeros(300),
          np.abs(full / luminance(full)[:, None] - tgt).max(1), atol=1e-12)  # fmt: skip


def test_compose_colour_blue_default_unchanged():
    from nebula.render.gas_frames import Exposure, compose_colour

    rng = np.random.default_rng(12)
    pic = np.zeros((20, 30, 8))
    pic[..., 0:3] = rng.uniform(0.0, 2.0, (20, 30, 3))
    exp = Exposure(0.8, 1.0)
    check("blue 0 = the picture as before", compose_colour(pic, exp, agx=1),
          compose_colour(pic, exp, agx=1, blue=0.0), atol=0)  # fmt: skip
    a = compose_colour(pic, exp, agx=1, blue=0.9).astype(float)
    check("blue 0.9 makes the gas bluer (mean B - R)", True,
          bool((a[..., 2] - a[..., 0]).mean() > 0))  # fmt: skip
