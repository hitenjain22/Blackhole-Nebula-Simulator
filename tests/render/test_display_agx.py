"""Round 7 display step (docs/nebula-plan/08-colour-fixes.md Fix 2 and 3): AgX, soft gamut
compression, the Punchy knob and bloom (render/tone.py). Expected values: expected-values §13
(reference/scripts/26_display_agx.py)."""

import numpy as np

from nebula.physics.colour import xyz_to_linear_srgb
from nebula.render.colour_data import load_cmf
from nebula.render.tone import (
    GAMUT_LIMITS,
    _compress_distance,
    agx,
    agx_linear,
    bloom,
    display_agx,
    luminance,
    soft_gamut_compress,
)
from tests.helpers import check

PALETTE_NM = (656.28, 486.13, 434.05, 500.68, 495.89, 658.35, 654.80, 671.65, 673.08, 587.56)


def _line_rgb(nm):
    lam, cmf = load_cmf()
    return xyz_to_linear_srgb(np.array([np.interp(nm, lam, cmf[:, k]) for k in range(3)]))


def _sat(rgb):
    rgb = np.asarray(rgb, float)
    return 1.0 - rgb.min(-1) / rgb.max(-1)


def test_agx_matches_the_reference_values():
    cases = {
        (0.01,) * 3: (0.0059951523,) * 3,
        (0.18,) * 3: (0.2145190916,) * 3,
        (1.0,) * 3: (0.590159251,) * 3,
        (16.0,) * 3: (0.9951080084,) * 3,
        (0.3, 0.05, 0.12): (0.326860924, 0.0889578524, 0.1543637585),
        (3.0, 0.5, 1.2): (0.8865437769, 0.5228178697, 0.6402647621),
        (30.0, 5.0, 12.0): (1.0406652198, 0.934078954, 0.9737578385),
    }
    for x, want in cases.items():
        check(f"AgX {x} (expected-values §13)", want, agx_linear(np.array(x)), atol=1e-9)
    check("AgX black stays black", [0.0, 0.0, 0.0], agx_linear(np.zeros(3)), atol=1e-15)


def test_agx_grey_neutral_and_monotonic():
    g = np.logspace(-4, 4, 200)
    out = agx(np.repeat(g[:, None], 3, axis=1))
    check("AgX greys stay neutral (max channel spread)", 0.0, float(np.ptp(out, axis=1).max()),
          atol=1e-12)  # fmt: skip
    expo = 2.0 ** np.linspace(-12, 8, 400)
    for c in ([0.3, 0.05, 0.12], [0.05, 0.3, 0.32], [1.0, 0.8, 0.6], [0.2, 0.1, 1.0]):
        y = luminance(display_agx(expo[:, None] * np.array(c)))
        check(f"brighter input never darker output {c}", True, bool(np.all(np.diff(y) >= -1e-12)))
    out = display_agx(np.array([[50.0, -3.0, 20.0], [1e5, 1e4, 3e4]]))
    check("display output inside [0, 1]", True, bool(out.min() >= 0.0 and out.max() <= 1.0))


def test_path_to_white():
    """A saturated colour turns whiter as it gets brighter (the neon fix)."""
    pink = np.array([0.3, 0.05, 0.12])
    dim, bright = display_agx(0.1 * pink), display_agx(100.0 * pink)
    check(f"saturation bright {_sat(bright):.3f} < dim {_sat(dim):.3f}", True,
          bool(_sat(bright) < 0.5 * _sat(dim)))  # fmt: skip


def test_soft_gamut_compression():
    rng = np.random.default_rng(7)
    inner = rng.uniform(0.25, 1.0, (500, 3))  # every distance < 0.75 < threshold 0.8
    check("colours well inside the gamut are untouched", inner, soft_gamut_compress(inner),
          atol=0.0)  # fmt: skip
    check("curve: d 0.9 with the R limit (§13)", 0.876099645,
          float(_compress_distance(0.9, 0.8, GAMUT_LIMITS[0], 1.2)), atol=1e-9)  # fmt: skip
    check("curve: d 1.0 with the R limit (§13)", 0.917610858,
          float(_compress_distance(1.0, 0.8, GAMUT_LIMITS[0], 1.2)), atol=1e-9)  # fmt: skip
    for k, lim in enumerate(GAMUT_LIMITS):
        check(f"curve: the limit of channel {k} maps to the edge", 1.0,
              float(_compress_distance(lim, 0.8, lim, 1.2)), atol=1e-12)  # fmt: skip
    worst = np.zeros(3)
    for nm in PALETTE_NM:
        c = soft_gamut_compress(_line_rgb(nm))
        worst = np.maximum(worst, (c.max() - c) / c.max())
    check("every palette line lands on or inside the sRGB edge; the worst on it", [1.0] * 3,
          worst, atol=1e-6)  # fmt: skip


def test_punchy():
    c = np.array([0.4, 0.15, 0.25])
    check("punchy 0 = no look", agx_linear(c), agx_linear(c, punchy=0.0), atol=0.0)
    check("punchy 1 is more saturated", True, bool(_sat(agx(c, 1.0)) > _sat(agx(c, 0.0))))


def test_bloom():
    rng = np.random.default_rng(3)
    img = rng.uniform(0.0, 1.0, (90, 160, 3)) ** 8
    out = bloom(img, 0.04)
    check("bloom keeps the total light (per channel)", img.sum((0, 1)), out.sum((0, 1)),
          rtol=1e-12)  # fmt: skip
    check("bloom is proportional (no threshold)", 2.0 * out, bloom(2.0 * img, 0.04), rtol=1e-12)
    check("strength 0 = unchanged", img, bloom(img, 0.0), atol=0.0)
    for amp in (1e-3, 1e3):
        pt = np.zeros((90, 160, 3))
        pt[45, 80] = amp
        b = bloom(pt, 0.04)
        check(f"a point of {amp:g} spreads 4% of its light into its surroundings", 0.04,
              float(1.0 - b[45, 80, 0] / amp), atol=0.004)  # fmt: skip
        check(f"point {amp:g}: glow reaches 20 px away", True, bool(b[45, 100, 0] > 0.0))


def test_compose_colour_default_unchanged_and_agx_option():
    """agx 0, bloom 0 (the defaults) give the Phase 9 picture exactly; agx 1 gives a valid
    picture whose brightest saturated pixels are whiter."""
    from nebula.physics.colour import srgb_encode
    from nebula.render.frames import to_uint8
    from nebula.render.frames import tone_map as star_tone
    from nebula.render.gas_frames import Exposure, compose_colour
    from nebula.render.tone import to_gamut, tone_map

    rng = np.random.default_rng(11)
    pic = np.zeros((36, 64, 8))
    pic[..., 0:3] = rng.uniform(0.0, 3.0, (36, 64, 3)) ** 3
    pic[..., 4:7] = rng.uniform(0.0, 0.2, (36, 64, 3))
    exp = Exposure(0.7, 1.0)
    old = to_uint8(srgb_encode(np.clip(
        to_gamut(tone_map(xyz_to_linear_srgb(pic[..., 0:3]) * 0.7)) + star_tone(pic[..., 4:7], 1.0),
        0.0, 1.0)))  # fmt: skip
    check("compose_colour defaults = the Phase 9 picture", old, compose_colour(pic, exp), atol=0)
    new = compose_colour(pic, exp, agx=1, punchy=0.5, bloom=0.04)
    check("AgX picture: uint8, same shape", (old.shape, np.uint8), (new.shape, new.dtype))


def test_nebula_display_settings_checked(tmp_path):
    import dataclasses

    import pytest

    from nebula.render.director import Shot, ShotError

    s = Shot.load("configs/shots/full_story.toml")
    base = {"gain": 1.0}
    ok = dataclasses.replace(s, colour="true", opacity="thermal",
                             nebula={**base, "agx": 1, "punchy": 0.3, "bloom": 0.04})  # fmt: skip
    ok.validate()
    for bad in ({"agx": 2}, {"punchy": 0.5}, {"agx": 1, "punchy": 1.5}, {"bloom": 0.9}):
        with pytest.raises(ShotError):
            dataclasses.replace(ok, nebula={**base, **bad}).validate()


def test_nebula_recipe_settings_checked():
    import dataclasses

    import pytest

    from nebula.render.director import Shot, ShotError

    s = dataclasses.replace(Shot.load("configs/shots/full_story.toml"), colour="true",
                            opacity="thermal")  # fmt: skip
    good = {"recipe": 1, "n_sat": 3e13, "scatter": 0.2, "dust": 0.5, "albedo": 0.5, "drama": 0.1}
    dataclasses.replace(s, nebula=good).validate()
    for bad in ({"recipe": 2}, {"o3_base": 2.5, "o3_teal": 2.0}, {"teal_share": 1.0},
                {"n2_lo": 0.6}, {"albedo": 1.5}, {"drama": -0.1}, {"n_sat": 0.0}):  # fmt: skip
        with pytest.raises(ShotError):
            dataclasses.replace(s, nebula={**good, **bad}).validate()
