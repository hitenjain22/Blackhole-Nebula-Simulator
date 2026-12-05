"""The painted backdrop nebula (render/backdrop.py; Hiten 2026-11-27)."""

import numpy as np
import pytest

from nebula.render import backdrop as B
from nebula.render.starfield import (
    StarFieldConfig,
    build_cube_map,
    texel_directions,
    texel_solid_angles,
)
from tests.helpers import check


def _near_centre(cfg, n, seed=1):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    v[:, 2] = np.abs(v[:, 2]) + 0.8  # within ~60 deg of the centre
    v /= np.linalg.norm(v, axis=1)[:, None]
    return v @ B._frame(cfg)


def test_fast_matches_reference():
    """Rule 2: the Numba march equals the NumPy reference (same arithmetic, so to rounding)."""
    wake = B.BackdropConfig(centre_az_deg=15.0, centre_elev_deg=-8.0, size_deg=30.0, aspect=0.5,
                            angle_deg=10.0, trail_from=(38.0, -13.0), trail_to=(85.0, -24.0),
                            trail_width_deg=3.5, knot=2.0, knot_width_deg=5.0,
                            knot_at=(50.0, -15.0))  # fmt: skip
    import dataclasses

    edge = dataclasses.replace(wake, edge_lobe=8.0, edge_width_deg=5.0, edge_rag_deg=1.5)
    for cfg in (B.BackdropConfig(), B.BackdropConfig(teal=0.4, dust=2.0, saturation=1.0, seed=3),
                wake, edge):  # fmt: skip
        d = _near_centre(cfg, 300)
        if cfg.trail_from is not None:  # and directions round the wake's path
            rng = np.random.default_rng(2)
            a, b = B._sky(*cfg.trail_from), B._sky(*cfg.trail_to)
            t = rng.uniform(-0.3, 1.3, 300)[:, None]
            w = a * (1 - t) + b * t + rng.normal(scale=0.06, size=(300, 3))
            d = np.concatenate([d, w / np.linalg.norm(w, axis=1)[:, None]])
        ref, fast = B.radiance_reference(d, cfg), B.radiance_fast(d, cfg)
        check(f"backdrop fast vs reference (rel max), seed {cfg.seed}", 0.0,
              float(np.abs(fast - ref).max() / np.abs(ref).max()), atol=1e-12)  # fmt: skip
    cfg = B.BackdropConfig()
    near = _near_centre(cfg, 300)
    far = -near  # >= ~128 deg from the centre: the envelope there is <= exp(-2.84^2 / 2) ~ 2%
    ratio = np.abs(B.radiance_fast(far, cfg)).max() / np.abs(B.radiance_fast(near, cfg)).max()
    check("backdrop far side / centre (max), below 0.05", True, bool(ratio < 0.05))


def test_line_colours():
    pink, teal = B.line_colours()
    check("pink: luminance 1", 1.0, float(pink @ B.LUMA), rtol=1e-12)
    check("teal: luminance 1", 1.0, float(teal @ B.LUMA), rtol=1e-12)
    check("colours in gamut (min channel >= 0)", True, bool(min(pink.min(), teal.min()) >= 0))
    check("pink is red over green, teal green over red", True,
          bool(pink[0] > pink[1] and teal[1] > teal[0]))  # fmt: skip


def test_bake_normalized_and_repeatable(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "CACHE", tmp_path)
    monkeypatch.setattr(B, "BAKE_FACE", 24)
    cfg = B.BackdropConfig()
    a = B.baked_faces(cfg, 24, texel_directions, texel_solid_angles)
    lum = (a @ B.LUMA).ravel()
    w = np.tile(texel_solid_angles(24).ravel(), 6)
    order = np.argsort(lum)
    cum = np.cumsum(w[order]) / w.sum()
    check("bake: 99.5th percentile luminance", 1.0,
          float(lum[order][np.searchsorted(cum, 0.995)]), rtol=1e-12)  # fmt: skip
    for f in tmp_path.iterdir():
        f.unlink()
    b = B.baked_faces(cfg, 24, texel_directions, texel_solid_angles)
    check("bake: two bakes identical", 0.0, float(np.abs(a - b).max()), atol=0.0)
    up = B.baked_faces(cfg, 48, texel_directions, texel_solid_angles)
    check("bake: upsampled to the sky's face size", (6, 48, 48, 3), up.shape)


def test_sky_level_is_linear(tmp_path, monkeypatch):
    """The sky gains exactly level x the baked faces (level = brightness x band level)."""
    monkeypatch.setattr(B, "CACHE", tmp_path)
    monkeypatch.setattr(B, "BAKE_FACE", 16)
    base = dict(n_stars=500, face_size=16, cube_stars=False)
    sky0 = build_cube_map(StarFieldConfig(**base))
    s1 = build_cube_map(StarFieldConfig(**base, backdrop=B.BackdropConfig()))
    s2 = build_cube_map(StarFieldConfig(**base, backdrop=B.BackdropConfig(),
                                        backdrop_brightness=2.0))  # fmt: skip
    f0, f1, f2 = (s.faces.astype(float) * s.scale for s in (sky0, s1, s2))
    check(
        "backdrop x2 adds twice the light (rel)",
        0.0,
        float(np.abs((f2 - f0) - 2 * (f1 - f0)).max() / np.abs(f1 - f0).max()),
        atol=2e-3,
    )  # fmt: skip (float32 storage of the cube)
    check("no backdrop: sky unchanged by default", None, StarFieldConfig().backdrop)


def test_shot_settings_checked(tmp_path):
    import re

    from nebula.render.director import Shot, ShotError
    from nebula.render.shot_render import backdrop_config

    src = open("configs/shots/full_story_loop.toml").read()
    src = re.sub(r"(?m)^backdrop.* = .*\n", "", src)  # the shot may set a backdrop already
    for bad, msg in (('backdrop = "fog"', "backdrop must"), ("backdrop_saturation = 2.0", "0-1"),
                     ("backdrop_centre = [0.0, 120.0]", "elevation"),
                     ("backdrop_size = 0.0", "positive"),
                     ("backdrop_clarity = 1.5", "backdrop_clarity")):  # fmt: skip
        f = tmp_path / "s.toml"
        f.write_text(src.replace("[stars]\n", f"[stars]\n{bad}\n", 1))
        with pytest.raises(ShotError, match=msg):
            Shot.load(f)
    f.write_text(src.replace("[stars]\n", '[stars]\nbackdrop = "nebula"\n', 1))
    from nebula.render.director import STAR_SETTINGS

    s = Shot.load(f)
    cfg = backdrop_config({**STAR_SETTINGS, **s.stars})
    check("[stars] backdrop = nebula gives a BackdropConfig", True, cfg is not None)
    check("default: no backdrop", None, backdrop_config(dict(STAR_SETTINGS)))


def test_wake_lights_its_path():
    """The wake is lit along its path (s = 0.3) and dark beyond its end, off the body."""
    cfg = B.BackdropConfig(centre_az_deg=15.0, centre_elev_deg=-8.0, size_deg=20.0,
                           trail_from=(38.0, -13.0), trail_to=(85.0, -24.0))  # fmt: skip
    plain = B.BackdropConfig(centre_az_deg=15.0, centre_elev_deg=-8.0, size_deg=20.0)
    a, b = B._sky(38.0, -13.0), B._sky(85.0, -24.0)
    n = np.cross(a, b)
    n /= np.linalg.norm(n)
    arc = np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)

    def along(s):  # the point a fraction s along the great circle
        return a * np.cos(s * arc) + np.cross(n, a) * np.sin(s * arc)

    on = np.array([along(0.3)])
    beyond = np.array([along(1.4)])
    lum = lambda c, d: float(B.radiance_fast(d, c)[0] @ B.LUMA)  # noqa: E731
    check(
        "wake: lit on its path (vs no wake)", True, lum(cfg, on) > 10 * max(lum(plain, on), 1e-30)
    )
    check("wake: dark beyond its end", 0.0, lum(cfg, beyond), atol=1e-12)


def test_knot_glows_where_the_wake_starts():
    """The knot lights the wake's start (trail_from) far more than without it, in a whiter
    colour (knot_white), and does nothing with knot = 0 (the default)."""
    kw = dict(centre_az_deg=15.0, centre_elev_deg=-8.0, size_deg=20.0, trail_from=(38.0, -13.0),
              trail_to=(85.0, -24.0))  # fmt: skip
    plain, knot = B.BackdropConfig(**kw), B.BackdropConfig(**kw, knot=2.0, knot_white=0.8)
    d = np.array([B._sky(38.0, -13.0)])
    a, b = B.radiance_fast(d, plain)[0], B.radiance_fast(d, knot)[0]
    check("knot: lit at the wake's start (x3 vs none)", True, bool(b @ B.LUMA > 3 * (a @ B.LUMA)))
    sat = lambda c: float((c.max() - c.min()) / c.max())  # noqa: E731
    check("knot: whiter than the cloud there", True, sat(b) < sat(a) if a.max() > 0 else True)
    far = np.array([B._sky(-150.0, 40.0)])
    check("knot: nothing far away", 0.0, float(np.abs(B.radiance_fast(far, knot)).max()),
          atol=0.0)  # fmt: skip


def test_knot_sits_at_knot_at():
    """With knot_at set, the knot glows there (the blob's start), not at the wake's start."""
    kw = dict(centre_az_deg=15.0, centre_elev_deg=-8.0, size_deg=20.0, trail_from=(38.0, -13.0),
              trail_to=(85.0, -24.0), knot=2.0, knot_width_deg=2.0)  # fmt: skip
    moved = B.BackdropConfig(**kw, knot_at=(50.0, -15.6))
    here, there = np.array([B._sky(50.0, -15.6)]), np.array([B._sky(38.0, -13.0)])
    lum = lambda c, d: float(B.radiance_fast(d, c)[0] @ B.LUMA)  # noqa: E731
    plain = B.BackdropConfig(**{**kw, "knot": 0.0})
    check("knot_at: lit there (x3 vs no knot)", True, lum(moved, here) > 3 * lum(plain, here))
    check("knot_at: not at the wake's start (within 10% of no knot)", True,
          lum(moved, there) < 1.1 * lum(plain, there) + 1e-30)  # fmt: skip


def test_clear_look():
    """clarity 0 changes nothing; > 0 keeps hue order, raises colour strength, darkens dim
    fill relative to bright wisps (crisper), and the bake stays normalized."""
    rgb = np.array([[0.9, 0.5, 0.7], [0.09, 0.05, 0.07], [0.3, 0.3, 0.3]])
    check("clear_look 0: unchanged", 0.0, float(np.abs(B.clear_look(rgb, 0.0) - rgb).max()),
          atol=0.0)  # fmt: skip
    out = B.clear_look(rgb, 0.8)
    sat = lambda c: (c.max(-1) - c.min(-1)) / c.max(-1)  # noqa: E731
    check("clear_look: colour stronger (pink texel)", True, bool(sat(out[0]) > sat(rgb[0])))
    check("clear_look: channel order kept", True,
          bool(np.all(np.argsort(out[:2], -1) == np.argsort(rgb[:2], -1))))  # fmt: skip
    y = lambda c: float(c @ B.LUMA)  # noqa: E731
    check("clear_look: dim / bright ratio lower (crisper)", True,
          bool(y(out[1]) / y(out[0]) < y(rgb[1]) / y(rgb[0])))  # fmt: skip
    check("clear_look: grey loses most of its light", True, bool(y(out[2]) < 0.5 * y(rgb[2])))


def test_bake_with_clarity_normalized(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "CACHE", tmp_path)
    monkeypatch.setattr(B, "BAKE_FACE", 24)
    a = B.baked_faces(B.BackdropConfig(clarity=0.7), 24, texel_directions, texel_solid_angles)
    lum = (a @ B.LUMA).ravel()
    w = np.tile(texel_solid_angles(24).ravel(), 6)
    order = np.argsort(lum)
    cum = np.cumsum(w[order]) / w.sum()
    check("bake with clarity: 99.5th percentile luminance", 1.0,
          float(lum[order][np.searchsorted(cum, 0.995)]), rtol=1e-12)  # fmt: skip


def test_edge_ends_the_cloud_at_the_ball():
    """edge_lobe (Hiten 2026-12-04: the ball comes from the cloud's left-most edge): no cloud
    past the ball along its line, cloud just inside it, and the edge recedes beside it (the ball
    is the tip of a lobe). No knot, so only the cloud's own gas lights."""
    kw = dict(centre_az_deg=15.0, centre_elev_deg=-8.0, size_deg=40.0, aspect=0.8,
              knot_at=(49.6, -15.6))  # fmt: skip
    cut = B.BackdropConfig(**kw, edge_lobe=10.0, edge_width_deg=4.0, edge_soft_deg=1.0,
                           edge_margin_deg=1.0)  # fmt: skip
    plain = B.BackdropConfig(**kw)
    rot = B._frame(cut)
    bx, by = B._knot_xy(cut, rot)
    u = np.array([bx, by]) / np.hypot(bx, by)
    perp = np.array([-u[1], u[0]])

    def dirs(along_deg, across_deg, n=400):
        """n directions scattered within 0.5 deg of a point (along, across) from the ball."""
        rng = np.random.default_rng(int(along_deg * 10 + across_deg * 1000) % 2**31)
        xy = (np.array([bx, by]) + np.radians(along_deg) * u + np.radians(across_deg) * perp
              + np.radians(0.5) * rng.normal(size=(n, 2)))  # fmt: skip
        th = np.hypot(xy[:, 0], xy[:, 1])
        v = np.stack([xy[:, 0] * np.sin(th) / th, xy[:, 1] * np.sin(th) / th, np.cos(th)], 1)
        return v @ rot

    lum = lambda c, d: float((B.radiance_fast(d, c) @ B.LUMA).mean())  # noqa: E731
    past, inside, beside = dirs(4.0, 0.0), dirs(-4.0, 0.0), dirs(-4.0, 12.0)
    check("edge: nothing past the ball", 0.0, lum(cut, past), atol=0)
    check("edge: the cloud just inside the ball (as without the cut)", lum(plain, inside),
          lum(cut, inside), rtol=1e-9)  # fmt: skip
    check("edge: cut back beside the ball (lobe; < 5% of no cut)", True,
          lum(cut, beside) < 0.05 * lum(plain, beside))  # fmt: skip
