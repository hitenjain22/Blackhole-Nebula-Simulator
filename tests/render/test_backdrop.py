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
    for cfg in (B.BackdropConfig(), B.BackdropConfig(teal=0.4, dust=2.0, saturation=1.0, seed=3)):
        d = _near_centre(cfg, 300)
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
    check("backdrop x2 adds twice the light (rel)", 0.0,
          float(np.abs((f2 - f0) - 2 * (f1 - f0)).max() / np.abs(f1 - f0).max()),
          atol=2e-3)  # fmt: skip (float32 storage of the cube)
    check("no backdrop: sky unchanged by default", None, StarFieldConfig().backdrop)


def test_shot_settings_checked(tmp_path):
    from nebula.render.director import Shot, ShotError
    from nebula.render.shot_render import backdrop_config

    src = open("configs/shots/full_story_loop.toml").read()
    for bad, msg in (('backdrop = "fog"', "backdrop must"), ("backdrop_saturation = 2.0", "0-1"),
                     ("backdrop_centre = [0.0, 120.0]", "elevation"),
                     ("backdrop_size = 0.0", "positive")):  # fmt: skip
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
