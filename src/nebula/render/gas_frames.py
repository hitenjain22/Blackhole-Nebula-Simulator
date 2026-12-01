"""Gas frames for display (phases/phase-08-gas-rendering.md 8.1, last stage): GPU picture ->
displayable sRGB.

Phase 8 colour is a placeholder (phase-08 intro: "a temperature colour map or grey"). The gas
is grey, so its brightness is tone mapped (frames.aces_curve) and shown through a fire colour
ramp (matplotlib "afmhot": black -> red -> orange -> yellow -> white). The stars behind it are
already dimmed by the gas on the GPU (T x star radiance) and are tone mapped as in Phase 2
(frames.tone_map), then added in linear light. Phase 9 replaces this with blackbody colour,
Doppler beaming and redshift, computed per sample on the GPU; this module then reduces to
frames.to_png_array.
"""

from dataclasses import dataclass
from functools import cache

import matplotlib
import numpy as np

from nebula.render.frames import LUMA, aces_curve, srgb_decode, srgb_encode, to_uint8, tone_map

_RAMP = matplotlib.colormaps["afmhot"]


@dataclass(frozen=True)
class Exposure:
    """gas: multiplies gas intensity [W m^-2 sr^-1] before the tone curve; stars: multiplies
    star radiance (cube-map flux units) before tone mapping (artistic, like a camera)."""

    gas: float
    stars: float = 1.0


def auto_gas_exposure(intensity: np.ndarray, percentile: float = 99.5, level: float = 2.0):
    """Exposure putting the given percentile of the (non-zero) gas brightness at ``level`` on
    the tone curve (aces(2) = 0.8: bright gas near white, the hottest few pixels saturate)."""
    lit = intensity[intensity > 0]
    return level / float(np.percentile(lit, percentile)) if lit.size else 1.0


def auto_star_exposure(star_rgb: np.ndarray, percentile: float = 99.98) -> float:
    """Phase 2's rule (scripts/validation_images.py, DECISIONS Step 2.4): this percentile of
    the star luminance maps to 0.5 before the tone curve."""
    y = np.asarray(star_rgb, np.float64) @ LUMA
    top = float(np.percentile(y, percentile))
    return 0.5 / top if top > 0 else 1.0


def gas_display_linear(intensity: np.ndarray, exposure: float) -> np.ndarray:
    """(H, W) gas intensity -> (H, W, 3) linear display RGB through the fire ramp."""
    level = aces_curve(np.asarray(intensity, np.float64) * exposure)
    return srgb_decode(_RAMP(level)[..., :3])  # the ramp's colours are sRGB-encoded


def compose(picture: np.ndarray, exposure: Exposure) -> np.ndarray:
    """GPU picture (H, W, 4) = (gas I, T x star RGB) -> uint8 sRGB (H, W, 3)."""
    gas = gas_display_linear(picture[..., 0], exposure.gas)
    stars = tone_map(picture[..., 1:4], exposure.stars)
    return to_uint8(srgb_encode(np.clip(gas + stars, 0.0, 1.0)))


BLUE_GRADE_K = 1e5  # the colour arc's end: gas this hot glows blue-white (blackbody colour)


@cache
def blue_grade_target() -> np.ndarray:
    """Linear sRGB of a BLUE_GRADE_K blackbody with luminance 1 (render.tone.blue_grade)."""
    from nebula.physics.colour import blackbody_xyz_si, xyz_to_linear_srgb
    from nebula.render import tone
    from nebula.render.colour_data import load_cmf

    lam, cmf = load_cmf()
    rgb = xyz_to_linear_srgb(blackbody_xyz_si(BLUE_GRADE_K, lam, cmf))
    return rgb / float(tone.luminance(rgb))


def compose_colour(picture: np.ndarray, exposure: Exposure, points=None,
                   point_exposure: float = 0.0, saturation: float = 1.0, agx: int = 0,
                   punchy: float = 0.0, bloom: float = 0.0, blue: float = 0.0,
                   neb_tint: float = 0.0, neb_tint_rgb=None) -> np.ndarray:  # fmt: skip
    """Phase 9 GPU picture (H, W, 8) = (X, Y, Z, bolometric, T x star RGB, 0) -> uint8 sRGB.
    ``points``: (H, W, 3) pinpoint-star radiance (render/point_stars.py), added to the cube's
    sky (then the Milky Way band only) before the stars' tone curve, at ``point_exposure``.

    Gas: CIE XYZ -> linear sRGB (physics.colour.xyz_to_linear_srgb), times the exposure, then
    the hue-preserving tone curve and gamut step of render.tone (true colour, phase-09 9.5).
    Stars: as in Phase 8 (frames.tone_map, already dimmed by the gas on the GPU), added in
    linear light; their brightness is an artistic multiplier (9.5).

    Round 7 (render/tone.py; labelled look, DECISIONS 2026-11-24): ``bloom`` > 0 adds the
    energy-conserving glow to the exposed gas light; ``agx`` 1 replaces the luminance curve and
    least desaturation with soft gamut compression + AgX (``punchy``: its Punchy look); ``blue``
    grades the gas toward hot blue-white (BLUE_GRADE_K blackbody) at the same luminance;
    ``neb_tint`` grades it toward ``neb_tint_rgb`` (the nebula's own colour, linear sRGB of
    luminance 1) the same way, before ``blue`` (DECISIONS 2026-11-30: the cloud looks like a
    part of the nebula until it heats)."""
    from nebula.physics.colour import xyz_to_linear_srgb
    from nebula.render import tone

    rgb = xyz_to_linear_srgb(picture[..., 0:3])
    if saturation != 1.0:
        y = picture[..., 1:2]
        rgb = y + saturation * (rgb - y)
    lin = rgb * exposure.gas
    if neb_tint > 0.0:
        if neb_tint_rgb is None:
            raise ValueError("neb_tint needs neb_tint_rgb")
        lin = tone.blue_grade(lin, neb_tint, neb_tint_rgb)
    if blue > 0.0:
        lin = tone.blue_grade(lin, blue, blue_grade_target())
    if bloom > 0.0:
        lin = tone.bloom(lin, bloom)
    if agx:
        gas = tone.display_agx(lin, punchy)
    else:
        gas = tone.to_gamut(tone.tone_map(lin))
    sky = picture[..., 4:7] * exposure.stars
    if points is not None:
        sky = sky + np.asarray(points) * point_exposure
    stars = tone_map(sky, 1.0)
    return to_uint8(srgb_encode(np.clip(gas + stars, 0.0, 1.0)))
