"""The galaxy band (render/starfield.py band_style "galaxy"; Hiten 2026-11-24): same total
light as the classic band, a bulge, dust lanes darker in light and in stars, faint colours."""

import dataclasses

import numpy as np

from nebula.render.starfield import (
    LUMA_WEIGHTS,
    StarFieldConfig,
    _fibonacci_sphere,
    _galaxy_frame,
    _galaxy_parts,
    band_radiance,
    generate_stars,
)
from tests.helpers import check

CLASSIC = StarFieldConfig(n_stars=20_000)
GALAXY = dataclasses.replace(CLASSIC, band_style="galaxy")


def _lum(rgb):
    return rgb @ LUMA_WEIGHTS


def test_same_total_light_as_the_classic_band():
    d = _fibonacci_sphere(40_000)
    check("galaxy band total light = classic band's (exposures carry over)",
          float(_lum(band_radiance(d, CLASSIC, 1.0)).sum()),
          float(_lum(band_radiance(d, GALAXY, 1.0)).sum()), rtol=1e-9)  # fmt: skip


def test_bulge_dust_lanes_and_faint_colours():
    pole, core, e2 = _galaxy_frame(GALAXY)
    lon = np.radians(np.linspace(-180, 180, 721))
    plane = np.cos(lon)[:, None] * core + np.sin(lon)[:, None] * e2
    lum = _lum(band_radiance(plane, GALAXY, 1.0))
    centre = np.abs(lon) < np.radians(10)
    outer = np.abs(lon) > np.radians(120)
    check("bulge: the band is brighter toward its core (median, 3x)", True,
          bool(np.median(lum[centre]) > 3 * np.median(lum[outer])))  # fmt: skip
    _, tau, col = _galaxy_parts(_fibonacci_sphere(40_000), GALAXY)
    check("dust lanes exist (some optical depth > 1)", True, bool(tau.max() > 1.0))
    sat = 1.0 - col.min(-1) / col.max(-1)
    check("colours stay faint (saturation < 0.35 everywhere)", True, bool(sat.max() < 0.35))
    grey = dataclasses.replace(GALAXY, band_colour_amount=0.0)
    rgb = band_radiance(_fibonacci_sphere(5000), grey, 1.0)
    spread = np.ptp(rgb, axis=-1) / np.maximum(rgb.max(-1), 1e-300)
    check("band_colour 0: the whole band (lanes too) is grey", 0.0, float(spread.max()), atol=1e-9)
    check("band_colour 0 = grey", 0.0, float(np.ptp(_galaxy_parts(plane, grey)[2], axis=-1).max()),
          atol=1e-12)  # fmt: skip


def test_band_stars_gather_in_the_bulge_and_avoid_the_lanes():
    st = generate_stars(dataclasses.replace(GALAXY, n_stars=40_000))
    check("exactly n_stars", 40_000, len(st.direction))
    _, tau, _ = _galaxy_parts(st.direction, GALAXY)
    k = int(GALAXY.band_star_fraction * 40_000)
    band = st.direction[:k]
    _, tau_b, _ = _galaxy_parts(band, GALAXY)
    # stars placed the same way without the dust thinning would sit in tau > 1 dust more often
    rng = np.random.default_rng(1)
    pole, core, e2 = _galaxy_frame(GALAXY)
    w = np.radians(GALAXY.band_width_deg)
    lon, lat = rng.uniform(-np.pi, np.pi, k), w * rng.normal(size=k)
    raw = ((np.cos(lat) * np.cos(lon))[:, None] * core + (np.cos(lat) * np.sin(lon))[:, None] * e2
           + np.sin(lat)[:, None] * pole)  # fmt: skip
    _, tau_raw, _ = _galaxy_parts(raw, GALAXY)
    f_b, f_raw = float(np.mean(tau_b > 1)), float(np.mean(tau_raw > 1))
    check(f"fewer band stars in thick dust ({f_b:.3f} vs {f_raw:.3f})", True, f_b < 0.7 * f_raw)
    near_core = np.degrees(np.arccos(np.clip(band @ core, -1, 1))) < 20
    check("bulge: >= 20% of band stars within 20 deg of the core", True,
          bool(near_core.mean() > 0.2))  # fmt: skip
    check("deterministic", st.direction, generate_stars(dataclasses.replace(GALAXY,
          n_stars=40_000)).direction, atol=0)  # fmt: skip
    check("finite", True, bool(np.all(np.isfinite(tau))))


def test_classic_band_unchanged_by_default():
    check("default band style is classic", "classic", StarFieldConfig().band_style)


def test_cool_palette_is_less_tinted():
    d = _fibonacci_sphere(20_000)
    cool = dataclasses.replace(GALAXY, band_palette="cool")

    def mean_sat(cfg):
        rgb = band_radiance(d, cfg, 1.0)
        lit = rgb.max(-1) > 0.05 * rgb.max()
        return float(np.mean(np.ptp(rgb[lit], axis=-1) / rgb[lit].max(-1)))

    s_warm, s_cool = mean_sat(GALAXY), mean_sat(cool)
    check(f"cool palette less tinted (mean saturation {s_cool:.3f} vs warm {s_warm:.3f})", True,
          s_cool < 0.6 * s_warm)  # fmt: skip
    check("cool palette keeps the total light", float(_lum(band_radiance(d, GALAXY, 1.0)).sum()),
          float(_lum(band_radiance(d, cool, 1.0)).sum()), rtol=0.02)  # fmt: skip
