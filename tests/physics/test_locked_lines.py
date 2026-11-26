"""Round 7 locked line recipe and its look helpers (physics/emission_lines.py; expected values
§14, reference/scripts/27_locked_lines.py)."""

import numpy as np

from nebula.physics.colour import chromaticity
from nebula.physics.emission_lines import (
    EXT_LINE_WAVE_NM,
    doublet_ratios,
    drama_tint,
    dust_av_thin_capped,
    hot_fade,
    lines_to_xyz,
    locked_emission_code,
    locked_emissivities_si,
    scattered_light_y,
    smooth_weight,
)
from nebula.render.colour_data import load_cmf, load_emission_tables
from tests.helpers import check

TAB = load_emission_tables()
LAM, CMF = load_cmf()
SAMPLE = [2.9504250000e-23, 1.0316171329e-23, 4.8279681818e-24, 5.1580856643e-24,
          1.7285989406e-24, 8.8512750000e-24, 3.0084188289e-24, 2.5432829578e-24,
          1.8823545422e-24, 0, 0, 0, 0, 1.0316171329e-24, 0]  # fmt: skip


def test_doublet_ratios_from_the_tables_equal_pyneb():
    check("doublet ratios (§14)", [0.3351241242, 0.3398853644, 0.5746704193],
          doublet_ratios(TAB), rtol=1e-9)  # fmt: skip


def test_sample_emissivities():
    j = locked_emissivities_si(100.0 * 1e6, 1e4, 0.5, 0.3, TAB)
    check("locked recipe sample, 15 lines (§14)", SAMPLE, j, rtol=1e-9)


def test_fade_and_mix_colours():
    check("fade 1/(1+(T/3e4)^3) (§14)", [0.5, 0.1111111111, 0.0262901655],
          hot_fade(np.array([3e4, 6e4, 1e5]), 3e4, 3.0), atol=1e-10)  # fmt: skip
    for r, want in ((0.5, (0.332396, 0.228625)), (2.0, (0.248438, 0.305706))):
        xyz = lines_to_xyz(locked_emissivities_si(1e8, 1e4, r, 0.3, TAB), 1.0, LAM, CMF,
                           EXT_LINE_WAVE_NM)  # fmt: skip
        check(f"mix colour r_o3 {r} (§14)", want, chromaticity(xyz), atol=1e-6)


def test_lines_always_together():
    """No line glows alone: every on-line is a fixed share of H alpha or H beta."""
    rng = np.random.default_rng(5)
    t = rng.uniform(5e3, 2e5, 200)
    j = locked_emissivities_si(1e8, t, rng.uniform(0, 3, 200), rng.uniform(0.1, 0.5, 200), TAB)
    on = j[:, [0, 1, 2, 3, 5, 7, 13]]
    check("H alpha present wherever any line is", True, bool(np.all(j[:, 0] >= on.max(1) / 3.0)))
    check("[O I], [Ne III], He II off", 0.0, float(np.abs(j[:, [9, 10, 11, 12, 14]]).max()))


def test_code_wrapper_and_saturation():
    from nebula import units

    gu = units.GasUnits()
    rho = 1e8 * 1e6 * units.M_P / units.X_HYDROGEN / gu.density_to_si(1.0)  # n_H = 1e8 cm^-3
    j = locked_emission_code(rho, 1e4, 0.5, 0.3, TAB)
    check("code wrapper = SI x length unit", locked_emissivities_si(1e14, 1e4, 0.5, 0.3, TAB)
          * gu.bh.length_m, j, rtol=1e-9)  # fmt: skip
    jc = locked_emission_code(rho, 1e4, 0.5, 0.3, TAB, n_sat=1e6)
    check("n_sat caps the density (lines ~ n^2: 1e-4)", j * 1e-4, jc, rtol=1e-9)


def test_smooth_weight():
    check("quantile: share 0.2 -> half-on at n0 (§14)", 0.5,
          float(smooth_weight(0.8416212336, 0.2, 4.0)), atol=1e-9)  # fmt: skip
    n = np.random.default_rng(1).normal(size=200000)
    w = smooth_weight(n, 0.2, 50.0)
    check("steep weight: ~20% of a Gaussian field on", 0.2, float(np.mean(w)), atol=0.01)
    w4 = smooth_weight(n, 0.2, 4.0)
    check("weight (steepness 4) is smooth, inside (0, 1)", True, bool(np.all((w4 > 0) & (w4 < 1))))


def test_scattered_light_and_dust_cap():
    n = np.array([1.0, 10.0, 100.0, 1000.0, 0.0])
    y_lines = 4.0 * (n / 100.0) ** 2  # lines ~ n^2, luminance 4 at n_ref = 100
    y = scattered_light_y(y_lines, n, 100.0, 0.2)
    check("scattered light ~ n, = 0.2 x the lines at n_ref, 0 at n = 0",
          [0.008, 0.08, 0.8, 8.0, 0.0], y, rtol=1e-12)  # fmt: skip
    av = dust_av_thin_capped(np.array([0.5, 3.0, 3.0]), np.array([1e3, 1e3, 10.0]), 100.0, 1.0)
    check("dust A_V capped at 1 and scaled down in thin gas", [0.5, 1.0, 0.1], av, rtol=1e-12)


def test_drama_tint_keeps_luminance():
    rng = np.random.default_rng(9)
    c = rng.uniform(0.1, 2.0, (50, 3))
    lines = rng.uniform(0.0, 1.0, (50, 3))
    t = drama_tint(c, lines, 0.1)
    check("tint keeps the continuum's luminance Y", c[:, 1], t[:, 1], rtol=1e-12)
    check("weight 0 = unchanged", c, drama_tint(c, lines, 0.0), atol=0.0)
    full = drama_tint(c[:1], lines[:1], 1.0)
    check("weight 1 = the lines' chromaticity", chromaticity(lines[0]), chromaticity(full[0]),
          atol=1e-12)  # fmt: skip
    check("no line light: unchanged", c[:1], drama_tint(c[:1], np.zeros((1, 3)), 0.5), atol=0.0)
