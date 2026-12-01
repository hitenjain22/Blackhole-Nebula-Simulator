"""physics/photoionization.py (Nebula v2; docs/research/nebula_v2_plan.md): recombination,
Stromgren balance, ionized fraction, ionization parameter, line-ratio trends, CCM89 dust and the
reflection spectrum."""

import numpy as np

from nebula.physics import photoionization as P
from nebula.render.colour_data import load_emission_tables
from tests.helpers import check


def test_case_b_alpha_matches_osterbrock_ferland():
    """OF06 Table 2.1: 4.54e-13, 2.59e-13, 1.43e-13 cm^3/s at 5,000, 10,000, 20,000 K."""
    t = np.array([5e3, 1e4, 2e4])
    check("alpha_B vs OF06 Table 2.1", np.array([4.54e-13, 2.59e-13, 1.43e-13]),
          P.case_b_alpha_cgs(t), rtol=0.02)  # fmt: skip


def test_stromgren_balance():
    """Uniform gas: the recombination column at R_S equals Q / (4 pi alpha_B) (the photon budget
    is used up exactly at the Stromgren radius), and the ionized fraction there is 1/2."""
    q, n = 1e49, 10.0
    r_s = float(P.stromgren_radius_cgs(q, n))
    check("Stromgren radius (Q 1e49 /s, n 10 cm^-3) [pc]", 14.6, r_s / 3.0857e18, rtol=0.01)
    s = np.linspace(0.0, 1.5 * r_s, 30001)
    col = P.recombination_column(np.full_like(s, n), s)
    budget = q / (4 * np.pi * P.case_b_alpha_cgs(1e4))
    i = int(np.argmin(np.abs(s - r_s)))
    check("column at R_S = Q / (4 pi alpha_B)", budget, col[i], rtol=1e-4)
    x = P.ionized_fraction(col, budget, 0.1)
    check("ionized fraction 1/2 at R_S", 0.5, float(x[i]), atol=2e-3)
    check("ionized inside, neutral beyond", True, bool(x[s < 0.8 * r_s].min() > 0.85 and
                                                       x[s > 1.3 * r_s].max() < 0.05))  # fmt: skip


def test_clump_shadow():
    """A dense clump on the ray uses up the budget: the gas behind it stays neutral (pillars)."""
    s = np.linspace(0.0, 2.0, 20001)
    n = np.ones_like(s)
    budget = float(P.recombination_column(n, s)[np.argmin(np.abs(s - 1.5))])  # R_S 1.5 bare
    n_clump = np.where((s > 0.5) & (s < 0.6), 30.0, 1.0)
    x = P.ionized_fraction(P.recombination_column(n_clump, s), budget, 0.05)
    check("clump: lit in front of it", True, bool(x[s < 0.45].min() > 0.99))
    check("clump: dark behind it (where bare gas is lit)", True,
          bool(x[(s > 0.8) & (s < 1.3)].max() < 0.01))  # fmt: skip


def test_ionization_parameter_and_line_trends():
    check("U (Q 1e49, r 1 pc, n 100)", 1e49 / (4 * np.pi * 3.0857e18**2 * 100 * 2.99792458e10),
          float(P.ionization_parameter(1e49, 3.0857e18, 100.0)), rtol=1e-12)  # fmt: skip
    lu = np.linspace(-4.5, -1.5, 31)
    o3 = P.o3_hbeta_ratio(lu)
    n2 = P.n2_halpha_ratio(lu, 1.0)
    check("[O III]/H beta rises with U", True, bool(np.all(np.diff(o3) >= 0) and o3[-1] > 5))
    check("[N II]/H alpha falls with U", True, bool(np.all(np.diff(n2) <= 0) and n2[0] > 0.5))
    x = np.linspace(0, 1, 101)
    check("[N II]/H alpha peaks at the front (x = 1/2)", 0.5,
          float(x[np.argmax(P.n2_halpha_ratio(-3.0, x))]), atol=1e-12)  # fmt: skip


def test_ccm89_matches_tabulated_curve():
    """Our CCM89 formula against the independently tabulated A/A_V at the 15 line wavelengths
    (data/emission_lines.npz, made with the dust_extinction package's CCM89, R_V 3.1)."""
    tab = load_emission_tables()
    got = P.ccm89_a_over_av(tab["ext_wave_nm"] * 1e-3)
    check("CCM89 = tabulated A/A_V", tab["ext_a_over_av"], got, rtol=2e-3)
    check("A/A_V = 1 at V (549 nm)", 1.0, float(P.ccm89_a_over_av(0.549)), atol=0.01)


def test_reflection_light_is_bluer_than_the_star():
    lam = np.array([450.0, 650.0])
    from nebula.physics.colour import planck_lambda_si

    star = planck_lambda_si(lam * 1e-9, 2e4)
    refl = P.reflection_spectrum(lam, 2e4)
    check("reflection: blue/red ratio above the star's", True,
          bool(refl[0] / refl[1] > 1.3 * star[0] / star[1]))  # fmt: skip
