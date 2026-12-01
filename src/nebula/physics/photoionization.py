"""How stars light up a nebula: photoionization, its layered colours, and dust scattering
(Nebula v2, docs/research/nebula_v2_plan.md; DECISIONS 2026-12-01). Used by the render-time
nebula (render/nebula_hii.py) to decide, for every point, how strongly it is lit, which lines it
glows in and how much blue starlight its dust scatters. Pure functions (rule 1).

Formulas and sources:
- Case-B hydrogen recombination coefficient: alpha_B = 2.59e-13 T4^-0.833 cm^3 s^-1, T4 = T /
  10^4 K: a power law through Osterbrock & Ferland (2006, "Astrophysics of Gaseous Nebulae and
  Active Galactic Nuclei", 2nd ed., Table 2.1: 4.54e-13, 2.59e-13, 1.43e-13 at 5,000, 10,000,
  20,000 K), within 2% of those values.
- Stromgren sphere (OF06 Eq. 2.19): a star emitting Q ionizing photons per second ionizes a
  sphere of radius R_S = (3 Q / (4 pi n_H^2 alpha_B))^(1/3) in uniform gas of density n_H (all
  ionizing photons used up by recombinations inside, on-the-spot approximation).
- Non-uniform gas, per direction from the star (the same balance in each cone): the gas is
  ionized out to the distance d where the recombination column
      C(d) = integral_0^d n_H(s)^2 s^2 ds
  reaches C_S = Q / (4 pi alpha_B) (for uniform gas C = n^2 R^3 / 3, giving R_S). Dense clumps
  use the budget up early: the gas behind them stays neutral (pillars and shadows). Real fronts
  are thin (a photon mean free path ~ 1 / (n sigma) << R_S); a rendering softens them over a
  fractional column width (ionized_fraction).
- Ionization parameter (OF06 Ch. 13; the standard definition): U = Q / (4 pi r^2 n_H c), the
  ionizing photons per hydrogen atom arriving at r.
- Line ratios vs ionization (labelled approximation, the observed and modelled trends, not a fit
  to one table): high-ionization [O III] 5007 / H beta rises with U, low-ionization [N II] 6584 /
  H alpha (and [S II], set by s2_per_n2 in physics.emission_lines) falls with U; both [N II] and
  [S II] peak in the partly ionized gas at the ionization front. Trends: Kewley & Dopita (2002,
  ApJS 142, 35) photoionization grids; observed stratification in HII regions with integral-
  field maps ([O III] compact round the stars, [S II]/H alpha and [N II]/H alpha rising outward
  to the front: N44 / LMC arXiv 2204.01293; Galactic HII regions arXiv 2310.01703,
  2503.07954; M33 arXiv 2509.15305). Used forms (log10, clipped to the observed ranges):
      log [O III]/H beta = clip(0.5 + 1.0 (log U + 2.5), -1.5, 1.0)
      log [N II]/H alpha = clip(-0.6 - 0.5 (log U + 2.5), -1.5, 0.0) + log(1 + 3 * 4 x (1 - x))
  (x the ionized fraction: x (1 - x) is largest at the front).
- Dust scattering (reflection nebulae): interstellar dust scatters with albedo ~0.5 and
  forward-peaked phase (g > 0.5) at optical wavelengths (Draine 2003, ARA&A / arXiv
  astro-ph/0304060; review arXiv 2009.00018); with a roughly flat albedo the scattered light
  follows the extinction curve, A(lambda) / A_V, which rises to the blue: reflection nebulae are
  blue. A(lambda) / A_V: Cardelli, Clayton & Mathis (1989, ApJ 345, 245, CCM89) Eqs. 2-3 (infrared,
  0.3-1.1 um^-1) and 3a-3b (optical / near-IR, 1.1-3.3 um^-1), R_V = 3.1.

Units: cgs for the _cgs functions (rule 4 exception: naturally physical), wavelengths in nm or
um as named. NumPy arrays or scalars.
"""

import numpy as np

C_CGS = 2.99792458e10  # cm s^-1
ALPHA_B_1E4 = 2.59e-13  # cm^3 s^-1 at 10^4 K (OF06 Table 2.1)
ALPHA_B_SLOPE = -0.833


def case_b_alpha_cgs(t_k):
    """Case-B recombination coefficient of hydrogen [cm^3 s^-1] (module notes; OF06 Table 2.1)."""
    return ALPHA_B_1E4 * (np.asarray(t_k, float) / 1e4) ** ALPHA_B_SLOPE


def stromgren_radius_cgs(q_ion, n_h, t_k=1e4):
    """R_S [cm] = (3 Q / (4 pi n_H^2 alpha_B))^(1/3) (OF06 Eq. 2.19); Q [s^-1], n_H [cm^-3]."""
    n_h = np.asarray(n_h, float)
    return (3.0 * np.asarray(q_ion, float) / (4.0 * np.pi * n_h**2 * case_b_alpha_cgs(t_k))) ** (
        1.0 / 3.0
    )


def recombination_column(n_h, s):
    """C(s_k) = integral_0^s_k n_H^2 s^2 ds along one ray from the star (trapezoid rule on the
    samples (s, n_H); s increasing from 0), the same units as n_H^2 s^3. The gas at s is ionized
    while C(s) < Q / (4 pi alpha_B) (module notes)."""
    n_h, s = np.asarray(n_h, float), np.asarray(s, float)
    f = n_h**2 * s**2
    return np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(s))])


def ionized_fraction(column, column_front, width):
    """x = 1 / (1 + exp((C / C_S - 1) / width)): 1 well inside the front, 1/2 at it, 0 beyond
    (a front softened over a fractional column ``width`` for rendering; real fronts are thin)."""
    z = (np.asarray(column, float) / column_front - 1.0) / width
    return 1.0 / (1.0 + np.exp(np.clip(z, -60.0, 60.0)))


def ionization_parameter(q_ion, r_cm, n_h):
    """U = Q / (4 pi r^2 n_H c) (dimensionless; OF06 Ch. 13)."""
    return np.asarray(q_ion, float) / (
        4.0 * np.pi * np.asarray(r_cm, float) ** 2 * np.asarray(n_h, float) * C_CGS
    )


def o3_hbeta_ratio(log_u):
    """[O III] 5007 / H beta vs log U (labelled approximation of the trend; module notes)."""
    return 10.0 ** np.clip(0.5 + 1.0 * (np.asarray(log_u, float) + 2.5), -1.5, 1.0)


def n2_halpha_ratio(log_u, x_ion):
    """[N II] 6584 / H alpha vs log U, raised in the partly ionized front (x (1 - x)) (labelled
    approximation; module notes)."""
    x = np.asarray(x_ion, float)
    base = np.clip(-0.6 - 0.5 * (np.asarray(log_u, float) + 2.5), -1.5, 0.0)
    return 10.0**base * (1.0 + 3.0 * 4.0 * x * (1.0 - x))


def ccm89_a_over_av(lam_um, r_v=3.1):
    """A(lambda) / A_V of CCM89 for 0.303-3.3 um (x = 1 / lambda in 0.3-3.3 um^-1): infrared
    (x < 1.1) a = 0.574 x^1.61, b = -0.527 x^1.61; optical (1.1 <= x <= 3.3) the y = x - 1.82
    polynomials of CCM89 Eqs. 3a-3b; A / A_V = a + b / R_V."""
    x = 1.0 / np.asarray(lam_um, float)
    if np.any((x < 0.3) | (x > 3.3)):
        raise ValueError("ccm89_a_over_av: lambda outside 0.303-3.33 um")
    y = x - 1.82
    a_opt = (1.0 + 0.17699 * y - 0.50447 * y**2 - 0.02427 * y**3 + 0.72085 * y**4
             + 0.01979 * y**5 - 0.77530 * y**6 + 0.32999 * y**7)  # fmt: skip
    b_opt = (1.41338 * y + 2.28305 * y**2 + 1.07233 * y**3 - 5.38434 * y**4
             - 0.62251 * y**5 + 5.30260 * y**6 - 2.09002 * y**7)  # fmt: skip
    a_ir, b_ir = 0.574 * x**1.61, -0.527 * x**1.61
    a = np.where(x < 1.1, a_ir, a_opt)
    b = np.where(x < 1.1, b_ir, b_opt)
    return a + b / r_v


def reflection_spectrum(lam_nm, t_star, r_v=3.1):
    """Relative spectrum of starlight scattered by dust: B_lambda(T_star) A(lambda) / A_V (flat
    albedo; module notes), on the wavelengths lam_nm (in 330-1000 nm). Normalized to max 1."""
    from nebula.physics.colour import planck_lambda_si

    lam = np.asarray(lam_nm, float)
    spec = planck_lambda_si(lam * 1e-9, t_star) * ccm89_a_over_av(lam * 1e-3, r_v)
    return spec / spec.max()
