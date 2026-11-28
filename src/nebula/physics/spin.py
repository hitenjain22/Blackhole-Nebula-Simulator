"""Spin of the hole in the gas dynamics (phases/phase-11-spin.md 11.3; reference/expected-values.md
section 10; planning script reference/scripts/18_kerr_and_spin_coupling.py).

The gas keeps generalised Newtonian (GN) gravity (gravity.py: exact Schwarzschild orbit shapes)
and gets two extra accelerations from the hole's spin J = a j_hat (code units G = c = M = 1, so
a is the dimensionless spin and J has units of M^2):

    frame dragging (gravitomagnetic, Lense-Thirring):
        a_LT = (2 / r^3) [ 3 (J . n)(n x v) - J x v ],     n = x / r
    spin-induced oblateness (mass quadrupole Q = -a^2), a_Q = -grad Phi_Q with
        Phi_Q = (a^2 / (2 r^3)) (3 zeta^2 - 1),  zeta = (j_hat . x) / r:
        a_Q = -(a^2 / 2) [ (3 - 15 zeta^2) x / r^5 + 6 zeta j_hat / r^4 ]

Both are the leading post-Newtonian spin terms (gravitomagnetic field of a spinning mass and the
Kerr quadrupole: e.g. Poisson & Will 2014, "Gravity", ch. 9; Nelson & Papaloizou 2000, MNRAS 315,
570 for the Lense-Thirring form Phantom uses). Coupled to the canonical GN integrator as a
generalised force F = M(x) a_spin with M the inverse of gravity.gn_mass_matrix_inv, so that the
motion is exactly x'' = a_GN + a_spin ("acceleration coupling", the choice of phase-11 11.3).

What this does NOT capture: the ISCO shift (GN keeps r = 6 for any spin); see 11.3.

Units: x in GM/c^2, v in c, accelerations in c^4/(GM), rates in c^3/(GM).
"""

import numpy as np

from nebula.physics.gravity import gn_mass_matrix_inv


def kerr_nodal_rate(r, a: float):
    """Exact nodal (Lense-Thirring + quadrupole) precession rate of a slightly tilted prograde
    circular orbit of Boyer-Lindquist radius r around a Kerr hole of spin a:

        Omega_nod = Omega_phi - Omega_theta = Omega_phi [1 - sqrt(1 - 4 a r^-1.5 + 3 a^2 / r^2)],
        Omega_phi = 1 / (r^1.5 + a)

    (Kato 1990, PASJ 42, 99; Wagoner 1999, Phys. Rep. 311, 259). Units c^3/(GM); phase-11 11.1,
    expected-values section 10."""
    r = np.asarray(r, float)
    om_phi = 1.0 / (r**1.5 + a)
    return om_phi * (1.0 - np.sqrt(1.0 - 4.0 * a * r**-1.5 + 3.0 * a * a / r**2))


def lense_thirring_accel(x: np.ndarray, v: np.ndarray, a: float, j_hat=(0.0, 0.0, 1.0)):
    """a_LT = (2 / r^3) [3 (J . n)(n x v) - J x v], J = a j_hat (module docstring).
    Shapes (..., 3)."""
    jv = a * np.asarray(j_hat, float)
    r = np.linalg.norm(x, axis=-1, keepdims=True)
    n = x / r
    jn = np.sum(jv * n, axis=-1, keepdims=True)
    return (2.0 / r**3) * (3.0 * jn * np.cross(n, v) - np.cross(jv, v))


def quadrupole_accel(x: np.ndarray, a: float, j_hat=(0.0, 0.0, 1.0)):
    """a_Q = -(a^2 / 2) [(3 - 15 zeta^2) x / r^5 + 6 zeta j_hat / r^4], zeta = j_hat . x / r
    (module docstring). Shape (..., 3)."""
    jh = np.asarray(j_hat, float)
    r = np.linalg.norm(x, axis=-1, keepdims=True)
    zeta = np.sum(jh * x, axis=-1, keepdims=True) / r
    return -(a * a / 2.0) * ((3.0 - 15.0 * zeta**2) * x / r**5 + 6.0 * zeta * jh / r**4)


def spin_accel(x: np.ndarray, v: np.ndarray, a: float, j_hat=(0.0, 0.0, 1.0)):
    """a_spin = a_LT + a_Q (phase-11 11.3). Zero for a = 0."""
    return lense_thirring_accel(x, v, a, j_hat) + quadrupole_accel(x, a, j_hat)


def spin_force_on_p(x: np.ndarray, v: np.ndarray, a: float, j_hat=(0.0, 0.0, 1.0)):
    """Generalised force on the canonical GN momentum, F = M(x) a_spin with M = (A I + C x x^T)^-1
    (gravity.gn_mass_matrix_inv), so dp/dt = -dH/dx + F gives x'' = a_GN + a_spin exactly
    (phase-11 11.3 "acceleration coupling"). M a_spin is found by solving Minv F = a_spin."""
    acc = spin_accel(x, v, a, j_hat)
    minv = gn_mass_matrix_inv(x)
    return np.linalg.solve(minv, acc[..., None])[..., 0]
