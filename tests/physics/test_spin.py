"""Spin in the gas dynamics (physics/spin.py): phase-11 11.3 tests 1-5, expected values sec. 10."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from nebula.physics.gravity import gn_accel, gn_dH_dp, gn_dH_dx, gn_mass_matrix_inv, gn_p_from_v
from nebula.physics.spin import kerr_nodal_rate, lense_thirring_accel, spin_accel, spin_force_on_p
from tests.helpers import check

A = 0.9


def _canonical_rhs(a, with_q=True):
    def rhs(t, s):
        x, p = s[:3], s[3:]
        v = gn_dH_dp(x, p)
        f = spin_force_on_p(x, v, a) if with_q else _lt_force(x, v, a)
        return np.concatenate([v, -gn_dH_dx(x, p) + f])

    return rhs


def _lt_force(x, v, a):
    return np.linalg.solve(gn_mass_matrix_inv(x), lense_thirring_accel(x, v, a))


def _node_rate(r, incl_deg=10.0, norb=40, with_q=True, a=A):
    """Nodal rate of a GN circular orbit (speed (r-2)/(r sqrt(r-3))) tilted incl_deg to the spin,
    integrated in the canonical form with the spin force on p (DOP853, rtol 1e-11), from a
    straight-line fit of the node angle atan2(L_x, -L_y) (as reference/scripts/18)."""
    i = np.radians(incl_deg)
    vc = (r - 2) / (r * np.sqrt(r - 3))
    x0 = np.array([r, 0.0, 0.0])
    v0 = vc * np.array([0.0, np.cos(i), np.sin(i)])
    s0 = np.concatenate([x0, gn_p_from_v(x0, v0)])
    t_end = norb * 2 * np.pi * r / vc
    sol = solve_ivp(_canonical_rhs(a, with_q), [0, t_end], s0, method="DOP853", rtol=1e-11,
                    atol=1e-13, t_eval=np.linspace(0, t_end, 4001))  # fmt: skip
    lv = np.cross(sol.y[:3].T, sol.y[3:].T)
    node = np.unwrap(np.arctan2(lv[:, 0], -lv[:, 1]))
    return np.polyfit(sol.t, node, 1)[0]


def test_zero_spin_is_plain_gn():
    """11.3 test 1: a = 0 gives exactly zero spin acceleration and force."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 3)) * 30
    v = rng.normal(size=(50, 3)) * 0.1
    check("spin: a = 0 acceleration", 0.0, float(np.abs(spin_accel(x, v, 0.0)).max()), atol=0)
    check("spin: a = 0 force on p", 0.0, float(np.abs(spin_force_on_p(x, v, 0.0)).max()), atol=0)


@pytest.mark.parametrize(
    "r, want",
    [(25.0, 9.955963e-5), (50.0, 1.302237e-5), (100.0, 1.678400e-6), (500.0, 1.396527e-8)],
)
def test_exact_kerr_nodal_rate(r, want):
    """Expected-values section 10 table (exact Kerr, a = 0.9), 7 significant figures."""
    check(f"Kerr nodal rate r = {r:g}", want, float(kerr_nodal_rate(r, A)), rtol=1e-6)


def test_force_gives_gn_plus_spin_acceleration():
    """11.3 test 5: the canonical form with F = M a_spin moves exactly as x'' = a_GN + a_spin:
    Minv F = a_spin at random states (1e-12), and an eccentric tilted orbit integrated both ways
    agrees (positions, 1e-8 relative after one radial orbit)."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(40, 3)) * 20
    x *= (1 + 8 / np.linalg.norm(x, axis=1))[:, None]  # keep r > 8
    v = rng.normal(size=(40, 3)) * 0.1
    back = (gn_mass_matrix_inv(x) @ spin_force_on_p(x, v, A)[..., None])[..., 0]
    want = spin_accel(x, v, A)
    check("spin: Minv F = a_spin", 0.0, float(np.abs(back - want).max() / np.abs(want).max()),
          atol=1e-12)  # fmt: skip

    x0, v0 = np.array([60.0, 0.0, 0.0]), np.array([0.0, 0.08, 0.06])
    t_end = 2 * np.pi * 45.0**1.5

    def acc_rhs(t, s):
        return np.concatenate([s[3:], gn_accel(s[:3], s[3:]) + spin_accel(s[:3], s[3:], A)])

    kw = dict(method="DOP853", rtol=1e-12, atol=1e-14)
    s_acc = solve_ivp(acc_rhs, [0, t_end], np.concatenate([x0, v0]), **kw).y[:3, -1]
    s0 = np.concatenate([x0, gn_p_from_v(x0, v0)])
    s_can = solve_ivp(_canonical_rhs(A), [0, t_end], s0, **kw).y[:3, -1]
    check("spin: canonical vs acceleration form (1 orbit)", 0.0,
          float(np.linalg.norm(s_can - s_acc) / np.linalg.norm(s_acc)), atol=1e-8)  # fmt: skip


def test_nodal_rate_r500():
    """11.3 test 2: r = 500, tilt 10 deg, a = 0.9. LT + Q within 0.2% of exact Kerr
    (1.396527e-8); LT only within 0.2% of 2a/r^3 = 1.44e-8."""
    got = _node_rate(500.0)
    check("nodal rate r 500, LT+Q / exact Kerr", 1.0, got / 1.396527e-8, rtol=2e-3)
    got_lt = _node_rate(500.0, with_q=False)
    check("nodal rate r 500, LT only / (2a/r^3)", 1.0, got_lt / 1.44e-8, rtol=2e-3)


def test_nodal_rate_r50_and_direction():
    """11.3 test 3: r = 50, LT + Q: 0.988 +- 0.01 of exact Kerr (1.302237e-5); planning value
    0.9879 (recorded in the table). Test 4: J along +z and L_z > 0: the node ADVANCES (rate > 0)."""
    got = _node_rate(50.0)
    check("nodal rate r 50, LT+Q / exact Kerr", 0.988, got / 1.302237e-5, atol=0.01)
    check("nodal rate r 50: node advances (prograde)", True, bool(got > 0))
