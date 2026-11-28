"""Turbulent kicks for the cloud (sim/turbulent_cloud.py; phase-14 N4 tests)."""

import numpy as np

from nebula.sim.turbulent_cloud import interpolate_periodic, turbulent_velocities
from tests.helpers import check


def _ball(n, radius, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(4 * n, 3))
    x = x[np.linalg.norm(x, axis=1) < 1.5][:n]
    x *= radius / 1.5
    return x + np.array([5000.0, 0.0, 0.0]), rng.uniform(0.5, 1.5, len(x)) / len(x)


def test_interpolation_exact_on_grid_and_linear():
    """On grid nodes the value is the node's; a field linear inside one cell is reproduced
    exactly between the nodes (trilinear interpolation)."""
    rng = np.random.default_rng(1)
    f = rng.normal(size=(2, 8, 8, 8))
    idx = rng.integers(0, 8, size=(20, 3))
    pts = idx * 0.5 + 3.0  # grid spacing 4 / 8 = 0.5, origin 3
    got = interpolate_periodic(f, pts, np.full(3, 3.0), 4.0)
    check("interp: grid nodes", 0.0, float(np.abs(got - f[:, idx[:, 0], idx[:, 1], idx[:, 2]].T)
                                         .max()), atol=1e-14)  # fmt: skip
    i, j, k = np.meshgrid(np.arange(8), np.arange(8), np.arange(8), indexing="ij")
    lin = np.array([1 + 2 * i + 3 * j - k])  # linear within cells away from the wrap
    p = rng.uniform(0, 6.99, size=(50, 3))  # stay off the periodic wrap (cells 0-6)
    want = 1 + 2 * p[:, 0] + 3 * p[:, 1] - p[:, 2]
    got = interpolate_periodic(lin.astype(float), p, np.zeros(3), 8.0)[:, 0]
    check("interp: linear field reproduced", 0.0, float(np.abs(got - want).max()), atol=1e-12)


def test_kicks_keep_the_orbit():
    """N4: centre of mass and its velocity unchanged (the kicks carry no net momentum), no net
    spin, and the asked rms speed."""
    x, m = _ball(5000, 100.0)
    dv = turbulent_velocities(x, m, 100.0, 1.5e-4, np.random.default_rng(2), n_grid=32)
    p = (m[:, None] * dv).sum(0)
    scale = m.sum() * 1.5e-4
    check("kicks: net momentum / (M rms)", np.zeros(3), p / scale, atol=1e-12)
    xc = x - (m[:, None] * x).sum(0) / m.sum()
    ang = (m[:, None] * np.cross(xc, dv)).sum(0)
    check("kicks: net spin / (M R rms)", np.zeros(3), ang / (scale * 100.0), atol=1e-12)
    rms = np.sqrt((m * (dv**2).sum(1)).sum() / m.sum())
    check("kicks: mass-weighted rms speed", 1.5e-4, float(rms), rtol=1e-12)


def test_kicks_are_turbulent_not_noise():
    """Neighbouring particles move together (large eddies hold the power for k^-4): velocity
    correlation of pairs closer than 10 is high, of pairs 150 apart low."""
    x, m = _ball(5000, 100.0, seed=3)
    dv = turbulent_velocities(x, m, 100.0, 1.0, np.random.default_rng(4), n_grid=32)
    rng = np.random.default_rng(5)
    a, b = rng.integers(0, len(x), (2, 200000))
    d = np.linalg.norm(x[a] - x[b], axis=1)
    corr = (dv[a] * dv[b]).sum(1)
    near, far = corr[d < 10].mean(), corr[(d > 140) & (d < 160)].mean()
    print(f"    <dv . dv'>: near {near:.3f}, 150 apart {far:.3f}")
    check("kicks: close pairs correlated (> 0.5)", True, bool(near > 0.5))
    check("kicks: far pairs much less (< near / 3)", True, bool(abs(far) < near / 3))


def test_add_turbulence_keeps_orbit():
    """N4 step 1: the turbulent cloud's centre of mass, its velocity and its spin about it equal
    the smooth cloud's (1e-12 relative); rms kick = Mach x c_s(10^4 K); Mach 0 = unchanged."""
    from nebula.sim.cloud import CLOUD_TEMPERATURE, cloud_ic
    from nebula.sim.turbulent_cloud import add_turbulence
    from nebula.units import gas_sound_speed_from_temperature

    ic = cloud_ic(2000, 60.0, seed=3)
    assert add_turbulence(ic, 0.0, 1, 60.0) is ic
    t = add_turbulence(ic, 1.5, 7, 60.0, n_grid=32)
    m = ic.mass
    vcm0, vcm1 = (m[:, None] * ic.v).sum(0) / m.sum(), (m[:, None] * t.v).sum(0) / m.sum()
    check("turb cloud: COM velocity", 0.0, float(np.abs(vcm1 - vcm0).max() / np.abs(vcm0).max()),
          atol=1e-12)  # fmt: skip
    xc = ic.x - (m[:, None] * ic.x).sum(0) / m.sum()
    s0 = (m[:, None] * np.cross(xc, ic.v - vcm0)).sum(0)
    s1 = (m[:, None] * np.cross(xc, t.v - vcm1)).sum(0)
    scale = (m * np.linalg.norm(xc, axis=1)).sum() * 1.5 * 5.05e-5
    check("turb cloud: spin about COM", 0.0, float(np.abs(s1 - s0).max() / scale), atol=1e-12)
    rms = np.sqrt((m * ((t.v - ic.v) ** 2).sum(1)).sum() / m.sum())
    want = 1.5 * float(gas_sound_speed_from_temperature(CLOUD_TEMPERATURE))
    check("turb cloud: rms kick / (1.5 c_s)", 1.0, float(rms / want), rtol=1e-12)
    assert np.array_equal(t.x, ic.x) and np.array_equal(t.u, ic.u)
