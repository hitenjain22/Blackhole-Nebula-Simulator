"""Tear-off strands (render/tear.py; DECISIONS 2026-11-30): start geometry, the orbit + anchor
motion against the tested integrator, the split rule, stretch-based smoothing lengths and mass,
the fade."""

import numpy as np

from nebula.physics.gravity import gn_p_from_v
from nebula.physics.orbits import apocentre_state
from nebula.render.director import CODE_DAY
from nebula.render.interpolate import advance
from nebula.render.nebula3d import Nebula3DConfig
from nebula.render.tear import TearConfig, at, build
from tests.helpers import check

ARM = Nebula3DConfig()


def _cloud(n=4000, seed=2):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3))
    d *= (60.0 * rng.uniform(0, 1, n) ** (1 / 3) / np.linalg.norm(d, axis=1))[:, None]
    x0, v0, _ = apocentre_state(25.0, 5000.0)
    return x0 + d, np.tile(v0, (n, 1))


def _strands(**kw):
    cx, cv = _cloud()
    cfg = TearConfig(n_strands=40, n_points=30, **kw)
    return build(cfg, ARM, 1e-10, cx, cv), cx, cv


def test_start_geometry():
    st, cx, _ = _strands()
    xs = st.x0.reshape(40, 30, 3)
    c = np.asarray(ARM.cloud_start)
    u = np.asarray(ARM.direction) / np.linalg.norm(ARM.direction)
    check("tear: strands start inside the cloud", True,
          bool((np.linalg.norm(xs[:, 0] - c, axis=1) < 60.0).all()))  # fmt: skip
    check("tear: ... in its back half (towards the arm)", True,
          bool(((xs[:, 0] - c) @ u >= -1e-9).all()))  # fmt: skip
    reach = (xs[:, -1] - c) @ u - ARM.tip_back
    check("tear: strands end inside the arm, reach 250-700 past its tip", True,
          bool((reach > 240).all() and (reach < 710).all()))  # fmt: skip
    a = st.anchor.reshape(40, 30)
    check("tear: anchor 0 at the cloud, 1 at the arm", (0.0, 1.0), (float(a[:, 0].max()),
          float(a[:, -1].min())))  # fmt: skip
    st2, _, _ = _strands()
    check("tear: reproducible", 0.0, float(np.abs(st.x0 - st2.x0).max()), atol=0)


def test_motion_is_orbit_blended_by_anchor():
    """Free points (anchor 0) follow advance() exactly; anchored points stay put; the cache
    (incremental frames) gives the same answer as one long step."""
    st, _, _ = _strands()
    t = 12.3 * CODE_DAY
    x, _, _, _ = at(st, t, CODE_DAY)
    xo, _, _ = advance(st.x0, st.p0, t)
    free = st.anchor == 0.0
    full = st.anchor == 1.0
    check("tear: free points follow their GN orbits", 0.0,
          float(np.abs(x[free] - xo[free]).max()), atol=1e-6)  # fmt: skip
    check("tear: anchored points stay at their start", 0.0,
          float(np.abs(x[full] - st.x0[full]).max()), atol=1e-12)  # fmt: skip
    fresh, _, _ = _strands()
    x2, _, _, _ = at(fresh, t, CODE_DAY)  # no cache below day 12
    check("tear: cached = uncached", 0.0, float(np.abs(x - x2).max()), atol=1e-6)


def test_stretch_h_mass_and_split():
    st, _, _ = _strands()
    _, _, h0, m0 = at(st, 0.0, CODE_DAY)
    check("tear: h = h0 at the start", 12.0, float(h0.max()), rtol=1e-12)
    _, _, h, m = at(st, 40.0 * CODE_DAY, CODE_DAY)
    check("tear: strands stretch by day 40 (some h above h0)", True, float(h.max()) > 12.5)
    check("tear: h capped", True, float(h.max()) <= 60.0)
    check("tear: mass kept before the fade", float(m0.sum()), float(m.sum()), rtol=1e-12)
    x, _, _, _ = at(st, 54.0 * CODE_DAY, CODE_DAY)
    check("tear: nothing within the split radius", True,
          bool((np.linalg.norm(x, axis=1) >= 2000.0).all()))  # fmt: skip
    xe, _, _, me = at(st, 90.0 * CODE_DAY, CODE_DAY)
    check("tear: faded out by the end of the fade window", 0, len(xe))


def test_momentum_from_velocity():
    st, _, cv = _strands()
    free = st.anchor == 0.0
    want = gn_p_from_v(st.x0[free], np.tile(cv[0], (free.sum(), 1)))
    check("tear: free points carry the cloud's GN momentum", 0.0,
          float(np.abs(st.p0[free] - want).max()), atol=1e-15)  # fmt: skip
