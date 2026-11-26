"""Round 8: the inner disc as a thin emitting slab (physics.steady_disc slab notes;
render.inner_disc.disc_surface; march.RelativisticBlackbody.disc_source_and_tau, crossed in
march.march_segment). CPU checks; the GPU twin is checked in test_gpu_disc_surface.py."""

import dataclasses

import numpy as np

from nebula.physics import steady_disc
from nebula.physics.colour import blackbody_xyz_lut, bolometric_intensity_si, chroma_lut
from nebula.physics.steady_disc import plane_crossing, slab_optical_depth
from nebula.render.colour_data import load_cmf
from nebula.render.gasgrid import LogSphericalGrid
from nebula.render.inner_disc import DiscSurface, EdgeFeed, disc_surface
from nebula.render.march import RelativisticBlackbody, march_segment, texture_from_fields
from tests.helpers import check

FEED = EdgeFeed(sigma=1e-6, t_em=2e5, h_over_r=0.1, lvec=np.array([0.0, 0.0, 1.0]))
LAM, CMF = load_cmf()
LUT = chroma_lut(1e3, 1e8, 4096, LAM, CMF)


def _surface(**kw):
    args = dict(r_in=6.0, r_ref=50.0, r_taper=(35.0, 50.0), stripes=0.0, tau=0.8)
    return disc_surface(FEED, **{**args, **kw})


def _model(disc, r_cam=1e4, spin=0.0):
    return RelativisticBlackbody(kappa=1.0, r_cam=r_cam, log_t=LUT[0], log_chroma=LUT[1],
                                 opacity="thermal", disc=disc, spin=spin)  # fmt: skip


def _empty():
    g = LogSphericalGrid(r_min=2.0, r_max=400.0, nr=64, nth=32, nph=64)
    z = np.zeros(g.shape)
    return texture_from_fields(g, z, z, np.zeros((*g.shape, 3)))


def test_plane_crossing_and_slab_depth():
    n = [0.0, 0.0, 1.0]
    check("crossing fraction", 0.25, plane_crossing([0, 0, 1.0], [0, 0, -3.0], n), atol=1e-15)
    check("no crossing: NaN", True, bool(np.isnan(plane_crossing([0, 0, 1.0], [1, 0, 2.0], n))))
    check("end on the plane: next segment's", True,
          bool(np.isnan(plane_crossing([0, 0, 1.0], [0, 0, 0.0], n))))  # fmt: skip
    check("slab depth: tau / |cos i| x path factor", 0.4 * 1.2 / 0.5,
          float(slab_optical_depth(0.4, -0.5, 1.2)), rtol=1e-15)  # fmt: skip
    check("grazing capped at 50 x", 0.4 * 50, float(slab_optical_depth(0.4, 0.0)), rtol=1e-15)


def test_table():
    d = _surface()
    check("densest point has tau = the knob", 0.8, float(d.tau_table.max()), rtol=1e-12)
    for r in (8.0, 20.0):
        t, _ = d.at(r)
        want = float(steady_disc.temperature(r, 6.0, 50.0, 2e5))
        check(f"T({r:g}) = the steady disc's (table interpolation)", want, t, rtol=2e-3)
    check("nothing inside r_in or beyond the taper", [(0.0, 0.0), (0.0, 0.0)],
          [d.at(5.0), d.at(60.0)])  # fmt: skip
    rings = _surface(fine_rings=0.3)
    lnr = d.lnr0 + (np.arange(len(d.tau_table)) + 0.5) * d.dlnr
    inner = (np.exp(lnr) > 8.0) & (np.exp(lnr) < 30.0)  # away from the edges' fade
    ratio = rings.tau_table[inner] / d.tau_table[inner]
    ratio = ratio / ratio.mean() - 1.0
    flips = np.nonzero(np.diff(np.sign(ratio)))[0]
    check("fine rings change tau by several % (rms)", True, bool(ratio.std() > 0.05))
    check("... on 0.5-3% scales in r (mean half-period in ln r)", True,
          bool(0.003 < np.mean(np.diff(lnr[inner][flips])) < 0.03))  # fmt: skip


def test_march_through_the_slab():
    """A straight segment straight down through the disc at r = 10 adds B(g T)(1 - e^-tau) and
    dims by e^-tau; a segment missing the disc (or crossing beyond it) changes nothing."""
    d = _surface()
    m = _model(d)
    tex = [_empty()]
    a, b = np.array([10.0, 0.0, 5.0]), np.array([10.0, 0.0, -5.0])
    i, t, _ = march_segment(tex, m, a, b, curved=True)
    src, tau = m.disc_source_and_tau(np.array([10.0, 0.0, 0.0]), (b - a) / np.linalg.norm(b - a))
    check("transmission = e^-tau", np.exp(-tau), t, rtol=1e-12)
    check("intensity = S (1 - e^-tau)", src * -np.expm1(-tau), i, rtol=1e-12)
    t_d, tau_p = d.at(10.0)
    check("tau of a perpendicular crossing ~ tau_perp x gas-frame path factor (>= 1)", True,
          bool(tau_p <= tau < 1.2 * tau_p))  # fmt: skip
    # source temperature: the bolometric radiance is sigma (g T)^4 / pi for some g near 1
    g = (src[3] / bolometric_intensity_si(1.0)) ** 0.25 / t_d
    check("observed temperature g T with g in (0.7, 1)", True, bool(0.7 < g < 1.0))
    check("colour = blackbody at g T", blackbody_xyz_lut(g * t_d, *LUT), src[:3], rtol=1e-6)
    for lo, hi, why in (((10.0, 0.0, 5.0), (10.0, 0.0, 1.0), "no crossing"),
                        ((80.0, 0.0, 5.0), (80.0, 0.0, -5.0), "beyond the disc")):  # fmt: skip
        i2, t2, _ = march_segment(tex, m, np.array(lo), np.array(hi), curved=True)
        check(f"{why}: unchanged", (0.0, 1.0), (float(np.abs(i2).max()), t2))


def test_doppler_lopsided():
    """Seen edge-on-ish, the side moving toward the camera is brighter (the real lopsided look
    Hiten chose)."""
    d = _surface()
    m = _model(d)
    e = np.array([0.0, -0.3, -1.0])
    e /= np.linalg.norm(e)
    # the camera sits toward -e (+y, +z); orbits are prograde about +z: at (+10, 0, 0) the gas
    # moves toward +y (toward the camera), at (-10, 0, 0) toward -y (away)
    toward = m.disc_source_and_tau(np.array([10.0, 0.0, 0.0]), e)[0][3]
    away = m.disc_source_and_tau(np.array([-10.0, 0.0, 0.0]), e)[0][3]
    check(f"approaching side brighter (bolometric ratio {toward / away:.2f})", True,
          bool(toward > 1.5 * away))  # fmt: skip


def test_no_disc_unchanged():
    m = dataclasses.replace(_model(None))
    tex = [_empty()]
    i, t, _ = march_segment(tex, m, np.array([10.0, 0.0, 5.0]), np.array([10.0, 0.0, -5.0]),
                            curved=True)  # fmt: skip
    check("no disc: nothing", (0.0, 1.0), (float(np.abs(i).max()), t))
    check("DiscSurface carries its spin", 0.9, _surface(spin=0.9).spin)
    check("an empty feed: no disc", None, disc_surface(dataclasses.replace(FEED, sigma=0.0), 6.0,
          50.0, (35.0, 50.0), 0.0))  # fmt: skip
    check("type", DiscSurface, type(_surface()))


def test_disc_mode_settings():
    import pytest

    from nebula.render.director import Shot, ShotError

    s = Shot.load("configs/shots/full_story_loop.toml")
    base = dict(s.disc)
    dataclasses.replace(
        s, disc={**base, "mode": "surface", "tau": 0.6, "fine_rings": 0.3}
    ).validate()
    for bad in ({"mode": "blob"}, {"mode": "surface", "tau": 0.0},
                {"mode": "surface", "fine_rings": 1.5}):  # fmt: skip
        with pytest.raises(ShotError):
            dataclasses.replace(s, disc={**base, **bad}).validate()
    with pytest.raises(ShotError):
        dataclasses.replace(s, colour="grey", disc={**base, "mode": "surface"}).validate()
