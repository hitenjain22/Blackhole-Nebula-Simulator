"""Images of points near a non-spinning hole (physics.geodesics.schw_image_table /
schw_point_images; the lensed camera-path preview, Hiten 2026-11-24). Each found image is
checked against an independently traced ray (schw_ray_path): it must pass through the point."""

import numpy as np
from scipy.optimize import brentq

from nebula.physics.geodesics import schw_image_table, schw_point_images, schw_ray_path
from tests.helpers import check


def _miss(D, r, big_phi, psi, side):
    ang = big_phi if side > 0 else 2.0 * np.pi - big_phi
    _, pos = schw_ray_path(D, psi, 8000)
    return float(np.min(np.linalg.norm(pos - r * np.array([np.cos(ang), np.sin(ang)]), axis=1)) / r)


def test_images_lie_on_real_rays():
    D = 420.0
    tab = schw_image_table(D)
    rng = np.random.default_rng(3)
    n = 200
    r = 10 ** rng.uniform(np.log10(6.0), np.log10(2000.0), n)
    big_phi = rng.uniform(0.01, np.pi - 0.01, n)
    idx, psi, side = schw_point_images(tab, r, big_phi)
    miss = np.array(
        [_miss(D, r[i], big_phi[i], p, s) for i, p, s in zip(idx, psi, side, strict=True)]
    )
    prim = side > 0
    check("primary images: the ray passes the point (median miss / r)", 0.0,
          float(np.median(miss[prim])), atol=1e-3)  # fmt: skip
    check("primary images: worst miss / r", 0.0, float(miss[prim].max()), atol=1e-2)
    # secondary images sit just outside the shadow edge, where a point's position barely moves
    # its image: a looser check of position (the angle on screen is far more accurate)
    check("secondary images: median miss / r", 0.0, float(np.median(miss[~prim])), atol=1e-2)
    found = np.bincount(idx[prim], minlength=n) > 0
    check("a primary image for >= 97% of the points", True, bool(found.mean() >= 0.97))


def test_ring_of_a_source_behind_the_hole():
    """A point straight behind the hole (r 4000, camera at 420): its images on the two sides are
    mirror images (equal psi) and both rays pass through the point. (A weak-field Einstein
    radius is not a valid check this close: the exact ring for a source at infinity, 5.79 deg,
    already exceeds the weak-field 5.59 deg by 3.6%.)"""
    D, r = 420.0, 4000.0
    tab = schw_image_table(D)
    big_phi = np.pi - 1e-4
    _, psi, side = schw_point_images(tab, np.array([r]), np.array([big_phi]))
    p_plus, p_minus = psi[side > 0], psi[side < 0]
    check("one image on each side", (1, 1), (len(p_plus), len(p_minus)))
    check("mirror images: equal angles (relative)", float(p_plus[0]), float(p_minus[0]),
          rtol=1e-3)  # fmt: skip

    # on screen what matters is the viewing angle: compare with the exact one (the ray whose
    # outgoing branch crosses r at polar angle big_phi), 0.01 deg ~ 0.1 px at 480 px / 45 deg
    def phi_at_r(psi):
        phi, pos = schw_ray_path(D, psi, 40000)
        rr = np.hypot(pos[:, 0], pos[:, 1])
        k = int(np.argmin(rr))
        return float(np.interp(r, rr[k:], phi[k:])) - big_phi

    p = float(p_plus[0])
    exact = brentq(phi_at_r, p * 0.99, p * 1.01, xtol=1e-12)
    check("ring image angle vs the exact ray (deg)", np.degrees(exact), np.degrees(p), atol=0.01)
