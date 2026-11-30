"""Tilted spin axis in the renderer (render/spin_frame.py; DECISIONS 2026-11-29)."""

import numpy as np
import pytest

from nebula.render.camera import Camera
from nebula.render.gasgrid import LogSphericalGrid
from nebula.render.gpu_march import OUT_SKY_DIR, render_gas, upload_scene
from nebula.render.march import GreyBlackbody, texture_from_fields
from nebula.render.spin_frame import rotate_camera, spin_axis, world_to_hole
from nebula.render.starfield import (
    StarFieldConfig,
    build_cube_map,
    texel_directions,
    texel_solid_angles,
)
from tests.helpers import check


@pytest.mark.parametrize("tilt, phi", [(30.0, 0.0), (30.0, 40.0), (90.0, 90.0), (150.0, 200.0)])
def test_rotation_takes_spin_to_z(tilt, phi):
    r = world_to_hole(tilt, phi)
    check(f"spin frame: R j = z (tilt {tilt:g}, phi {phi:g})", np.array([0.0, 0.0, 1.0]),
          r @ spin_axis(tilt, phi), atol=1e-14)  # fmt: skip
    check("spin frame: R orthonormal", np.eye(3), r @ r.T, atol=1e-14)
    check("spin frame: det R = 1", 1.0, float(np.linalg.det(r)), atol=1e-14)


def test_zero_tilt_is_identity():
    check("spin frame: tilt 0 = identity", np.eye(3), world_to_hole(0.0, 123.0), atol=0)


def test_rotated_camera_sees_rotated_directions():
    """Each pixel of the turned camera looks along R times the original pixel's direction."""
    cam = Camera(position=(300.0, -40.0, 90.0), look_at=(10.0, 5.0, 0.0), up=(0.1, 0.2, 1.0),
                 vfov_deg=40.0, width=64, height=36)  # fmt: skip
    r = world_to_hole(30.0, 25.0)
    rc = rotate_camera(cam, r)
    px, py = np.meshgrid(np.arange(64) + 0.5, np.arange(36) + 0.5)
    want = cam.directions(px, py) @ r.T
    check("spin frame: camera pixel directions", 0.0,
          float(np.abs(rc.directions(px, py) - want).max()), atol=1e-12)  # fmt: skip


def _centroid(cube, size):
    """Light-weighted mean direction of a cube map: sum of direction x radiance x the texel's
    solid angle (texels near face corners cover less sky)."""
    faces = cube.faces if hasattr(cube, "faces") else cube
    omega = texel_solid_angles(size)
    tot = np.zeros(3)
    for f in range(6):
        d = texel_directions(f, size)
        w = np.asarray(faces[f], float).mean(-1) * omega
        tot += (d * w[..., None]).reshape(-1, 3).sum(0)
    return tot / np.linalg.norm(tot)


def test_sky_turns_with_the_frame():
    """Baked in the hole's frame the sky's light centroid (the band's bulge and its stars)
    moves to R times its world direction (stars, band); tilt 0 bakes the same sky as before."""
    size = 128
    base = dict(n_stars=4000, face_size=size, band_style="galaxy")
    r = world_to_hole(30.0, 0.0)
    plain = build_cube_map(StarFieldConfig(**base))
    turned = build_cube_map(StarFieldConfig(**base, rotation=tuple(map(tuple, r))))
    c0, c1 = _centroid(plain, size), _centroid(turned, size)
    check("spin frame: sky centroid turns by R (rad)", 0.0,
          float(np.arccos(np.clip(c1 @ (r @ c0), -1, 1))), atol=0.02)  # fmt: skip
    check("spin frame: and really moved (rad)", True,
          bool(np.arccos(np.clip(c1 @ c0, -1, 1)) > 0.2))  # fmt: skip


def test_shadow_turns_with_the_spin_axis():
    """GPU, spin a = 0.9 (KERR shader): the camera looks along -x at the hole. Tilting the spin
    by 90 deg about the view axis (tilt 90, azimuth 90: j = +y) must turn the (D-shaped, offset)
    shadow by exactly 90 deg in the picture: the square pixel grid maps onto itself."""
    g = LogSphericalGrid()
    scene = upload_scene([texture_from_fields(g, np.full(g.shape, 1e-30), np.full(g.shape, 1e4))],
                         GreyBlackbody(kappa=1.0))  # fmt: skip
    cam = Camera(position=(40.0, 0.0, 0.0), look_at=(0.0, 0.0, 0.0), up=(0.0, 0.0, 1.0),
                 vfov_deg=26.0, width=96, height=96)  # fmt: skip
    m0 = render_gas(cam, scene, n_sub=1, out_mode=OUT_SKY_DIR, spin=0.9)[0][..., 3] < 0.5
    rc = rotate_camera(cam, world_to_hole(90.0, 90.0))
    m1 = render_gas(rc, scene, n_sub=1, out_mode=OUT_SKY_DIR, spin=0.9)[0][..., 3] < 0.5
    n = m0.sum()
    best = min(int((m1 != np.rot90(m0, k)).sum()) for k in (1, 3))
    unturned = int((m1 != m0).sum())
    print(f"    shadow {n} px; differs from the 90 deg turn by {best}, from no turn by {unturned}")
    check("spin frame: shadow = 90 deg turn (share of shadow px)", 0.0, best / n, atol=0.005)
    check("spin frame: the turn is visible (no-turn differs > 3%)", True, unturned / n > 0.03)
