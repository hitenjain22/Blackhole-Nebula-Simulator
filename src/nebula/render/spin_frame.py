"""A tilted spin axis for the renderer (DECISIONS 2026-11-29: spin a = 0.9 tilted 30 deg to the
cloud's orbit, which stays in the x-y plane so the approved camera paths still fit).

The light rays (kerr_rays.py, the KERR shader) put the spin on +z. With the spin along
j = (sin t cos f, sin t sin f, cos t) (t = spin_tilt, f = spin_phi, the same angles as the
Phantom run's nebula_spin_tilt / nebula_spin_phi) each frame is rendered in the hole's own
frame: world vectors are turned by R (R j = +z: the rotation by t about the axis j x z) -
camera position, aim and up, gas positions and velocities, the render-time disc, box centres -
and the sky is baked with directions turned the same way (starfield.StarFieldConfig.rotation).
A rotation changes no lengths or angles, so the picture is the same as rendering the world
frame around a hole whose spin points along j. tilt = 0 is the identity: no change at all.

Look-only side effect (labelled): the shader's colour-variety noise is keyed to position, so
its random pattern is drawn in the hole frame (a different, equally random texture).
"""

import numpy as np

from nebula.render.camera import Camera


def spin_axis(tilt_deg: float, phi_deg: float = 0.0) -> np.ndarray:
    """Unit spin direction j for a tilt from +z and an azimuth from +x (degrees)."""
    t, f = np.radians(tilt_deg), np.radians(phi_deg)
    return np.array([np.sin(t) * np.cos(f), np.sin(t) * np.sin(f), np.cos(t)])


def world_to_hole(tilt_deg: float, phi_deg: float = 0.0) -> np.ndarray:
    """Rotation matrix R (3, 3) with R j = +z (Rodrigues' formula about j x z); the identity
    for tilt 0."""
    j = spin_axis(tilt_deg, phi_deg)
    axis = np.cross(j, [0.0, 0.0, 1.0])
    s = np.linalg.norm(axis)
    if s < 1e-15:
        return np.eye(3) if j[2] > 0 else np.diag([1.0, -1.0, -1.0])
    k = axis / s
    c = float(j[2])
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + s * kx + (1.0 - c) * kx @ kx


def rotate_camera(cam: Camera, rot: np.ndarray) -> Camera:
    """The same camera with its position, aim and up turned by rot (pixels see the same scene
    turned by rot)."""

    def turn(v):
        return tuple(float(c) for c in rot @ np.asarray(v, float))

    return Camera(position=turn(cam.position), look_at=turn(cam.look_at), up=turn(cam.up),
                  vfov_deg=cam.vfov_deg, width=cam.width, height=cam.height)  # fmt: skip
