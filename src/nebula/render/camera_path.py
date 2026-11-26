"""Camera paths that can pass over the hole's poles (Hiten 2026-11-23: a diagonal loop around
and over the hole, so the disc's lensed halo opens into a ring from above and the disc seems to
flip). Pure geometry, no rendering.

Today's [[camera]] keys use elevation and azimuth with |elev| <= 80 and a world-z "up": at a
pole the azimuth is undefined and the picture would spin. Here a path is given by directions
(unit vectors from the target to the camera) at keyframe times instead:

- ``direction_curve``: the directions at any times, from a monotone cubic (PCHIP) through each
  component of the keyframe vectors, normalised. Smooth (continuous slope) and passes through
  the keys exactly. Consecutive keys must be < 120 degrees apart (otherwise the interpolated
  vector can pass near zero).
- ``transported_up``: the camera's up vector carried along the path by parallel transport:
  each frame's up is the previous one turned by the rotation that takes the previous view
  direction to the new one (Rodrigues' formula), then made exactly perpendicular. The picture
  never snaps, also straight above the hole; the horizon rolls smoothly as the camera goes
  over, which is what makes the disc seem to flip. Over a closed loop that is not a great
  circle the up vector comes back turned (holonomy); paths here are open shots.
- ``smooth_direction_curve`` and ``retime`` (Hiten 2026-11-24: the loop "comes to a stop"
  over the hole and on the diagonal): PCHIP sets a component's slope to zero at every key
  where that component turns around, so the camera braked at 89, 93, 96.5 and 100.5 s. The
  smooth curve is a cubic spline with continuous curvature (C2) through the same keys; the
  camera then moves along it at a steady angular speed (arc-length re-timing, e.g. R. Parent,
  "Computer Animation", ch. 3), easing from the speed it arrives with to the cruise speed and
  from the cruise speed to the speed it leaves with (smoothstep ramps), so speed and direction
  of motion are continuous where the re-timed window meets the rest of the shot.
"""

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

MAX_KEY_ANGLE_DEG = 120.0


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def direction_curve(key_t, key_dirs, t) -> np.ndarray:
    """Unit directions (len(t), 3) through the keyframe directions (normalised first)."""
    key_t = np.asarray(key_t, float)
    d = unit(np.asarray(key_dirs, float))
    if len(key_t) != len(d) or len(d) < 2:
        raise ValueError("need matching times and at least two direction keys")
    ang = np.degrees(np.arccos(np.clip(np.sum(d[1:] * d[:-1], axis=1), -1.0, 1.0)))
    if np.any(ang >= MAX_KEY_ANGLE_DEG):
        k = int(np.argmax(ang))
        raise ValueError(f"direction keys {k} and {k + 1} are {ang[k]:.0f} deg apart "
                         f"(< {MAX_KEY_ANGLE_DEG:.0f}: add a key between them)")  # fmt: skip
    return unit(PchipInterpolator(key_t, d, axis=0, extrapolate=False)(np.asarray(t, float)))


def rotate_onto(a, b, v):
    """v turned by the smallest rotation taking unit vector a onto unit vector b (Rodrigues);
    a == b leaves v unchanged; a == -b is undefined (raises)."""
    a, b, v = (np.asarray(x, float) for x in (a, b, v))
    axis = np.cross(a, b)
    s, c = np.linalg.norm(axis), float(a @ b)
    if s < 1e-12:
        if c > 0:
            return v.copy()
        raise ValueError("view direction reversed in one frame: path too fast")
    k = axis / s
    return v * c + np.cross(k, v) * s + k * (k @ v) * (1.0 - c)


def transported_up(forward, up0=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Up vectors (n, 3), perpendicular to each forward (n, 3) view direction, carried along
    by parallel transport from up0 (projected off the first forward direction)."""
    f = unit(np.asarray(forward, float))
    up = np.asarray(up0, float) - (np.asarray(up0, float) @ f[0]) * f[0]
    if np.linalg.norm(up) < 1e-6:
        raise ValueError("up0 is parallel to the first view direction")
    out = np.empty_like(f)
    out[0] = up / np.linalg.norm(up)
    for k in range(1, len(f)):
        u = rotate_onto(f[k - 1], f[k], out[k - 1])
        u = u - (u @ f[k]) * f[k]
        out[k] = u / np.linalg.norm(u)
    return out


def _check_keys(key_t, d):
    if len(key_t) != len(d) or len(d) < 2:
        raise ValueError("need matching times and at least two direction keys")
    ang = np.degrees(np.arccos(np.clip(np.sum(d[1:] * d[:-1], axis=1), -1.0, 1.0)))
    if np.any(ang >= MAX_KEY_ANGLE_DEG):
        k = int(np.argmax(ang))
        raise ValueError(f"direction keys {k} and {k + 1} are {ang[k]:.0f} deg apart "
                         f"(< {MAX_KEY_ANGLE_DEG:.0f}: add a key between them)")  # fmt: skip


def smooth_direction_curve(key_t, key_dirs):
    """Callable tau -> unit directions (len(tau), 3): a cubic spline with continuous curvature
    ("natural" ends) through each component of the keyframe directions, normalised; passes
    through the keys exactly. No braking at a component's turning keys (module notes)."""
    key_t = np.asarray(key_t, float)
    d = unit(np.asarray(key_dirs, float))
    _check_keys(key_t, d)
    sp = CubicSpline(key_t, d, axis=0, bc_type="natural")
    return lambda tau: unit(sp(np.atleast_1d(np.asarray(tau, float))))


def angular_speed(curve, tau, h: float = 1e-3) -> np.ndarray:
    """|d direction / d tau| [degrees per unit tau] of a direction curve, central differences."""
    tau = np.atleast_1d(np.asarray(tau, float))
    a, b = curve(tau - h), curve(tau + h)
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=1), -1.0, 1.0))) / (2.0 * h)


def _ramp_integral(x):
    """Integral of smoothstep from 0 to x (x in [0, 1]): x^3 - x^4 / 2."""
    return x**3 - 0.5 * x**4


def retime(curve, t0: float, t1: float, ease_in: float, ease_out: float, n: int = 20001):
    """Re-time a direction curve inside [t0, t1] (curve parameter tau = video time outside):
    returns (tau_of_t, cruise speed [deg/s], arrival speed, leaving speed). The angle travelled
    S(t) follows a speed that ramps by smoothstep from the curve's own speed at t0 to a constant
    cruise over ``ease_in`` s and from the cruise to the curve's speed at t1 over the last
    ``ease_out`` s; the cruise is set so that S(t1) = the whole angle from tau t0 to t1."""
    tau = np.linspace(t0, t1, n)
    d = curve(tau)
    seg = np.degrees(np.arccos(np.clip(np.sum(d[1:] * d[:-1], axis=1), -1.0, 1.0)))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total, dur = float(s[-1]), t1 - t0
    v_in, v_out = (float(v) for v in angular_speed(curve, [t0, t1]))
    if ease_in < 0 or ease_out < 0 or ease_in + ease_out > dur:
        raise ValueError("need ease_in, ease_out >= 0 and ease_in + ease_out <= the window")
    v_c = (total - 0.5 * (v_in * ease_in + v_out * ease_out)) / (dur - 0.5 * (ease_in + ease_out))
    if v_c <= 0:
        raise ValueError("the window is too long for its path: the cruise speed would be <= 0")
    s_in = v_in * ease_in + (v_c - v_in) * ease_in * 0.5
    t_out = dur - ease_out

    def travelled(t):
        u = np.clip(np.asarray(t, float) - t0, 0.0, dur)
        x_in = np.clip(u / ease_in, 0.0, 1.0) if ease_in > 0 else np.ones_like(u)
        first = v_in * u + (v_c - v_in) * ease_in * _ramp_integral(x_in)
        mid = s_in + v_c * (u - ease_in)
        w = u - t_out
        x_out = np.clip(w / ease_out, 0.0, 1.0) if ease_out > 0 else np.zeros_like(u)
        last = (
            s_in
            + v_c * (t_out - ease_in)
            + v_c * w
            + (v_out - v_c) * ease_out * _ramp_integral(x_out)
        )
        return np.where(u <= ease_in, first, np.where(u <= t_out, mid, last))

    def tau_of_t(t):
        return np.interp(travelled(t), s, tau)

    return tau_of_t, v_c, v_in, v_out
