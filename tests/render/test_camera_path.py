"""Over-the-pole camera paths (render/camera_path.py)."""

import numpy as np
import pytest

from nebula.render.camera_path import direction_curve, rotate_onto, transported_up, unit
from tests.helpers import check


def _loop(n=2000, tilt_deg=60.0):
    """A diagonal loop: a great circle through the poles' side, tilted tilt_deg from the
    vertical, sampled densely (camera directions from the hole), and its forward vectors."""
    th = np.linspace(0.0, 2.0 * np.pi * 0.9, n)
    tilt = np.radians(tilt_deg)
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.0, np.cos(tilt), np.sin(tilt)])
    pos = np.cos(th)[:, None] * a + np.sin(th)[:, None] * b
    return pos, -pos  # looking at the hole


def test_keys_are_hit_and_the_curve_is_unit():
    key_t = [0.0, 1.0, 2.0, 3.0, 4.0]
    keys = unit(np.array([[1, 0, 0.2], [0.3, 0.6, 0.9], [-0.4, 0.2, 1.0], [-1, -0.3, 0.4],
                          [-0.5, -1, -0.2]]))  # fmt: skip
    d = direction_curve(key_t, keys, key_t)
    check("direction curve passes through the keys", keys, d, atol=1e-12)
    t = np.linspace(0, 4, 401)
    check("direction curve is unit length", 1.0, np.linalg.norm(direction_curve(key_t, keys, t),
          axis=1), atol=1e-12)  # fmt: skip
    with pytest.raises(ValueError):
        direction_curve([0, 1], [[1, 0, 0], [-1, 0.01, 0]], [0.5])


def test_up_over_the_pole_stays_smooth_and_perpendicular():
    """A loop passing straight over the pole (tilt 90): up stays perpendicular to the view,
    unit, finite, and turns by at most ~ the view's own turn per frame (no snap at the pole)."""
    pos, fwd = _loop(tilt_deg=90.0)
    up = transported_up(fwd, up0=(0.0, 0.0, 1.0))
    check("up is unit and finite", 1.0, np.linalg.norm(up, axis=1), atol=1e-12)
    check("up perpendicular to the view", 0.0, np.abs(np.sum(up * fwd, axis=1)).max(), atol=1e-12)
    turn_view = np.arccos(np.clip(np.sum(fwd[1:] * fwd[:-1], 1), -1, 1))
    turn_up = np.arccos(np.clip(np.sum(up[1:] * up[:-1], 1), -1, 1))
    check("up never turns more than the view per frame (no snap)", True,
          bool(np.all(turn_up <= turn_view + 1e-9)))  # fmt: skip


def test_great_circle_transport_keeps_the_roll():
    """Along a great circle, parallel transport is a pure rotation about the circle's axis:
    the up vector keeps its angle to that axis (no roll drift)."""
    pos, fwd = _loop(tilt_deg=60.0)
    axis = unit(np.cross(pos[0], pos[10]))
    up = transported_up(fwd, up0=(0.0, 0.0, 1.0))
    check("angle between up and the loop's axis constant", 0.0,
          float(np.ptp(up @ axis)), atol=1e-9)  # fmt: skip


def test_rotate_onto():
    a, b = unit([1.0, 0.0, 0.0]), unit([0.0, 1.0, 0.0])
    check("rotate a onto b takes a to b", b, rotate_onto(a, b, a), atol=1e-15)
    check("the rotation axis is left alone", [0, 0, 1.0], rotate_onto(a, b, [0, 0, 1.0]),
          atol=1e-15)  # fmt: skip


def _loop_shot(tmp_path, roll="free_from = 2.0\nfree_to = 8.0\nblend = 3.0"):
    """A tiny shot (no simulation needed for the path) going over the north pole."""
    from nebula.render.director import Shot

    text = f"""name = "loop"
duration = 10.0
fps = 10
[[sources]]
run = "none"
[[camera]]
t = 0.0
r = 100.0
elev = 20.0
az = 0.0
[[camera]]
t = 4.0
r = 100.0
dir = [0.3, 0.2, 1.0]
[[camera]]
t = 6.0
r = 100.0
dir = [-0.6, -0.5, 0.7]
[[camera]]
t = 10.0
r = 100.0
elev = 15.0
az = 220.0
[[time]]
t = 0.0
day = 0.0
[[time]]
t = 10.0
day = 1.0
[camera_roll]
{roll}
"""
    f = tmp_path / "loop.toml"
    f.write_text(text)
    return Shot.load(f)


def test_director_loop_over_the_pole(tmp_path):
    """dir keys take the camera over the pole; inside the free window the up vector is carried
    along (perpendicular to the view, no snap); before the window it is world z (projected);
    every frame makes a valid Camera."""
    from nebula.render import director as D

    shot = _loop_shot(tmp_path)
    vt = np.arange(100) / 10.0
    tracks = {}
    _, pos, look, vfov, _ = D._sample(shot, vt, tracks)
    elev = np.degrees(np.arcsin(pos[:, 2] / np.linalg.norm(pos, axis=1)))
    check("the path goes beyond 80 deg elevation (over the pole)", True, bool(elev.max() > 80))
    fwd = look - pos
    up = D.camera_up(shot, vt, fwd)
    f = fwd / np.linalg.norm(fwd, axis=1, keepdims=True)
    check("up perpendicular to the view, all frames", 0.0, float(np.abs(np.sum(up * f, 1)).max()),
          atol=1e-12)  # fmt: skip
    turn = np.degrees(np.arccos(np.clip(np.sum(up[1:] * up[:-1], 1), -1, 1)))
    roll = D.hand_over_roll(shot, vt, fwd)
    # the roll back to world up (~157 deg here) spread over the 3-s hand-over with a smoothstep
    # (peak rate 1.5x the mean): <= 1.5 x 157 / 30 frames ~ 8 deg per frame, plus the view's own
    # turn (< ~10 deg per frame on this fast test path)
    check(f"up turns smoothly (< 20 deg per 0.1 s frame; hand-over roll {roll:.0f} deg)", True,
          bool(turn.max() < 20.0))  # fmt: skip
    world = np.array([0.0, 0.0, 1.0]) - f[:15] @ np.array([0.0, 0.0, 1.0])[:, None] * f[:15]
    world = world / np.linalg.norm(world, axis=1, keepdims=True)
    check("before the window: world up", world, up[:15], atol=1e-12)
    plan = D.FramePlan(vt, vt, pos, look, vfov, np.zeros(100), up=up)
    cams = [plan.camera(i, 32, 18) for i in range(100)]
    check("a valid camera every frame", 100, len(cams))


def test_shots_without_the_new_settings_are_unchanged():
    from nebula.render import director as D

    s = D.Shot.load("configs/shots/full_story.toml")
    check("no [camera_roll]: no up vectors (world z as before)", None,
          D.camera_up(s, np.arange(5.0), np.ones((5, 3))))  # fmt: skip
    check("no [camera_roll]: roll weight 0", 0.0, float(D.roll_weight(s, np.arange(100.0)).max()))


def test_smooth_curve_passes_keys_without_braking():
    """The C2 curve passes through the keys, and unlike PCHIP keeps moving through a key where
    a component turns around (the loop's stops at 89 / 93 / 96.5 / 100.5 s)."""
    from nebula.render.camera_path import angular_speed, smooth_direction_curve

    key_t = [0.0, 1.0, 2.0, 3.0, 4.0]
    keys = unit(np.array([[1, 0, 0.2], [0.3, 0.6, 0.9], [-0.4, 0.2, 1.0], [-1, -0.3, 0.4],
                          [-0.5, -1, -0.2]]))  # fmt: skip
    c = smooth_direction_curve(key_t, keys)
    check("smooth curve passes through the keys", keys, c(key_t), atol=1e-12)
    pchip = angular_speed(lambda t: direction_curve(key_t, keys, t), [1.0, 2.0, 3.0])
    smooth = angular_speed(c, [1.0, 2.0, 3.0])
    name = f"no braking at inner keys (smooth {np.round(smooth, 1)}, PCHIP {np.round(pchip, 1)})"
    check(name, True, bool(smooth.min() > 0.6 * smooth.max()))


def test_retime_steady_speed_and_continuous_edges():
    from nebula.render.camera_path import angular_speed, retime, smooth_direction_curve

    key_t = [0.0, 2.0, 5.0, 7.0, 9.0, 12.0, 14.0]
    keys = unit(np.array([[1, 0, 0.3], [0.8, 0.5, 0.5], [0.2, 0.4, 1.0], [-0.5, -0.1, 0.9],
                          [-0.4, -0.9, 0.3], [0.5, -0.8, 0.4], [0.9, -0.3, 0.3]]))  # fmt: skip
    c = smooth_direction_curve(key_t, keys)
    tau_of_t, v_c, v_in, v_out = retime(c, 2.0, 12.0, 2.0, 2.0)
    t = np.linspace(2.0, 12.0, 4001)
    d = c(tau_of_t(t))
    sp = np.degrees(np.arccos(np.clip(np.sum(d[1:] * d[:-1], 1), -1, 1))) / (t[1] - t[0])
    tm = 0.5 * (t[1:] + t[:-1])
    cruise = (tm > 4.0) & (tm < 10.0)
    check("cruise: steady angular speed (relative spread)", 0.0,
          float(np.ptp(sp[cruise]) / v_c), atol=1e-3)  # fmt: skip
    check("no dip anywhere in the window", True,
          bool(sp.min() > 0.99 * min(v_in, v_out, v_c)))  # fmt: skip
    check("window starts and ends where the curve does (tau = t at the edges)",
          [2.0, 12.0], tau_of_t(np.array([2.0, 12.0])), atol=1e-9)  # fmt: skip
    check("speed continuous at the edges: arrival", float(angular_speed(c, [2.0])[0]),
          float(sp[0]), rtol=0.01)  # fmt: skip
    check("speed continuous at the edges: leaving", float(angular_speed(c, [12.0])[0]),
          float(sp[-1]), rtol=0.01)  # fmt: skip


def test_loop_shot_has_no_stops():
    """configs/shots/full_story_loop.toml: steady speed through the loop; the camera passes
    under the disc (Hiten 2026-11-26: "goes under it to show ... the accretion disk flipping")
    and stays there, upside down, zooming out to the end (Hiten 2026-11-27: no flip back to
    the start angle; replaces the old "comes back to the start angle" check)."""
    from nebula.render.director import Shot, _direction_path, hand_over_roll, path_parameter

    s = Shot.load("configs/shots/full_story_loop.toml")
    c = _direction_path(s)
    t = np.arange(78.0, 115.0, 0.05)
    d = c(path_parameter(s, t, c))
    sp = np.degrees(np.arccos(np.clip(np.sum(d[1:] * d[:-1], 1), -1, 1))) / 0.05
    tm = 0.5 * (t[1:] + t[:-1])
    mid = (tm > 82.5) & (tm < 100.0)
    check("loop: steady speed 82-100 s (relative spread)", 0.0,
          float(np.ptp(sp[mid]) / sp[mid].mean()), atol=1e-2)  # fmt: skip
    elev = np.degrees(np.arcsin(np.clip(d[:, 2], -1, 1)))
    check("loop goes under the disc: lowest elevation below -40 deg", True, elev.min() < -40.0)
    check("stays under the disc from 103.5 s to the end (max elevation < -40)", True,
          bool(elev[t >= 103.5].max() < -40.0))  # fmt: skip
    vt = np.arange(0.0, s.duration, 1.0 / s.fps)
    pos = c(path_parameter(s, vt, c))
    check("no roll back to world up at the end (deg)", 0.0,
          hand_over_roll(s, vt, -pos), atol=0.0)  # fmt: skip


def test_camera_speed_settings_checked(tmp_path):
    from nebula.render.director import ShotError

    _loop_shot(tmp_path)  # writes loop.toml (dir keys at 0, 4, 6, 10 s)
    base = (tmp_path / "loop.toml").read_text()
    cases = (("from = 1.0\nto = 8.0", "key times"), ("from = 4.0\nto = 6.0\nease_in = 3.0", "ease"),
             ("from = 4.0\nto = 6.0\nspeed = 2.0", "unknown"))  # fmt: skip
    from nebula.render.director import Shot

    for bad, msg in cases:
        f = tmp_path / "s.toml"
        f.write_text(base + f"\n[camera_speed]\n{bad}\n")
        with pytest.raises(ShotError, match=msg):
            Shot.load(f)
    f.write_text(base + "\n[camera_speed]\nfrom = 4.0\nto = 10.0\nease_in = 1.0\n")
    check("a valid [camera_speed] loads", True, Shot.load(f).camera_speed is not None)
