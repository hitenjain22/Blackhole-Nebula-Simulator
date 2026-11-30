"""Slow parts of a shot down (Hiten 2026-11-29: "all the camera movements that take place near the
black hole, let's slow them down ... show things off"). DECISIONS 2026-11-29.

A slow segment (a, b, k) makes the story-time stretch [a, b] of a shot last k times longer on
screen. Everything keyed in time moves together (camera, simulation days, nebula looks, camera
speed and roll windows, the fade), so the approved look is kept and only the pace changes. The
map from old to new video time is piecewise linear and increasing:

    T(t) = t + sum over segments (k - 1) * |[a, b] intersected with [0, t]|

Key times are mapped by T; durations attached to a key (ease_in after "from", ease_out before
"to", blend, fade_out at the end) are mapped as the length of their mapped interval. The shot
file is rewritten line by line so its comments (the decision history) stay.
"""

import re

import numpy as np


def time_map(t, segments):
    """New video time T(t) for old video time t (seconds); segments = [(a, b, k), ...] with
    a < b, k > 0, not overlapping."""
    t = np.asarray(t, float)
    out = t.copy()
    for a, b, k in segments:
        out = out + (k - 1.0) * np.clip(np.minimum(t, b) - a, 0.0, b - a)
    return out


def check_segments(segments) -> None:
    s = sorted(segments)
    for a, b, k in s:
        if not (b > a >= 0 and k > 0):
            raise ValueError(f"slow segment {(a, b, k)}: need 0 <= a < b and k > 0")
    for (_, b0, _), (a1, _, _) in zip(s, s[1:], strict=False):
        if a1 < b0:
            raise ValueError("slow segments overlap")


_KEY = re.compile(r"^(\s*)([A-Za-z_]+)(\s*=\s*)([-+0-9.eE]+)(.*)$")


def _fmt(x: float) -> str:
    return f"{round(float(x), 6):g}" if abs(x) < 1e5 else repr(float(x))


def retime_toml_text(text: str, segments) -> str:
    """The shot file's text with every time setting mapped (module docstring). Known time
    settings: top-level duration, fade_out; t in any [[...]] table; [camera_speed] from, to,
    ease_in, ease_out; [camera_roll] free_from, free_to, blend."""
    check_segments(segments)
    lines = text.split("\n")
    duration = None
    for ln in lines:
        m = _KEY.match(ln)
        if m and m.group(2) == "duration" and not m.group(1):
            duration = float(m.group(4))
            break
    if duration is None:
        raise ValueError("shot has no top-level duration")

    def T(x):  # noqa: N802
        return float(time_map(x, segments))

    section = ""
    speed, roll = {}, {}
    # first pass: collect [camera_speed]/[camera_roll] anchors (durations need them)
    for ln in lines:
        h = ln.strip()
        if h.startswith("["):
            section = h
            continue
        m = _KEY.match(ln)
        if m and section == "[camera_speed]":
            speed[m.group(2)] = float(m.group(4))
        if m and section == "[camera_roll]":
            roll[m.group(2)] = float(m.group(4))
    out, section = [], ""
    for ln in lines:
        h = ln.strip()
        if h.startswith("["):
            section = h
            out.append(ln)
            continue
        m = _KEY.match(ln)
        if not m:
            out.append(ln)
            continue
        key, v = m.group(2), float(m.group(4))
        new = None
        if section == "" and key == "duration":
            new = T(v)
        elif section == "" and key == "fade_out":
            new = T(duration) - T(duration - v)
        elif section.startswith("[[") and key == "t":
            new = T(v)
        elif section == "[camera_speed]" and key in ("from", "to"):
            new = T(v)
        elif section == "[camera_speed]" and key == "ease_in":
            new = T(speed["from"] + v) - T(speed["from"])
        elif section == "[camera_speed]" and key == "ease_out":
            new = T(speed["to"]) - T(speed["to"] - v)
        elif section == "[camera_roll]" and key in ("free_from", "free_to"):
            new = T(v)
        elif section == "[camera_roll]" and key == "blend":
            a0 = roll.get("free_from", 0.0)
            new = T(a0 + v) - T(a0)
        if new is None:
            out.append(ln)
        else:
            out.append(f"{m.group(1)}{key}{m.group(3)}{_fmt(new)}{m.group(5)}")
    return "\n".join(out)
