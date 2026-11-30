"""Slowing parts of a shot (render/retime.py; DECISIONS 2026-11-29)."""

from pathlib import Path

import numpy as np
import pytest

from nebula.render.director import Shot
from nebula.render.retime import retime_toml_text, time_map
from tests.helpers import check

ROOT = Path(__file__).resolve().parents[2]
SEGS = [(17.0, 41.0, 1.5), (72.0, 107.0, 1.5)]


def test_time_map():
    """Hand values: before the first segment unchanged; inside it stretched; after both, shifted
    by the total extra time (k - 1)(b - a) = 12 + 17.5."""
    t = np.array([0.0, 17.0, 29.0, 41.0, 50.0, 72.0, 107.0, 115.0])
    want = np.array([0.0, 17.0, 35.0, 53.0, 62.0, 84.0, 136.5, 144.5])
    check("retime: T(t) at hand points", want, time_map(t, SEGS), atol=1e-12)
    fine = np.linspace(0, 115, 10001)
    assert np.all(np.diff(time_map(fine, SEGS)) > 0)


def test_retimed_story_shot(tmp_path):
    """The approved story shot, slowed: loads and validates; every keyed time (camera, days,
    nebula keys) is T(old); keyed values unchanged; duration, fade, camera speed/roll windows
    mapped; the comment lines are all kept."""
    src = ROOT / "configs/shots/full_story_loop.toml"
    text = src.read_text()
    out = tmp_path / "slow.toml"
    out.write_text(retime_toml_text(text, SEGS))
    old, new = Shot.load(src), Shot.load(out)
    for name in ("camera", "time", "nebula_keys"):
        a, b = getattr(old, name), getattr(new, name)
        check(f"retime: [[{name}]] times", time_map([k["t"] for k in a], SEGS),
              np.array([k["t"] for k in b]), atol=1e-6)  # fmt: skip
        assert [{k: v for k, v in x.items() if k != "t"} for x in a] == [
            {k: v for k, v in x.items() if k != "t"} for x in b
        ]
    check("retime: duration", 144.5, new.duration, atol=1e-6)
    check("retime: fade_out (after the slow parts)", old.fade_out, new.fade_out, atol=1e-6)
    cs_old, cs_new = old.camera_speed, new.camera_speed
    check("retime: camera_speed from/to", time_map([cs_old["from"], cs_old["to"]], SEGS),
          np.array([cs_new["from"], cs_new["to"]]), atol=1e-6)  # fmt: skip
    check("retime: ease_in x1.5", 1.5 * cs_old["ease_in"], cs_new["ease_in"], atol=1e-6)
    check("retime: roll free_from", float(time_map(old.camera_roll["free_from"], SEGS)),
          new.camera_roll["free_from"], atol=1e-6)  # fmt: skip
    comments = [ln for ln in text.split("\n") if ln.lstrip().startswith("#")]
    assert comments == [ln for ln in out.read_text().split("\n") if ln.lstrip().startswith("#")]


def test_bad_segments():
    with pytest.raises(ValueError):
        retime_toml_text("duration = 10.0\n", [(5.0, 3.0, 2.0)])
    with pytest.raises(ValueError):
        retime_toml_text("duration = 10.0\n", [(1.0, 5.0, 2.0), (4.0, 6.0, 2.0)])
