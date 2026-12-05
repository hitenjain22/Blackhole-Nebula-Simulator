"""The nebula pulled out by the cloud (render/nebula_drag.py; DECISIONS 2026-11-30 "nebula
drag"): the flow, its backward map (fast copy against the reference), the map grid, and the
GPU's drag sampling against the CPU reference (gas_march.wgsl #if NEB)."""

import math

import numpy as np
import pytest

from nebula.render import nebula_drag as ND
from tests.helpers import check

SIG = 300.0
CFG = ND.DragConfig(sigma=SIG, stop_day=80.0)


def _path():
    """A cloud falling from (5000, 0, 0) on a curve (starts slowly, speeds up), days 0-90."""
    days = np.linspace(0.0, 90.0, 46)
    s = (days / 90.0) ** 2
    c = np.stack([5000.0 - 3600.0 * s, 360.0 * np.sin(np.pi * s), 40.0 * s], axis=1)
    return ND.path_table(days, c, 90.0)


@pytest.fixture(scope="module")
def tab():
    return _path()


def test_flow_moves_with_the_cloud_and_keeps_volumes():
    c, u = np.array([10.0, -20.0, 5.0]), np.array([30.0, -12.0, 7.0])
    check("drag flow: v = U at the cloud's centre", u, ND.flow_reference(c[None], c, u, SIG)[0],
          rtol=1e-14)  # fmt: skip
    rng = np.random.default_rng(1)
    x = c + rng.normal(size=(200, 3)) * SIG
    h = 1e-3 * SIG
    div = np.zeros(len(x))
    for a in range(3):
        dx = np.zeros(3)
        dx[a] = h
        div += (ND.flow_reference(x + dx, c, u, SIG)[:, a]
                - ND.flow_reference(x - dx, c, u, SIG)[:, a]) / (2 * h)  # fmt: skip
    check("drag flow: divergence 0 (/ (|U| / sigma))", 0.0,
          float(np.abs(div).max() / (np.linalg.norm(u) / SIG)), atol=1e-6)  # fmt: skip
    far = c + np.array([6.0 * SIG, 0.0, 0.0])
    check("drag flow: still beyond 6 sigma (/ |U|)", 0.0,
          float(np.linalg.norm(ND.flow_reference(far[None], c, u, SIG)) / np.linalg.norm(u)),
          atol=1e-6)  # fmt: skip


def test_backward_map_fast_matches_reference(tab):
    rng = np.random.default_rng(2)
    c, _ = ND.at(tab, 50.0)
    p = c + rng.normal(size=(300, 3)) * 2 * SIG
    steps = ND.schedule(tab, 50.0, CFG)
    ref = ND.backward_map_reference(p, tab, steps, SIG)
    fast = ND.backward_map_fast(p, tab, steps, SIG)
    check("drag map: Numba = NumPy reference (/ sigma)", 0.0,
          float(np.abs(fast - ref).max() / SIG), atol=1e-12)  # fmt: skip
    moved = np.linalg.norm(ref - p, axis=1)
    check("drag map: material near the cloud moved > 1,000 units", True,
          bool(moved.max() > 1000.0))  # fmt: skip


def test_backward_map_keeps_volumes_and_inverts(tab):
    """det dX0/dp = 1 (the flow keeps volumes) and following the flow forward from X0 comes
    back to p (RK4 with the schedule reversed)."""
    steps = ND.schedule(tab, 60.0, CFG)
    c, _ = ND.at(tab, 60.0)
    rng = np.random.default_rng(3)
    p = c + rng.normal(size=(40, 3)) * SIG
    h = 1e-3 * SIG
    jac = np.zeros((len(p), 3, 3))
    for a in range(3):
        dx = np.zeros(3)
        dx[a] = h
        jac[:, :, a] = (ND.backward_map_fast(p + dx, tab, steps, SIG)
                        - ND.backward_map_fast(p - dx, tab, steps, SIG)) / (2 * h)  # fmt: skip
    det = np.linalg.det(jac)
    check("drag map: volume kept (det dX0/dp = 1)", 1.0, det, atol=1e-4)
    check("drag map: and the material is stretched (some |dX0/dp| far from 1)", True,
          bool(np.abs(np.linalg.svd(jac, compute_uv=False) - 1.0).max() > 0.5))  # fmt: skip
    x0 = ND.backward_map_fast(p, tab, steps, SIG)
    # forward: dx/dt = +v, RK4 over the schedule from day 0 up to day t
    x = x0.copy()
    up = steps[::-1]
    for t, t1 in zip(up[:-1], up[1:], strict=True):
        hh = t1 - t

        def v(xx, tt):
            cc, uu = ND.at(tab, tt)
            return ND.flow_reference(xx, cc, uu, SIG)

        k1 = v(x, t)
        k2 = v(x + 0.5 * hh * k1, t + 0.5 * hh)
        k3 = v(x + 0.5 * hh * k2, t + 0.5 * hh)
        k4 = v(x + hh * k3, t + hh)
        x = x + hh / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    check("drag map: forward from X0 returns to p (/ sigma)", 0.0,
          float(np.abs(x - p).max() / SIG), atol=1e-4)  # fmt: skip


def test_map_grid_and_sampling(tab):
    dm = ND.build_map(tab, 60.0, CFG)
    check("drag map: none on day 0", True, ND.build_map(tab, 0.0, CFG) is None)
    steps = ND.schedule(tab, 60.0, CFG)
    i, j, k = 12, 20, 9
    node = dm.lo + np.array([i, j, k]) * dm.cell
    want = ND.backward_map_fast(node[None], tab, steps, SIG)[0]
    check("drag map: node value = the map there (float32, / sigma)", 0.0,
          float(np.abs(ND.source(dm, node) - want).max() / SIG), atol=1e-5)  # fmt: skip
    mid = dm.lo + np.array([i + 0.5, j, k]) * dm.cell
    avg = 0.5 * (dm.x0[k, j, i].astype(float) + dm.x0[k, j, i + 1])
    check("drag map: halfway between nodes = their mean", 0.0,
          float(np.abs(ND.source(dm, mid) - avg).max()), atol=1e-9)  # fmt: skip
    # the box's faces: X0 = p there (the flow moved nothing that far from the path)
    face = []
    n0, n1, n2 = dm.dims
    for kk in (0, n2 - 1):
        for jj in range(0, n1, 5):
            for ii in range(0, n0, 5):
                pt = dm.lo + np.array([ii, jj, kk]) * dm.cell
                face.append(np.linalg.norm(dm.x0[kk, jj, ii] - pt))
    check("drag map: the box's faces are not moved (< 1 unit)", True, bool(max(face) < 1.0))
    far = dm.lo - 10.0
    check("drag map: outside the box X0 = p", 0.0, float(np.abs(ND.source(dm, far) - far).max()),
          atol=0)  # fmt: skip


def test_map_matches_the_exact_flow_in_both_frames(tab):
    """The gridded map (world frame and a frame turned by 30 deg, render/spin_frame.py) against
    the exact backward map at random points: within one nebula voxel (24 units, the default
    VolumeConfig.voxel; the map's error is then invisible)."""
    a = math.radians(30.0)
    rot = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    c, _ = ND.at(tab, 55.0)
    rng = np.random.default_rng(5)
    p = c + rng.normal(size=(200, 3)) * SIG
    exact = ND.backward_map_fast(p, tab, ND.schedule(tab, 55.0, CFG), SIG)
    dm_w = ND.build_map(tab, 55.0, CFG)
    dm_r = ND.build_map(tab, 55.0, CFG, rot=rot)
    err_w = np.linalg.norm(np.array([ND.source(dm_w, q) for q in p]) - exact, axis=1)
    err_r = np.linalg.norm(np.array([ND.source(dm_r, rot @ q) for q in p]) - exact @ rot.T,
                           axis=1)  # fmt: skip
    check("drag map: gridded = exact, world frame (units)", 0.0, float(err_w.max()), atol=24.0)
    check("drag map: gridded = exact, turned frame (units)", 0.0, float(err_r.max()), atol=24.0)
    check("drag map: and typically far better (median < 1 unit)", True,
          bool(np.median(err_w) < 1.0 and np.median(err_r) < 1.0))  # fmt: skip


def test_keep_fades_with_distance_moved():
    dm = ND.DragMap(np.zeros(3), 1.0, np.zeros((2, 2, 2, 3), np.float32), 1500.0, 4000.0)
    p = np.zeros(3)
    check("drag fade: kept below fade_from", 1.0, ND.keep(dm, p, [1000.0, 0, 0]), atol=0)
    check("drag fade: half way", 0.5, ND.keep(dm, p, [2750.0, 0, 0]), rtol=1e-12)
    check("drag fade: gone beyond fade_to", 0.0, ND.keep(dm, p, [5000.0, 0, 0]), atol=0)


def test_box_distance():
    """The distance to the map's box: 0 inside, the gap to the nearest face or edge outside
    (the march's step cap, nebula_volume / nebula_layers step_limit)."""
    dm = ND.DragMap(np.array([0.0, 0.0, 0.0]), 1.0, np.zeros((5, 4, 3, 3), np.float32), 1.0, 2.0)
    hi = np.array([2.0, 3.0, 4.0])  # (n - 1) cell per axis, dims (3, 4, 5)
    check("drag box: 0 inside", 0.0, ND.box_distance(dm, hi / 2), atol=0)
    check("drag box: past a face", 1.5, ND.box_distance(dm, [1.0, 4.5, 2.0]), rtol=1e-12)
    check("drag box: past an edge", math.hypot(3.0, 4.0),
          ND.box_distance(dm, [-3.0, 1.0, 8.0]), rtol=1e-12)  # fmt: skip
