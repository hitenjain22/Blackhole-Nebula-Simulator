"""The 3D nebula arm (render/nebula3d.py) and its plumbing: merging a cached deposit into a box
(gasgrid.merge_grids) and detail boxes together with bricks (snapshot_scene). DECISIONS
2026-11-29; docs/research/nebula3d_plan.md."""

import numpy as np
import pytest

from nebula.render.bricks import BrickLattice
from nebula.render.gasgrid import CartesianBox, LogSphericalGrid, deposit_box, merge_grids
from nebula.render.nebula3d import Nebula3DConfig, bounding_box, sample
from nebula.render.snapshot_scene import textures_from_particles
from tests.helpers import check


def _particles(rng, n, centre, spread, tagged):
    x = centre + rng.normal(size=(n, 3)) * spread
    h = rng.uniform(2.0, 6.0, n)
    t = rng.uniform(5e3, 5e4, n)
    v = rng.normal(size=(n, 4 if tagged else 3)) * 0.01
    if tagged:
        v[:, 3] = rng.uniform(0, 1, n)
    return x, h, t, v


@pytest.mark.parametrize("tags", [(True, True), (True, False)])
def test_merge_equals_joint_deposit(tags):
    """Depositing A and B separately and merging = depositing A and B together (float32)."""
    rng = np.random.default_rng(4)
    box = CartesianBox(centre=(0.0, 0.0, 0.0), size=80.0, n=40)
    xa, ha, ta, va = _particles(rng, 600, np.zeros(3), 12.0, tags[0])
    xb, hb, tb, vb = _particles(rng, 400, np.array([5.0, -3.0, 2.0]), 9.0, tags[1])
    ga = deposit_box(xa, ha, 2.0, ta, va, box)
    gb = deposit_box(xb, hb, 3.0, tb, vb, box)
    vb4 = vb if vb.shape[1] == 4 else np.c_[vb, np.full(len(vb), 0.5)]  # untagged = neutral
    va4 = va if va.shape[1] == 4 else np.c_[va, np.full(len(va), 0.5)]
    joint = deposit_box(np.r_[xa, xb], np.r_[ha, hb], np.r_[np.full(600, 2.0), np.full(400, 3.0)],
                        np.r_[ta, tb], np.r_[va4, vb4], box)  # fmt: skip
    got = merge_grids(ga, gb)
    check("merge: mass", 0.0, float(np.abs(got.mass - joint.mass).max() / joint.mass.max()),
          atol=1e-12)  # fmt: skip
    for name in ("rho", "t_mass", "t_em", "vel", "tag"):
        a, b = getattr(got, name), getattr(joint, name)
        check(f"merge: {name}", 0.0, float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30)),
              atol=2e-6)  # fmt: skip


def test_nebula_sample():
    cfg = Nebula3DConfig(n=20_000, seed=3)
    a, b = sample(cfg, cloud_mean_rho=2.0), sample(cfg, cloud_mean_rho=2.0)
    check("nebula3d: reproducible", 0.0, float(np.abs(a.x - b.x).max()), atol=0)
    check("nebula3d: count", 20_000, len(a.x))
    lo, hi = bounding_box(cfg)
    check("nebula3d: inside its box", True, bool(((a.x >= lo) & (a.x <= hi)).all()))
    dc = np.linalg.norm(a.x - np.asarray(cfg.cloud_start), axis=1)
    check(
        "nebula3d: the cloud's pocket is empty (< 0.7 cavity_r)",
        0,
        int((dc < 0.7 * cfg.cavity_r).sum()),
    )
    check("nebula3d: the arm's tip wraps the cloud (particles within cavity_r + 60)", True,
          bool((dc < cfg.cavity_r + 60).sum() > 20))  # fmt: skip
    check("nebula3d: 99th-percentile density = density x cloud mean", cfg.density * 2.0,
          float(np.percentile(a.rho, 99)), rtol=1e-12)  # fmt: skip
    check(
        "nebula3d: h within limits",
        True,
        bool((a.h >= cfg.h_min).all() and (a.h <= cfg.h_max).all()),
    )
    check("nebula3d: tags in [0, 1] and varied", True,
          bool(a.tag.min() >= 0 and a.tag.max() <= 1 and a.tag.std() > 0.05))  # fmt: skip


def _mass(texs, grid, lat):
    """Mass held by the log-grid and brick textures (rho x cell volume)."""
    log = float((texs[0].rho * grid.volumes()[..., None]).sum())
    return log + float(texs[-1].rho.sum()) * lat.dx**3


def test_box_with_bricks_routes_each_particle_once():
    """Detail box and bricks together: the log and brick textures are unchanged by a box far
    away; the 50 particles deep inside a box near (5,000, 0, 0) leave the log grid and bricks
    (they are in the box), the other 300 stay."""
    rng = np.random.default_rng(9)
    grid = LogSphericalGrid(r_max=8000.0, nr=230)
    lat = BrickLattice(r_fine=8000.0)
    x = np.r_[rng.normal(size=(300, 3)) * 5 + [200.0, 0, 0],
              rng.normal(size=(50, 3)) * 5 + [5000.0, 0, 0]]  # fmt: skip
    h = np.full(len(x), 2.0)
    t = np.full(len(x), 1e4)
    v = np.zeros((len(x), 3))
    plain = textures_from_particles(x, h, 1.0, t, v, grid, bricks=lat)
    far_box = [{"centre": (-3000.0, 0.0, 0.0), "size": 200.0, "n": 20}]
    far = textures_from_particles(x, h, 1.0, t, v, grid, boxes=far_box, bricks=lat)
    check("box+bricks: three textures (log, box, bricks)", 3, len(far))
    check("box+bricks: log grid unchanged by a far box", 0.0,
          float(np.abs(plain[0].rho - far[0].rho).max()), atol=0)  # fmt: skip
    check("box+bricks: mass outside boxes (no box)", 350.0, _mass(plain, grid, lat), rtol=1e-4)
    near_box = [{"centre": (5000.0, 0.0, 0.0), "size": 400.0, "n": 40}]
    near = textures_from_particles(x, h, 1.0, t, v, grid, boxes=near_box, bricks=lat)
    check("box+bricks: the 50 inside the box left the log grid and bricks", 300.0,
          _mass(near, grid, lat), rtol=1e-4)  # fmt: skip
    box_mass = float(near[1].rho.sum()) * (400.0 / 40) ** 3
    check("box+bricks: and are in the box", 50.0, box_mass, rtol=1e-4)
