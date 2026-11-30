"""Additive boxes (gasgrid.CartesianBox.add; the 3D nebula's box, DECISIONS 2026-11-30): the
box's fields add on top of the log grid + bricks instead of replacing them, so gas inside the
nebula's box keeps its fine brick cells. CPU routing and sampling, then the GPU twin (rule 2).
Also the arm's taper and end fade (render/nebula3d.py)."""

import numpy as np
import pytest

from nebula.render.bricks import BrickLattice
from nebula.render.gasgrid import CartesianBox, LogSphericalGrid, deposit_box
from nebula.render.march import sample, sample_rho_gb
from nebula.render.nebula3d import Nebula3DConfig, field
from nebula.render.snapshot_scene import textures_from_particles
from tests.helpers import check

BOX = {"centre": (60.0, 0.0, 0.0), "size": 120.0, "n": 24, "add": True}


def _scene(rng, n=3000):
    """A thin curved stream (-> bricks) through the box region plus a few wide particles."""
    ang = rng.uniform(-1.2, 1.2, n)
    rad = 45.0 + 8.0 * ang**2
    x = np.stack([rad * np.cos(ang), rad * np.sin(ang), rng.normal(0, 0.6, n)], axis=1)
    x[:, :2] += rng.normal(0, 0.6, (n, 2))
    h = np.full(n, 0.7)
    t = rng.uniform(1e4, 3e5, n)
    return x, h, t


def _nebula(rng):
    """A static cloud of wide particles filling the box (the 'nebula')."""
    xn = rng.normal([70.0, 0.0, 0.0], 18.0, (800, 3))
    hn = np.full(800, 6.0)
    return xn, hn, deposit_box(xn, hn, 2e-6, np.full(800, 1e4), np.zeros((800, 3)),
                               CartesianBox(**BOX))  # fmt: skip


def test_additive_box_leaves_the_gas_in_place_and_adds():
    rng = np.random.default_rng(41)
    x, h, t = _scene(rng)
    _, _, neb = _nebula(rng)
    g = LogSphericalGrid(r_max=400.0)
    lat = BrickLattice(0.5)
    v = np.zeros_like(x)
    plain = textures_from_particles(x, h, 3e-5, t, v, g, bricks=lat)
    withb = textures_from_particles(x, h, 3e-5, t, v, g, boxes=[BOX], bricks=lat,
                                    box_extra=[neb])  # fmt: skip
    check("additive box: textures (log, box, bricks)", 3, len(withb))
    check("additive box: log grid unchanged", 0.0,
          float(np.abs(plain[0].rho - withb[0].rho).max()), atol=0)  # fmt: skip
    check("additive box: bricks unchanged (gas keeps its fine cells)", 0.0,
          float(np.abs(plain[1].rho - withb[2].rho).max()), atol=0)  # fmt: skip
    check("additive box: the box holds only the nebula", 0.0,
          float(np.abs(withb[1].rho - neb.rho).max()), atol=0)  # fmt: skip
    # sampling: plain fields + box weight x box fields
    from nebula.render.march import _box_weight, sample_box

    pts = np.c_[rng.uniform(5, 115, 200), rng.uniform(-50, 50, 200), rng.uniform(-8, 8, 200)]
    got = np.array([sample(withb, p) for p in pts])
    want = np.array([np.add(sample(plain, p), _box_weight(withb[1].grid, p)
                            * np.asarray(sample_box(withb[1], p))) for p in pts])  # fmt: skip
    check("additive box: sample = log + bricks + w box", 0.0,
          float(np.abs(got - want).max() / np.abs(want).max()), atol=1e-12)  # fmt: skip
    vg = np.array([sample_rho_gb(withb, p) for p in pts[:20]])
    check("additive box: rho_gb finite", True, bool(np.isfinite(vg).all()))


def test_detail_box_still_replaces():
    """A non-additive box keeps the old meaning: the gas deep inside goes to the box only."""
    rng = np.random.default_rng(43)
    x, h, t = _scene(rng)
    g = LogSphericalGrid(r_max=400.0)
    box = {k: v for k, v in BOX.items() if k != "add"}
    texs = textures_from_particles(x, h, 3e-5, t, np.zeros_like(x), g, boxes=[box],
                                   bricks=BrickLattice(0.5))  # fmt: skip
    check("detail box: has gas", True, float(texs[1].rho.sum()) > 0)


SHIFT_PX = 0.02  # as tests/render/test_bricks.py test_gpu_matches_cpu_with_bricks (float32 aim)


@pytest.fixture(scope="module")
def additive_scene():
    from nebula.render.march import GreyBlackbody

    rng = np.random.default_rng(47)
    x, h, t = _scene(rng)
    _, _, neb = _nebula(rng)
    texs = textures_from_particles(x, h, 3e-5, t, np.zeros_like(x), LogSphericalGrid(r_max=400.0),
                                   boxes=[BOX], bricks=BrickLattice(0.5),
                                   box_extra=[neb])  # fmt: skip
    return texs, GreyBlackbody(kappa=40.0)


def test_gpu_matches_cpu_additive_box(additive_scene):
    """Rule 2 for the additive box: the WGSL sample_fields / cell_size twins against march.py,
    with test_gpu_matches_cpu_with_bricks's criterion (seen pixels within 1e-3 or a 0.02 px ray
    shift; faint and dark pixels |dI| < 1e-9 of the peak; transmission 1e-3; steps 2%)."""
    from nebula.render.bent_rays import render_reference
    from nebula.render.camera import Camera
    from nebula.render.gpu_march import render_gas, upload_scene

    texs, model = additive_scene
    base = dict(position=(20.0, -140.0, 45.0), look_at=(40.0, 0.0, 0.0), vfov_deg=50.0,
                width=48, height=28)  # fmt: skip
    cam = Camera(**base)
    gpu, _ = render_gas(cam, upload_scene(texs, model), n_sub=1)
    peak = gpu[..., 0].max()
    rng = np.random.default_rng(53)
    seen = np.argwhere(gpu[..., 0] > 1e-6 * peak)
    seen = seen[rng.choice(len(seen), min(60, len(seen)), replace=False)]
    dark = np.argwhere(gpu[..., 0] <= 1e-6 * peak)
    pick = np.concatenate([seen, dark[rng.choice(len(dark), min(10, len(dark)), replace=False)]])
    pixels = [(int(c), int(r)) for r, c in pick]
    cpu = render_reference(cam, texs, model, pixels=pixels)
    rows, cols = pick[:, 0], pick[:, 1]
    g, c = gpu[rows, cols], cpu[rows, cols]
    ns = len(seen)
    dist = np.linalg.norm(np.asarray(base["position"]) - np.asarray(base["look_at"]))
    turn = dist * 2.0 * cam.tan_half_vfov / cam.height * SHIFT_PX
    shifted = []
    for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        la = np.asarray(base["look_at"]) + turn * (sx * cam.right + sy * cam.up_cam)
        ref = render_reference(Camera(**{**base, "look_at": tuple(la)}), texs, model,
                               pixels=pixels[:ns])  # fmt: skip
        shifted.append(ref[rows[:ns], cols[:ns], 0])
    shifted = np.array(shifted)
    gi, ci = g[:ns, 0], c[:ns, 0]
    close = np.abs(gi - ci) <= 1e-3 * ci
    bracket = (gi >= shifted.min(0) * (1 - 1e-3)) & (gi <= shifted.max(0) * (1 + 1e-3))
    check(f"additive box GPU vs CPU: {ns} seen pixels within 1e-3 or a {SHIFT_PX} px shift",
          ns, int((close | bracket).sum()))  # fmt: skip
    check("additive box GPU vs CPU: |dI| / peak, dark pixels", np.zeros(len(pick) - ns),
          np.abs(g[ns:, 0] - c[ns:, 0]) / peak, atol=1e-9)  # fmt: skip
    check("additive box GPU vs CPU: transmission", c[:, 1], g[:, 1], atol=1e-3)
    check("additive box GPU vs CPU: mean steps per ray within 2%", c[:, 3].mean(),
          g[:, 3].mean(), rtol=0.02)  # fmt: skip


def test_arm_taper_and_end_fade():
    """taper 1/2: density ~ (r_tip / R(s))^(1/2), so the line glow across the arm (~ n^2 x
    width) stays even instead of growing toward the root; end_fade: zero at the root."""
    cfg = Nebula3DConfig(taper=0.5, end_fade=0.3)
    flat = Nebula3DConfig()
    u = np.asarray(cfg.direction) / np.linalg.norm(cfg.direction)
    tip = np.asarray(cfg.cloud_start) + cfg.tip_back * u
    perp = np.cross(u, [0.0, 0.0, 1.0])
    perp /= np.linalg.norm(perp)
    t = np.linspace(-1200, 1200, 2401)

    def glow(c, s):  # integral of field^2 across the arm at s (n^2 x path)
        return np.trapezoid(field(tip + s * c.length * u + t[:, None] * perp, c) ** 2, t)

    ratio_flat = glow(flat, 0.6) / glow(flat, 0.08)
    ratio_tap = glow(cfg, 0.6) / glow(cfg, 0.08)
    check("arm taper: root-ward glow / tip glow drops (taper 0.5 vs 0)", True,
          ratio_tap < 0.6 * ratio_flat)  # fmt: skip
    check("arm end fade: nothing at the root", 0.0, float(glow(cfg, 1.0)), atol=0)
