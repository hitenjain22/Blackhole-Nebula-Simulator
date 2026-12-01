"""The 3D backdrop nebula (render/nebula_volume.py, gas_march.wgsl #if NEB; DECISIONS 2026-11-30).

A miniature of the story's nebula (every length x K = 0.006: the eye at the opening camera, the
blob at the cloud's start) so the GPU test runs on a small grid; the field is scale-free (noise
points FREQ R v / rho_blob), so the miniature is the same nebula."""

import dataclasses
import math

import numpy as np
import pytest

from nebula.physics.colour import chroma_lut
from nebula.render import nebula_volume as NV
from nebula.render.backdrop import LUMA, BackdropConfig, clear_look
from nebula.render.bent_rays import render_reference_colour
from nebula.render.camera import Camera
from nebula.render.colour_data import load_cmf
from nebula.render.gasgrid import LogSphericalGrid
from nebula.render.gpu_march import OUT_COLOUR, OUT_COLOUR_PICTURE, render_gas, upload_scene
from nebula.render.march import RelativisticBlackbody, texture_from_fields
from tests.helpers import check

K = 0.006
BC = BackdropConfig(centre_az_deg=15.0, centre_elev_deg=-8.0, size_deg=33.0, aspect=0.5,
                    angle_deg=10.0, trail_from=(38.0, -13.0), trail_to=(54.0, -16.6),
                    trail_width_deg=3.0, knot=0.4, knot_width_deg=2.0, knot_white=0.3,
                    knot_at=(49.6, -15.6), clarity=1.0)  # fmt: skip
EYE = tuple(K * v for v in (-573.04, -6553.0, 2394.1))
VC = NV.VolumeConfig(eye=EYE, blob=(5000.0 * K, 0.0, 0.0), front=300 * K, depth=4000 * K,
                     edge=600 * K, voxel=0.6, voxel_depth=1.2)  # fmt: skip


@pytest.fixture(scope="module")
def vol():
    return NV.bake(BC, VC)


def _slab_points(n, seed):
    """Points spread over the slab, the wake and the knot (where the field is non-zero)."""
    gm = NV.geometry(BC, VC)
    rng = np.random.default_rng(seed)
    xa = rng.uniform(-1.0, 1.0, n)
    ya = rng.uniform(-0.55, 0.55, n)
    rho = rng.uniform(gm.rho_f - 2 * gm.edge, gm.rho_b + 2 * gm.edge, n)
    pts = NV._world(gm, xa, ya, rho)
    pts[: n // 4] = gm.blob + rng.normal(size=(n // 4, 3)) * gm.s_k  # the knot
    return pts


VC_ARM = dataclasses.replace(VC, arm=1, arm_root=(34.0, -12.0, 1000 * K), arm_r_root=600 * K,
                             arm_r_tip=110 * K, arm_bend=(0.0, 0.0, 200 * K), arm_wobble=0.4)  # fmt: skip


@pytest.mark.parametrize("arm", [False, True])
def test_field_fast_matches_reference(arm):
    vc = VC_ARM if arm else VC
    x = _slab_points(4000, 1)
    if arm:  # and points round the arm's axis
        gm = NV.geometry(BC, vc)
        rng = np.random.default_rng(11)
        k = rng.integers(0, NV.ARM_K + 1, 1500)
        x[-1500:] = gm.arm_pts[k] + rng.normal(size=(1500, 3)) * 400 * K
    ref = NV.field_reference(x, BC, vc)
    fast = NV.field_fast(x, BC, vc)
    check("nebula volume: field has light here", True, bool((ref[:, :3] @ LUMA > 0).mean() > 0.3))
    check("nebula volume: Numba field = NumPy reference (/ max)", 0.0,
          float(np.abs(fast - ref).max() / np.abs(ref).max()), atol=1e-12)  # fmt: skip


def test_depth_profiles_integrate_to_one():
    """The slab's depth profile integrates to L and the wake's Gaussian to s_w sqrt(2 pi): the
    light integrated across the slab from the eye is the painting's layer average."""
    gm = NV.geometry(BC, VC)
    rho = np.linspace(gm.rho_f - 3 * gm.edge, gm.rho_b + 3 * gm.edge, 400001)
    z = np.clip((rho - gm.rho_f + gm.edge) / gm.edge, 0, 1)
    z2 = np.clip((rho - gm.rho_b) / gm.edge, 0, 1)
    dep = z * z * (3 - 2 * z) * (1 - z2 * z2 * (3 - 2 * z2))
    check("nebula volume: integral of D = L", gm.length, float(np.trapezoid(dep, rho)), rtol=1e-6)
    zw = np.linspace(-NV.CUT_SIGMA, NV.CUT_SIGMA, 400001)
    gw = np.trapezoid(np.exp(-0.5 * zw**2), zw) / math.sqrt(2 * math.pi)
    check("nebula volume: wake/knot Gaussian (cut at 4 sigma) integrates to 1", 1.0, gw,
          rtol=1e-4)  # fmt: skip


def test_bake_holds_the_field(vol):
    nx, ny, nr = vol.dims
    check("nebula volume: dims are whole macro cells", True,
          all(n % NV.MACRO == 0 for n in vol.dims))  # fmt: skip
    rng = np.random.default_rng(2)
    idx = np.stack([rng.integers(0, n, 3000) for n in (nx, ny, nr)], axis=1)
    centre = vol.lo + (idx + 0.5) * vol.d
    gm = NV.geometry(BC, VC)
    want = NV.field_fast(NV._world(gm, centre[:, 0], centre[:, 1], centre[:, 2]), BC, VC)
    got = vol.data[idx[:, 2], idx[:, 1], idx[:, 0]].astype(float)
    check("nebula volume: voxel = field at its centre (float16, / max)", 0.0,
          float(np.abs(got - want).max() / np.abs(vol.data).max()), atol=1e-3)  # fmt: skip
    pad = NV.PAD
    edge = np.concatenate([vol.data[:, :, :pad].ravel(), vol.data[:, :, -pad:].ravel(),
                           vol.data[:, :pad].ravel(), vol.data[:, -pad:].ravel()])  # fmt: skip
    check("nebula volume: the padding faces hold < 1e-3 of the peak", True,
          bool(np.abs(edge.astype(float)).max() < 2e-3 * np.abs(vol.data).max()))  # fmt: skip


def test_sample_is_trilinear(vol):
    i, j, k = 40, 30, 12
    c = vol.lo + (np.array([i, j, k]) + 0.5) * vol.d
    gm = NV.geometry(BC, VC)
    p = NV._world(gm, c[0], c[1], c[2])
    err = float(np.abs(NV.sample(vol, p) * vol.scale - vol.data[k, j, i]).max())
    check("nebula volume: sample at a voxel centre = its value", 0.0, err, atol=2e-6)
    mid = vol.lo + (np.array([i + 1.0, j + 0.5, k + 0.5])) * vol.d  # between voxels i and i + 1
    pm = NV._world(gm, mid[0], mid[1], mid[2])
    want = 0.5 * (vol.data[k, j, i].astype(float) + vol.data[k, j, i + 1])
    check("nebula volume: halfway = the mean of the two", 0.0,
          float(np.abs(NV.sample(vol, pm) * vol.scale - want).max()), atol=2e-6)  # fmt: skip
    check("nebula volume: 0 outside the box", 0.0,
          float(np.abs(NV.sample(vol, np.array(EYE))).max()), atol=0)  # fmt: skip


def _rays(n, seed, origin):
    """Rays from origin toward random points of the slab."""
    tgt = _slab_points(n, seed)
    d = tgt - origin
    return d / np.linalg.norm(d, axis=1)[:, None]


def test_numba_march_matches_reference(vol):
    for name, x0 in (("eye", np.array(EYE)), ("near the hole", np.array([-8.0, -9.0, 5.0]))):
        dirs = _rays(60, 3, x0)
        fast = NV.march_many(vol, x0, dirs)
        ref = np.array([NV.march_tail(vol, x0, e, np.zeros(3), 1.0, 0.0)[0] for e in dirs])
        check(f"nebula volume: Numba march = reference march ({name}, / max)", 0.0,
              float(np.abs(fast - ref).max() / np.abs(ref).max()), atol=1e-9)  # fmt: skip


def test_step_limits_skip_no_light(vol):
    """The march with its step limits (macro skips, distance to the shell) against a plain
    march with steps of 0.1 voxel everywhere: the same light within 1% (of the brightest ray)."""
    x0 = np.array([-8.0, -9.0, 5.0])
    dirs = _rays(40, 4, x0)
    fast = NV.march_many(vol, x0, dirs)
    ds = 0.1 * min(vol.d[2], vol.lo[2] * vol.d[0])
    brute = []
    for e in dirs:
        t_in, t_out = NV.tail_range(vol, x0, e)
        neb, tr = np.zeros(3), 1.0
        for t in np.arange(t_in, t_out, ds):
            step = min(ds, t_out - t)
            neb, tr = NV.nebula_step(vol, x0 + (t + 0.5 * step) * e, step, neb, tr)
        brute.append(neb)
    brute = np.array(brute)
    check("nebula volume: rays with light", True, bool((brute @ LUMA > 0).sum() > 20))
    check("nebula volume: skipping march = fine march (/ brightest)", 0.0,
          float(np.abs(fast - brute).max() / np.abs(brute).max()), atol=0.01)  # fmt: skip


def test_occupancy_covers_every_lit_voxel(vol):
    full = vol.data.astype(np.float32)
    lum = full[..., :3] @ LUMA.astype(np.float32)
    lit = (lum > NV.OCCUPIED_FRACTION * lum.max()) | (
        full[..., 3] > NV.OCCUPIED_FRACTION * full[..., 3].max()
    )
    k, j, i = np.nonzero(lit)
    m = NV.MACRO
    check("nebula volume: every lit voxel's macro cell is occupied", True,
          bool(np.all(vol.macro[k // m, j // m, i // m] > 0)))  # fmt: skip
    check("nebula volume: some cells are empty (the skip is used)", True,
          bool((vol.macro == 0).mean() > 0.05))  # fmt: skip


def test_finish_pixel():
    x = np.array([0.03, 0.02, 0.05])
    fin = NV.Finish(level=2.0, k1=0.01, k2=1.5, clarity=1.3)
    check("nebula volume: finish = level clear_look(x / k1) / k2", 2.0 * clear_look(x[None] / 0.01,
          1.3)[0] / 1.5, NV.finish_pixel(x, fin), rtol=1e-14)  # fmt: skip
    fin0 = NV.Finish(level=2.0, k1=0.01, k2=1.0, clarity=0.0)
    check("nebula volume: no clarity = level x / k1", 2.0 * x / 0.01, NV.finish_pixel(x, fin0),
          rtol=1e-14)  # fmt: skip


def test_turned_volume(vol):
    """The volume in a turned frame (render/spin_frame.py) samples the same nebula."""
    a = math.radians(30.0)
    r = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    tv = vol.turned(r)
    pts = _slab_points(50, 5)
    got = np.array([NV.sample(tv, r @ p) for p in pts])
    want = np.array([NV.sample(vol, p) for p in pts])
    check("nebula volume: turned frame samples the same (/ max)", 0.0,
          float(np.abs(got - want).max() / np.abs(want).max()), atol=1e-12)  # fmt: skip


def _ring():
    """A ring of hot gas round the hole (radius 12) to have gas in front of and behind parts of
    the nebula, on a log grid reaching r 60 (the nebula runs past it: the tail is used)."""
    g = LogSphericalGrid(r_min=4.0, r_max=60.0, nr=96, nth=64, nph=128)
    r = g.r_centres()[:, None, None]
    th = ((np.arange(g.nth) + 0.5) * g.dth)[None, :, None]
    prof = np.exp(-(((r - 12.0) / 3.0) ** 2) - ((r * np.cos(th)) / 2.0) ** 2) * np.ones(g.shape)
    return texture_from_fields(g, 2e-7 * prof, np.full(g.shape, 2.0e4), np.zeros((*g.shape, 3)))


def _mini_drag(day):
    """The miniature's cloud falling from the blob toward the hole (days 0-90) and its drag map
    on ``day`` (render/nebula_drag.py, lengths x K)."""
    from nebula.render import nebula_drag as ND

    days = np.linspace(0.0, 90.0, 46)
    s = (days / 90.0) ** 2
    c = np.stack([K * (5000.0 - 3600.0 * s), K * 360.0 * np.sin(np.pi * s), K * 40.0 * s], axis=1)
    cfg = ND.DragConfig(sigma=300 * K, fade_from=1500 * K, fade_to=4000 * K, stop_day=80.0)
    return ND.build_map(ND.path_table(days, c, 90.0), day, cfg)


@pytest.mark.parametrize("spin, drag", [(0.0, False), (0.9, False), (0.9, True)])
def test_gpu_matches_cpu(vol, spin, drag):
    """gas_march.wgsl's NEB block against the CPU reference (march_segment, march_bent_ray's
    tail, finish_pixel) from the eye looking past the hole into the nebula: the finished
    nebula light, the gas XYZ and the transmission, at pixels with at least 1e-3 of the
    brightest, within 1e-3 of it (the float32 march's floor, as Phase 9 test 13). Without
    spin the raw light (no finish); with spin through the full finish (level, k1, k2 and the
    clarity grade, the shader's neb_finish). With drag: the nebula pulled out by a falling
    cloud (render/nebula_drag.py; the shader's drag_source, drag_keep and finer steps)."""
    from nebula.physics import kerr as KP

    lam, cmf = load_cmf()
    lt, lc = chroma_lut(1e3, 1e8, 4096, lam, cmf)
    cam = Camera(position=EYE, look_at=(18.0, 0.0, 0.0), vfov_deg=70.0, width=40, height=28)
    r_cam = float(np.linalg.norm(cam.position))
    f_cam = float(KP.metric_parts(np.asarray(cam.position, float), spin)[1]) if spin else 0.0
    if spin:
        fin = NV.Finish(level=2.5, k1=0.05, k2=0.7, clarity=1.3)
    else:
        fin = NV.Finish(level=1.0, k1=1.0, k2=1.0, clarity=0.0)  # the raw light
    dm = _mini_drag(60.0) if drag else None
    model = RelativisticBlackbody(kappa=1.0, r_cam=r_cam, log_t=lt, log_chroma=lc,
                                  opacity="thermal", spin=spin, f_cam=f_cam,
                                  nebula=(vol, fin, dm))  # fmt: skip
    tex = _ring()
    scene = upload_scene([tex], model)
    pic, timings = render_gas(cam, scene, n_sub=1, out_mode=OUT_COLOUR_PICTURE, spin=spin)
    gas, _ = render_gas(cam, scene, n_sub=1, out_mode=OUT_COLOUR, spin=spin)
    check(f"NEB spin {spin} drag {drag}: GPU values finite", True, bool(np.all(np.isfinite(pic))))
    check(f"NEB spin {spin} drag {drag}: slowest tile < 1 s", True, timings.max < 1.0)
    pixels = [(i, j) for j in range(1, 28, 3) for i in range(1, 40, 3)]
    rows, cols = np.array([p[1] for p in pixels]), np.array([p[0] for p in pixels])
    cpu = render_reference_colour(cam, [tex], model, pixels=pixels, spin=spin)[rows, cols]
    gpu_neb = pic.reshape(28, 40, 2, 4)[rows, cols, 1, :3].astype(float)
    cpu_neb = cpu[:, 7:10]
    lum = cpu_neb @ LUMA
    sel = lum > 1e-3 * lum.max()
    check(f"NEB spin {spin} drag {drag}: pixels with nebula light", True, bool(sel.sum() > 30))
    name = f"NEB spin {spin} drag {drag}"
    err = float(np.abs(gpu_neb - cpu_neb)[sel].max() / np.abs(cpu_neb).max())
    check(f"{name}: nebula light GPU = CPU (/ brightest)", 0.0, err, atol=1e-3)
    if drag:  # the drag must change what this camera sees, or the comparison tests nothing
        still = dataclasses.replace(model, nebula=(vol, fin, None))
        cpu0 = render_reference_colour(cam, [tex], still, pixels=pixels, spin=spin)[rows, cols]
        moved = float(np.abs(cpu0[:, 7:10] - cpu_neb).max() / np.abs(cpu_neb).max())
        check(f"{name}: the drag changes the picture (> 5% of the brightest)", True, moved > 0.05)
    gxyz = gas.reshape(28, 40, 2, 4)[rows, cols, 0].astype(float)
    sel_g = cpu[:, 3] > 1e-3 * cpu[:, 3].max()
    err = float(np.abs(gxyz - cpu[:, :4])[sel_g].max() / np.abs(cpu[:, :4]).max())
    check(
        f"NEB spin {spin} drag {drag}: gas XYZ + bolometric GPU = CPU (/ brightest)",
        0.0,
        err,
        atol=1e-3,
    )
    gt = gas.reshape(28, 40, 2, 4)[rows, cols, 1, 0].astype(float)
    err = float(np.abs(gt - cpu[:, 4]).max())
    check(f"{name}: transmission GPU = CPU", 0.0, err, atol=1e-3)
    check(f"NEB spin {spin} drag {drag}: the nebula dims some rays (T < 0.99)", True,
          bool((cpu[:, 4] < 0.99).sum() > 5))  # fmt: skip


def test_colour_at_the_cloud_start(vol):
    """neb_tint's target (DECISIONS 2026-11-30): the nebula's own finished colour round the
    cloud's start, luminance 1, and pink (red over green, as the painting's hydrogen glow)."""
    fin = NV.Finish(level=1.0, k1=0.02, k2=0.5, clarity=1.3)
    rgb = NV.colour_at(vol, fin, VC.blob, 2.0 * K * 312.0)
    check("neb_tint target: luminance 1", 1.0, float(rgb @ LUMA), rtol=1e-12)
    check("neb_tint target: pink (R > 1.2 G, B > G)", True, bool(rgb[0] > 1.2 * rgb[1] and
                                                                 rgb[2] > rgb[1]))  # fmt: skip


def test_neb_tint_setting():
    """neb_tint is a keyable display setting, checked 0-1, and compose_colour applies it as
    tone.blue_grade toward its target."""
    from nebula.render import tone
    from nebula.render.director import (
        DISPLAY_SETTINGS,
        NEBULA_KEYABLE,
        NEBULA_SETTINGS,
        ShotError,
        check_nebula,
    )
    from nebula.render.gas_frames import Exposure, compose_colour

    check("neb_tint: a display setting", True, "neb_tint" in DISPLAY_SETTINGS)
    check("neb_tint: keyable", True, "neb_tint" in NEBULA_KEYABLE)
    with pytest.raises(ShotError):
        check_nebula({**NEBULA_SETTINGS, "neb_tint": 1.5})
    rng = np.random.default_rng(7)
    pic = np.zeros((4, 5, 8), np.float32)
    pic[..., :3] = rng.uniform(0.1, 1.0, (4, 5, 3))
    target = np.array([1.6, 0.6, 1.4])
    target = target / float(target @ LUMA)
    exp = Exposure(2.0, 0.0)
    got = compose_colour(pic, exp, neb_tint=0.7, neb_tint_rgb=target)
    from nebula.physics.colour import xyz_to_linear_srgb
    from nebula.render.frames import srgb_encode, to_uint8

    lin = tone.blue_grade(xyz_to_linear_srgb(pic[..., :3]) * 2.0, 0.7, target)
    want = to_uint8(srgb_encode(np.clip(tone.to_gamut(tone.tone_map(lin)), 0.0, 1.0)))
    check("neb_tint: compose_colour = blue_grade toward the target", 0,
          int(np.abs(got.astype(int) - want.astype(int)).max()), atol=0)  # fmt: skip


def test_arm_reaches_the_blob():
    """The arm (Hiten 2026-11-30: the ball at the tip of a nebula arm): light all along its axis
    from where it leaves the body to the blob; the body cut away round the blob's direction;
    without the arm, the field is unchanged (arm = 0 is the default)."""
    gm = NV.geometry(BC, VC_ARM)
    on = NV.field_fast(gm.arm_pts[12:], BC, VC_ARM)  # past the fade-in at the root
    check("arm: light all along its axis", True, bool(np.all(on[:, :3] @ LUMA > 0)))
    off = NV.field_fast(gm.arm_pts[12:], BC, VC)
    check("arm: it adds light there", True, bool(np.all(on[:, :3] @ LUMA > off[:, :3] @ LUMA)))
    behind = gm.eye + (gm.rho_blob + 1500 * K) * gm.blob_dir  # in the slab, behind the blob
    check("arm: the body behind the blob is cut away", 0.0,
          float(NV.field_fast(behind[None], BC, VC_ARM)[0, :3] @ LUMA), atol=1e-12)  # fmt: skip
    x = _slab_points(500, 3)
    check("arm: arm = 0 leaves the field as before", 0.0, float(np.abs(
        NV.field_fast(x, BC, dataclasses.replace(VC_ARM, arm=0)) - NV.field_fast(x, BC, VC)).max()),
        atol=0)  # fmt: skip
