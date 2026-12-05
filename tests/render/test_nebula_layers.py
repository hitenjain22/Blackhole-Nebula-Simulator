"""The painting made 3D by its layers (render/nebula_layers.py; DECISIONS 2026-12-04): seen from
the eye, the sheets are exactly the painting; the bumps have unit area; nothing outside the
sheets. A coarse map (0.5 deg texels) keeps the bake quick; directions at texel centres make the
map's interpolation exact, so only the 3D construction is tested."""

import numpy as np
import pytest

from nebula.render import backdrop as B
from nebula.render import nebula_layers as NL
from tests.helpers import check

BC = B.BackdropConfig(centre_az_deg=15.0, centre_elev_deg=-8.0, size_deg=33.0, aspect=0.5,
                      angle_deg=10.0, trail_from=(38.0, -13.0), trail_to=(54.0, -16.6),
                      trail_width_deg=3.0, knot=0.4, knot_width_deg=2.0, knot_white=0.3,
                      knot_at=(49.6, -15.6), clarity=1.0)  # fmt: skip
EYE = (-573.04, -6553.0, 2394.1)  # the opening camera at t = 0 (full_story_slow.toml)
LC = NL.LayersConfig(eye=EYE, blob=(5000.0, 0.0, 0.0), spacing=1500.0, width=700.0,
                     texel_deg=0.5)  # fmt: skip
# folded sheets of varying thickness, one sheet in front of the ball
WAVY = NL.LayersConfig(eye=EYE, blob=(5000.0, 0.0, 0.0), spacing=3000.0, width=500.0,
                       texel_deg=0.5, ball_sheet=1, wave=1.2, thick=0.5, wave_deg=3.0)  # fmt: skip


@pytest.fixture(scope="module", params=["round", "wavy"])
def lay(request):
    return NL.bake(BC, LC if request.param == "round" else WAVY)


def _texels(lay, n, seed):
    """(i, j) of n random lit texels and the unit directions through their centres."""
    rng = np.random.default_rng(seed)
    lit = np.argwhere(lay.maps[:-1, ..., :3].astype(float).sum(-1).max(0)
                      > 0.01 * float(lay.maps[:-1, ..., :3].max()))  # fmt: skip
    j, i = lit[rng.integers(0, len(lit), n)].T
    xa = lay.lo[0] + (i + 0.5) * lay.d[0]
    ya = lay.lo[1] + (j + 0.5) * lay.d[1]
    return i, j, NL._dirs(lay.rot, xa, ya)


def _texel_dirs(lay, n, seed):
    return _texels(lay, n, seed)[2]


def test_bump_has_unit_area():
    w = 700.0
    t = np.linspace(-100.0, 800.0, 90001)
    check("layers: bump area", 1.0, float(np.trapezoid(NL.bump(t, w), t)), rtol=1e-6)
    check("layers: bump zero outside [0, w]", 0.0,
          float(np.abs(NL.bump(np.array([-1.0, w + 1.0]), w)).max()), atol=0)  # fmt: skip


def test_from_the_eye_the_sheets_are_their_layers(lay):
    """Marching from the eye through the sheets composites the stored layers exactly as the
    painting composites its layers (em_0 + T_0 em_1 + T_0 T_1 em_2, T_k = e^-ab_k): the 3D
    construction loses nothing."""
    i, j, dirs = _texels(lay, 12, 1)
    for n, e in enumerate(dirs):
        m = lay.maps[:, j[n], i[n]].astype(float) / lay.scale
        want, tr = np.zeros(3), 1.0
        for k in range(B.N_STEPS):
            want += tr * m[k, :3]
            tr *= np.exp(-m[k, 3])
        neb, t_end, _ = NL.march_tail(lay, lay.eye, e, np.zeros(3), 1.0, 0.0)
        check(f"layers: eye's view = composite of the layers, ray {n} (colour, / lum)", 0.0,
              float(np.abs(neb - want).max() / (want @ B.LUMA)), atol=1e-6)  # fmt: skip
        check(f"layers: eye's view transmission, ray {n}", tr, t_end, rtol=1e-6)


def test_stored_layers_are_the_paintings(lay):
    """The stored maps hold the painting's layer terms, to float16 rounding (2^-11 relative
    per value, as the GPU holds them)."""
    i, j, dirs = _texels(lay, 200, 6)
    em, ab = B.layer_terms_fast(dirs, BC)
    want = np.concatenate([em, ab[..., None]], axis=-1)  # (N_STEPS, n, 4)
    got = lay.maps[:-1, j, i].astype(float) / lay.scale
    err = np.abs(got - want) - 2.0**-11 * np.abs(want)
    check("layers: stored = painting's layer terms (beyond float16 rounding, / max)", 0.0,
          float(max(err.max(), 0.0) / np.abs(want).max()), atol=1e-6)  # fmt: skip
    paint = B.radiance_fast(dirs, BC)
    comp, tr = np.zeros_like(paint), np.ones(len(dirs))
    for k in range(B.N_STEPS):
        comp += tr[:, None] * got[k, :, :3]
        tr *= np.exp(-got[k, :, 3])
    check("layers: their composite = the painting (luminance, float16 storage)",
          paint @ B.LUMA, comp @ B.LUMA, rtol=2e-3)  # fmt: skip


def test_the_layers_are_the_painting(lay):
    """Compositing the stored layers as backdrop.radiance_reference does gives the painting."""
    dirs = _texel_dirs(lay, 200, 2)
    em, ab = B.layer_terms_reference(dirs, BC)
    out, tr = np.zeros((len(dirs), 3)), np.ones(len(dirs))
    for k in range(B.N_STEPS):
        out += tr[:, None] * em[k]
        tr *= np.exp(-ab[k])
    paint = B.radiance_reference(dirs, BC)
    check("layers: composite of the layer terms = painting (/ max)", 0.0,
          float(np.abs(out - paint).max() / paint.max()), atol=1e-12)  # fmt: skip


def test_nothing_outside_the_sheets(lay):
    e = _texel_dirs(lay, 1, 3)[0]
    near = lay.eye + (lay.rho[0] - lay.half - 50.0) * e  # just in front of sheet 0
    gap = lay.eye + 0.5 * (lay.rho[0] + lay.rho[1]) * e  # between sheets 0 and 1
    far = lay.eye + (NL.rho_max(lay) + 50.0) * e
    for name, p in (("in front", near), ("between sheets", gap), ("beyond", far)):
        check(f"layers: nothing {name}", 0.0, float(np.abs(NL.sample(lay, p)).max()), atol=0)
    rs = np.linspace(lay.rho[0] - lay.half, lay.rho[0] + lay.half, 200)
    check("layers: light inside sheet 0", True,
          bool(max(NL.sample(lay, lay.eye + r * e)[:3].sum() for r in rs) > 0))


def test_sample_many_matches_sample(lay):
    rng = np.random.default_rng(4)
    e = _texel_dirs(lay, 300, 5) + rng.normal(size=(300, 3)) * 0.01
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    rho = rng.uniform(lay.rho[0] - 1.2 * lay.half, NL.rho_max(lay), 300)
    p = lay.eye + rho[:, None] * e
    one = np.array([NL.sample(lay, q) for q in p])
    many = NL.sample_many(lay, p)
    check("layers: has light and dust here", True, bool((one[:, 3] > 0).sum() > 30))
    check("layers: sample_many = sample (/ max)", 0.0,
          float(np.abs(many - one).max() / np.abs(one).max()), atol=1e-12)  # fmt: skip


def test_ball_sits_in_its_sheet():
    for cfg in (LC, WAVY):
        lay = NL.bake(BC, cfg)
        k = cfg.ball_sheet
        rho_blob = float(np.linalg.norm(np.asarray(cfg.blob) - lay.eye))
        check(f"layers: the ball in sheet {k}'s light (rho_k - w <= rho_blob <= rho_k)", True,
              bool(lay.rho[k] - lay.width <= rho_blob <= lay.rho[k]))  # fmt: skip


def test_wavy_sheets_are_folded():
    """The folds and thickness map spans its settings (D_k / w within +-wave, f within
    1 +- thick) and really varies (else the side views would not change)."""
    lay = NL.bake(BC, WAVY)
    geo = lay.maps[-1].astype(float)
    check("layers: folds within +-wave", True, bool(np.abs(geo[..., :3]).max() <= WAVY.wave))
    check("layers: thickness within 1 +- thick", True,
          bool(np.abs(geo[..., 3] - 1.0).max() <= WAVY.thick + 1e-3))  # fmt: skip
    check("layers: folds vary (std > 0.1 wave)", True,
          bool(geo[..., 0].std() > 0.1 * WAVY.wave))  # fmt: skip


# --------------------------------------------------------------------------- GPU = CPU
# The story in miniature (every length x K, as tests/render/test_nebula_volume.py) so the gas
# grid round the hole reaches the sheets.

K = 0.006
MINI = NL.LayersConfig(eye=tuple(K * v for v in EYE), blob=(5000.0 * K, 0.0, 0.0),
                       spacing=1500.0 * K, width=700.0 * K, texel_deg=0.5)  # fmt: skip
MINI_WAVY = NL.LayersConfig(eye=MINI.eye, blob=MINI.blob, spacing=3000.0 * K, width=500.0 * K,
                            texel_deg=0.5, ball_sheet=1, wave=1.2, thick=0.5,
                            wave_deg=3.0)  # fmt: skip


# The view aside runs without spin: there the sheets' dust lanes are crossed at a slant and one
# corner ray's transmission moves 1.1e-3 under a 2e-4 rad nudge of its direction (the Kerr
# shader's float32 sky-direction floor, tests/render/test_kerr_gpu.py test 6), so the Kerr
# float32 bending, not this block, would set that check (AI_LOG 2026-12-04).
@pytest.mark.parametrize("spin, drag, view, wavy",
                         [(0.0, False, "eye", False), (0.0, False, "aside", False),
                          (0.9, False, "eye", False), (0.9, True, "eye", False),
                          (0.0, False, "aside", True), (0.9, True, "eye", True)])  # fmt: skip
def test_gpu_matches_cpu(spin, drag, view, wavy):
    """gas_march.wgsl's NEBL block (neb_field, neb_step, neb_tail) against the CPU reference
    (march_segment and march_bent_ray's tail with nebula_layers): the nebula light and the
    transmission at pixels with at least 1e-3 of the brightest, within 1e-3 of it (the float32
    march's floor, as tests/render/test_nebula_volume.py). From the eye and from a camera
    aside (the sheets' parallax); with drag the sheets pulled out by a falling cloud."""
    import dataclasses

    from nebula.physics import kerr as KP
    from nebula.physics.colour import chroma_lut
    from nebula.render.bent_rays import render_reference_colour
    from nebula.render.camera import Camera
    from nebula.render.colour_data import load_cmf
    from nebula.render.gpu_march import OUT_COLOUR, OUT_COLOUR_PICTURE, render_gas, upload_scene
    from nebula.render.march import RelativisticBlackbody
    from nebula.render.nebula_volume import Finish
    from tests.render.test_nebula_volume import _mini_drag, _ring

    lay = NL.bake(BC, MINI_WAVY if wavy else MINI)
    lam, cmf = load_cmf()
    lt, lc = chroma_lut(1e3, 1e8, 4096, lam, cmf)
    pos = MINI.eye if view == "eye" else tuple(np.asarray(MINI.eye) + [12.0, -6.0, 9.0])
    # with drag: looking at the cloud on day 60 (tests/render/test_nebula_volume._mini_drag)
    look, fov = ((20.4, 2.1, 0.1), 40.0) if drag else ((30.0, 0.0, 0.0), 70.0)
    cam = Camera(position=pos, look_at=look, vfov_deg=fov, width=40, height=28)
    r_cam = float(np.linalg.norm(cam.position))
    f_cam = float(KP.metric_parts(np.asarray(cam.position, float), spin)[1]) if spin else 0.0
    fin = (Finish(level=2.5, k1=0.05, k2=0.7, clarity=1.0) if spin
           else Finish(level=1.0, k1=1.0, k2=1.0, clarity=0.0))  # fmt: skip
    dm = _mini_drag(60.0) if drag else None
    model = RelativisticBlackbody(kappa=1.0, r_cam=r_cam, log_t=lt, log_chroma=lc,
                                  opacity="thermal", spin=spin, f_cam=f_cam,
                                  nebula=(lay, fin, dm))  # fmt: skip
    tex = _ring()
    scene = upload_scene([tex], model)
    pic, timings = render_gas(cam, scene, n_sub=1, out_mode=OUT_COLOUR_PICTURE, spin=spin)
    gas, _ = render_gas(cam, scene, n_sub=1, out_mode=OUT_COLOUR, spin=spin)
    name = f"NEBL spin {spin} drag {drag} {view}{' wavy' if wavy else ''}"
    check(f"{name}: GPU values finite", True, bool(np.all(np.isfinite(pic))))
    check(f"{name}: slowest tile < 1 s", True, timings.max < 1.0)
    # every third pixel, through (23, 13): with drag the cloud's one-pixel streak is there
    pixels = [(i, j) for j in range(1, 28, 3) for i in range(2, 40, 3)]
    rows, cols = np.array([p[1] for p in pixels]), np.array([p[0] for p in pixels])
    cpu = render_reference_colour(cam, [tex], model, pixels=pixels, spin=spin)[rows, cols]
    gpu_neb = pic.reshape(28, 40, 2, 4)[rows, cols, 1, :3].astype(float)
    cpu_neb = cpu[:, 7:10]
    lum = cpu_neb @ B.LUMA
    sel = lum > 1e-3 * lum.max()
    check(f"{name}: pixels with nebula light", True, bool(sel.sum() > 30))
    err = float(np.abs(gpu_neb - cpu_neb)[sel].max() / np.abs(cpu_neb).max())
    check(f"{name}: nebula light GPU = CPU (/ brightest)", 0.0, err, atol=1e-3)
    if drag:  # the drag must change what this camera sees, or the comparison tests nothing
        still = dataclasses.replace(model, nebula=(lay, fin, None))
        cpu0 = render_reference_colour(cam, [tex], still, pixels=pixels, spin=spin)[rows, cols]
        moved = float(np.abs(cpu0[:, 7:10] - cpu_neb).max() / np.abs(cpu_neb).max())
        # the streak is one pixel wide here (a bright patch elsewhere sets the brightest): > 1%
        # of the brightest is 10x the GPU = CPU tolerance below, so the comparison sees it
        check(f"{name}: the drag changes the picture (> 1% of the brightest)", True, moved > 0.01)
    gt = gas.reshape(28, 40, 2, 4)[rows, cols, 1, 0].astype(float)
    check(f"{name}: transmission GPU = CPU", 0.0, float(np.abs(gt - cpu[:, 4]).max()), atol=1e-3)
    check(f"{name}: the sheets dim some rays (T < 0.99)", True, bool((cpu[:, 4] < 0.99).sum() > 5))
