"""Round 8 surface disc on the GPU (gas_march.wgsl DISC block) vs the CPU reference
(march.march_segment + RelativisticBlackbody.disc_source_and_tau), rule 2: a scene with only
the disc, a tilted and a near edge-on view, non-spinning and spin 0.9. Whole picture X, Y, Z,
bolometric within Phase 9's 1e-3 at pixels away from the shadow edge and at least 1e-3 of
the brightest; the disc must be most of the light there."""

import numpy as np
import pytest

from nebula.physics import kerr as K
from nebula.physics.colour import chroma_lut
from nebula.render.bent_rays import render_reference_colour
from nebula.render.camera import Camera
from nebula.render.colour_data import load_cmf
from nebula.render.gasgrid import LogSphericalGrid
from nebula.render.gpu_march import OUT_COLOUR, render_gas, upload_scene
from nebula.render.inner_disc import EdgeFeed, disc_surface
from nebula.render.march import RelativisticBlackbody, texture_from_fields
from tests.helpers import check
from tests.render.test_gpu_colour import _away_from_shadow_edge

FEED = EdgeFeed(sigma=1e-6, t_em=2e5, h_over_r=0.1,
                lvec=np.array([0.1, -0.05, 1.0]))  # a slightly tilted disc  # fmt: skip


def _empty():
    g = LogSphericalGrid(r_min=2.0, r_max=200.0, nr=64, nth=32, nph=64)
    z = np.zeros(g.shape)
    return texture_from_fields(g, z, z, np.zeros((*g.shape, 3)))


@pytest.mark.parametrize("view,spin", [("tilted", 0.0), ("edge_on", 0.0), ("tilted", 0.9)])
def test_disc_gpu_matches_cpu(view, spin):
    from nebula.physics.orbits import isco_radius

    r_in = float(isco_radius(spin))
    disc = disc_surface(FEED, r_in=r_in, r_ref=50.0, r_taper=(20.0, 30.0), stripes=0.3,
                        tau=0.8, t_stripes=0.1, fine_rings=0.3, spin=spin)  # fmt: skip
    pos = (55.0, 0.0, 22.0) if view == "tilted" else (58.0, 0.0, 6.0)
    cam = Camera(position=pos, vfov_deg=55.0, width=40, height=28)
    lam, cmf = load_cmf()
    lt, lc = chroma_lut(1e3, 1e8, 4096, lam, cmf)
    f_cam = float(K.metric_parts(np.asarray(pos, float), spin)[1]) if spin > 0 else 0.0
    model = RelativisticBlackbody(kappa=1.0, r_cam=float(np.linalg.norm(pos)), log_t=lt,
                                  log_chroma=lc, opacity="thermal", disc=disc, spin=spin,
                                  f_cam=f_cam)  # fmt: skip
    tex = [_empty()]
    gpu, timings = render_gas(cam, upload_scene(tex, model), n_sub=1, out_mode=OUT_COLOUR,
                              spin=spin)  # fmt: skip
    check(f"disc {view} a={spin}: GPU values finite", True, bool(np.all(np.isfinite(gpu))))
    check(f"disc {view} a={spin}: slowest tile < 1 s", True, timings.max < 1.0)
    pixels = [(i, j) for j in range(1, 28, 2) for i in range(1, 40, 2)]
    rows = np.array([p[1] for p in pixels])
    cols = np.array([p[0] for p in pixels])
    cpu = render_reference_colour(cam, tex, model, pixels=pixels, spin=spin)
    g, c = gpu[rows, cols, :4].astype(float), cpu[rows, cols, :4]
    total = c[:, 3]
    sel = _away_from_shadow_edge(cam, cols, rows) & (total >= 1e-3 * total.max())
    check(f"disc {view} a={spin}: the disc is seen (>= 20 lit pixels)", True, sel.sum() >= 20)
    for k, ch in enumerate(("X", "Y", "Z", "bolometric")):
        rel = np.abs(g[sel, k] - c[sel, k]) / c[sel, k]
        check(f"disc {view} a={spin}: {ch} GPU vs CPU ({sel.sum()} px)", np.zeros(sel.sum()),
              rel, atol=1e-3)  # fmt: skip


def test_shaders_without_the_disc_are_unchanged():
    """The DISC block only enters the DISC variant: the others' text has no disc code."""
    from nebula.render.gpu_march import shader_source

    for colour, kerr, lines in ((True, False, False), (True, True, False), (True, False, True),
                                (False, False, False)):  # fmt: skip
        src = shader_source(colour, kerr=kerr, lines=lines)
        check(f"no disc code (colour={colour}, kerr={kerr}, lines={lines})", False,
              "disc_cross" in src or "s_disc" in src)  # fmt: skip
    check("the DISC variant has it", True, "disc_cross" in shader_source(True, disc=True))
