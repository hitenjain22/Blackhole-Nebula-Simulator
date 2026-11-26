"""N4 colour tags carried with the gas (gasgrid.N_FIELDS notes): a 4th column of v is
deposited mass-weighted like the velocity on the log grid, boxes and bricks. Fast (Numba) vs
readable reference, the tagged-mass ledger, and no tag without the column."""

import numpy as np

from nebula.render.bricks import BrickLattice, deposit_bricks, deposit_bricks_reference
from nebula.render.gasgrid import (
    deposit_box,
    deposit_box_reference,
    deposit_log,
    deposit_log_reference,
    deposit_log_split,
)
from tests.helpers import check
from tests.render.test_bricks import particles
from tests.render.test_gasgrid import B, G, _box_particles, _log_particles


def _tagged(v, seed):
    tag = np.random.default_rng(seed).uniform(0.0, 1.0, len(v))
    return np.c_[v, tag], tag


def test_log_and_box_tags_match_reference():
    x, h, m, t, v = _log_particles()
    v4, tag = _tagged(v, 5)
    fast, ref = deposit_log(x, h, m, t, v4, G), deposit_log_reference(x, h, m, t, v4, G)
    check("log grid tag: fast = reference", ref.tag, fast.tag, atol=1e-6)
    check("log grid velocity unchanged by the tag column", deposit_log(x, h, m, t, v, G).vel,
          fast.vel, atol=0)  # fmt: skip
    check("tagged mass: fast = reference", float((ref.mass * ref.tag).sum()),
          float((fast.mass * fast.tag).sum()), rtol=1e-9)  # fmt: skip
    xb, hb, mb, tb, vb = _box_particles()
    vb4, _ = _tagged(vb, 6)
    fb, rb = deposit_box(xb, hb, mb, tb, vb4, B), deposit_box_reference(xb, hb, mb, tb, vb4, B)
    check("box tag: fast = reference", rb.tag, fb.tag, atol=1e-6)
    check("no tag column: no tag", None, deposit_log(x, h, m, t, v, G).tag)


def test_tag_ledger_and_uniform_tag():
    """All particles tagged 0.3 -> every cell with gas holds 0.3; tagged mass sums match."""
    x, h, m, t, v = _log_particles()
    v4 = np.c_[v, np.full(len(v), 0.3)]
    g = deposit_log(x, h, m, t, v4, G)
    has = g.mass > 0
    check("uniform tag stays uniform", 0.3, g.tag[has], atol=1e-6)
    v4r, tag = _tagged(v, 7)
    g2 = deposit_log(x, h, m, t, v4r, G)
    want = float(np.sum(np.broadcast_to(m, len(tag)) * tag))
    got = float((g2.mass * g2.tag).sum())
    out_tag = want - got  # tagged mass of the part outside the grid
    check("tagged mass: grid + outside share = particles (outside fraction as for the mass)",
          g2.outside / float(np.sum(m)), out_tag / want, atol=0.05)  # fmt: skip
    s = deposit_log_split(x, h, m, t, v4, G)
    check("split deposit: uniform tag stays uniform", 0.3, s.tag[s.mass > 0], atol=1e-5)


def test_brick_tags_match_reference():
    x, h, m, t = particles(200)
    v = np.random.default_rng(8).normal(0, 0.1, (200, 3))
    v4, _ = _tagged(v, 9)
    lat = BrickLattice(dx=0.5)
    fast = deposit_bricks(x, h, m, t, lat, v=v4)
    ref = deposit_bricks_reference(x, h, m, t, lat, v=v4)
    check("brick tag: fast = reference", ref.tag, fast.tag, atol=1e-6)
    check("brick velocity: fast = reference", ref.vel, fast.vel, atol=1e-6)
    check("no tag column: no brick tag", None, deposit_bricks(x, h, m, t, lat, v=v).tag)


def test_tag_noise_many_matches_tag_noise():
    from nebula.render.march import noise_waves, tag_noise, tag_noise_many

    p = np.random.default_rng(4).uniform(-300, 300, (50, 3))
    want = np.array([tag_noise(q, 60.0, noise_waves(), 3)[0] for q in p])
    check("vectorised noise = tag_noise's O++ pattern", want, tag_noise_many(p, 60.0, 3),
          atol=1e-12)  # fmt: skip


def test_particle_tags_from_the_first_snapshot():
    """Tags by particle id from the story's first snapshot (configs/shots/full_story_loop.toml):
    in [0, 1], about teal_share of the cloud mostly teal, and a parcel keeps its tag."""
    from pathlib import Path
    from types import SimpleNamespace

    from nebula.render.director import Shot, Timeline
    from nebula.render.interpolate import load_snap
    from nebula.render.shot_render import ShotRenderer

    shot = Shot.load("configs/shots/full_story_loop.toml")
    shot = __import__("dataclasses").replace(shot, nebula={**shot.nebula, "tags": 1})
    tl = Timeline.from_sources(shot.sources, Path("runs"))
    stub = SimpleNamespace(shot=shot, timeline=tl, _x0=None)
    s0 = load_snap(tl.paths[0])
    w = ShotRenderer.particle_tags(stub, s0.ids)
    check("tags in [0, 1]", True, bool(w.min() >= 0.0 and w.max() <= 1.0))
    share = float(np.mean(w > 0.5))
    check(f"about teal_share 0.2 of the cloud mostly teal ({share:.2f})", True, 0.1 < share < 0.3)
    later = load_snap(tl.paths[len(tl.paths) // 2])
    w2 = ShotRenderer.particle_tags(stub, later.ids)
    common, i0, i1 = np.intersect1d(s0.ids, later.ids, return_indices=True)
    check("a parcel keeps its tag", w[i0], w2[i1], atol=0)
    check("unknown ids get 1/2", 0.5, float(ShotRenderer.particle_tags(stub, [-12345])[0]))


def test_locked_colour_follows_the_tag():
    """CPU: with tags on, tag 1 gives the teal [O III]-rich mix, tag 0 the pink base."""
    from nebula.physics.colour import chroma_lut, chromaticity
    from nebula.render.colour_data import load_cmf, load_emission_tables
    from nebula.render.march import LineLook, RelativisticBlackbody

    lam, cmf = load_cmf()
    lt, lc = chroma_lut(1e3, 1e8, 4096, lam, cmf)
    look = LineLook(tables=load_emission_tables(), lam=lam, cmf=cmf, recipe=1, n_sat=3e13,
                    variety=1.2, variety_scale=8.0, tags=1)  # fmt: skip
    m = RelativisticBlackbody(kappa=1.0, r_cam=1e4, log_t=lt, log_chroma=lc, opacity="thermal",
                              lines=look)  # fmt: skip
    pos = np.array([300.0, 20.0, 5.0])
    teal = chromaticity(m._locked_source(1e-12, 1.2e4, 1.0, pos, 1.0)[1])
    pink = chromaticity(m._locked_source(1e-12, 1.2e4, 1.0, pos, 0.0)[1])
    check(f"tag 1 is greener than tag 0 (y {teal[1]:.3f} vs {pink[1]:.3f})", True,
          bool(teal[1] > pink[1] + 0.05))  # fmt: skip
