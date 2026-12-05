"""Nebula v2 (render/nebula_hii.py; docs/research/nebula_v2_plan.md): the density's Numba copy
against its NumPy original, the light grids against plain-Python marches, and the field's
basic properties. A coarse light grid keeps the test quick."""

import numpy as np
import pytest

from nebula.render import nebula_hii as H
from tests.helpers import check

EYE = (-573.04, -6553.0, 2394.1)  # the opening camera at t = 0 (full_story_v2.toml)
CFG = H.HiiConfig(light_grid=40, light_steps=48)


@pytest.fixture(scope="module")
def model():
    lay = H.layout(CFG, EYE)
    return lay, H.light_grids(CFG, lay)


def _points(lay, n, seed):
    rng = np.random.default_rng(seed)
    ells = np.vstack([lay.lobes, lay.arm])
    k = rng.integers(0, len(ells), n)
    return ells[k, :3] + rng.normal(size=(n, 3)) * ells[k, 3:] * 0.8


def test_density_fast_matches_reference(model):
    lay, _ = model
    x = _points(lay, 3000, 1)
    ref = H.density_reference(x, CFG, lay)
    fast = H.density_fast(x, CFG, lay)
    check("v2 density: has gas here", True, bool((ref > 0.05).mean() > 0.3))
    check("v2 density: Numba = NumPy (/ max)", 0.0, float(np.abs(fast - ref).max() / ref.max()),
          atol=1e-12)  # fmt: skip


def test_light_columns_match_plain_march(model):
    lay, lit = model
    rng = np.random.default_rng(2)
    nn = lit.dens.shape[0]
    for _ in range(6):
        i, j, k = rng.integers(0, nn, 3)
        p = lit.lo + (np.array([i, j, k]) + 0.5) * lit.h
        c_ref, d_ref = H.light_reference(p, CFG, lay, lit)
        check(f"v2 light: recombination column at cell {i, j, k}", c_ref, lit.col[i, j, k],
              rtol=1e-9, atol=1e-12)  # fmt: skip
        check(f"v2 light: dust column at cell {i, j, k}", d_ref, lit.dcol[i, j, k], rtol=1e-9,
              atol=1e-12)  # fmt: skip


def test_ambient_column_is_the_shallowest_side(model):
    _, lit = model
    d2 = lit.dens**2
    rng = np.random.default_rng(3)
    nn = d2.shape[0]
    for _ in range(6):
        i, j, k = rng.integers(0, nn, 3)
        cols = [d2[i:, j, k].sum(), d2[: i + 1, j, k].sum(), d2[i, j:, k].sum(),
                d2[i, : j + 1, k].sum(), d2[i, j, k:].sum(), d2[i, j, : k + 1].sum()]  # fmt: skip
        check(f"v2 ambient: smallest side column at {i, j, k}", min(cols) * lit.h,
              lit.amb[i, j, k], rtol=1e-12, atol=1e-15)  # fmt: skip


def test_field_properties(model):
    lay, lit = model
    far = np.array([[-40000.0, 0.0, 0.0], [0.0, 0.0, 0.0]])  # far away; the hole
    check("v2 field: nothing far away or at the hole", 0.0,
          float(np.abs(H.field(far, CFG, lay, lit)).max()), atol=0)  # fmt: skip
    near_star = lay.star + np.array([[100.0, 0, 0], [0, 150.0, 0], [0, 0, -120.0]])
    check("v2 field: the cluster's hollow is empty", 0.0,
          float(H.density_fast(near_star, CFG, lay).max()), atol=1e-6)  # fmt: skip
    arm = lay.arm[:, :3]
    f = H.field(arm, CFG, lay, lit)
    check("v2 field: light all along the arm's lumps", True, bool(np.all(f[:, :3].sum(1) > 0)))
    check("v2 field: absorption = kappa n x SCALE", CFG.dust / CFG.cavity
          * H.density_fast(arm, CFG, lay) * H.SCALE, f[:, 3], rtol=1e-12)  # fmt: skip


def test_colour_table_is_pink_to_teal():
    lo3, ln2, lut = H.colour_table()
    low = lut[0, len(ln2) // 2]  # weak [O III]: hydrogen pink
    high = lut[-1, 0]  # strong [O III], weak [N II]: teal
    check("v2 colour: low ionization is pink (R > G)", True, bool(low[0] > low[1]))
    check("v2 colour: high ionization is teal (G, B > R)", True,
          bool(high[1] > high[0] and high[2] > high[0]))  # fmt: skip
