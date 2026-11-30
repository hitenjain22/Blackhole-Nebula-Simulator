"""Rule 2 for the spin forces copied into our Phantom patch (extern_gnewton.f90 nebula_spin_*;
DECISIONS 2026-11-29 option A): at 400 random states (r 4-6,000, G = c = M = 1, spin a = 0.9
tilted 30 deg at azimuth 40 deg) the Fortran gives the same accelerations and GN momentum as
physics/spin.py and physics/gravity.py.

Data: tests/data/phantom_spin_sample.npz, written by phantom/tests/spin_check.sh on a sim VM
(the patched extern_gnewton.f90 compiled with stub units/io modules, double precision).
Tolerance 1e-12 relative to each quantity's size (only rounding differs)."""

from pathlib import Path

import numpy as np
import pytest

from nebula.physics.gravity import gn_accel, gn_p_from_v
from nebula.physics.spin import (
    lense_thirring_accel,
    quadrupole_accel,
    spin_accel,
    spin_force_on_p,
)
from tests.helpers import check

DATA = Path(__file__).resolve().parents[1] / "data" / "phantom_spin_sample.npz"


@pytest.fixture(scope="module")
def d():
    return dict(np.load(DATA))


def _rel(a, b):
    return float((np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)).max())


def test_spin_axis(d):
    th, ph = np.radians(30.0), np.radians(40.0)
    want = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    check("phantom spin: axis", want, d["j_hat"], atol=1e-14)


def test_spin_parts_match(d):
    j = d["j_hat"]
    check("phantom spin: Lense-Thirring", 0.0,
          _rel(d["a_lt"], lense_thirring_accel(d["x"], d["v"], 0.9, j)), atol=1e-12)  # fmt: skip
    check("phantom spin: quadrupole", 0.0, _rel(d["a_q"], quadrupole_accel(d["x"], 0.9, j)),
          atol=1e-12)  # fmt: skip
    check("phantom spin: GN momentum p", 0.0, _rel(d["p"], gn_p_from_v(d["x"], d["v"])),
          atol=1e-12)  # fmt: skip


def test_torque_matches(d):
    """The ledger's torque per unit mass: x cross F, F = M a_spin the force on the GN momentum
    (physics.spin.spin_force_on_p); Phantom uses the closed form (r / (r - 2)) x cross a."""
    want = np.cross(d["x"], spin_force_on_p(d["x"], d["v"], 0.9, d["j_hat"]))
    check("phantom spin: torque x cross F", 0.0, _rel(d["torque"], want), atol=1e-12)


def test_total_acceleration_matches(d):
    """Phantom's spatial + velocity-dependent force = a_GN + a_spin (the acceleration coupling of
    phase-11 11.3), relative to |a_GN| (the spin part is ~1e-3-1e-6 of it)."""
    want = gn_accel(d["x"], d["v"]) + spin_accel(d["x"], d["v"], 0.9, d["j_hat"])
    check("phantom spin: total acceleration", 0.0, _rel(d["acc"], want), atol=1e-12)
    # and the spin part is really in there (not lost below the tolerance)
    spin_only = np.linalg.norm(spin_accel(d["x"], d["v"], 0.9, d["j_hat"]), axis=1)
    assert np.median(spin_only / np.linalg.norm(want, axis=1)) > 1e-8


RING = Path(__file__).resolve().parents[1] / "data" / "phantom_spin_ring.npz"
RING_HALF = Path(__file__).resolve().parents[1] / "data" / "phantom_spin_ring_halfdt.npz"


def test_phantom_ring_precesses_at_our_rate():
    """Full-code check (phase-11 11.3 tests 2-4 and 6 in Phantom): a thin cooled gas ring at r 50
    (2,000 particles, phantom/tests/ring_ic.py; R6.6 settings, beta cooling 1 with the 1e4 K
    floor) with the spin a = 0.9 tilted 30 deg, run 48,000 (21 orbits; ~36 deg of nodal turn).
    Data: tests/data/phantom_spin_ring.npz (phantom/tests/ring_check.py; runs
    ~/runs_ph/spin_ring_check2 on nebula-sim-2). Criteria set before the run (DECISIONS
    2026-11-29): node rate within 1% of our physics on the same particles (every 20th, test
    particles, DOP853); the ledger with W_spin drifts no more than 2x the spin-off run + 1e-7."""
    d = dict(np.load(RING))
    check("phantom ring: node rate / ours", 1.0, float(d["rate_phantom"] / d["rate_ours"]),
          rtol=0.01)  # fmt: skip
    check("phantom ring: node advances (prograde)", True, bool(d["rate_phantom"] > 0))
    spin_drift = float(np.abs(d["ledger_spin"]).max())
    limit = 2 * float(np.abs(d["ledger_nospin"]).max()) + 1e-7
    check("phantom ring: ledger drift with W_spin", 0.0, spin_drift, atol=limit)
    # angular momentum: the spin torques turn L (the wobble); L minus the torque impulse
    # (nb_lspin) must stay put. Its residual is time-step error of the tally (DECISIONS
    # 2026-11-30, Hiten approved): it must halve when the step halves (ratio in [1.6, 2.4], the
    # same ring at orbfac 0.005: tests/data/phantom_spin_ring_halfdt.npz) and stay below 1e-5
    # of the spin's own L change.
    h = dict(np.load(RING_HALF))
    l_spin = float(np.abs(d["lledger_spin"]).max())
    l_turn = float(np.abs(d["lledger_spin_without"]).max())
    check("phantom ring: L ledger residual / spin's L change", 0.0, l_spin / l_turn, atol=1e-5)
    check("phantom ring: L residual dt / (dt/2) (first order)", 2.0,
          l_spin / float(np.abs(h["lledger_spin"]).max()), atol=0.4)  # fmt: skip
    check("phantom ring: half step, same node rate", 1.0,
          float(h["rate_phantom"] / h["rate_ours"]), rtol=0.01)  # fmt: skip
    check("phantom ring: and L really turned (|dL|/|L| without it > 0.1)", True,
          bool(l_turn > 0.1))  # fmt: skip
    print(f"    ledger drift: with W {spin_drift:.2e}, without W "
          f"{np.abs(d['ledger_spin_without_w']).max():.2e}, no spin "
          f"{np.abs(d['ledger_nospin']).max():.2e}")  # fmt: skip
