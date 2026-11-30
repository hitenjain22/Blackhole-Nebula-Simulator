"""Measure the Phantom spin ring check (phantom/tests/ring_ic.py runs) and the same particles in
our physics (physics/spin.py, DOP853): writes tests/data/phantom_spin_ring.npz.

    uv run --with sarracen --with scikit-learn python phantom/tests/ring_check.py \
        SPIN_DIR NOSPIN_DIR OUT

Node angle: of the total angular momentum L about the spin axis j (spin tilt 30 deg, azimuth 0):
atan2 of L_perp's components in the plane normal to j. Ledger: E = sum_all m (H_GN(x, p) + u)
+ E_rad (swallowed particles included, frozen) minus nb_wspin, relative to sum m |H| at t = 0."""

import glob
import sys

import numpy as np
import sarracen
from scipy.integrate import solve_ivp

from nebula.physics.gravity import gn_accel, gn_hamiltonian, gn_p_from_v
from nebula.physics.spin import spin_accel

A, TILT = 0.9, np.radians(30.0)
J = np.array([np.sin(TILT), 0.0, np.cos(TILT)])
E1 = np.cross(J, [0, 1.0, 0])
E1 /= np.linalg.norm(E1)
E2 = np.cross(J, E1)


def load(run):
    rows = []
    for f in sorted(glob.glob(f"{run}/ring_0*"))[:]:
        d = sarracen.read_phantom(f)
        s = d[0] if isinstance(d, tuple) else d
        x, v = s[["x", "y", "z"]].to_numpy(), s[["vx", "vy", "vz"]].to_numpy()
        m = s.params["massoftype"]
        p = gn_p_from_v(x, v)
        lv = m * np.cross(x, p).sum(0)
        # E_rad (nb_erad, the patch's radiated-energy total) counts as energy still owned
        e = m * (gn_hamiltonian(x, p).sum() + s["u"].to_numpy().sum()) + s.params.get(
            "nb_erad", 0.0
        )
        rows.append(
            (
                s.params["time"],
                np.arctan2(lv @ E2, lv @ E1),
                e,
                s.params.get("nb_wspin", 0.0),
                m * np.abs(gn_hamiltonian(x, p)).sum(),
                x,
                v,
                lv,
                np.array([s.params.get(f"nb_lspin{c}", 0.0) for c in "xyz"]),
            )
        )
    return rows


def node_rate(t, node):
    return np.polyfit(t, np.unwrap(node), 1)[0]


spin, nospin, out = load(sys.argv[1]), load(sys.argv[2]), sys.argv[3]
t = np.array([r[0] for r in spin])
node_ph = np.unwrap([r[1] for r in spin])
rate_ph = node_rate(t, node_ph)
# our physics, the same starting particles (every 20th), test particles
x0, v0 = spin[0][5][::20], spin[0][6][::20]


def rhs(_, s):
    x, v = s[:3], s[3:]
    return np.concatenate([v, gn_accel(x, v) + spin_accel(x, v, A, J)])


lsum = np.zeros((len(t), 3))
for xi, vi in zip(x0, v0, strict=True):
    sol = solve_ivp(rhs, [0, t[-1]], np.concatenate([xi, vi]), method="DOP853", rtol=1e-11,
                    atol=1e-13, t_eval=t)  # fmt: skip
    lsum += np.cross(sol.y[:3].T, gn_p_from_v(sol.y[:3].T, sol.y[3:].T))
rate_ref = node_rate(t, np.arctan2(lsum @ E2, lsum @ E1))


def led(rows):
    return np.array([(r[2] - r[3] - rows[0][2] + rows[0][3]) / rows[0][4] for r in rows])


led_now = np.array([(r[2] - spin[0][2]) / spin[0][4] for r in spin])


def lled(rows, with_torque=True):
    l0 = rows[0][7] - (rows[0][8] if with_torque else 0)
    return np.array(
        [
            np.linalg.norm(r[7] - (r[8] if with_torque else 0) - l0) / np.linalg.norm(rows[0][7])
            for r in rows
        ]
    )


np.savez(out, lledger_spin=lled(spin), lledger_spin_without=lled(spin, False),
         lledger_nospin=lled(nospin), t=t, node_phantom=node_ph, rate_phantom=rate_ph,
         rate_ours=rate_ref,
         ledger_spin=led(spin), ledger_spin_without_w=led_now, ledger_nospin=led(nospin),
         node_nospin=np.unwrap([r[1] for r in nospin]),
         wspin=np.array([r[3] for r in spin]))  # fmt: skip
print(f"node rate Phantom {rate_ph:.6e}, ours {rate_ref:.6e}, ratio {rate_ph / rate_ref:.5f}")
print(
    f"ledger max |drift|: spin (with W) {np.abs(led(spin)).max():.2e}, without W "
    f"{np.abs(led_now).max():.2e}, no spin {np.abs(led(nospin)).max():.2e}"
)
