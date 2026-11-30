"""Starting dump for the Phantom spin ring check (DECISIONS 2026-11-29; phase-11 11.3 tests 2-4,6
at full-code level): N particles in a thin cold ring, r in [49.5, 50.5], in the x-y plane, on GN
circular orbits (speed (r - 2) / (r sqrt(r - 3))), u at 10^4 K, cloud particle mass.

    uv run --with sarracen --with scikit-learn python phantom/tests/ring_ic.py OUT TEMPLATE [n=2000]
"""

import sys

import numpy as np
import sarracen

from nebula.units import gas_u_from_temperature

out, template = sys.argv[1], sys.argv[2]
opts = dict(a.split("=", 1) for a in sys.argv[3:])
n = int(opts.get("n", 2000))
rng = np.random.default_rng(11)
r = rng.uniform(49.5, 50.5, n)
ph = rng.uniform(0, 2 * np.pi, n)
z = rng.normal(0, 0.15, n)
vc = (r - 2) / (r * np.sqrt(r - 3))
x = np.c_[r * np.cos(ph), r * np.sin(ph), z]
v = np.c_[-vc * np.sin(ph), vc * np.cos(ph), np.zeros(n)]
tmpl = sarracen.read_phantom(template)
params = dict((tmpl[0] if isinstance(tmpl, tuple) else tmpl).params)
m = 2.3274e-12  # M_bh, as the 10k cloud trials
params.update(nparttot=np.int32(n), nparttot_2=np.int64(n), npartoftype=np.int32(n),
              massoftype=m, mass=m, time=0.0)  # fmt: skip
sdf = sarracen.SarracenDataFrame(
    {
        "x": x[:, 0],
        "y": x[:, 1],
        "z": x[:, 2],
        "vx": v[:, 0],
        "vy": v[:, 1],
        "vz": v[:, 2],
        "h": np.full(n, 0.6),
        "u": np.full(n, gas_u_from_temperature(1e4)),
    }  # fmt: skip
)
sdf.params = params
sarracen.write_phantom(out, sdf)
print("wrote", out, n)
