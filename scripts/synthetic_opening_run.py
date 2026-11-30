"""A stand-in run for the opening (days 0-94) where the real Phantom runs are not on the
machine (cloud containers, CI): the story's start cloud (radius 60, 10^4 K, gas + radiation
EOS, the r_p 25 / r_a 5,000 orbit) moved along gravity-only GN orbits (render.interpolate.advance,
the in-between-frame integrator), with SPH-like densities from the k nearest neighbours.

Not physics for the video: no pressure, no cooling, so the cloud stays at 10^4 K and stretches
ballistically (tidal stretching far from the hole is close to ballistic, so the shape is a fair
preview until a few days before pericentre). For look checks of the opening only.

Usage: uv run python scripts/synthetic_opening_run.py NAME [n=20000] [every_days=2] [to_day=94]
Writes runs/NAME/ (refuses an existing folder, rule 8) with a manifest.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from nebula.physics.gravity import gn_p_from_v
from nebula.render.director import CODE_DAY
from nebula.render.interpolate import advance
from nebula.sim.cloud import cloud_ic
from nebula.sim.coupled import CoupledConfig

ROOT = Path(__file__).resolve().parents[1]
K_NEIGH = 64  # neighbours for the density estimate
ETA = 1.6  # h = ETA (m / rho)^(1/3), the runs' hfact


def density_h(x: np.ndarray, m: float) -> tuple[np.ndarray, np.ndarray]:
    """rho from the K_NEIGH nearest neighbours (k m / the ball volume), h = ETA (m / rho)^(1/3)."""
    d, _ = cKDTree(x).query(x, k=K_NEIGH)
    rho = K_NEIGH * m / (4.0 / 3.0 * np.pi * d[:, -1] ** 3)
    return rho, ETA * (m / rho) ** (1.0 / 3.0)


def main() -> None:
    name = sys.argv[1]
    opts = dict(a.split("=", 1) for a in sys.argv[2:])
    n = int(opts.get("n", 20000))
    every = float(opts.get("every_days", 2.0))
    to_day = float(opts.get("to_day", 94.0))
    folder = ROOT / "runs" / name
    if folder.exists():
        sys.exit(f"{folder} exists (rule 8: never overwrite a run)")
    (folder / "snapshots").mkdir(parents=True)
    hydro = CoupledConfig().hydro
    ic = cloud_ic(n_target=n, radius=60.0, seed=1, hydro=hydro)
    m = float(ic.mass[0])
    x, p = ic.x.copy(), gn_p_from_v(ic.x, ic.v)
    ids = np.arange(len(x), dtype=np.int64)
    days = np.arange(0.0, to_day + 1e-9, every)
    for k, day in enumerate(days):
        if k > 0:
            x, p, alive = advance(x, p, every * CODE_DAY)
            x, p, ids, ic_u = x[alive], p[alive], ids[alive], ic.u[alive]
        else:
            ic_u = ic.u
        rho, h = density_h(x, m)
        np.savez(folder / "snapshots" / f"snap_{k:05d}.npz", t=np.float64(day * CODE_DAY),
                 x=x.astype(np.float32), p=p.astype(np.float32), u=ic_u.astype(np.float32),
                 rho=rho.astype(np.float32), h=h.astype(np.float32), ids=ids)  # fmt: skip
        print(f"day {day:5.1f}: {len(x)} particles, median h {np.median(h):.1f}", flush=True)
    man = {"config": {"eos": hydro.eos, "gravity": "gn", "r_acc": 4.0, "particle_mass": m,
                      "source": "scripts/synthetic_opening_run.py (ballistic stand-in, no "
                                "pressure or cooling; look checks only)",
                      "n": n, "every_days": every, "seed": 1}}  # fmt: skip
    (folder / "manifest.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
