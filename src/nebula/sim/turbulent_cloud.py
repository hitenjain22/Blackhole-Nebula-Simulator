"""Add turbulent motion to a cloud's particles (phases/phase-14-nebula.md N4, first piece).

The field is physics.turbulence.solenoidal_field on a periodic grid laid over the cloud (box of
side 2 R around its centre of mass), read at each particle by trilinear interpolation. Then, as
N4 asks ("mean velocity and spin removed: keeps the tested orbit"), the mass-weighted mean
velocity and the rigid rotation carrying the field's angular momentum about the centre of mass
are taken out, and what remains is scaled to a mass-weighted rms speed of mach x c_s. The result
is added to the cloud's orbital velocity, so the centre of mass moves exactly as before.

Code units (G = c = M_bh = 1); c_s from units.gas_sound_speed_from_temperature.
"""

import numpy as np

from nebula.physics.turbulence import solenoidal_field


def interpolate_periodic(field: np.ndarray, points: np.ndarray, origin: np.ndarray,
                         size: float) -> np.ndarray:  # fmt: skip
    """Trilinear interpolation of a periodic grid field (c, n, n, n) covering the cube
    [origin, origin + size)^3 (cell-corner samples at origin + i size/n) at points (N, 3).
    Returns (N, c)."""
    n = field.shape[1]
    g = (np.asarray(points, float) - origin) / size * n
    i0 = np.floor(g).astype(int)
    f = g - i0
    out = np.zeros((len(g), field.shape[0]))
    for dx in (0, 1):
        wx = f[:, 0] if dx else 1 - f[:, 0]
        ix = (i0[:, 0] + dx) % n
        for dy in (0, 1):
            wy = f[:, 1] if dy else 1 - f[:, 1]
            iy = (i0[:, 1] + dy) % n
            for dz in (0, 1):
                wz = f[:, 2] if dz else 1 - f[:, 2]
                iz = (i0[:, 2] + dz) % n
                out += (wx * wy * wz)[:, None] * field[:, ix, iy, iz].T
    return out


def remove_bulk_motion(x: np.ndarray, dv: np.ndarray, m: np.ndarray) -> np.ndarray:
    """dv with its mass-weighted mean and its rigid rotation about the centre of mass removed:
    dv - <dv> - w x (x - x_cm), with w = I^-1 L (L the angular momentum of dv - <dv> about the
    centre of mass, I the inertia tensor). After this sum m dv = 0 and sum m (x - x_cm) x dv = 0
    (to rounding)."""
    m = np.asarray(m, float)
    xc = x - (m[:, None] * x).sum(0) / m.sum()
    d = dv - (m[:, None] * dv).sum(0) / m.sum()
    ang = (m[:, None] * np.cross(xc, d)).sum(0)
    r2 = (xc**2).sum(1)
    outer = (m[:, None, None] * xc[:, :, None] * xc[:, None, :]).sum(0)
    inertia = (m * r2).sum() * np.eye(3) - outer
    w = np.linalg.solve(inertia, ang)
    d = d - np.cross(w, xc)
    return d - (m[:, None] * d).sum(0) / m.sum()


def turbulent_velocities(x: np.ndarray, m: np.ndarray, radius: float, rms_speed: float,
                         rng: np.random.Generator, n_grid: int = 128,
                         slope: float = -4.0) -> np.ndarray:  # fmt: skip
    """Turbulent velocity kicks (N, 3) for particles at x (N, 3) with masses m: k^slope
    solenoidal field on an n_grid^3 box of side 2 radius around the centre of mass, bulk motion
    and spin removed, mass-weighted rms speed = rms_speed. Add them to the orbital velocities."""
    m = np.asarray(m, float)
    centre = (m[:, None] * x).sum(0) / m.sum()
    field = solenoidal_field(n_grid, rng, slope=slope)
    dv = remove_bulk_motion(x, interpolate_periodic(field, x, centre - radius, 2 * radius), m)
    rms = np.sqrt((m * (dv**2).sum(1)).sum() / m.sum())
    return dv * (rms_speed / rms)


def add_turbulence(ic, mach: float, seed: int, radius: float, n_grid: int = 128):
    """A copy of a CloudIC (sim/cloud.py) with turbulent kicks of rms speed mach x c_s(10^4 K)
    added to its velocities (N4 step 1; docs/research/n4_lumpy_cloud_plan.md). mach = 0 returns
    the cloud unchanged, so old runs reproduce. The centre of mass, its velocity and the
    cloud's spin about it are unchanged (remove_bulk_motion), so the tested orbit is kept."""
    from dataclasses import replace

    from nebula.sim.cloud import CLOUD_TEMPERATURE
    from nebula.units import gas_sound_speed_from_temperature

    if mach <= 0:
        return ic
    c_s = float(gas_sound_speed_from_temperature(CLOUD_TEMPERATURE))
    dv = turbulent_velocities(ic.x, ic.mass, radius, mach * c_s, np.random.default_rng(seed),
                              n_grid=n_grid)  # fmt: skip
    return replace(ic, v=ic.v + dv)
