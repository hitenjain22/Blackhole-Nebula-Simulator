"""The 3D nebula pulled out by the infalling cloud (Hiten 2026-11-30: "I want the ball of gas to
actually BE A PART of the nebula ... ripping and stretching off of the nebula itself"; "a gooey
stretch works better than a snap"; DECISIONS 2026-11-30 "nebula drag"). Labelled cheat: the
nebula (render/nebula_volume.py) is painted and static; here it is moved at render time by a
made-up flow that follows the cloud, so the cloud drags a gooey tail of the nebula out with it.

Flow (render time; days and code lengths): the cloud's centre c(t) moves with U(t) = dc/dt; the
nebula's material moves with

    v(x, t) = curl curl (phi U),  phi = (sigma^2 / 2) exp(-r^2 / 2 sigma^2),  d = x - c, r = |d|
            = e^(-r^2 / 2 sigma^2) [U (1 - r^2 / 2 sigma^2) + d (d . U) / 2 sigma^2]

v = U at the centre (the material there moves with the cloud), falls off over sigma, and as the
curl of a field its divergence is 0: the flow keeps volumes, so the pulled-out material does not
appear or vanish, it stretches long and thin like taffy (and swirls back at the sides). The flow
runs from day 0 to ``stop_day`` (afterwards nothing moves: the map stays at stop_day).

Backward map: where the material at p on day t was on day 0, X0(p, t), by RK4 backward along
v. The renderer samples the static nebula at X0 instead of p, times a fade with the distance
the material moved, keep = 1 - smoothstep((|p - X0| - fade_from) / (fade_to - fade_from)): the
tail and the glow riding with the cloud thin away as the cloud travels toward the hole, so
nothing has to snap.

The cloud's path is tabulated once (PCHIP through its centre of mass at each snapshot, sampled
every TABLE_DT days; c and U linear between table points) and the RK4 steps are a fixed
schedule (the cloud moves at most step_frac sigma per step), the same for the readable reference
(``backward_map_reference``, NumPy) and the fast copy (``_backward_map_fast``, Numba); tests:
tests/render/test_nebula_drag.py. The map is computed on a grid of nodes (every cell_frac
sigma) over the box of the path so far, padded by ``pad`` sigma (beyond it the flow moved
nothing: < 1e-5 sigma U per unit time), in the render's frame, and sampled trilinearly between
nodes; outside the box X0 = p.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

TABLE_DT = 0.05  # days between path table points


@dataclass(frozen=True)
class DragConfig:
    sigma: float = 300.0  # the flow's reach round the cloud's centre (code units)
    fade_from: float = 1500.0  # material moved farther than this starts to fade
    fade_to: float = 4000.0  # and is gone here
    stop_day: float = 92.0  # the flow stops after this day
    # map node spacing / sigma: 0.1 keeps the map's interpolation error under one nebula voxel
    # (measured on a curved path: max 19, median 0.4 units at sigma 300; 0.2 gave max 72)
    cell_frac: float = 0.1
    pad: float = 5.0  # map box: the path so far +- pad sigma
    step_frac: float = 1.0 / 6.0  # RK4: the cloud moves at most this x sigma per step


@dataclass(frozen=True)
class PathTable:
    """The cloud's centre c and velocity U (per day), every TABLE_DT days from day 0."""

    c: np.ndarray  # (m, 3)
    u: np.ndarray  # (m, 3)
    dt: float = TABLE_DT

    @property
    def day_max(self) -> float:
        return (len(self.c) - 1) * self.dt


def path_table(days: np.ndarray, centres: np.ndarray, day_max: float) -> PathTable:
    """PCHIP through the cloud's centre at the snapshot days, tabulated (with its derivative)
    from day 0 to day_max."""
    from scipy.interpolate import PchipInterpolator

    f = PchipInterpolator(np.asarray(days, float), np.asarray(centres, float), axis=0)
    t = np.arange(0.0, day_max + 0.5 * TABLE_DT, TABLE_DT)
    return PathTable(f(t), f.derivative()(t))


def at(tab: PathTable, day: float) -> tuple[np.ndarray, np.ndarray]:
    """(c, U) on ``day`` (linear between table points; held at the ends)."""
    f = min(max(day / tab.dt, 0.0), len(tab.c) - 1.0)
    i = min(int(f), len(tab.c) - 2)
    w = f - i
    return (1 - w) * tab.c[i] + w * tab.c[i + 1], (1 - w) * tab.u[i] + w * tab.u[i + 1]


def flow_reference(x: np.ndarray, c: np.ndarray, u: np.ndarray, sigma: float) -> np.ndarray:
    """v (n, 3) at points x (n, 3) round a cloud at c moving with u (module notes)."""
    d = np.asarray(x, float) - c
    q = (d * d).sum(axis=1) / (2.0 * sigma * sigma)
    e = np.exp(-q)
    return e[:, None] * (u[None, :] * (1.0 - q)[:, None]
                         + d * ((d @ u) / (2.0 * sigma * sigma))[:, None])  # fmt: skip


def schedule(tab: PathTable, day: float, cfg: DragConfig) -> np.ndarray:
    """RK4 step boundaries from min(day, stop_day) down to 0 (decreasing; the cloud moves at
    most step_frac sigma per step)."""
    t = min(day, cfg.stop_day, tab.day_max)
    out = [t]
    while t > 1e-12:
        sp = float(np.linalg.norm(at(tab, t)[1]))
        h = min(t, cfg.step_frac * cfg.sigma / max(sp, 1e-9))
        t = max(t - h, 0.0)
        out.append(t)
    return np.array(out)


def backward_map_reference(p: np.ndarray, tab: PathTable, steps: np.ndarray,
                           sigma: float) -> np.ndarray:  # fmt: skip
    """X0 (n, 3): where the material at p (n, 3) on day steps[0] was on day steps[-1] (RK4
    backward along the flow over the schedule)."""
    x = np.asarray(p, float).copy()
    for t, t1 in zip(steps[:-1], steps[1:], strict=True):
        h = t - t1

        def v(xx, tt):
            c, u = at(tab, tt)
            return flow_reference(xx, c, u, sigma)

        k1 = v(x, t)
        k2 = v(x - 0.5 * h * k1, t - 0.5 * h)
        k3 = v(x - 0.5 * h * k2, t - 0.5 * h)
        k4 = v(x - h * k3, t - h)
        x = x - h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return x


# --------------------------------------------------------------------------- fast (Numba)


@njit(cache=True, inline="always")
def _at_nb(cc, uu, dt, day, out_c, out_u):
    f = min(max(day / dt, 0.0), cc.shape[0] - 1.0)
    i = min(int(f), cc.shape[0] - 2)
    w = f - i
    for k in range(3):
        out_c[k] = (1 - w) * cc[i, k] + w * cc[i + 1, k]
        out_u[k] = (1 - w) * uu[i, k] + w * uu[i + 1, k]


@njit(cache=True, inline="always")
def _flow_nb(x0, x1, x2, c, u, sigma, out):
    d0, d1, d2 = x0 - c[0], x1 - c[1], x2 - c[2]
    q = (d0 * d0 + d1 * d1 + d2 * d2) / (2.0 * sigma * sigma)
    e = math.exp(-q)
    du = (d0 * u[0] + d1 * u[1] + d2 * u[2]) / (2.0 * sigma * sigma)
    out[0] = e * (u[0] * (1.0 - q) + d0 * du)
    out[1] = e * (u[1] * (1.0 - q) + d1 * du)
    out[2] = e * (u[2] * (1.0 - q) + d2 * du)


@njit(cache=True, parallel=True)
def _backward_map_fast(p, cc, uu, dt, steps, sigma):
    n = p.shape[0]
    out = np.empty((n, 3))
    m = steps.shape[0]
    for i in prange(n):
        c = np.empty(3)
        u = np.empty(3)
        k1 = np.empty(3)
        k2 = np.empty(3)
        k3 = np.empty(3)
        k4 = np.empty(3)
        x0, x1, x2 = p[i, 0], p[i, 1], p[i, 2]
        for s in range(m - 1):
            t = steps[s]
            h = t - steps[s + 1]
            _at_nb(cc, uu, dt, t, c, u)
            _flow_nb(x0, x1, x2, c, u, sigma, k1)
            _at_nb(cc, uu, dt, t - 0.5 * h, c, u)
            _flow_nb(x0 - 0.5 * h * k1[0], x1 - 0.5 * h * k1[1], x2 - 0.5 * h * k1[2], c, u,
                     sigma, k2)  # fmt: skip
            _flow_nb(x0 - 0.5 * h * k2[0], x1 - 0.5 * h * k2[1], x2 - 0.5 * h * k2[2], c, u,
                     sigma, k3)  # fmt: skip
            _at_nb(cc, uu, dt, t - h, c, u)
            _flow_nb(x0 - h * k3[0], x1 - h * k3[1], x2 - h * k3[2], c, u, sigma, k4)
            x0 -= h / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
            x1 -= h / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
            x2 -= h / 6.0 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
        out[i, 0], out[i, 1], out[i, 2] = x0, x1, x2
    return out


def backward_map_fast(p: np.ndarray, tab: PathTable, steps: np.ndarray, sigma: float):
    """backward_map_reference, fast (Numba; points in parallel)."""
    return _backward_map_fast(np.ascontiguousarray(p, dtype=float), tab.c, tab.u, tab.dt,
                              np.asarray(steps, float), float(sigma))  # fmt: skip


# --------------------------------------------------------------------------- the map


@dataclass(frozen=True)
class DragMap:
    """X0 on a node grid in the render's frame: node (i, j, k) at lo + (i, j, k) cell holds
    x0[k, j, i] (GPU texel (i, j, k)); outside [lo, lo + (n - 1) cell] the map is p itself."""

    lo: np.ndarray
    cell: float
    x0: np.ndarray  # (n2, n1, n0, 3) float32
    fade_from: float
    fade_to: float

    @property
    def dims(self) -> tuple[int, int, int]:
        return self.x0.shape[2], self.x0.shape[1], self.x0.shape[0]


def build_map(tab: PathTable, day: float, cfg: DragConfig, rot=None) -> DragMap | None:
    """The drag map on ``day`` in the render's frame (points there are rot @ world; None = the
    world frame); None on day 0 (nothing has moved)."""
    steps = schedule(tab, day, cfg)
    if len(steps) < 2:
        return None
    t = steps[0]
    k = int(np.ceil(t / tab.dt)) + 1
    path = tab.c[: max(k, 2)]
    if rot is not None:
        path = path @ np.asarray(rot, float).T
    pad = cfg.pad * cfg.sigma
    cell = cfg.cell_frac * cfg.sigma
    lo = path.min(axis=0) - pad
    n = np.ceil((path.max(axis=0) + pad - lo) / cell).astype(int) + 1
    axes = [lo[a] + np.arange(n[a]) * cell for a in range(3)]
    z, y, x = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    nodes = np.stack([x, y, z], axis=-1).reshape(-1, 3)  # render frame, (k, j, i) order
    world = nodes if rot is None else nodes @ np.asarray(rot, float)
    x0 = backward_map_fast(world, tab, steps, cfg.sigma)
    if rot is not None:
        x0 = x0 @ np.asarray(rot, float).T
    return DragMap(lo, float(cell), x0.reshape(n[2], n[1], n[0], 3).astype(np.float32),
                   float(cfg.fade_from), float(cfg.fade_to))  # fmt: skip


def source(dm: DragMap, p) -> np.ndarray:
    """X0 at p (trilinear between nodes; p itself outside the map's box)."""
    p = np.asarray(p, float)
    f = (p - dm.lo) / dm.cell
    n0, n1, n2 = dm.dims
    if not (0.0 <= f[0] <= n0 - 1 and 0.0 <= f[1] <= n1 - 1 and 0.0 <= f[2] <= n2 - 1):
        return p
    i = [min(int(f[a]), (n0, n1, n2)[a] - 2) for a in range(3)]
    t = [f[a] - i[a] for a in range(3)]
    out = np.zeros(3)
    for a in range(2):
        for b in range(2):
            for c in range(2):
                w = ((t[0] if a else 1 - t[0]) * (t[1] if b else 1 - t[1])
                     * (t[2] if c else 1 - t[2]))  # fmt: skip
                out += w * dm.x0[i[2] + c, i[1] + b, i[0] + a].astype(float)
    return out


def inside(dm: DragMap, p) -> bool:
    f = (np.asarray(p, float) - dm.lo) / dm.cell
    n0, n1, n2 = dm.dims
    return bool(0.0 <= f[0] <= n0 - 1 and 0.0 <= f[1] <= n1 - 1 and 0.0 <= f[2] <= n2 - 1)


def box_distance(dm: DragMap, p) -> float:
    """Distance from p to the map's box (0 inside): a ray from p travels at least this far
    before any moved material, so the march's steps outside the box may be this long and no
    longer (nebula_volume.step_limit, nebula_layers.step_limit; the shader's drag_gap)."""
    p = np.asarray(p, float)
    hi = dm.lo + (np.array(dm.dims) - 1) * dm.cell
    out = np.maximum(np.maximum(dm.lo - p, p - hi), 0.0)
    return math.sqrt(float(out @ out))


def keep(dm: DragMap, p, x0) -> float:
    """1 - smoothstep((|p - X0| - fade_from) / (fade_to - fade_from)): material that moved far
    fades away (module notes)."""
    dd = np.asarray(p, float) - np.asarray(x0, float)
    z = (math.sqrt(float(dd @ dd)) - dm.fade_from) / (dm.fade_to - dm.fade_from)
    z = min(max(z, 0.0), 1.0)
    return 1.0 - z * z * (3.0 - 2.0 * z)
