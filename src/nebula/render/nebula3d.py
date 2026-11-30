"""The real 3D nebula arm (Hiten 2026-11-29; docs/research/nebula3d_plan.md; DECISIONS
2026-11-29): static procedural "nebula particles" around the cloud's start, drawn by the same gas
renderer as the simulated cloud (same emission-line colours, true parallax, lensed by the hole).
Labelled cheat: procedural, not simulated; it does not move or feel gravity.

Shape, in world coordinates (code units), with the arm's axis from the tip T (the cloud's start
pushed back by ``tip_back`` along u, so the blob sits on the arm's leading edge) to the root
T + length u (u = ``direction``, normalized, pointing away from the hole):

    s       = clip((p - T) . u / length, 0, 1)          position along the arm (0 tip, 1 root)
    d       = |p - T - s length u|                      distance from the axis
    R(s)    = r_tip + (r_root - r_tip) s^0.7             tube radius, widening to the root
    taper   = (r_tip / R(s))^taper x (1 - smoothstep((s - (1 - end_fade)) / end_fade))
            the density thins as the tube widens (taper 1/2 keeps the line glow across the arm,
            ~ n^2 x width, about even from tip to root, so the root does not outshine the tip)
            and fades to nothing over the last ``end_fade`` of the length, so the arm has no
            visible end and runs out into the painted nebula behind it (2026-11-30)
    q       = p / scale + WARP (fbm(p/2scale + 11), fbm(.. + 23), fbm(.. + 37))   (folds)
    edge    = smoothstep((R(s) (0.75 + 0.5 fbm(q / 2 + 5)) - d) / (0.35 R(s)))   lumpy surface
    ridge   = 1 - |2 fbm(q) - 1|                         filaments (backdrop.py's recipe)
    rho     = edge (FILL + RIDGE_GAIN ridge^3) (1 - cavity) taper,
    cavity  = smoothstep((cavity_r - |p - C|) / (0.3 cavity_r))   the blob's own volume (C the
              cloud's start) is left empty: the simulated cloud is the gas there, and after it
              leaves the arm keeps a torn-out pocket

fbm is backdrop._fbm_ref (value noise, 4 octaves) in units of ``scale``. Particles: rejection
sampling of rho / RHO_MAX in the arm's bounding box (seeded), equal masses (the field's integral
/ N), smoothing length h = ETA (m / rho)^(1/3) clipped to [h_min, h_max]. The density is scaled
so that rho's 99th percentile over the particles equals ``density`` x the cloud's mean starting
density (units.CLOUD_MASS... via sim.cloud). Colour tag per particle in [0, 1] (N4 tags:
0.5 neutral): 0.5 + tag_spread (fbm(q / 3 + 71) - 0.5) / 0.15, clipped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nebula.render.backdrop import _fbm_ref

WARP = 1.2
FILL = 0.25
RIDGE_GAIN = 1.5
RHO_MAX = FILL + RIDGE_GAIN  # the field's upper bound (edge, ridge <= 1)
ETA = 1.2


def _smooth(z):
    z = np.clip(z, 0.0, 1.0)
    return z * z * (3.0 - 2.0 * z)


@dataclass(frozen=True)
class Nebula3DConfig:
    cloud_start: tuple[float, float, float] = (5000.0, 0.0, 0.0)
    cloud_radius: float = 60.0  # the story's cloud (its mean density sets the nebula's)
    direction: tuple[float, float, float] = (1.0, 0.35, -0.15)  # tip -> root (away from hole)
    length: float = 1800.0
    tip_back: float = 40.0  # the arm's tip sits this far behind the cloud's centre
    r_tip: float = 90.0
    r_root: float = 650.0
    scale: float = 160.0  # noise feature size (units)
    cavity_r: float = 75.0  # empty pocket where the simulated cloud is
    n: int = 300_000
    seed: int = 7
    density: float = 0.3  # 99th-percentile density / the cloud's mean starting density
    h_min: float = 6.0
    h_max: float = 60.0
    tag_spread: float = 0.8
    taper: float = 0.0  # density x (r_tip / R(s))^taper (0: off, the 2026-11-29 arm)
    end_fade: float = 0.0  # share of the length over which the root fades out (0: off)


@dataclass(frozen=True)
class NebulaParticles:
    x: np.ndarray  # (n, 3)
    h: np.ndarray  # (n,)
    rho: np.ndarray  # (n,) field density at the particle (units of the cloud's mean)
    mass: float  # per particle (cloud_mean_rho x volume units)
    tag: np.ndarray  # (n,) colour tag in [0, 1]


def _frame(cfg: Nebula3DConfig):
    u = np.asarray(cfg.direction, float)
    u /= np.linalg.norm(u)
    tip = np.asarray(cfg.cloud_start, float) + cfg.tip_back * u
    return u, tip


def field(p: np.ndarray, cfg: Nebula3DConfig) -> np.ndarray:
    """The arm's density shape at points p (n, 3), in [0, RHO_MAX] (module docstring)."""
    u, tip = _frame(cfg)
    rel = p - tip
    s = np.clip(rel @ u / cfg.length, 0.0, 1.0)
    d = np.linalg.norm(rel - (s * cfg.length)[:, None] * u, axis=1)
    rad = cfg.r_tip + (cfg.r_root - cfg.r_tip) * s**0.7
    a = p / cfg.scale
    b = a / 2.0
    q = a + WARP * np.stack([_fbm_ref(b[:, 0] + 11, b[:, 1] + 11, b[:, 2] + 11, 3, 101),
                             _fbm_ref(b[:, 0] + 23, b[:, 1] + 23, b[:, 2] + 23, 3, 102),
                             _fbm_ref(b[:, 0] + 37, b[:, 1] + 37, b[:, 2] + 37, 3, 103)],
                            axis=1)  # fmt: skip
    lump = _fbm_ref(q[:, 0] / 2 + 5, q[:, 1] / 2 + 5, q[:, 2] / 2 + 5, 3, 104)
    edge = _smooth((rad * (0.75 + 0.5 * lump) - d) / (0.35 * rad))
    ridge = 1.0 - np.abs(2.0 * _fbm_ref(q[:, 0], q[:, 1], q[:, 2], 4, 105) - 1.0)
    dc = np.linalg.norm(p - np.asarray(cfg.cloud_start, float), axis=1)
    cavity = _smooth((cfg.cavity_r - dc) / (0.3 * cfg.cavity_r))
    taper = (cfg.r_tip / rad) ** cfg.taper
    if cfg.end_fade > 0.0:
        taper = taper * (1.0 - _smooth((s - (1.0 - cfg.end_fade)) / cfg.end_fade))
    return edge * (FILL + RIDGE_GAIN * ridge**3) * (1.0 - cavity) * taper


def tags(p: np.ndarray, cfg: Nebula3DConfig) -> np.ndarray:
    a = p / cfg.scale / 3.0 + 71.0
    g = _fbm_ref(a[:, 0], a[:, 1], a[:, 2], 3, 106)
    return np.clip(0.5 + cfg.tag_spread * (g - 0.5) / 0.15, 0.0, 1.0)


def bounding_box(cfg: Nebula3DConfig) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned box (lo, hi) holding the whole arm (tube radius x 1.25 for the lumps)."""
    u, tip = _frame(cfg)
    root = tip + cfg.length * u
    r = 1.25 * cfg.r_root
    lo = np.minimum(tip - 1.25 * cfg.r_tip, root - r)
    hi = np.maximum(tip + 1.25 * cfg.r_tip, root + r)
    return lo, hi


def sample(cfg: Nebula3DConfig, cloud_mean_rho: float = 1.0) -> NebulaParticles:
    """cfg.n particles following the field (rejection sampling, seeded): see the module notes.
    Densities and the particle mass in units of ``cloud_mean_rho`` x 1 (pass the cloud's mean
    starting density in gas code units to get gas code units)."""
    rng = np.random.default_rng(cfg.seed)
    lo, hi = bounding_box(cfg)
    vol = float(np.prod(hi - lo))
    got, tried, acc_sum = [], 0, 0.0
    need = cfg.n
    while need > 0:
        m = max(4 * need, 50_000)
        p = lo + (hi - lo) * rng.random((m, 3))
        f = field(p, cfg)
        keep = rng.random(m) * RHO_MAX < f
        tried += m
        acc_sum += f.sum()
        got.append(p[keep][:need])
        need -= int(min(keep.sum(), need))
    x = np.concatenate(got)
    rho_field = field(x, cfg)
    # density scale: the 99th percentile at the particles = cfg.density x the cloud's mean
    k = cfg.density * cloud_mean_rho / np.percentile(rho_field, 99)
    total = k * vol * acc_sum / tried  # integral of the scaled field over the box
    mass = total / cfg.n
    rho = k * rho_field
    h = np.clip(ETA * (mass / np.maximum(rho, 1e-30)) ** (1.0 / 3.0), cfg.h_min, cfg.h_max)
    return NebulaParticles(x=x, h=h, rho=rho, mass=float(mass), tag=tags(x, cfg))


BOX_N = 192  # nebula box cells per side (192: ~13 units, 170 MB of textures on the Mac GPU)


def config_from_settings(d: dict) -> tuple[Nebula3DConfig, int]:
    """(Nebula3DConfig, box cells per side) from a shot's [nebula3d] table (unknown keys are
    an error; ``on`` and ``box_n`` are the renderer's)."""
    d = dict(d)
    d.pop("on", None)
    box_n = int(d.pop("box_n", BOX_N))
    names = set(Nebula3DConfig.__dataclass_fields__)
    bad = sorted(set(d) - names)
    if bad:
        raise ValueError(f"[nebula3d]: unknown settings {bad}")
    conv = {k: (tuple(float(c) for c in v) if isinstance(v, list) else v) for k, v in d.items()}
    return Nebula3DConfig(**conv), box_n


def box_around(x: np.ndarray, h: np.ndarray, n: int) -> dict:
    """A cubic detail box (CartesianBox keywords) holding every particle's kernel (2 h)."""
    lo = (x - 2.0 * h[:, None]).min(0)
    hi = (x + 2.0 * h[:, None]).max(0)
    size = float((hi - lo).max()) * 1.02
    return {"centre": tuple(float(c) for c in (lo + hi) / 2.0), "size": size, "n": int(n)}
