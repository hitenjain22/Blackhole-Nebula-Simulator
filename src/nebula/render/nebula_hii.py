"""Nebula v2: a big star-lit nebula beside the cloud's start, with an arm whose tip holds the
cloud (Hiten 2026-12-01; docs/research/nebula_v2_plan.md; DECISIONS 2026-12-01 "Nebula v2").
Render-time look (labelled cheat: not simulated, static, no gravity); the light uses
physics/photoionization.py. Baked into the same eye-centred Volume as render/nebula_volume.py, so
the shader, the drag (render/nebula_drag.py) and neb_tint work unchanged.

Model (world frame, code units; the prototype scripts/proto_nebula_hii.py, current best
outputs/checks/nebula_v2_proto_6.png):
- Density n (units of the cloud's mean): a complex of lumpy ellipsoid lobes (a main lobe beside
  and beyond the blob as seen from the opening camera, ``lobes`` more spread away from the blob
  and sideways), edges ragged by large lumps and fine turbulence; lognormal turbulence
  n = exp(sigma_ln (4 (t - 1/2)) - sigma_ln^2 / 2) with t a domain-warped fBm (6 octaves); a
  hollow round the star cluster (inside the main lobe, toward the camera and the arm); the arm: a
  chain of ``arm_lobes`` lumps from the main lobe's surface out to the blob (the blob in the last
  lump's outer part), of its own less clumpy material on a faint floor, not hollowed.
- Light (physics.photoionization): on a coarse world grid round the complex, the recombination
  column C = integral n^2 s^2 ds from the cluster and the dust column integral n ds (marched on
  the density grid), and an ambient light bath from outside (the galaxy's ultraviolet): the
  smallest of the six axis columns sum n^2 dx to the grid's faces. Ionized fractions:
  x_star = ionized_fraction(C, C_S, front_w), C_S the budget of a Stromgren radius r_s0 x cavity
  past the hollow's wall at mean density; x_amb = ionized_fraction(column_amb, amb_depth,
  front_w); x = max(x_star, amb_gain x_amb).
- Colour: log U = log_u_wall + log((cavity / r)^2 / n) (the cluster's light), or log_u_amb -
  log n where the bath lights it; [O III]/H beta and [N II]/H alpha from physics.photoionization;
  line colours (physics.emission_lines.locked_emissivities_si -> lines_to_xyz -> linear sRGB)
  per unit H alpha, from a table bilinear in (log O3/Hb, log N2/Ha); saturation toward grey at
  each point's luminance.
- Light per unit length: j = n^2 x rgb_lines + scatter n T_dust (cavity / r)^2 rgb_reflection x
  (mean line light / mean scattered light on the grid), T_dust = exp(-kappa dust column);
  absorption alpha = kappa n (1 + dust_lanes S^6), kappa = dust / cavity, S = 1 - |2 fBm - 1|
  (thin dusty sheets: dark lanes; 0 = off). Stored x SCALE (values O(1)-O(100)).

Two copies of the density: ``density_reference`` (NumPy) and ``_density_fast`` (Numba); the
light grids have a plain-Python reference for single voxels (``light_reference``); tests:
tests/render/test_nebula_hii.py.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from numba import njit, prange

from nebula.physics import photoionization as P
from nebula.render.backdrop import LUMA, _fbm, _fbm_ref

SCALE = 1000.0  # stored values / SCALE = per unit length (j and alpha)


@dataclass(frozen=True)
class HiiConfig:
    centre: tuple[float, float, float] = (11930.0, -2830.0, 429.0)  # main lobe
    radii: tuple[float, float, float] = (6000.0, 6000.0, 5000.0)
    lump: float = 0.35  # edge lumpiness (fraction of the radius)
    edge_fine: float = 0.5  # fine turbulence in the edges (ragged rims)
    edge_w: float = 0.12  # edge softness (fraction of the radius)
    lobes: int = 7  # more lobes, away from the blob and sideways
    lobe_spread: float = 1.0
    lobe_side: float = 1.2
    star: tuple[float, float, float] | None = None  # None: in the main lobe toward eye and arm
    star_lean: float = 0.3
    star_depth: float = 0.45
    cavity: float = 2600.0  # the hollow round the cluster
    blob: tuple[float, float, float] = (5000.0, 0.0, 0.0)
    scale: float = 3000.0  # base noise scale
    sigma_ln: float = 2.2  # lognormal clumpiness
    warp: float = 1.0
    r_s0: float = 0.25  # the cluster's reach past the hollow's wall (mean density), / cavity
    front_w: float = 0.25
    log_u_wall: float = -2.8
    dust: float = 9.0  # absorption per unit length at mean density x cavity
    scatter: float = 0.3
    amb_depth: float = 250.0
    amb_gain: float = 0.7
    log_u_amb: float = -3.8
    arm_lobes: int = 4
    arm_r0: float = 1100.0
    arm_r1: float = 700.0
    arm_density: float = 0.8
    arm_sigma: float = 0.7
    arm_floor: float = 0.3
    saturation: float = 0.85
    dust_lanes: float = 0.0  # extra dust in thin sheets (dark lanes): kappa x (1 + this x sheets)
    lane_scale: float = 0.6  # their noise frequency (x the base noise's)
    light_grid: int = 192
    light_steps: int = 160
    seed: int = 21


@dataclass(frozen=True)
class Layout:
    """Lobe and arm-lump ellipsoids (rows: centre xyz, radii xyz) and the cluster's position."""

    lobes: np.ndarray
    arm: np.ndarray
    star: np.ndarray
    blob: np.ndarray


def layout(cfg: HiiConfig, eye) -> Layout:
    """The complex's lobes, the arm's lumps and the cluster, from the settings and the eye (the
    opening camera) (seeded)."""
    blob = np.asarray(cfg.blob, float)
    cen, rad = np.asarray(cfg.centre, float), np.asarray(cfg.radii, float)
    eye = np.asarray(eye, float)
    to_eye = (eye - cen) / np.linalg.norm(eye - cen)
    to_blob = (blob - cen) / np.linalg.norm(blob - cen)
    lean = cfg.star_lean * to_blob + to_eye
    lean /= np.linalg.norm(lean)
    star = (np.asarray(cfg.star, float) if cfg.star is not None
            else cen + cfg.star_depth * rad.mean() * lean)  # fmt: skip
    away = -to_blob
    rng = np.random.default_rng(cfg.seed)
    lobes = [np.r_[cen, rad]]
    for _ in range(cfg.lobes):
        rnd = rng.normal(size=3)
        rnd -= (rnd @ away) * away
        off = away * rng.uniform(0.1, 0.7) + cfg.lobe_side * rnd / np.linalg.norm(
            rnd
        ) * rng.uniform(0.5, 1.0)
        lobes.append(
            np.r_[cen + cfg.lobe_spread * rad.mean() * off, rad * rng.uniform(0.6, 1.1, 3)]
        )
    arm = []
    start = cen + to_blob * rad.mean() * 0.8
    end = blob - to_blob * 0.45 * cfg.arm_r1
    for k in range(cfg.arm_lobes):
        f = (k + 1) / cfg.arm_lobes
        r = cfg.arm_r0 + (cfg.arm_r1 - cfg.arm_r0) * f
        rnd = rng.normal(size=3)
        rnd -= (rnd @ to_blob) * to_blob
        jit = 0.25 * r * rnd / np.linalg.norm(rnd) * (1.0 - 0.7 * f)
        arm.append(np.r_[start + (end - start) * f + jit, r * rng.uniform(0.85, 1.15, 3)])
    return Layout(np.array(lobes), np.array(arm) if arm else np.zeros((0, 6)), star, blob)


def _smooth(z):
    z = np.clip(z, 0.0, 1.0)
    return z * z * (3.0 - 2.0 * z)


# --------------------------------------------------------------------------- density


def density_reference(x: np.ndarray, cfg: HiiConfig, lay: Layout) -> np.ndarray:
    """n (units of the cloud's mean) at world points x (n, 3) (module notes; NumPy original)."""
    x = np.asarray(x, float)
    sd = cfg.seed
    p = x / cfg.scale
    px, py, pz = p[:, 0], p[:, 1], p[:, 2]
    w = cfg.warp
    qx = px + w * (_fbm_ref(px * 0.5 + 11.0, py * 0.5 + 11.0, pz * 0.5 + 11.0, 3, sd + 1) - 0.5)
    qy = py + w * (_fbm_ref(px * 0.5 + 23.0, py * 0.5 + 23.0, pz * 0.5 + 23.0, 3, sd + 2) - 0.5)
    qz = pz + w * (_fbm_ref(px * 0.5 + 37.0, py * 0.5 + 37.0, pz * 0.5 + 37.0, 3, sd + 3) - 0.5)
    turb = _fbm_ref(qx * 1.5, qy * 1.5, qz * 1.5, 6, sd + 5)
    lump = _fbm_ref(qx * 0.5 + 5.0, qy * 0.5 + 5.0, qz * 0.5 + 5.0, 3, sd + 4)
    edge = 1.0 - cfg.lump + 2.0 * cfg.lump * lump + cfg.edge_fine * (turb - 0.5)

    def mask(ells):
        out = np.zeros(len(x))
        for e in ells:
            re = np.linalg.norm((x - e[:3]) / e[3:], axis=1)
            out = np.maximum(out, 1.0 - _smooth((re - edge) / cfg.edge_w))
        return out

    body = mask(lay.lobes)
    rs = np.linalg.norm(x - lay.star, axis=1)
    hollow = _smooth((rs - cfg.cavity * (0.75 + 0.5 * lump)) / (0.35 * cfg.cavity))
    sig = cfg.sigma_ln
    n = body * hollow * np.exp(sig * (turb - 0.5) * 4.0 - 0.5 * sig * sig)
    if len(lay.arm):
        arm = mask(lay.arm)
        s2 = cfg.arm_sigma * sig
        clumps = np.exp(s2 * (turb - 0.5) * 4.0 - 0.5 * s2 * s2)
        n_arm = arm * cfg.arm_density * (cfg.arm_floor + clumps)
        n = np.where(arm > 0.0, np.maximum(n, n_arm), n)
    return n


@njit(cache=True, inline="always")
def _sm(z):
    z = min(max(z, 0.0), 1.0)
    return z * z * (3.0 - 2.0 * z)


@njit(cache=True, parallel=True)
def _density_fast(x, lobes, arm, star, cavity, scale, sig, warp, lumpa, edge_fine, edge_w,
                  arm_den, arm_sig, arm_floor, sd):  # fmt: skip
    n_pts = x.shape[0]
    out = np.zeros(n_pts)
    for i in prange(n_pts):
        px, py, pz = x[i, 0] / scale, x[i, 1] / scale, x[i, 2] / scale
        qx = px + warp * (_fbm(px * 0.5 + 11.0, py * 0.5 + 11.0, pz * 0.5 + 11.0, 3, sd + 1) - 0.5)
        qy = py + warp * (_fbm(px * 0.5 + 23.0, py * 0.5 + 23.0, pz * 0.5 + 23.0, 3, sd + 2) - 0.5)
        qz = pz + warp * (_fbm(px * 0.5 + 37.0, py * 0.5 + 37.0, pz * 0.5 + 37.0, 3, sd + 3) - 0.5)
        turb = _fbm(qx * 1.5, qy * 1.5, qz * 1.5, 6, sd + 5)
        lump = _fbm(qx * 0.5 + 5.0, qy * 0.5 + 5.0, qz * 0.5 + 5.0, 3, sd + 4)
        edge = 1.0 - lumpa + 2.0 * lumpa * lump + edge_fine * (turb - 0.5)
        body = 0.0
        for k in range(lobes.shape[0]):
            ex = (x[i, 0] - lobes[k, 0]) / lobes[k, 3]
            ey = (x[i, 1] - lobes[k, 1]) / lobes[k, 4]
            ez = (x[i, 2] - lobes[k, 2]) / lobes[k, 5]
            body = max(body, 1.0 - _sm((math.sqrt(ex * ex + ey * ey + ez * ez) - edge) / edge_w))
        dx, dy, dz = x[i, 0] - star[0], x[i, 1] - star[1], x[i, 2] - star[2]
        rs = math.sqrt(dx * dx + dy * dy + dz * dz)
        hollow = _sm((rs - cavity * (0.75 + 0.5 * lump)) / (0.35 * cavity))
        n = body * hollow * math.exp(sig * (turb - 0.5) * 4.0 - 0.5 * sig * sig)
        a = 0.0
        for k in range(arm.shape[0]):
            ex = (x[i, 0] - arm[k, 0]) / arm[k, 3]
            ey = (x[i, 1] - arm[k, 1]) / arm[k, 4]
            ez = (x[i, 2] - arm[k, 2]) / arm[k, 5]
            a = max(a, 1.0 - _sm((math.sqrt(ex * ex + ey * ey + ez * ez) - edge) / edge_w))
        if a > 0.0:
            s2 = arm_sig * sig
            n = max(n, a * arm_den * (arm_floor + math.exp(s2 * (turb - 0.5) * 4.0
                                                          - 0.5 * s2 * s2)))  # fmt: skip
        out[i] = n
    return out


def density_fast(x: np.ndarray, cfg: HiiConfig, lay: Layout) -> np.ndarray:
    """density_reference, fast (Numba; points in parallel)."""
    return _density_fast(np.ascontiguousarray(x, dtype=float), lay.lobes, lay.arm, lay.star,
                         float(cfg.cavity), float(cfg.scale), float(cfg.sigma_ln),
                         float(cfg.warp), float(cfg.lump), float(cfg.edge_fine),
                         float(cfg.edge_w), float(cfg.arm_density), float(cfg.arm_sigma),
                         float(cfg.arm_floor), int(cfg.seed))  # fmt: skip


# --------------------------------------------------------------------------- light grids


@dataclass(frozen=True)
class Light:
    """Coarse world grids (n, n, n), cell centres lo + (i + 1/2) h: density, the recombination
    column from the cluster, the dust column from it, the ambient column; and the scatter norm."""

    lo: np.ndarray
    h: float
    dens: np.ndarray
    col: np.ndarray
    dcol: np.ndarray
    amb: np.ndarray
    scatter_norm: float


@njit(cache=True, inline="always")
def _tri(g, lo, h, x, y, z):
    nn = g.shape[0]
    fx, fy, fz = (x - lo[0]) / h - 0.5, (y - lo[1]) / h - 0.5, (z - lo[2]) / h - 0.5
    if fx < 0 or fy < 0 or fz < 0 or fx > nn - 1 or fy > nn - 1 or fz > nn - 1:
        return 0.0
    i, j, k = min(int(fx), nn - 2), min(int(fy), nn - 2), min(int(fz), nn - 2)
    tx, ty, tz = fx - i, fy - j, fz - k
    v = 0.0
    for a in range(2):
        for b in range(2):
            for c in range(2):
                v += ((tx if a else 1 - tx) * (ty if b else 1 - ty) * (tz if c else 1 - tz)
                      * g[i + a, j + b, k + c])  # fmt: skip
    return v


@njit(cache=True, parallel=True)
def _columns(dens, lo, h, star, steps):
    nn = dens.shape[0]
    col = np.zeros((nn, nn, nn))
    dcol = np.zeros((nn, nn, nn))
    for i in prange(nn):
        for j in range(nn):
            for k in range(nn):
                x, y, z = lo[0] + (i + 0.5) * h, lo[1] + (j + 0.5) * h, lo[2] + (k + 0.5) * h
                dx, dy, dz = x - star[0], y - star[1], z - star[2]
                length = math.sqrt(dx * dx + dy * dy + dz * dz)
                ds = length / steps
                c, dc = 0.0, 0.0
                for m in range(steps):
                    s = (m + 0.5) * ds
                    f = s / max(length, 1e-300)
                    n = _tri(dens, lo, h, star[0] + dx * f, star[1] + dy * f, star[2] + dz * f)
                    c += n * n * s * s * ds
                    dc += n * ds
                col[i, j, k] = c
                dcol[i, j, k] = dc
    return col, dcol


@njit(cache=True, parallel=True)
def _ambient(dens, h):
    """Per cell: the smallest of the six columns sum n^2 dx from it to the grid's faces along
    +-x, +-y, +-z (how deep below the surface it sits for a light bath from outside)."""
    nn = dens.shape[0]
    out = np.zeros((nn, nn, nn))
    for i in prange(nn):
        for j in range(nn):
            for k in range(nn):
                c1 = c2 = c3 = c4 = c5 = c6 = 0.0
                for m in range(i, nn):
                    c1 += dens[m, j, k] ** 2
                for m in range(0, i + 1):
                    c2 += dens[m, j, k] ** 2
                for m in range(j, nn):
                    c3 += dens[i, m, k] ** 2
                for m in range(0, j + 1):
                    c4 += dens[i, m, k] ** 2
                for m in range(k, nn):
                    c5 += dens[i, j, m] ** 2
                for m in range(0, k + 1):
                    c6 += dens[i, j, m] ** 2
                out[i, j, k] = min(c1, c2, c3, c4, c5, c6) * h
    return out


def light_grids(cfg: HiiConfig, lay: Layout) -> Light:
    """The coarse light grids over the complex's box (module notes)."""
    ells = np.vstack([lay.lobes, lay.arm]) if len(lay.arm) else lay.lobes
    lo = (ells[:, :3] - ells[:, 3:] * (1.0 + cfg.lump + 0.5 * cfg.edge_fine)).min(0)
    hi = (ells[:, :3] + ells[:, 3:] * (1.0 + cfg.lump + 0.5 * cfg.edge_fine)).max(0)
    lo = np.minimum(lo, lay.star - 1.0)
    hi = np.maximum(hi, lay.star + 1.0)
    nn = int(cfg.light_grid)
    h = float((hi - lo).max() / nn)
    g = (
        lo[0] + (np.arange(nn) + 0.5) * h,
        lo[1] + (np.arange(nn) + 0.5) * h,
        lo[2] + (np.arange(nn) + 0.5) * h,
    )
    pts = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    dens = density_fast(pts, cfg, lay).reshape(nn, nn, nn)
    col, dcol = _columns(dens, lo, h, lay.star, int(cfg.light_steps))
    amb = _ambient(dens, h)
    lit = Light(lo, h, dens, col, dcol, amb, 1.0)
    # the scatter's scale: mean line light / mean (n T_dust (cavity / r)^2) over the grid (every
    # 7th cell: the mean, at a seventh of the memory)
    sub = pts[::7]
    lines = _line_light(sub, dens.ravel()[::7], lit, cfg, lay)
    r = np.linalg.norm(sub - lay.star, axis=1) + 1.0
    kappa = cfg.dust / cfg.cavity
    sl = dens.ravel()[::7] * np.exp(-kappa * dcol.ravel()[::7]) * (cfg.cavity / r) ** 2
    norm = float(lines[:, 1].mean() / max(sl.mean(), 1e-30))
    return replace(lit, scatter_norm=norm)


def light_reference(p, cfg: HiiConfig, lay: Layout, lit: Light) -> tuple[float, float]:
    """(recombination column, dust column) from the cluster to the point p, marched on the
    density grid as _columns does (plain Python: the readable original, for tests)."""
    p = np.asarray(p, float)
    d = p - lay.star
    length = float(np.sqrt(d @ d))
    ds = length / cfg.light_steps
    c = dc = 0.0
    for m in range(cfg.light_steps):
        s = (m + 0.5) * ds
        q = lay.star + d * (s / length)
        n = _tri_ref(lit.dens, lit.lo, lit.h, q)
        c += n * n * s * s * ds
        dc += n * ds
    return c, dc


def _tri_ref(g, lo, h, q):
    nn = g.shape[0]
    f = (np.asarray(q, float) - lo) / h - 0.5
    if np.any(f < 0) or np.any(f > nn - 1):
        return 0.0
    i = np.minimum(f.astype(int), nn - 2)
    t = f - i
    v = 0.0
    for a in range(2):
        for b in range(2):
            for c in range(2):
                v += ((t[0] if a else 1 - t[0]) * (t[1] if b else 1 - t[1])
                      * (t[2] if c else 1 - t[2]) * g[i[0] + a, i[1] + b, i[2] + c])  # fmt: skip
    return v


@njit(cache=True, parallel=True)
def _sample_grid(g, lo, h, pts):
    out = np.zeros(pts.shape[0])
    for i in prange(pts.shape[0]):
        out[i] = _tri(g, lo, h, pts[i, 0], pts[i, 1], pts[i, 2])
    return out


# --------------------------------------------------------------------------- colour and light


_LUT: dict = {}


def colour_table(n: int = 48):
    """(log O3/Hb axis, log N2/Ha axis, linear sRGB per unit H alpha (n, n, 3)): the line colours
    of physics.emission_lines' locked recipe at 10^4 K, cached."""
    if n not in _LUT:
        from nebula.physics.colour import xyz_to_linear_srgb
        from nebula.physics.emission_lines import (
            EXT_LINE_WAVE_NM,
            lines_to_xyz,
            locked_emissivities_si,
        )
        from nebula.render.colour_data import load_cmf, load_emission_tables

        lam, cmf = load_cmf()
        tables = load_emission_tables()
        lo3, ln2 = np.linspace(-1.5, 1.0, n), np.linspace(-1.5, 0.7, n)
        lut = np.zeros((n, n, 3))
        for a, v in enumerate(lo3):
            j = locked_emissivities_si(1e8, 1e4, 10.0**v, 10.0**ln2, tables)
            lut[a] = (
                xyz_to_linear_srgb(lines_to_xyz(j, 1.0, lam, cmf, EXT_LINE_WAVE_NM)) / j[:, 0:1]
            )
        _LUT[n] = (lo3, ln2, lut)
    return _LUT[n]


def _bilinear(lo3, ln2, lut, a, b):
    fa = np.clip((a - lo3[0]) / (lo3[1] - lo3[0]), 0, len(lo3) - 1.000001)
    fb = np.clip((b - ln2[0]) / (ln2[1] - ln2[0]), 0, len(ln2) - 1.000001)
    ia, ib = fa.astype(int), fb.astype(int)
    ta, tb = (fa - ia)[:, None], (fb - ib)[:, None]
    return ((1 - ta) * (1 - tb) * lut[ia, ib] + ta * (1 - tb) * lut[ia + 1, ib]
            + (1 - ta) * tb * lut[ia, ib + 1] + ta * tb * lut[ia + 1, ib + 1])  # fmt: skip


def _line_light(pts, n, lit: Light, cfg: HiiConfig, lay: Layout):
    """Line light per unit length (linear sRGB, before SCALE) at points with densities n."""
    col = _sample_grid(lit.col, lit.lo, lit.h, pts)
    amb = _sample_grid(lit.amb, lit.lo, lit.h, pts)
    r_in = cfg.cavity
    budget = r_in**3 * ((1.0 + cfg.r_s0) ** 3 - 1.0) / 3.0
    x_star = P.ionized_fraction(col, budget, cfg.front_w)
    x_amb = cfg.amb_gain * P.ionized_fraction(amb, max(cfg.amb_depth, 1e-9), cfg.front_w)
    x = np.maximum(x_star, x_amb)
    r = np.linalg.norm(pts - lay.star, axis=1) + 1.0
    n_safe = np.maximum(n, 1e-3)
    log_u = np.where(x_amb > x_star, cfg.log_u_amb - np.log10(n_safe),
                     cfg.log_u_wall + np.log10((r_in / r) ** 2 / n_safe))  # fmt: skip
    lo3, ln2, lut = colour_table()
    rgb = _bilinear(lo3, ln2, lut, np.log10(P.o3_hbeta_ratio(log_u)),
                    np.log10(P.n2_halpha_ratio(log_u, x)))  # fmt: skip
    y = rgb @ LUMA
    rgb = y[:, None] + cfg.saturation * (rgb - y[:, None])
    return (n * n * x)[:, None] * rgb


_REFL: dict = {}


def reflection_rgb(t_star: float = 2.5e4) -> np.ndarray:
    """Linear sRGB (luminance 1) of dust-scattered starlight (physics.photoionization)."""
    if t_star not in _REFL:
        from nebula.physics.colour import xyz_to_linear_srgb
        from nebula.render.colour_data import load_cmf

        lam, cmf = load_cmf()
        sel = (lam >= 330) & (lam <= 1000)
        spec = P.reflection_spectrum(lam[sel], t_star)
        rgb = xyz_to_linear_srgb((spec[:, None] * cmf[sel]).sum(0))
        _REFL[t_star] = rgb / float(rgb @ LUMA)
    return _REFL[t_star]


def field(x: np.ndarray, cfg: HiiConfig, lay: Layout, lit: Light) -> np.ndarray:
    """(n, 4): j (linear sRGB) and alpha per unit length, times SCALE, at world points x."""
    x = np.ascontiguousarray(x, dtype=float)
    n = density_fast(x, cfg, lay)
    out = np.zeros((len(x), 4))
    some = n > 0.0
    if not some.any():
        return out
    xs, ns = x[some], n[some]
    j = _line_light(xs, ns, lit, cfg, lay)
    kappa = cfg.dust / cfg.cavity
    dcol = _sample_grid(lit.dcol, lit.lo, lit.h, xs)
    r = np.linalg.norm(xs - lay.star, axis=1) + 1.0
    sl = ns * np.exp(-kappa * dcol) * (cfg.cavity / r) ** 2
    j = j + (cfg.scatter * lit.scatter_norm * sl)[:, None] * reflection_rgb()
    out[some, :3] = j
    k_eff = kappa * ns
    if cfg.dust_lanes > 0.0:
        # thin dusty sheets: 1 - |2 fBm - 1| is near 1 on them, and the 6th power thins them
        q = xs / cfg.scale * cfg.lane_scale
        sheet = (1.0 - np.abs(2.0 * _fbm_ref(q[:, 0] + 61.0, q[:, 1] + 61.0, q[:, 2] + 61.0, 4,
                                             cfg.seed + 9) - 1.0)) ** 6  # fmt: skip
        k_eff = k_eff * (1.0 + cfg.dust_lanes * sheet)
    out[some, 3] = k_eff
    return out * SCALE


# --------------------------------------------------------------------------- the bake


def frame_toward(direction) -> np.ndarray:
    """Rotation R (rows e1, e2, c) taking the unit vector ``direction`` onto +z."""
    c = np.asarray(direction, float)
    c = c / np.linalg.norm(c)
    a = np.array([0.0, 0.0, 1.0]) if abs(c[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(a, c)
    e1 /= np.linalg.norm(e1)
    return np.stack([e1, np.cross(c, e1), c])


def bake(cfg: HiiConfig, eye, voxel: float, voxel_depth: float):
    """The Volume (render/nebula_volume.py) of this nebula seen from ``eye`` (cached on disk,
    keyed by the settings, the eye, the voxel sizes and this file)."""
    from nebula.render import nebula_volume as NV

    eye = np.asarray(eye, float)
    lay = layout(cfg, eye)
    rot = frame_toward(lay.lobes[0, :3] - eye)
    ells = np.vstack([lay.lobes, lay.arm]) if len(lay.arm) else lay.lobes
    reach = ells[:, 3:].max(1) * (1.0 + cfg.lump + 0.5 * cfg.edge_fine)
    dist = np.linalg.norm(ells[:, :3] - eye, axis=1)
    rho_range = (max(float((dist - reach).min()), 1.0), float((dist + reach).max()))
    rho_mid = float(np.linalg.norm(lay.blob - eye))
    blob = repr((sorted(asdict(cfg).items()), tuple(eye.round(3)), voxel, voxel_depth)).encode()
    key = "hii_" + hashlib.sha256(blob + Path(__file__).read_bytes()).hexdigest()[:16]
    lit_box: list = []

    def fld(x):
        if not lit_box:
            lit_box.append(light_grids(cfg, lay))
        return field(x, cfg, lay, lit_box[0])

    return NV.bake_field(fld, eye, rot, rho_range, voxel / rho_mid, voxel_depth, SCALE, key)
