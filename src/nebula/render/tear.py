"""Tear-off strands: the gas that connects the falling cloud to the 3D nebula arm and is pulled
out of the arm's tip as the cloud leaves (Hiten 2026-11-30: "it needs to look like the gas cloud
is actually ripping out of the nebula"). A first, render-only piece of phase-14 N5 (the
gravity-only streamer). Labelled cheat (DECISIONS 2026-11-30): gravity only (no pressure),
anchored to the static arm at its far end, faded out once stretched.

Strands at the story's start (code units; u = the arm's axis, render/nebula3d.py):
    strand j runs from A_j, a point in the cloud's back half (the side facing the arm), to
    B_j = the arm's tip + reach_j u + a point of the arm's cross-section, wiggling by
    ``wiggle`` x a smooth random offset; n_points points at fractions f in [0, 1] (0 at A).
    density along it  rho(f) = arm_rho (neck)^(1 - f)   (geometric: the neck by the cloud is
    ``neck`` times denser than the arm), mass per point = rho(f) x the strand's volume share.
    velocity at f      v(f) = (1 - a(f)) v_A,  v_A = the velocity of the cloud particle
                       nearest A_j (story snapshot 0), a(f) = smoothstep((f - f_anchor) /
                       (1 - f_anchor)): the far end is at rest.

Motion: every point follows its gravity-only GN orbit (render.interpolate.advance, the tested
in-between-frame integrator; tests/render/test_interpolate.py), and is then blended toward its
start position by its anchor weight a(f) (the cheat that holds the arm's end in place):
    x(t) = (1 - a) x_orbit(t) + a x(0).
Points that come within ``r_split`` of the hole are dropped (phase-14 N5's split rule: gravity-
only gas must not reach the stream crash). Smoothing length from the strand's own stretch: a
point's neighbours along its strand are s = L(t) / L(0) times farther apart, so h = h0
s^(1/3) (density ~ 1 / s, mass kept), capped at h_max. Everything fades out between days
``fade`` (the mass is multiplied by 1 - smoothstep: render-only).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nebula.physics.gravity import gn_p_from_v
from nebula.render.interpolate import advance
from nebula.render.nebula3d import Nebula3DConfig


def _smooth(z):
    z = np.clip(z, 0.0, 1.0)
    return z * z * (3.0 - 2.0 * z)


@dataclass(frozen=True)
class TearConfig:
    n_strands: int = 300
    n_points: int = 80
    reach: tuple[float, float] = (250.0, 700.0)  # how far into the arm the strands start
    neck: float = 15.0  # density by the cloud / the arm's density
    f_anchor: float = 0.55  # the anchored share of each strand starts here
    wiggle: float = 0.12  # sideways wander, x the strand's length
    h0: float = 12.0  # ~ the arm box's cell (render.nebula3d.BOX_N: ~14 units)
    h_max: float = 60.0
    r_split: float = 2000.0
    fade: tuple[float, float] = (55.0, 85.0)  # days: the strands fade out over this window
    cache_days: float = 1.0  # orbit states kept every this many days (incremental frames)
    seed: int = 5


@dataclass
class TearStrands:
    x0: np.ndarray  # (n, 3) start positions
    p0: np.ndarray  # (n, 3) GN momenta
    anchor: np.ndarray  # (n,) a(f)
    mass: np.ndarray  # (n,)
    seg0: np.ndarray  # (n,) start spacing to the strand neighbours (mean of both sides)
    n_points: int
    cfg: TearConfig
    _cache: dict = field(default_factory=dict)  # day index -> (x, p, alive)


def _wander(rng, n_strands, n_points):
    """Smooth random sideways offsets (n_strands, n_points, 2): a few low sine modes, zero at
    both ends."""
    f = np.linspace(0.0, 1.0, n_points)
    out = np.zeros((n_strands, n_points, 2))
    for k in (1, 2, 3):
        amp = rng.normal(0.0, 1.0 / k, (n_strands, 1, 2))
        out += amp * np.sin(np.pi * k * f)[None, :, None]
    return out / 1.5


def build(cfg: TearConfig, arm: Nebula3DConfig, arm_rho: float, cloud_x: np.ndarray,
          cloud_v: np.ndarray, cloud_radius: float | None = None) -> TearStrands:  # fmt: skip
    """The strands at the story's start (module notes). arm_rho: the arm's density near its tip
    (code density); cloud_x, cloud_v: the story's snapshot-0 cloud particles (positions,
    velocities)."""
    rng = np.random.default_rng(cfg.seed)
    u = np.asarray(arm.direction, float)
    u /= np.linalg.norm(u)
    e1 = np.cross(u, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    c = np.asarray(arm.cloud_start, float)
    rad = cloud_radius or arm.cloud_radius
    ns, npt = cfg.n_strands, cfg.n_points
    # A: inside the cloud's back half (towards the arm)
    d = rng.normal(size=(ns, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    d[d @ u < 0] -= 2.0 * (d[d @ u < 0] @ u)[:, None] * u  # mirror into the back half
    a = c + d * rad * rng.uniform(0.3, 0.9, (ns, 1)) ** (1.0 / 3.0)
    # B: in the arm, reach units past its tip, within its cross-section there
    tip = c + arm.tip_back * u
    reach = rng.uniform(*cfg.reach, ns)
    s = np.clip(reach / arm.length, 0.0, 1.0)
    r_arm = arm.r_tip + (arm.r_root - arm.r_tip) * s**0.7
    ang = rng.uniform(0.0, 2.0 * np.pi, ns)
    rr = r_arm * np.sqrt(rng.uniform(0.0, 0.6, ns))
    side = (rr * np.cos(ang))[:, None] * e1 + (rr * np.sin(ang))[:, None] * e2
    b = tip + reach[:, None] * u + side
    f = np.linspace(0.0, 1.0, npt)
    x = a[:, None, :] + f[None, :, None] * (b - a)[:, None, :]
    length = np.linalg.norm(b - a, axis=1)
    off = _wander(rng, ns, npt) * (cfg.wiggle * length)[:, None, None]
    x = x + off[..., 0:1] * e1 + off[..., 1:2] * e2
    # velocities: the nearest cloud particle's at A, fading to rest along the strand
    from scipy.spatial import cKDTree

    va = np.asarray(cloud_v, float)[cKDTree(np.asarray(cloud_x, float)).query(a)[1]]
    anchor = _smooth((f - cfg.f_anchor) / (1.0 - cfg.f_anchor))
    v = (1.0 - anchor)[None, :, None] * va[:, None, :]
    # masses: rho(f) x the volume each point stands for (strand length / points x h0^2 area)
    rho = arm_rho * cfg.neck ** (1.0 - f)
    vol = (length / (npt - 1))[:, None] * cfg.h0**2
    mass = rho[None, :] * vol
    x = x.reshape(-1, 3)
    seg = _spacing(x, npt)
    return TearStrands(x0=x, p0=gn_p_from_v(x, v.reshape(-1, 3)),
                       anchor=np.tile(anchor, ns), mass=mass.ravel(), seg0=seg, n_points=npt,
                       cfg=cfg)  # fmt: skip


def _spacing(x: np.ndarray, npt: int) -> np.ndarray:
    """Mean distance of each point to its neighbours along its strand (ends: one side)."""
    xs = x.reshape(-1, npt, 3)
    d = np.linalg.norm(np.diff(xs, axis=1), axis=2)  # (ns, npt - 1)
    out = np.empty(xs.shape[:2])
    out[:, 0], out[:, -1] = d[:, 0], d[:, -1]
    out[:, 1:-1] = 0.5 * (d[:, 1:] + d[:, :-1])
    return out.ravel()


def _orbit_state(st: TearStrands, t: float, code_day: float):
    """Orbit positions and momenta at code time t (>= 0): advanced from the latest cached state
    at or before t (states kept every cache_days)."""
    step = st.cfg.cache_days * code_day
    k = int(np.floor(t / step + 1e-9))
    if 0 not in st._cache:
        st._cache[0] = (st.x0.copy(), st.p0.copy(), np.ones(len(st.x0), bool))
    k0 = max(j for j in st._cache if j <= k) if any(j <= k for j in st._cache) else 0
    x, p, alive = st._cache[k0]
    for j in range(k0 + 1, k + 1):  # fill the cache up to k
        xa, pa, ok = advance(x[alive], p[alive], step)
        x, p = x.copy(), p.copy()
        x[alive], p[alive] = xa, pa
        alive = alive.copy()
        alive[np.flatnonzero(alive)[~ok]] = False
        st._cache[j] = (x, p, alive)
    if t - k * step > 0.0:
        xa, pa, ok = advance(x[alive], p[alive], t - k * step)
        x, p = x.copy(), p.copy()
        x[alive], p[alive] = xa, pa
        alive = alive.copy()
        alive[np.flatnonzero(alive)[~ok]] = False
    return x, p, alive


def at(st: TearStrands, t: float, code_day: float):
    """(x, p, h, mass) of the strands at code time t: orbits blended toward the start by the
    anchor weight, points within r_split dropped, h from the stretch, the fade applied to the
    masses. Empty arrays once faded out."""
    cfg = st.cfg
    day = t / code_day
    fade = 1.0 - float(_smooth((day - cfg.fade[0]) / max(cfg.fade[1] - cfg.fade[0], 1e-9)))
    if fade <= 0.0:
        z = np.zeros((0, 3))
        return z, z, np.zeros(0), np.zeros(0)
    xo, po, alive = _orbit_state(st, max(t, 0.0), code_day)
    a = st.anchor[:, None]
    x = (1.0 - a) * xo + a * st.x0
    p = (1.0 - a) * po  # the anchored share is at rest
    stretch = np.maximum(_spacing(x, st.n_points) / st.seg0, 1.0)
    h = np.minimum(cfg.h0 * stretch ** (1.0 / 3.0), cfg.h_max)
    keep = alive & (np.linalg.norm(x, axis=1) >= cfg.r_split)
    return x[keep], p[keep], h[keep], st.mass[keep] * fade


def config_from_settings(d: dict) -> TearConfig:
    """TearConfig from a shot's [tear] table (``on`` is the renderer's; unknown keys error)."""
    d = dict(d)
    d.pop("on", None)
    bad = sorted(set(d) - set(TearConfig.__dataclass_fields__))
    if bad:
        raise ValueError(f"[tear]: unknown settings {bad}")
    conv = {k: (tuple(float(c) for c in v) if isinstance(v, list) else v) for k, v in d.items()}
    return TearConfig(**conv)
