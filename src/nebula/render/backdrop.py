"""The painted backdrop nebula (Hiten 2026-11-27: "lets do the painted one for right now").

A giant emission nebula far behind the scene, baked once into the sky cube map: the hole lenses
it exactly as it lenses the galaxy band, at no extra GPU cost. Labelled cheat (DECISIONS
2026-11-27): it is painted, not simulated (Phase 14's N3 would bake a simulated Act 1 nebula
here instead), it does not feel gravity, and being at infinity it shows no parallax.

Model, artistic, in the nebula's own frame (R rotates the body's centre onto +z). One connected
cloud (Hiten 2026-11-27: "make it look like a giant cloud all connected"), plus an optional
streaky wake along a path on the sky, so the infalling gas looks torn out of it.

Per direction d (computed once):
  body     X, Y = the angle theta to the centre, along its direction on the sky (azimuthal
           equidistant), turned by ``angle``;
           body = exp(-(X^2 / size^2 + Y^2 / (aspect size)^2) / 2)
  mask     m = smoothstep((body (0.4 + 1.2 fbm(BODY_FREQ d + 5)) - BODY_LO) / (BODY_HI - BODY_LO))
           (3 octaves): a solid, lumpy-edged cloud, connected because the smooth body dominates
  edge     (edge_lobe > 0; needs knot_at) b = the knot's (X, Y) unturned, u = b / |b|, along =
           (x, y) . u, across = (x, y) . u_perp; tip = |b| + edge_margin - edge_lobe (1 -
           exp(-across^2 / 2 edge_width^2)) + edge_rag (2 fbm(EDGE_FREQ d + 3) - 1) (3 octaves);
           body *= 1 - smoothstep((along - tip + soft) / 2 soft): the cloud ends just past the
           ball, which is the tip of a lobe (Hiten 2026-12-04)
  wake     on the great circle from ``trail_from`` (s = 0) to ``trail_to`` (s = 1), delta = the
           angle off it: t = exp(-delta^2 / 2 (w (1 - s/2))^2) smoothstep((s + 0.15) / 0.15)
           (1 - smoothstep((s - 0.55) / 0.45)), w = ``trail_width``; 0 without a trail
Then through N_STEPS independent layers (decorrelated copies of the noise, layer k shifted by
k LAYER_SHIFT in every axis) at points p = FREQ R d + shift_k. Layers, not a continuous march
in depth: any continuous depth smears the far-away nebula's shapes into streaks (tried:
outputs/checks/backdrop_t2/t3):

  warp     q = p + WARP (fbm(p/2 + 11), fbm(p/2 + 23), fbm(p/2 + 37))   (3 octaves; folds)
  gas      g = m (FILL (0.3 + 2 fbm(p/2 + 91)^2) + max(fbm(q) - GAS_CUT, 0)^GAS_POW
           (0.3 + 2 ridge(2q)^3))   (5 / 6 / 4 octaves; ridge = 1 - |2 fbm - 1|: filaments)
  wake gas g += TRAIL_GAIN t max(fbm(STREAK_ALONG s + k, delta / w STREAK_PERP + k, 0.37 k)
           - 0.25, 0)^1.5   (4 octaves: streaks along the wake)
  knot     (with a wake and knot > 0) a glow where the infalling gas leaves the cloud (Hiten
           2026-11-27: match the gas cloud's colour and glow as it comes out):
           e = KNOT_SCALE knot exp(-a^2 / 2 knot_width^2) (0.3 + 2 fbm(p/2 + 91)^2)
           (0.4 + 1.2 ridge^2) (the nebula's filaments), a = angle to ``knot_at`` (default
           trail_from; the blob's start, so it is the cloud's torn tip); emission only (no
           absorption, not masked by the body), its colour pulled toward white by knot_white
           (the infalling gas renders near white there)
  dust     k = dust m max(fbm(1.3 q + 51) - DUST_CUT, 0)   (5 octaves; its own lanes)
  teal     w = clip((fbm(0.4 q + 71) - 0.5) / 0.15 + teal_bias, 0, 1) smoothstepped, times
           a hot core exp(-theta^2 / 2 (0.6 size)^2): oxygen glow in the heart of the nebula
  colour   c = (1 - w) PINK + w TEAL (luminance 1; line colours of the locked recipe at 10^4 K,
           pulled toward grey into the sRGB gamut, then by ``saturation``)
  march    I += T (g c + e c_knot) ds, c_knot = c + knot_white (1 - c);
           T *= exp(-(k + 0.25 g) OPACITY ds), ds = 1 / N_STEPS

fbm(x) = sum_o 0.5^o v(2.03^o x + o 17.1) / sum_o 0.5^o, v = value noise on the integer
lattice (hash of the cell corners, quintic-smoothed trilinear interpolation), in [0, 1].
Finally the radiance is scaled so its 99.5th percentile (by solid angle) has luminance 1; the
sky's level (starfield.build_cube_map) multiplies it. With ``clarity`` c > 0 (Hiten 2026-11-27:
the background cloud as crisp as the clarity-graded still of frame 2376, the black hole and gas
untouched) the baked radiance is then graded per texel (``clear_look``; no blur, so no cube-face
seams): a grey share CLEAR_GREY c min(R, G, B) is taken off (hue kept, colour stronger), the
luminance raised to the power 1 + CLEAR_POW c (dim fill darker, bright wisps kept: crisper), and
the result scaled back to the 99.5th-percentile normalization.

Two copies of the march: ``radiance_reference`` (plain vectorized NumPy, the readable original)
and ``_layer_terms_fast`` (Numba, rays in parallel); tests/render/test_backdrop.py checks they agree.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numba import njit, prange

LAYER_SHIFT = 37.3
N_STEPS = 3
FREQ = 4.5
BODY_FREQ = 1.05  # the body's lumpy edge (independent of the detail's FREQ)
WARP = 0.9
GAS_CUT = 0.5
FILL = 0.004
BODY_LO = 0.15
BODY_HI = 0.45
TRAIL_GAIN = 0.06
STREAK_ALONG = 6.0
STREAK_PERP = 1.2
EDGE_FREQ = 3.0  # the edge's raggedness
KNOT_SCALE = 0.05  # knot = 1: about as bright as the brightest filaments
GAS_POW = 2.0
DUST_CUT = 0.45
OPACITY = 4.0
LUMA = np.array([0.2126, 0.7152, 0.0722])
_M = 0xFFFFFFFF


@dataclass(frozen=True)
class BackdropConfig:
    centre_az_deg: float = 85.0  # where the body's centre sits on the sky
    centre_elev_deg: float = -20.0
    size_deg: float = 45.0  # Gaussian sigma of the body along its long axis
    aspect: float = 0.6  # short axis / long axis
    angle_deg: float = 0.0  # turn of the long axis about the centre
    trail_from: tuple | None = None  # wake: (az, elev) deg where it leaves the body
    trail_to: tuple | None = None  # (az, elev) deg where it fades out
    trail_width_deg: float = 3.0
    knot: float = 0.0  # glow where the wake leaves the cloud (0 = none; needs a trail)
    knot_width_deg: float = 4.0
    knot_white: float = 0.6  # 0 = the cloud's colours, 1 = white
    knot_at: tuple | None = None  # (az, elev) deg of the knot; None = trail_from
    teal: float = 0.0  # teal_bias: more (+) or less (-) oxygen glow
    dust: float = 1.0  # dark lanes' strength
    saturation: float = 0.7  # colour strength (0 = grey, 1 = the line colours)
    seed: int = 11
    clarity: float = 0.0  # crisper look after the bake (0 = none; clear_look)
    # the cloud's edge at the ball (Hiten 2026-12-04: the ball "needs to come from the left most
    # edge of the nebula"): the body is cut beyond a soft, ragged edge just past the knot (the
    # ball), receding by edge_lobe deg away from the ball's line, so the ball is the tip of a
    # lobe; 0 = no cut
    edge_lobe: float = 0.0
    edge_width_deg: float = 6.0  # the lobe's half-width (Gaussian sigma across the ball's line)
    edge_soft_deg: float = 2.0  # the edge's softness
    edge_margin_deg: float = 1.5  # the edge's tip, past the ball
    edge_rag_deg: float = 0.0  # the edge's raggedness (noise amplitude)


def _gamut_colour(rgb: np.ndarray) -> np.ndarray:
    """Luminance-1 colour pulled toward grey just enough that no channel is negative."""
    rgb = rgb / float(rgb @ LUMA)
    lo = rgb.min()
    if lo < 0.0:
        rgb = 1.0 + (rgb - 1.0) * (1.0 / (1.0 - lo))
    return rgb


def line_colours() -> tuple[np.ndarray, np.ndarray]:
    """(PINK, TEAL): linear sRGB, luminance 1, of the locked line recipe at 10^4 K, n_H 100
    cm^-3: hydrogen-dominated (O III / H beta 0.5, N II / H alpha 0.3) and oxygen-rich (4, 0.1)
    (physics.emission_lines; the gas's own line colours)."""
    from nebula.physics.colour import xyz_to_linear_srgb
    from nebula.physics.emission_lines import (
        EXT_LINE_WAVE_NM,
        lines_to_xyz,
        locked_emissivities_si,
    )
    from nebula.render.colour_data import load_cmf, load_emission_tables

    lam, cmf = load_cmf()
    tables = load_emission_tables()
    out = []
    for r_o3, r_n2 in ((0.5, 0.3), (4.0, 0.1)):
        j = locked_emissivities_si(1e8, 1e4, r_o3, r_n2, tables)
        out.append(_gamut_colour(xyz_to_linear_srgb(lines_to_xyz(j, 1.0, lam, cmf,
                                                                 EXT_LINE_WAVE_NM))))  # fmt: skip
    return out[0], out[1]


def _sky(az_deg: float, el_deg: float) -> np.ndarray:
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


def _trail(cfg: BackdropConfig, rot: np.ndarray):
    """The wake's (A, normal, arc) in the nebula's frame; arc 0 = no wake."""
    if cfg.trail_from is None or cfg.trail_to is None:
        return np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), 0.0
    a, b = rot @ _sky(*cfg.trail_from), rot @ _sky(*cfg.trail_to)
    n = np.cross(a, b)
    arc = float(np.arctan2(np.linalg.norm(n), a @ b))
    return a, n / np.linalg.norm(n), arc


def _knot_dir(cfg: BackdropConfig, rot: np.ndarray, ta: np.ndarray) -> np.ndarray:
    """The knot's direction in the nebula's frame (knot_at, else the wake's start ta)."""
    return ta if cfg.knot_at is None else rot @ _sky(*cfg.knot_at)


def _knot_xy(cfg: BackdropConfig, rot: np.ndarray) -> tuple[float, float]:
    """The knot's (X, Y) (azimuthal equidistant about the centre, unturned): the edge's ball."""
    if cfg.knot_at is None:
        raise ValueError("backdrop edge_lobe needs knot_at (the ball's direction)")
    kv = rot @ _sky(*cfg.knot_at)
    th = float(np.arccos(np.clip(kv[2], -1.0, 1.0)))
    s = float(np.hypot(kv[0], kv[1]))
    return th * kv[0] / s, th * kv[1] / s


def _frame(cfg: BackdropConfig) -> np.ndarray:
    """Rotation R (3, 3) taking the nebula's centre direction onto +z."""
    az, el = np.radians(cfg.centre_az_deg), np.radians(cfg.centre_elev_deg)
    c = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    a = np.array([0.0, 0.0, 1.0]) if abs(c[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(a, c)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(c, e1)
    return np.stack([e1, e2, c])


# --------------------------------------------------------------------------- reference (NumPy)


def _hash_ref(ix, iy, iz, seed):
    h = ((ix & 1023) * 73856093) ^ ((iy & 1023) * 19349663) ^ ((iz & 1023) * 83492791)
    h = (h ^ (seed * 2654435761)) & _M
    h = h ^ (h >> 13)
    h = (h * 0x5BD1E995) & _M
    h = h ^ (h >> 15)
    return h.astype(np.float64) / 4294967295.0


def _value_ref(x, y, z, seed):
    fx, fy, fz = np.floor(x), np.floor(y), np.floor(z)
    ix, iy, iz = fx.astype(np.int64), fy.astype(np.int64), fz.astype(np.int64)
    tx, ty, tz = x - fx, y - fy, z - fz
    ux = tx * tx * tx * (tx * (tx * 6.0 - 15.0) + 10.0)
    uy = ty * ty * ty * (ty * (ty * 6.0 - 15.0) + 10.0)
    uz = tz * tz * tz * (tz * (tz * 6.0 - 15.0) + 10.0)
    out = 0.0
    for dx in (0, 1):
        wx = ux if dx else 1.0 - ux
        for dy in (0, 1):
            wy = uy if dy else 1.0 - uy
            for dz in (0, 1):
                wz = uz if dz else 1.0 - uz
                out = out + wx * wy * wz * _hash_ref(ix + dx, iy + dy, iz + dz, seed)
    return out


def _fbm_ref(x, y, z, octaves, seed):
    s, amp, tot, f = 0.0, 1.0, 0.0, 1.0
    for o in range(octaves):
        s = s + amp * _value_ref(x * f + o * 17.1, y * f + o * 17.1, z * f + o * 17.1, seed + o)
        tot += amp
        amp *= 0.5
        f *= 2.03
    return s / tot


def _smooth_ref(z):
    z = np.clip(z, 0.0, 1.0)
    return z * z * (3.0 - 2.0 * z)


def radiance_reference(d: np.ndarray, cfg: BackdropConfig) -> np.ndarray:
    """Unnormalized linear RGB (n, 3) along directions d (n, 3) (module notes; the readable
    original of radiance_fast): the layers of layer_terms_reference composited front to back,
    I = sum_k T_k em_k, T_0 = 1, T_k+1 = T_k exp(-ab_k)."""
    em, ab = layer_terms_reference(d, cfg)
    out = np.zeros(em.shape[1:])
    trans = np.ones(em.shape[1])
    for k in range(N_STEPS):
        out += trans[:, None] * em[k]
        trans = trans * np.exp(-ab[k])
    return out


def layer_terms_reference(d: np.ndarray, cfg: BackdropConfig):
    """The painting's layers along directions d (n, 3): (em (N_STEPS, n, 3), ab (N_STEPS, n)),
    em_k = ds (g_k col_k + e_k kcol_k) the light of layer k and ab_k = (kd_k + 0.25 g_k) OPACITY
    ds its optical depth, ds = 1 / N_STEPS (module notes; render/nebula_layers.py puts each
    layer at its own depth)."""
    pink, teal = line_colours()
    rot = _frame(cfg)
    sd = cfg.seed
    dl = np.asarray(d, float) @ rot.T  # in the nebula's frame (centre = +z)
    theta = np.arccos(np.clip(dl[:, 2], -1.0, 1.0))
    sint = np.sqrt(dl[:, 0] ** 2 + dl[:, 1] ** 2)
    scale = np.where(sint > 1e-12, theta / np.maximum(sint, 1e-300), 1.0)
    ca, sa = np.cos(np.radians(cfg.angle_deg)), np.sin(np.radians(cfg.angle_deg))
    x, y = scale * dl[:, 0], scale * dl[:, 1]
    xr, yr = ca * x + sa * y, -sa * x + ca * y
    sig = np.radians(cfg.size_deg)
    body = np.exp(-0.5 * ((xr / sig) ** 2 + (yr / (cfg.aspect * sig)) ** 2))
    if cfg.edge_lobe > 0.0:
        bx, by = _knot_xy(cfg, rot)
        bl = np.hypot(bx, by)
        ux, uy = bx / bl, by / bl
        along, across = x * ux + y * uy, -x * uy + y * ux
        rag = _fbm_ref(EDGE_FREQ * dl[:, 0] + 3.0, EDGE_FREQ * dl[:, 1] + 3.0,
                       EDGE_FREQ * dl[:, 2] + 3.0, 3, sd + 1100)  # fmt: skip
        tip = (bl + np.radians(cfg.edge_margin_deg)
               - np.radians(cfg.edge_lobe) * (1.0 - np.exp(-0.5 * (across / np.radians(
                   cfg.edge_width_deg)) ** 2))
               + np.radians(cfg.edge_rag_deg) * (2.0 * rag - 1.0))  # fmt: skip
        soft = np.radians(cfg.edge_soft_deg)
        body = body * (1.0 - _smooth_ref((along - tip + soft) / (2.0 * soft)))
    lump = _fbm_ref(BODY_FREQ * dl[:, 0] + 5.0, BODY_FREQ * dl[:, 1] + 5.0,
                    BODY_FREQ * dl[:, 2] + 5.0, 3, sd + 900)  # fmt: skip
    m = _smooth_ref((body * (0.4 + 1.2 * lump) - BODY_LO) / (BODY_HI - BODY_LO))
    ta, tn, arc = _trail(cfg, rot)
    tw_w = np.radians(cfg.trail_width_deg)
    if arc > 0.0:
        delta = np.arcsin(np.clip(dl @ tn, -1.0, 1.0))
        dp = dl - (dl @ tn)[:, None] * tn
        sarc = np.arctan2(np.cross(ta, dp) @ tn, dp @ ta) / arc
        wid = tw_w * (1.0 - 0.5 * np.clip(sarc, 0.0, 1.0))
        tr = (np.exp(-0.5 * (delta / wid) ** 2) * _smooth_ref((sarc + 0.15) / 0.15)
              * (1.0 - _smooth_ref((sarc - 0.55) / 0.45)))  # fmt: skip
    else:
        delta = sarc = tr = np.zeros(len(dl))
    kn = np.zeros(len(dl))
    if arc > 0.0 and cfg.knot > 0.0:
        ka = np.arccos(np.clip(dl @ _knot_dir(cfg, rot, ta), -1.0, 1.0))
        kn = KNOT_SCALE * cfg.knot * np.exp(-0.5 * (ka / np.radians(cfg.knot_width_deg)) ** 2)
    core = np.exp(-0.5 * (theta / (0.6 * sig)) ** 2)
    ds = 1.0 / N_STEPS
    em = np.zeros((N_STEPS, len(dl), 3))
    ab = np.zeros((N_STEPS, len(dl)))
    for k in range(N_STEPS):
        sh = k * LAYER_SHIFT
        px, py, pz = FREQ * dl[:, 0] + sh, FREQ * dl[:, 1] + sh, FREQ * dl[:, 2] + sh
        qx = px + WARP * _fbm_ref(px * 0.5 + 11.0, py * 0.5 + 11.0, pz * 0.5 + 11.0, 3, sd + 100)
        qy = py + WARP * _fbm_ref(px * 0.5 + 23.0, py * 0.5 + 23.0, pz * 0.5 + 23.0, 3, sd + 200)
        qz = pz + WARP * _fbm_ref(px * 0.5 + 37.0, py * 0.5 + 37.0, pz * 0.5 + 37.0, 3, sd + 300)
        lumps = 0.3 + 2.0 * _fbm_ref(px / 2 + 91.0, py / 2 + 91.0, pz / 2 + 91.0, 5, sd + 800) ** 2
        fill = FILL * lumps
        base = np.maximum(_fbm_ref(qx, qy, qz, 6, sd) - GAS_CUT, 0.0)
        ridge = 1.0 - np.abs(2.0 * _fbm_ref(2 * qx, 2 * qy, 2 * qz, 4, sd + 500) - 1.0)
        e = kn * lumps * (0.4 + 1.2 * ridge**2)  # the nebula's own filaments
        g = m * (fill + base**GAS_POW * (0.3 + 2.0 * ridge**3))
        if arc > 0.0:
            st = _fbm_ref(STREAK_ALONG * sarc + k, delta / tw_w * STREAK_PERP + k,
                          np.full(len(dl), 0.37 * k), 4, sd + 1000)  # fmt: skip
            g = g + TRAIL_GAIN * tr * np.maximum(st - 0.25, 0.0) ** 1.5
        dk = _fbm_ref(1.3 * qx + 51.0, 1.3 * qy + 51.0, 1.3 * qz + 51.0, 5, sd + 600)
        kd = cfg.dust * m * np.maximum(dk - DUST_CUT, 0.0)
        tw = _fbm_ref(0.4 * qx + 71.0, 0.4 * qy + 71.0, 0.4 * qz + 71.0, 2, sd + 700)
        w = np.clip((tw - 0.5) / 0.15 + cfg.teal, 0.0, 1.0)
        w = w * w * (3.0 - 2.0 * w) * core
        col = (1.0 - w)[:, None] * pink + w[:, None] * teal
        col = 1.0 + cfg.saturation * (col - 1.0)
        kcol = col + cfg.knot_white * (1.0 - col)
        em[k] = ds * (g[:, None] * col + e[:, None] * kcol)
        ab[k] = (kd + 0.25 * g) * OPACITY * ds
    return em, ab


# --------------------------------------------------------------------------- fast (Numba)
# Mirrors layer_terms_reference line for line (rule 2; tests/render/test_backdrop.py).


@njit(cache=True, inline="always")
def _hash(ix, iy, iz, seed):
    h = ((ix & 1023) * 73856093) ^ ((iy & 1023) * 19349663) ^ ((iz & 1023) * 83492791)
    h = (h ^ (seed * 2654435761)) & 0xFFFFFFFF
    h = h ^ (h >> 13)
    h = (h * 0x5BD1E995) & 0xFFFFFFFF
    h = h ^ (h >> 15)
    return h / 4294967295.0


@njit(cache=True, inline="always")
def _value(x, y, z, seed):
    fx, fy, fz = np.floor(x), np.floor(y), np.floor(z)
    ix, iy, iz = np.int64(fx), np.int64(fy), np.int64(fz)
    tx, ty, tz = x - fx, y - fy, z - fz
    ux = tx * tx * tx * (tx * (tx * 6.0 - 15.0) + 10.0)
    uy = ty * ty * ty * (ty * (ty * 6.0 - 15.0) + 10.0)
    uz = tz * tz * tz * (tz * (tz * 6.0 - 15.0) + 10.0)
    out = 0.0
    for dx in range(2):
        wx = ux if dx else 1.0 - ux
        for dy in range(2):
            wy = uy if dy else 1.0 - uy
            for dz in range(2):
                wz = uz if dz else 1.0 - uz
                out += wx * wy * wz * _hash(ix + dx, iy + dy, iz + dz, seed)
    return out


@njit(cache=True)
def _fbm(x, y, z, octaves, seed):
    s, amp, tot, f = 0.0, 1.0, 0.0, 1.0
    for o in range(octaves):
        s += amp * _value(x * f + o * 17.1, y * f + o * 17.1, z * f + o * 17.1, seed + o)
        tot += amp
        amp *= 0.5
        f *= 2.03
    return s / tot


@njit(cache=True, inline="always")
def _smooth(z):
    z = min(max(z, 0.0), 1.0)
    return z * z * (3.0 - 2.0 * z)


@njit(cache=True, parallel=True)
def _layer_terms_fast(dl, sig, aspect, ca, sa, ta, tn, arc, tw_w, dust, teal_bias, sat, sd, pink,
                      teal, knot, knot_w, knot_white, kv, edge):  # fmt: skip
    # edge = (lobe, width, soft, margin, rag) in radians, then the knot's X, Y (lobe 0 = off)
    n = dl.shape[0]
    em = np.zeros((N_STEPS, n, 3))
    ab = np.zeros((N_STEPS, n))
    ds = 1.0 / N_STEPS
    for i in prange(n):
        c = min(max(dl[i, 2], -1.0), 1.0)
        theta = np.arccos(c)
        sint = np.sqrt(dl[i, 0] ** 2 + dl[i, 1] ** 2)
        scale = theta / sint if sint > 1e-12 else 1.0
        x, y = scale * dl[i, 0], scale * dl[i, 1]
        xr, yr = ca * x + sa * y, -sa * x + ca * y
        body = np.exp(-0.5 * ((xr / sig) ** 2 + (yr / (aspect * sig)) ** 2))
        env = body  # the skip below uses the uncut envelope (the cut leaves faint wake/knot)
        if edge[0] > 0.0:
            bl = np.sqrt(edge[5] ** 2 + edge[6] ** 2)
            ux, uy = edge[5] / bl, edge[6] / bl
            along, across = x * ux + y * uy, -x * uy + y * ux
            rag = _fbm(EDGE_FREQ * dl[i, 0] + 3.0, EDGE_FREQ * dl[i, 1] + 3.0,
                       EDGE_FREQ * dl[i, 2] + 3.0, 3, sd + 1100)  # fmt: skip
            tip = (bl + edge[3] - edge[0] * (1.0 - np.exp(-0.5 * (across / edge[1]) ** 2))
                   + edge[4] * (2.0 * rag - 1.0))  # fmt: skip
            body = body * (1.0 - _smooth((along - tip + edge[2]) / (2.0 * edge[2])))
        delta = 0.0
        sarc = 0.0
        tr = 0.0
        if arc > 0.0:
            dn = dl[i, 0] * tn[0] + dl[i, 1] * tn[1] + dl[i, 2] * tn[2]
            delta = np.arcsin(min(max(dn, -1.0), 1.0))
            d0, d1, d2 = dl[i, 0] - dn * tn[0], dl[i, 1] - dn * tn[1], dl[i, 2] - dn * tn[2]
            cx = ta[1] * d2 - ta[2] * d1
            cy = ta[2] * d0 - ta[0] * d2
            cz = ta[0] * d1 - ta[1] * d0
            sarc = np.arctan2(cx * tn[0] + cy * tn[1] + cz * tn[2],
                              d0 * ta[0] + d1 * ta[1] + d2 * ta[2]) / arc  # fmt: skip
            wid = tw_w * (1.0 - 0.5 * min(max(sarc, 0.0), 1.0))
            tr = (np.exp(-0.5 * (delta / wid) ** 2) * _smooth((sarc + 0.15) / 0.15)
                  * (1.0 - _smooth((sarc - 0.55) / 0.45)))  # fmt: skip
        kn = 0.0
        if arc > 0.0 and knot > 0.0:
            ka = np.arccos(min(max(dl[i, 0] * kv[0] + dl[i, 1] * kv[1] + dl[i, 2] * kv[2], -1.0),
                               1.0))  # fmt: skip
            kn = KNOT_SCALE * knot * np.exp(-0.5 * (ka / knot_w) ** 2)
        if env < 1e-4 and tr < 1e-4 and kn < 1e-4 * KNOT_SCALE:  # nothing to march here
            continue
        lump = _fbm(BODY_FREQ * dl[i, 0] + 5.0, BODY_FREQ * dl[i, 1] + 5.0,
                    BODY_FREQ * dl[i, 2] + 5.0, 3, sd + 900)  # fmt: skip
        m = _smooth((body * (0.4 + 1.2 * lump) - BODY_LO) / (BODY_HI - BODY_LO))
        core = np.exp(-0.5 * (theta / (0.6 * sig)) ** 2)
        for k in range(N_STEPS):
            sh = k * LAYER_SHIFT
            px, py, pz = FREQ * dl[i, 0] + sh, FREQ * dl[i, 1] + sh, FREQ * dl[i, 2] + sh
            qx = px + WARP * _fbm(px * 0.5 + 11.0, py * 0.5 + 11.0, pz * 0.5 + 11.0, 3, sd + 100)
            qy = py + WARP * _fbm(px * 0.5 + 23.0, py * 0.5 + 23.0, pz * 0.5 + 23.0, 3, sd + 200)
            qz = pz + WARP * _fbm(px * 0.5 + 37.0, py * 0.5 + 37.0, pz * 0.5 + 37.0, 3, sd + 300)
            lumps = 0.3 + 2.0 * _fbm(px / 2 + 91.0, py / 2 + 91.0, pz / 2 + 91.0, 5, sd + 800) ** 2
            fill = FILL * lumps
            base = max(_fbm(qx, qy, qz, 6, sd) - GAS_CUT, 0.0)
            ridge = 1.0 - abs(2.0 * _fbm(2 * qx, 2 * qy, 2 * qz, 4, sd + 500) - 1.0)
            e = kn * lumps * (0.4 + 1.2 * ridge**2)  # the nebula's own filaments
            g = m * (fill + base**GAS_POW * (0.3 + 2.0 * ridge**3))
            if arc > 0.0:
                st = _fbm(STREAK_ALONG * sarc + k, delta / tw_w * STREAK_PERP + k, 0.37 * k, 4,
                          sd + 1000)  # fmt: skip
                g += TRAIL_GAIN * tr * max(st - 0.25, 0.0) ** 1.5
            dk = _fbm(1.3 * qx + 51.0, 1.3 * qy + 51.0, 1.3 * qz + 51.0, 5, sd + 600)
            kd = dust * m * max(dk - DUST_CUT, 0.0)
            tw = _fbm(0.4 * qx + 71.0, 0.4 * qy + 71.0, 0.4 * qz + 71.0, 2, sd + 700)
            w = min(max((tw - 0.5) / 0.15 + teal_bias, 0.0), 1.0)
            w = w * w * (3.0 - 2.0 * w) * core
            for ch in range(3):
                col = (1.0 - w) * pink[ch] + w * teal[ch]
                col = 1.0 + sat * (col - 1.0)
                kcol = col + knot_white * (1.0 - col)
                em[k, i, ch] = ds * (g * col + e * kcol)
            ab[k, i] = (kd + 0.25 * g) * OPACITY * ds
    return em, ab


def radiance_fast(d: np.ndarray, cfg: BackdropConfig) -> np.ndarray:
    """radiance_reference, fast (Numba; rays in parallel; skips directions where the body,
    the wake and the knot are all below 1e-4, which the reference marches to ~0): the layers of
    layer_terms_fast composited front to back."""
    em, ab = layer_terms_fast(d, cfg)
    out = np.zeros(em.shape[1:])
    trans = np.ones(em.shape[1])
    for k in range(N_STEPS):
        out += trans[:, None] * em[k]
        trans = trans * np.exp(-ab[k])
    return out


def layer_terms_fast(d: np.ndarray, cfg: BackdropConfig):
    """layer_terms_reference, fast (Numba; rays in parallel; zero where radiance_fast skips)."""
    pink, teal = line_colours()
    rot = _frame(cfg)
    dl = np.ascontiguousarray(np.asarray(d, float) @ rot.T)
    ta, tn, arc = _trail(cfg, rot)
    ang = np.radians(cfg.angle_deg)
    return _layer_terms_fast(dl, float(np.radians(cfg.size_deg)), float(cfg.aspect),
                             float(np.cos(ang)), float(np.sin(ang)), ta, tn, float(arc),
                             float(np.radians(cfg.trail_width_deg)), float(cfg.dust),
                             float(cfg.teal), float(cfg.saturation), int(cfg.seed), pink, teal,
                             float(cfg.knot), float(np.radians(cfg.knot_width_deg)),
                             float(cfg.knot_white), _knot_dir(cfg, rot, ta),
                             _edge_args(cfg, rot))  # fmt: skip


def _edge_args(cfg: BackdropConfig, rot: np.ndarray) -> np.ndarray:
    """_layer_terms_fast's edge: (lobe, width, soft, margin, rag) in radians, knot X, Y."""
    if cfg.edge_lobe <= 0.0:
        return np.zeros(7)
    bx, by = _knot_xy(cfg, rot)
    return np.array([*np.radians([cfg.edge_lobe, cfg.edge_width_deg, cfg.edge_soft_deg,
                                  cfg.edge_margin_deg, cfg.edge_rag_deg]), bx, by])  # fmt: skip


# --------------------------------------------------------------------------- the baked sky layer

CLEAR_GREY = 0.6
CLEAR_POW = 0.8


def clear_look(rgb: np.ndarray, clarity: float) -> np.ndarray:
    """Clarity grade of normalized linear radiance (..., 3) (99.5th percentile luminance 1):
    rgb' = rgb - CLEAR_GREY c min(rgb); Y' = Y^(1 + CLEAR_POW c); rgb'' = rgb' Y' / Y (Y the
    Rec. 709 luminance of rgb'). Not renormalized here (baked_faces does that). A look choice
    (Hiten 2026-11-27), not physics; c = 0 returns the input."""
    if clarity <= 0:
        return rgb
    out = rgb - CLEAR_GREY * clarity * rgb.min(axis=-1, keepdims=True)
    y = np.maximum(out @ LUMA, 0.0)[..., None]
    scale = np.where(y > 0, np.maximum(y, 1e-30) ** (CLEAR_POW * clarity), 0.0)
    return np.maximum(out * scale, 0.0)


def _normalize(low: np.ndarray, solid_angles, n: int) -> np.ndarray:
    lum = (low @ LUMA).ravel()
    w = np.tile(solid_angles(n).ravel(), 6)
    order = np.argsort(lum)
    cum = np.cumsum(w[order]) / w.sum()
    return low / max(float(lum[order][np.searchsorted(cum, 0.995)]), 1e-30)


BAKE_FACE = 1024  # bake resolution per cube face (the nebula is smooth); upsampled to the sky's
CACHE = Path(__file__).resolve().parents[3] / "outputs/cache/backdrop"


def _key(cfg: BackdropConfig, face: int) -> str:
    src = Path(__file__).read_bytes()
    blob = repr((sorted(asdict(cfg).items()), face)).encode() + src
    return hashlib.sha256(blob).hexdigest()[:16]


def baked_faces(cfg: BackdropConfig, face_size: int, texel_directions, solid_angles,
                cache_tag: str = ""):  # fmt: skip
    """The backdrop's radiance on the sky cube (6, face_size, face_size, 3), normalized so its
    99.5th percentile (by solid angle) has luminance 1 (after clear_look when cfg.clarity > 0):
    baked at BAKE_FACE (cached on disk,
    keyed by the settings, this module's source and ``cache_tag``: the caller's turn of the
    directions, render/spin_frame.py), bilinearly upsampled per face."""
    from scipy.ndimage import zoom

    n = min(BAKE_FACE, face_size)
    path = CACHE / f"{_key(cfg, n)}{cache_tag}.npy"
    if path.exists():
        low = np.load(path)
    else:
        low = np.stack([radiance_fast(texel_directions(f, n).reshape(-1, 3), cfg).reshape(n, n, 3)
                        for f in range(6)])  # fmt: skip
        low = _normalize(low, solid_angles, n)
        if cfg.clarity > 0:
            low = _normalize(clear_look(low, cfg.clarity), solid_angles, n)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, low)
    if n == face_size:
        return low
    f = face_size / n
    return np.stack([zoom(low[k], (f, f, 1), order=1, grid_mode=True, mode="nearest")
                     for k in range(6)])  # fmt: skip
