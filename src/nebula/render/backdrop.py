"""The painted backdrop nebula (Hiten 2026-11-27: "lets do the painted one for right now").

A giant emission nebula far behind the scene, baked once into the sky cube map: the hole lenses
it exactly as it lenses the galaxy band, at no extra GPU cost. Labelled cheat (DECISIONS
2026-11-27): it is painted, not simulated (Phase 14's N3 would bake a simulated Act 1 nebula
here instead), it does not feel gravity, and being at infinity it shows no parallax.

Model, artistic, in the nebula's own frame. For each sky direction d the ray is marched front to
back through N_STEPS independent layers (decorrelated copies of the noise, layer k shifted by
k LAYER_SHIFT in every axis) at points p = FREQ R d + shift_k (R rotates the nebula's centre onto
+z, so its shapes are its own). Layers, not a continuous march in depth: any continuous depth
smears the far-away nebula's shapes into streaks (tried: outputs/checks/backdrop_t2/t3):

  warp     q = p + WARP (fbm(p/2 + 11), fbm(p/2 + 23), fbm(p/2 + 37))   (3 octaves; folds)
  envelope env = exp(-theta^2 / 2 size^2) (0.55 + 0.9 fbm(p/3 + 3))   (theta: angle to centre)
  gas      g = env max(fbm(q) - GAS_CUT, 0)^GAS_POW (0.3 + 2 ridge(2q)^3)   (6 / 4 octaves; ridge =
           1 - |2 fbm - 1|: thin bright filaments on the clumps)
  dust     k = dust env max(fbm(1.3 q + 51) - DUST_CUT, 0)   (5 octaves; its own lanes)
  teal     w = clip((fbm(0.4 q + 71) - 0.5) / 0.15 + teal_bias, 0, 1) smoothstepped, times
           a hot core exp(-theta^2 / 2 (0.6 size)^2): oxygen glow in the heart of the nebula
  colour   c = (1 - w) PINK + w TEAL (luminance 1; line colours of the locked recipe at 10^4 K,
           pulled toward grey into the sRGB gamut, then by ``saturation``)
  glow     g += GLOW env fbm(p/2 + 91)^2   (faint diffuse light between the bright clouds)
  march    I += T g c ds;  T *= exp(-(k + 0.25 g) OPACITY ds), ds = 1 / N_STEPS

fbm(x) = sum_o 0.5^o v(2.03^o x + o 17.1) / sum_o 0.5^o, v = value noise on the integer
lattice (hash of the cell corners, quintic-smoothed trilinear interpolation), in [0, 1].
Finally the radiance is scaled so its 99.5th percentile (by solid angle) has luminance 1; the
sky's level (starfield.build_cube_map) multiplies it.

Two copies of the march: ``radiance_reference`` (plain vectorized NumPy, the readable original)
and ``_radiance_fast`` (Numba, rays in parallel); tests/render/test_backdrop.py checks they agree.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numba import njit, prange

LAYER_SHIFT = 37.3
N_STEPS = 3
GLOW = 0.003
FREQ = 5.0
WARP = 0.9
GAS_CUT = 0.55
GAS_POW = 2.0
DUST_CUT = 0.45
OPACITY = 4.0
LUMA = np.array([0.2126, 0.7152, 0.0722])
_M = 0xFFFFFFFF


@dataclass(frozen=True)
class BackdropConfig:
    centre_az_deg: float = 85.0  # where it sits (behind the hole in the opening view)
    centre_elev_deg: float = -20.0
    size_deg: float = 45.0  # Gaussian sigma of the cloud complex on the sky
    teal: float = 0.0  # teal_bias: more (+) or less (-) oxygen glow
    dust: float = 1.0  # dark lanes' strength
    saturation: float = 0.7  # colour strength (0 = grey, 1 = the line colours)
    seed: int = 11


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


def radiance_reference(d: np.ndarray, cfg: BackdropConfig) -> np.ndarray:
    """Unnormalized linear RGB (n, 3) along directions d (n, 3) (module notes; the readable
    original of _radiance_fast)."""
    pink, teal = line_colours()
    rot = _frame(cfg)
    sd = cfg.seed
    dl = np.asarray(d, float) @ rot.T  # in the nebula's frame (centre = +z)
    theta = np.arccos(np.clip(dl[:, 2], -1.0, 1.0))
    sig = np.radians(cfg.size_deg)
    gauss = np.exp(-0.5 * (theta / sig) ** 2)
    core = np.exp(-0.5 * (theta / (0.6 * sig)) ** 2)
    ds = 1.0 / N_STEPS
    out = np.zeros((len(dl), 3))
    trans = np.ones(len(dl))
    for k in range(N_STEPS):
        sh = k * LAYER_SHIFT
        px, py, pz = FREQ * dl[:, 0] + sh, FREQ * dl[:, 1] + sh, FREQ * dl[:, 2] + sh
        qx = px + WARP * _fbm_ref(px * 0.5 + 11.0, py * 0.5 + 11.0, pz * 0.5 + 11.0, 3, sd + 100)
        qy = py + WARP * _fbm_ref(px * 0.5 + 23.0, py * 0.5 + 23.0, pz * 0.5 + 23.0, 3, sd + 200)
        qz = pz + WARP * _fbm_ref(px * 0.5 + 37.0, py * 0.5 + 37.0, pz * 0.5 + 37.0, 3, sd + 300)
        env = gauss * (0.55 + 0.9 * _fbm_ref(px / 3 + 3.0, py / 3 + 3.0, pz / 3 + 3.0, 2, sd + 400))
        base = np.maximum(_fbm_ref(qx, qy, qz, 6, sd) - GAS_CUT, 0.0)
        ridge = 1.0 - np.abs(2.0 * _fbm_ref(2 * qx, 2 * qy, 2 * qz, 4, sd + 500) - 1.0)
        g = env * base**GAS_POW * (0.3 + 2.0 * ridge**3)
        g = g + GLOW * env * _fbm_ref(px / 2 + 91.0, py / 2 + 91.0, pz / 2 + 91.0, 5, sd + 800) ** 2
        dk = _fbm_ref(1.3 * qx + 51.0, 1.3 * qy + 51.0, 1.3 * qz + 51.0, 5, sd + 600)
        kd = cfg.dust * env * np.maximum(dk - DUST_CUT, 0.0)
        tw = _fbm_ref(0.4 * qx + 71.0, 0.4 * qy + 71.0, 0.4 * qz + 71.0, 2, sd + 700)
        w = np.clip((tw - 0.5) / 0.15 + cfg.teal, 0.0, 1.0)
        w = w * w * (3.0 - 2.0 * w) * core
        col = (1.0 - w)[:, None] * pink + w[:, None] * teal
        col = 1.0 + cfg.saturation * (col - 1.0)
        out += (trans * g * ds)[:, None] * col
        trans = trans * np.exp(-(kd + 0.25 * g) * OPACITY * ds)
    return out


# --------------------------------------------------------------------------- fast (Numba)
# Mirrors radiance_reference line for line (rule 2; tests/render/test_backdrop.py).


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


@njit(cache=True, parallel=True)
def _radiance_fast(dl, sig, dust, teal_bias, sat, sd, pink, teal):
    n = dl.shape[0]
    out = np.zeros((n, 3))
    ds = 1.0 / N_STEPS
    for i in prange(n):
        c = min(max(dl[i, 2], -1.0), 1.0)
        theta = np.arccos(c)
        gauss = np.exp(-0.5 * (theta / sig) ** 2)
        if gauss < 1e-4:  # far outside the cloud complex: nothing to march
            continue
        core = np.exp(-0.5 * (theta / (0.6 * sig)) ** 2)
        trans = 1.0
        for k in range(N_STEPS):
            sh = k * LAYER_SHIFT
            px, py, pz = FREQ * dl[i, 0] + sh, FREQ * dl[i, 1] + sh, FREQ * dl[i, 2] + sh
            qx = px + WARP * _fbm(px * 0.5 + 11.0, py * 0.5 + 11.0, pz * 0.5 + 11.0, 3, sd + 100)
            qy = py + WARP * _fbm(px * 0.5 + 23.0, py * 0.5 + 23.0, pz * 0.5 + 23.0, 3, sd + 200)
            qz = pz + WARP * _fbm(px * 0.5 + 37.0, py * 0.5 + 37.0, pz * 0.5 + 37.0, 3, sd + 300)
            env = gauss * (0.55 + 0.9 * _fbm(px / 3 + 3.0, py / 3 + 3.0, pz / 3 + 3.0, 2, sd + 400))
            base = max(_fbm(qx, qy, qz, 6, sd) - GAS_CUT, 0.0)
            ridge = 1.0 - abs(2.0 * _fbm(2 * qx, 2 * qy, 2 * qz, 4, sd + 500) - 1.0)
            g = env * base**GAS_POW * (0.3 + 2.0 * ridge**3)
            g += GLOW * env * _fbm(px / 2 + 91.0, py / 2 + 91.0, pz / 2 + 91.0, 5, sd + 800) ** 2
            dk = _fbm(1.3 * qx + 51.0, 1.3 * qy + 51.0, 1.3 * qz + 51.0, 5, sd + 600)
            kd = dust * env * max(dk - DUST_CUT, 0.0)
            tw = _fbm(0.4 * qx + 71.0, 0.4 * qy + 71.0, 0.4 * qz + 71.0, 2, sd + 700)
            w = min(max((tw - 0.5) / 0.15 + teal_bias, 0.0), 1.0)
            w = w * w * (3.0 - 2.0 * w) * core
            for ch in range(3):
                col = (1.0 - w) * pink[ch] + w * teal[ch]
                col = 1.0 + sat * (col - 1.0)
                out[i, ch] += trans * g * ds * col
            trans *= np.exp(-(kd + 0.25 * g) * OPACITY * ds)
    return out


def radiance_fast(d: np.ndarray, cfg: BackdropConfig) -> np.ndarray:
    """radiance_reference, fast (Numba; rays in parallel; skips directions where the cloud
    complex's envelope is below 1e-4, which the reference marches to ~0)."""
    pink, teal = line_colours()
    dl = np.ascontiguousarray(np.asarray(d, float) @ _frame(cfg).T)
    return _radiance_fast(dl, float(np.radians(cfg.size_deg)), float(cfg.dust), float(cfg.teal),
                          float(cfg.saturation), int(cfg.seed), pink, teal)  # fmt: skip


# --------------------------------------------------------------------------- the baked sky layer

BAKE_FACE = 1024  # bake resolution per cube face (the nebula is smooth); upsampled to the sky's
CACHE = Path(__file__).resolve().parents[3] / "outputs/cache/backdrop"


def _key(cfg: BackdropConfig, face: int) -> str:
    src = Path(__file__).read_bytes()
    blob = repr((sorted(asdict(cfg).items()), face)).encode() + src
    return hashlib.sha256(blob).hexdigest()[:16]


def baked_faces(cfg: BackdropConfig, face_size: int, texel_directions, solid_angles):
    """The backdrop's radiance on the sky cube (6, face_size, face_size, 3), normalized so its
    99.5th percentile (by solid angle) has luminance 1: baked at BAKE_FACE (cached on disk,
    keyed by the settings and this module's source), bilinearly upsampled per face."""
    from scipy.ndimage import zoom

    n = min(BAKE_FACE, face_size)
    path = CACHE / f"{_key(cfg, n)}.npy"
    if path.exists():
        low = np.load(path)
    else:
        low = np.stack([radiance_fast(texel_directions(f, n).reshape(-1, 3), cfg).reshape(n, n, 3)
                        for f in range(6)])  # fmt: skip
        lum = (low @ LUMA).ravel()
        w = np.tile(solid_angles(n).ravel(), 6)
        order = np.argsort(lum)
        cum = np.cumsum(w[order]) / w.sum()
        p995 = float(lum[order][np.searchsorted(cum, 0.995)])
        low = low / max(p995, 1e-30)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, low)
    if n == face_size:
        return low
    f = face_size / n
    return np.stack([zoom(low[k], (f, f, 1), order=1, grid_mode=True, mode="nearest")
                     for k in range(6)])  # fmt: skip
