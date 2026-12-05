"""The painted nebula made 3D by its own layers (Hiten 2026-12-04: "you know how to paint a real
one, now just make that 3D"; DECISIONS 2026-12-04 "nebula layers"). Labelled cheat: painted,
static, not simulated.

The painted backdrop (render/backdrop.py) is N_STEPS see-through layers composited front to back
along every sky direction d: I(d) = sum_k T_k em_k(d), T_k+1 = T_k exp(-ab_k(d))
(backdrop.layer_terms_*). Here layer k becomes a thin curved sheet: a spherical shell round the
eye (the opening camera at t = 0, where the painting was designed from) at distance rho_k:

    light per unit length       j(p)     = sum_k em_k(u) B(rho_k - rho)
    absorption per unit length  alpha(p) = sum_k ab_k(u) B(rho - rho_k)
    B(t) = 8 sin^4(pi t / w) / (3 w) for 0 <= t <= w, else 0       (integral 1)

(the sheets folded and of varying thickness, LayersConfig wave / thick: B's start shifted by
D_k(u) and its width w f(u), both smooth fields on the sky; any D, f keep each bump's area, so
the eye's view is unchanged while side views show folds instead of smooth smears)
with u = (p - eye) / |p - eye|, rho = |p - eye|: each layer's light comes from the w before
rho_k and its dust dims from rho_k to rho_k + w (light first, then its own dimming, as the
painting composites), and the sheets are >= 2w apart. Seen from the eye, the integral along any
ray is exactly the painting (tests/render/test_nebula_layers.py); from anywhere else the sheets
show real parallax. Layer 0's light bump holds the cloud's start (rho_0 = rho_blob + w / 2), so
the ball sits inside the painting's own hook and knot (no separate arm).

Storage is separable: the layers' (em RGB, ab) on an azimuthal-equidistant angular grid about the
painting's centre (backdrop._frame), at about the painting's own bake resolution, maps[k, j, i]
(GPU texture (nx, ny, N_STEPS), texel (i, j, k)); the bumps are computed. Sampling: bilinear in the
angles between texel centres (indices clamped; 0 outside the map), times the bumps.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from nebula.render import backdrop as B
from nebula.render import nebula_drag
from nebula.render.backdrop import LUMA, BackdropConfig, clear_look

LAYER_STEPS = 24.0  # march steps across a sheet's width w (the bumps are smooth: tested)
CACHE = Path(__file__).resolve().parents[3] / "outputs/cache/nebula_layers"


@dataclass(frozen=True)
class LayersConfig:
    eye: tuple[float, float, float]  # where the painting is seen from (opening camera, t = 0)
    blob: tuple[float, float, float] = (5000.0, 0.0, 0.0)  # the cloud's start
    spacing: float = 1500.0  # sheet k at rho_blob + w / 2 + (k - ball_sheet) spacing (>= 2 H)
    width: float = 700.0  # w: each sheet's light and dust bumps (code units)
    texel_deg: float = 0.09  # angular map resolution (the painting bakes at ~0.088 deg)
    ball_sheet: int = 0  # the sheet holding the cloud's start (1: one sheet in front of it)
    wave: float = 0.0  # the sheets' folds: depth offsets up to wave x w (0 = round shells)
    thick: float = 0.0  # the sheets' thickness varies by up to this share (0 = all w)
    wave_deg: float = 4.0  # the folds' size on the sky


@dataclass(frozen=True)
class Layers:
    # (N_STEPS + 1, ny, nx, 4) float16 (as the GPU holds them): per sheet em RGB, ab x scale;
    # the last: the sheets' shape (D_0, D_1, D_2 in units of width, thickness factor f)
    maps: np.ndarray
    eye: np.ndarray  # (3,) in the render's frame
    rot: np.ndarray  # (3, 3): render frame -> the painting's frame (backdrop._frame)
    lo: np.ndarray  # (X0, Y0): the maps' lower edges (radians)
    d: np.ndarray  # (dX, dY)
    rho: np.ndarray  # (N_STEPS,) rho_k
    width: float
    scale: float
    half: float  # H: every sheet lies within rho_k +- H (folds + thickest bump)
    fine: float  # the march step inside a sheet's span (the thinnest bump / LAYER_STEPS)

    @property
    def dims(self) -> tuple[int, int]:
        """(nx, ny)."""
        return self.maps.shape[2], self.maps.shape[1]

    def turned(self, r_frame) -> Layers:
        """The same layers in a frame where points are r_frame @ p (render/spin_frame.py)."""
        r_frame = np.asarray(r_frame, float)
        return Layers(self.maps, r_frame @ self.eye, self.rot @ r_frame.T, self.lo, self.d,
                      self.rho, self.width, self.scale, self.half, self.fine)  # fmt: skip

    @property
    def n_sheets(self) -> int:
        return self.maps.shape[0] - 1


def _angles(rot, v):
    """Azimuthal-equidistant (X, Y) of vectors v (n, 3) about the frame's +z (as
    nebula_volume.coords)."""
    vl = v @ np.asarray(rot).T
    s = np.hypot(vl[:, 0], vl[:, 1])
    th = np.arctan2(s, vl[:, 2])
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(s > 0.0, th / np.maximum(s, 1e-300), 0.0)
    return k * vl[:, 0], k * vl[:, 1]


def _dirs(rot, xa, ya):
    th = np.hypot(xa, ya)
    sn = np.where(th > 1e-12, np.sin(th) / np.maximum(th, 1e-300), 1.0)
    dl = np.stack([xa * sn, ya * sn, np.cos(th)], axis=-1)
    return dl @ np.asarray(rot)


def _key(bcfg: BackdropConfig, lcfg: LayersConfig) -> str:
    blob = repr((sorted(asdict(bcfg).items()), sorted(asdict(lcfg).items()))).encode()
    src = Path(__file__).read_bytes() + Path(B.__file__).read_bytes()
    return hashlib.sha256(blob + src).hexdigest()[:16]


def bake(bcfg: BackdropConfig, lcfg: LayersConfig) -> Layers:
    """The layers' angular maps (cached on disk, keyed by both configs and both modules'
    source): the angular box holding every direction where any layer has light or dust above
    1e-4 of its peak (a 1-degree search), padded by 4 texels; then the sheets' shape map
    (module notes: D_k = wave w (2 fbm - 1), f = 1 + thick (2 fbm - 1), backdrop's value-noise
    fbm, 3 octaves, of the direction at 1 / wave_deg per radian)."""
    eye = np.asarray(lcfg.eye, float)
    rot = B._frame(bcfg)
    rho_blob = float(np.linalg.norm(np.asarray(lcfg.blob, float) - eye))
    w = float(lcfg.width)
    if not 0.0 <= lcfg.thick < 1.0 or lcfg.wave < 0.0:
        raise ValueError("nebula layers: 0 <= thick < 1 and wave >= 0")
    half = w * (lcfg.wave + 1.0 + lcfg.thick)
    if lcfg.spacing < 2.0 * half:
        raise ValueError("nebula layers: spacing must be >= 2 (wave + 1 + thick) width")
    rho = rho_blob + 0.5 * w + lcfg.spacing * (np.arange(B.N_STEPS) - lcfg.ball_sheet)
    if rho[0] - half <= 0.0:
        raise ValueError("nebula layers: the front sheet reaches the eye")
    fine = w * (1.0 - lcfg.thick) / LAYER_STEPS
    path = CACHE / f"{_key(bcfg, lcfg)}.npz"
    if path.exists():
        z = np.load(path)
        return Layers(z["maps"].astype(np.float16), eye, rot, z["lo"], z["d"], rho, w,
                      float(z["scale"]), half, fine)  # fmt: skip
    g = np.radians(np.arange(-179.5, 180.0, 1.0))
    xa, ya = np.meshgrid(g, g)
    keep = np.hypot(xa, ya) < np.pi * 0.98
    em, ab = B.layer_terms_fast(_dirs(rot, xa[keep], ya[keep]), bcfg)
    lit = (em.sum(-1) > 1e-4 * em.sum(-1).max()).any(0) | (ab > 1e-4 * ab.max()).any(0)
    xs, ys = xa[keep][lit], ya[keep][lit]
    step = np.radians(1.0)
    lo = np.array([xs.min() - step, ys.min() - step])
    hi = np.array([xs.max() + step, ys.max() + step])
    da = np.radians(lcfg.texel_deg)
    d = np.array([da, da])
    n = np.ceil((hi - lo) / d).astype(int) + 8
    lo = lo - 4 * d
    nx, ny = int(n[0]), int(n[1])
    gx, gy = np.meshgrid(lo[0] + (np.arange(nx) + 0.5) * da, lo[1] + (np.arange(ny) + 0.5) * da)
    dirs = _dirs(rot, gx.ravel(), gy.ravel())
    em, ab = B.layer_terms_fast(dirs, bcfg)
    raw = np.concatenate([em, ab[..., None]], axis=-1).reshape(B.N_STEPS, ny, nx, 4)
    scale = 100.0 / max(float(np.abs(raw).max()), 1e-30)  # stored values up to 100 (float16-safe)
    shape = np.zeros((1, ny, nx, 4))
    shape[..., 3] = 1.0
    if lcfg.wave > 0.0 or lcfg.thick > 0.0:
        fq = 1.0 / np.radians(lcfg.wave_deg)
        q = dirs * fq
        for c in range(4):  # D_0, D_1, D_2, f: independent noise fields (offset copies)
            o = 13.7 * (c + 1)
            nz = B._fbm_ref(q[:, 0] + o, q[:, 1] + o, q[:, 2] + o, 3, 4242 + c).reshape(ny, nx)
            amp = lcfg.wave if c < 3 else lcfg.thick
            shape[0, :, :, c] = (1.0 if c == 3 else 0.0) + amp * (2.0 * nz - 1.0)
    maps = np.concatenate([raw * scale, shape]).astype(np.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, maps=maps, lo=lo, d=d, scale=scale)
    return Layers(maps, eye, rot, lo, d, rho, w, scale, half, fine)


# --------------------------------------------------------------------------- sampling (reference)


def coords(lay: Layers, p) -> tuple[float, float, float]:
    """(u, v, rho): p's angular position in texels from the maps' lower edges, and its distance
    from the eye."""
    v = np.asarray(p, float) - lay.eye
    xa, ya = _angles(lay.rot, v[None])
    return (float((xa[0] - lay.lo[0]) / lay.d[0]), float((ya[0] - lay.lo[1]) / lay.d[1]),
            float(math.sqrt(float(v @ v))))  # fmt: skip


def _sheet_terms(lay: Layers, m, rho):
    """(j RGB, alpha) per unit length of the sheets with bilinear map values m (N_STEPS + 1,
    ..., 4) at distance rho (...,): sheet k's light bump B_wk(rho_k + D_k - rho), its dust bump
    B_wk(rho - rho_k - D_k), wk = f w (unit area for any D_k, f: exact from the eye)."""
    out = np.zeros((*np.shape(rho), 4))
    geo = m[-1]
    wk = lay.width * geo[..., 3]
    for k in range(lay.n_sheets):
        r = lay.rho[k] + lay.width * geo[..., k]
        out[..., :3] += m[k][..., :3] * bump(r - rho, wk)[..., None]
        out[..., 3] += m[k][..., 3] * bump(rho - r, wk)
    out /= lay.scale
    return out


def bump(t, w):
    """B(t) = 8 sin^4(pi t / w) / (3 w) on [0, w], else 0 (integral 1); w may be an array.
    sin^4 rather than 1 - cos: its first three derivatives vanish at both ends, so a march whose
    steps do not line up with a folded sheet's ends still sums it to ~(h / w)^5."""
    t, w = np.asarray(t, float), np.asarray(w, float)
    inside = (t >= 0.0) & (t <= w)
    sn = np.sin(np.pi * np.clip(t, 0.0, w) / w)
    return np.where(inside, 8.0 * sn**4 / (3.0 * w), 0.0)


def sample(lay: Layers, p) -> np.ndarray:
    """(j_R, j_G, j_B, alpha) per unit length at p (module notes): the maps bilinear in the
    angles between texel centres (indices clamped; 0 outside the map), then _sheet_terms."""
    u, v, rho = coords(lay, p)
    nx, ny = lay.dims
    if not (0.0 <= u <= nx and 0.0 <= v <= ny):
        return np.zeros(4)
    if min(abs(rho - r) for r in lay.rho) > lay.half:
        return np.zeros(4)
    gu, gv = u - 0.5, v - 0.5
    i0, j0 = math.floor(gu), math.floor(gv)
    tu, tv = gu - i0, gv - j0
    m = np.zeros((lay.maps.shape[0], 4))
    for a in range(2):
        ia = min(max(i0 + a, 0), nx - 1)
        for b in range(2):
            jb = min(max(j0 + b, 0), ny - 1)
            m += (tu if a else 1.0 - tu) * (tv if b else 1.0 - tv) * lay.maps[:, jb, ia].astype(
                float)  # fmt: skip
    return _sheet_terms(lay, m, np.float64(rho))


def sample_many(lay: Layers, p) -> np.ndarray:
    """sample for points p (n, 3), vectorized (previews): (n, 4)."""
    v = np.asarray(p, float) - lay.eye
    xa, ya = _angles(lay.rot, v)
    rho = np.sqrt((v * v).sum(-1))
    u, w_ = (xa - lay.lo[0]) / lay.d[0], (ya - lay.lo[1]) / lay.d[1]
    nx, ny = lay.dims
    near = np.min(np.abs(rho[:, None] - lay.rho[None, :]), axis=1) <= lay.half
    on = (u >= 0) & (u <= nx) & (w_ >= 0) & (w_ <= ny) & near
    out = np.zeros((len(v), 4))
    if not on.any():
        return out
    gu, gv = u[on] - 0.5, w_[on] - 0.5
    i0, j0 = np.floor(gu).astype(int), np.floor(gv).astype(int)
    tu, tv = gu - i0, gv - j0
    m = np.zeros((lay.maps.shape[0], on.sum(), 4))
    for a in range(2):
        ia = np.clip(i0 + a, 0, nx - 1)
        for b in range(2):
            jb = np.clip(j0 + b, 0, ny - 1)
            wgt = (tu if a else 1.0 - tu) * (tv if b else 1.0 - tv)
            m += wgt[None, :, None] * lay.maps[:, jb, ia].astype(float)
    out[on] = _sheet_terms(lay, m, rho[on])
    return out


def step_limit(lay: Layers, p, drag=None) -> float:
    """Longest march step from p that cannot skip a sheet: ``fine`` (the thinnest bump /
    LAYER_STEPS) inside any sheet's span [rho_k - H, rho_k + H] or in the drag map's box (render/nebula_drag.py: the material
    there is sampled where it came from); elsewhere the distance to the nearest span (in rho)
    or to the drag box, whichever is nearer, at least that. (A ray landing on a span's face
    takes the fine step from both sides; the bumps are 0 there: no copy can flip on the last
    bit of rho.)"""
    fine = lay.fine
    if drag is not None:
        if nebula_drag.inside(drag, p):
            return fine
        gap = nebula_drag.box_distance(drag, p)  # moved material can lie off the sheets
    else:
        gap = math.inf
    _, _, rho = coords(lay, p)
    for r in lay.rho:
        lo_s, hi_s = r - lay.half, r + lay.half
        if lo_s <= rho <= hi_s:
            return fine
        gap = min(gap, lo_s - rho if rho < lo_s else rho - hi_s)
    return max(gap, fine)


def sample_dragged(lay: Layers, p, drag=None) -> np.ndarray:
    """sample at p, with the drag map: the layers sampled where the material at p came from,
    times its fade (as nebula_volume.sample_dragged)."""
    if drag is None:
        return sample(lay, p)
    q = nebula_drag.source(drag, p)
    return sample(lay, q) * nebula_drag.keep(drag, p, q)


def nebula_step(lay: Layers, mid, ds: float, neb, transmission: float, drag=None):
    """One step of the layers' light (ds long, sampled at mid), as nebula_volume.nebula_step:
    (neb + T j ds (1 - e^-a) / a, T e^-a), a = alpha ds (Rybicki & Lightman 1979 Eq. 1.30)."""
    from nebula.render.nebula_volume import one_minus_exp_over_x

    f = sample_dragged(lay, mid, drag)
    if f[3] == 0.0 and not f[:3].any():
        return neb, transmission
    a = f[3] * ds
    neb = neb + transmission * ds * one_minus_exp_over_x(a) * f[:3]
    return neb, transmission * math.exp(-a)


def tail_range(lay: Layers, x0, e) -> tuple[float, float]:
    """(t_in, t_out) of the ray x0 + t e (t >= 0) inside the sphere rho <= rho_max round the
    eye; (0, 0) if it never is."""
    r_hi = rho_max(lay)
    q = np.asarray(x0, float) - lay.eye
    b = float(q @ e)
    disc = b * b - (float(q @ q) - r_hi * r_hi)
    if disc <= 0.0:
        return 0.0, 0.0
    t_out = -b + math.sqrt(disc)
    t_in = max(-b - math.sqrt(disc), 0.0)
    return (t_in, t_out) if t_out > t_in else (0.0, 0.0)


def march_tail(lay: Layers, x0, e, neb, transmission: float, t_stop: float, drag=None):
    """The layers beyond the gas grid (as nebula_volume.march_tail): straight on from x0 along
    e inside the sphere rho <= rho_max, until T < t_stop or TAIL_MAX_STEPS."""
    from nebula.render.nebula_volume import TAIL_MAX_STEPS

    e = np.asarray(e, float)
    t, t_out = tail_range(lay, x0, e)
    n = 0
    while t < t_out and transmission >= t_stop and n < TAIL_MAX_STEPS:
        p = np.asarray(x0, float) + t * e
        ds = min(step_limit(lay, p, drag), t_out - t)
        neb, transmission = nebula_step(lay, p + 0.5 * ds * e, ds, neb, transmission, drag)
        t += ds
        n += 1
    return neb, transmission, n


def rho_max(lay: Layers) -> float:
    """The far side of the last sheet."""
    return float(lay.rho[-1] + lay.half)


# --------------------------------------------------------------------------- finish


def finish_constants(bcfg: BackdropConfig, level: float, clarity: float, face: int = 256):
    """nebula_volume.Finish of the layers: from the eye the sheets are the painting, so k1 and
    k2 are the painting's own normalization over the whole sky (backdrop._normalize: the 99.5th
    percentile by solid angle), computed on a cube of ``face`` texels."""
    from nebula.render.nebula_volume import Finish
    from nebula.render.starfield import texel_directions, texel_solid_angles

    dirs = np.concatenate([texel_directions(f, face).reshape(-1, 3) for f in range(6)])
    w = np.tile(texel_solid_angles(face).ravel(), 6)
    rad = B.radiance_fast(dirs, bcfg)

    def pct(x):
        lum = x @ LUMA
        order = np.argsort(lum)
        cum = np.cumsum(w[order]) / w.sum()
        return max(float(lum[order][np.searchsorted(cum, 0.995)]), 1e-30)

    k1 = pct(rad)
    k2 = pct(clear_look(rad / k1, clarity)) if clarity > 0 else 1.0
    return Finish(float(level), k1, k2, float(clarity))
