"""The painted backdrop nebula made real 3D (Hiten 2026-11-30: "it needs to come from the nebula
itself, the one that seems to be painted into the background"; DECISIONS 2026-11-30 "3D
backdrop nebula").

The painted backdrop (render/backdrop.py) is a pattern of sky directions, at infinity: it shows
no parallax, so the infalling cloud (real 3D gas) slides across it and never comes out of it.
Here the same recipe fills a thick slab of real space, seen from the point it was designed from
(``eye``: the opening camera at t = 0; at that moment the blob sits exactly on the painted knot):

  v = X - eye, rho = |v|, u = v / rho, d = R u (the nebula's frame, backdrop._frame)
  angular part  body mask m(d), teal core, wake path (sarc, delta) and their widths: exactly the
                painting's functions of the direction d (backdrop.radiance_reference)
  depth         D(rho) = smoothstep((rho - rho_f + edge) / edge) (1 - smoothstep((rho - rho_b) /
                edge)): the slab, from rho_f = rho_blob - front (just in front of the blob) to
                rho_b = rho_blob + depth; L = integral D drho = rho_b - rho_f + edge
  noise points  p = FREQ d (rho_blob + (rho - rho_blob) / stretch) / rho_blob: real 3D noise (no
                layers). At the blob's depth p is the painting's first layer, FREQ d; across the
                slab p moves FREQ L / (stretch rho_blob) lattice cells along u (2.5 at stretch
                1): stretch > 1 lengthens the features along the line of sight, so the eye sees
                fewer of them stacked and the picture stays as crisp as the painting
  body gas      g_b = m (FILL lumps + max(fbm(q) - GAS_CUT, 0)^GAS_POW (0.3 + 2 ridge^3))
                with q, lumps, ridge as the painting (warp 3 octaves etc.)
  wake          a tube at the blob's depth along the painted wake (it ends on the blob):
                g_w = TRAIL_GAIN tr(d) max(fbm(STREAK_ALONG sarc, delta / w STREAK_PERP,
                0.37 z) - 0.25, 0)^1.5, z = (rho - rho_blob) / s_w, depth profile
                G_w = exp(-z^2 / 2), s_w = trail_width rho_blob
  knot          a glowing pocket round the blob's start (it stays when the blob leaves):
                e = KNOT_SCALE knot exp(-|X - blob|^2 / 2 s_k^2) lumps (0.4 + 1.2 ridge^2),
                s_k = knot_width rho_blob (the painted knot's angular width at the blob)
  dust, teal    as the painting (cfg.dust m max(fbm(1.3 q + 51) - DUST_CUT, 0); w)

Per unit length (so that integrating across the slab from the eye gives the painting's average
over its layers, sum_k g_k / N_STEPS):

  g_l = g_b D / L + g_w G_w / (s_w sqrt(2 pi)),   e_l = e / (s_k sqrt(2 pi)),
  k_l = kd D / L
  emission  j = g_l col + e_l kcol          (col, kcol: the painting's colours)
  absorption alpha = (k_l + 0.25 g_l) OPACITY

Baked once into an axis-aligned box (rgba: j and alpha, each times SCALE = L, so stored values
are in the painting's units), sampled trilinearly between voxel centres (0 outside the box). The
renderer integrates it along every ray as its own glow (gas_march.wgsl, #if NEB), separate from
the gas light, and finishes each pixel the way the painting was finished (backdrop.baked_faces):
divided by the 99.5th-percentile luminance of the eye's view (by solid angle), then
backdrop.clear_look and its renormalization, times the sky level of the painted backdrop
(starfield.build_cube_map). Its absorption dims everything behind it (gas, stars, sky).

Labelled cheats (DECISIONS 2026-11-30): the nebula is painted, not simulated (static, no
gravity); from the eye it looks like the painting, elsewhere it is a 3D slab built from the same
recipe; the clarity grade is applied per pixel to the nebula's light after the gas in front has
dimmed it (exact where nothing is in front).

Two copies of the field: ``field_reference`` (plain NumPy, the readable original) and
``_field_fast`` (Numba); tests/render/test_nebula_volume.py checks they agree.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numba import njit, prange

from nebula.render import nebula_drag
from nebula.render.backdrop import (
    BODY_FREQ,
    BODY_HI,
    BODY_LO,
    DUST_CUT,
    FILL,
    FREQ,
    GAS_CUT,
    GAS_POW,
    KNOT_SCALE,
    LUMA,
    OPACITY,
    STREAK_ALONG,
    STREAK_PERP,
    TRAIL_GAIN,
    WARP,
    BackdropConfig,
    _fbm,
    _fbm_ref,
    _frame,
    _knot_dir,
    _smooth,
    _smooth_ref,
    _trail,
    _value,
    _value_ref,
    clear_look,
    line_colours,
)

SQRT_2PI = math.sqrt(2.0 * math.pi)
ARM_K = 48  # segments of the arm's axis (a quadratic Bezier, as a polyline)
ARM_FADE_IN = 0.25  # the arm fades in over this first part of its length (it leaves the body)
ARM_COLUMN = 1.6  # a tube's mean chord / its radius (light per length = column / this)
ARM_FILL = 0.015  # the arm's own fill under the filaments (x lumps): it stays one connected arm
EDGE_AMP = 0.8  # the arm's ragged edge: radius x (1 - EDGE_AMP / 2 + EDGE_AMP noise)
EDGE_F = 1.5  # its noise frequency (x the warped noise point q: features ~1,300 units)
WOB_F = 2.2  # the wobble field's frequency (x the noise point p: features ~900 units)
CUT_SIGMA = 4.0  # Gaussians (wake depth, knot) are taken as 0 beyond this many sigma


def _fbmg_ref(x, y, z, octaves, seed, gain):
    """backdrop._fbm_ref with octave amplitudes gain^o (0.5: identical)."""
    s, amp, tot, f = 0.0, 1.0, 0.0, 1.0
    for o in range(octaves):
        s = s + amp * _value_ref(x * f + o * 17.1, y * f + o * 17.1, z * f + o * 17.1, seed + o)
        tot += amp
        amp *= gain
        f *= 2.03
    return s / tot


@njit(cache=True)
def _fbmg(x, y, z, octaves, seed, gain):
    s, amp, tot, f = 0.0, 1.0, 0.0, 1.0
    for o in range(octaves):
        s += amp * _value(x * f + o * 17.1, y * f + o * 17.1, z * f + o * 17.1, seed + o)
        tot += amp
        amp *= gain
        f *= 2.03
    return s / tot


@dataclass(frozen=True)
class VolumeConfig:
    eye: tuple[float, float, float]  # where the painting is seen from (opening camera, t = 0)
    blob: tuple[float, float, float] = (5000.0, 0.0, 0.0)  # the cloud's start
    front: float = 300.0  # the slab starts this far in front of the blob (toward the eye)
    depth: float = 4000.0  # and ends this far behind it
    edge: float = 600.0  # soft edge of the slab (each side)
    voxel: float = 24.0  # voxel width across the line of sight (units, at the blob's distance)
    voxel_depth: float = 60.0  # voxel length along it (depth is averaged by the view anyway)
    clarity: float = 1.3  # backdrop.clear_look strength for the nebula's light (painting 1.0)
    knot_sigma: float = 0.0  # knot's 3D width (0: the painted knot's angular width at the blob)
    stretch: float = 1.5  # noise features this many times longer along the eye's line of sight
    gain: float = 0.71  # octave persistence of the fine detail (base, ridge; painting 0.5)
    # the arm (Hiten 2026-11-30: the ball comes from the tip of a nebula arm reaching out): a
    # curved tube of the nebula's material from inside the body to the blob (module notes)
    arm: int = 0  # 0 = no arm (1: the arm replaces the painted wake)
    arm_root: tuple[float, float, float] = (34.0, -12.0, 1000.0)  # az, elev (deg, from the eye,
    # world frame) and distance behind the blob of the arm's root
    arm_bend: tuple[float, float, float] = (0.0, 0.0, 0.0)  # control point offset (world)
    arm_r_root: float = 600.0  # tube radius at the root
    arm_r_tip: float = 110.0  # and at the tip (the blob's r90 is ~60)
    arm_gain: float = 1.0  # its brightness seen across it / the body's seen through the slab
    arm_carve: float = 8.0  # deg: the body is cut away within this angle of the blob (eye's view)
    knot_gain: float = 1.0  # the painted knot's glow round the blob x this (0: the arm's tip only)
    arm_wobble: float = 0.0  # the arm's axis wanders by up to this x its local radius (organic)


@dataclass(frozen=True)
class Geometry:
    """Derived numbers shared by the reference, the fast copy and the renderer."""

    eye: np.ndarray
    blob: np.ndarray
    rot: np.ndarray  # R: world -> the nebula's frame
    rho_blob: float
    stretch: float
    gain: float
    rho_f: float
    rho_b: float
    edge: float
    length: float  # L = integral of D
    s_w: float  # wake depth sigma
    s_k: float  # knot sigma
    sig: float  # body sigma (rad)
    aspect: float
    ca: float
    sa: float
    ta: np.ndarray
    tn: np.ndarray
    arc: float
    tw_w: float
    knot: float
    kv: np.ndarray  # knot direction (nebula frame; only for reference checks)
    arm_pts: np.ndarray  # (ARM_K + 1, 3) the arm's axis, root to tip (world); empty: no arm
    arm_s: np.ndarray  # (ARM_K + 1,) position along it, 0 at the root, 1 at the tip
    arm_lo: np.ndarray  # the arm's box (axis +- the root radius)
    arm_hi: np.ndarray
    blob_dir: np.ndarray  # unit vector eye -> blob (world)
    cos_carve: tuple[float, float]  # cos of carve / 2 and carve (the body's cut round the blob)


def geometry(bcfg: BackdropConfig, vcfg: VolumeConfig) -> Geometry:
    eye = np.asarray(vcfg.eye, float)
    blob = np.asarray(vcfg.blob, float)
    rot = _frame(bcfg)
    rho_blob = float(np.linalg.norm(blob - eye))
    ta, tn, arc = _trail(bcfg, rot)
    tw_w = float(np.radians(bcfg.trail_width_deg))
    s_k = vcfg.knot_sigma or float(np.radians(bcfg.knot_width_deg)) * rho_blob
    ang = np.radians(bcfg.angle_deg)
    rho_f = rho_blob - vcfg.front
    rho_b = rho_blob + vcfg.depth
    blob_dir = (blob - eye) / rho_blob
    if vcfg.arm:
        az, el, behind = (float(v) for v in vcfg.arm_root)
        a, e = np.radians(az), np.radians(el)
        root = eye + (rho_blob + behind) * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a),
                                                     np.sin(e)])  # fmt: skip
        ctrl = 0.5 * (root + blob) + np.asarray(vcfg.arm_bend, float)
        t = np.linspace(0.0, 1.0, ARM_K + 1)[:, None]
        arm_pts = (1 - t) ** 2 * root + 2 * t * (1 - t) * ctrl + t**2 * blob  # quadratic Bezier
        seg = np.linalg.norm(np.diff(arm_pts, axis=0), axis=1)
        arm_s = np.r_[0.0, np.cumsum(seg)] / seg.sum()  # by length along the axis
        arm_lo = arm_pts.min(0) - vcfg.arm_r_root * 1.25
        arm_hi = arm_pts.max(0) + vcfg.arm_r_root * 1.25
        cc = (float(np.cos(np.radians(0.5 * vcfg.arm_carve))),
              float(np.cos(np.radians(vcfg.arm_carve))))  # fmt: skip
    else:
        arm_pts, arm_s = np.zeros((0, 3)), np.zeros(0)
        arm_lo, arm_hi = np.zeros(3), np.zeros(3)
        cc = (2.0, 2.0)  # no carve (cos never reaches 2)
    return Geometry(eye=eye, blob=blob, rot=rot, rho_blob=rho_blob,
                    stretch=float(vcfg.stretch), gain=float(vcfg.gain), rho_f=rho_f,
                    rho_b=rho_b,
                    edge=float(vcfg.edge), length=rho_b - rho_f + vcfg.edge, s_w=tw_w * rho_blob,
                    s_k=float(s_k), sig=float(np.radians(bcfg.size_deg)),
                    aspect=float(bcfg.aspect), ca=float(np.cos(ang)), sa=float(np.sin(ang)),
                    ta=ta, tn=tn, arc=float(arc), tw_w=tw_w,
                    knot=float(bcfg.knot) * float(vcfg.knot_gain) if arc > 0.0 else 0.0,
                    kv=_knot_dir(bcfg, rot, ta), arm_pts=arm_pts, arm_s=arm_s, arm_lo=arm_lo,
                    arm_hi=arm_hi, blob_dir=blob_dir, cos_carve=cc)  # fmt: skip


# --------------------------------------------------------------------------- reference (NumPy)


def field_reference(x: np.ndarray, bcfg: BackdropConfig, vcfg: VolumeConfig) -> np.ndarray:
    """(n, 4): emission j (linear RGB) and absorption alpha per unit length, times SCALE = L,
    at world points x (n, 3) (module notes; the readable original of _field_fast)."""
    gm = geometry(bcfg, vcfg)
    pink, teal = line_colours()
    sd = bcfg.seed
    x = np.asarray(x, float)
    wake_arc = 0.0 if vcfg.arm else gm.arc  # the arm replaces the painted wake
    v = x - gm.eye
    rho = np.linalg.norm(v, axis=1)
    vl = v @ gm.rot.T  # the nebula's frame
    dl = vl / np.maximum(rho, 1e-300)[:, None]
    # angular part: backdrop.radiance_reference
    theta = np.arccos(np.clip(dl[:, 2], -1.0, 1.0))
    sint = np.sqrt(dl[:, 0] ** 2 + dl[:, 1] ** 2)
    scale = np.where(sint > 1e-12, theta / np.maximum(sint, 1e-300), 1.0)
    xx, yy = scale * dl[:, 0], scale * dl[:, 1]
    xr, yr = gm.ca * xx + gm.sa * yy, -gm.sa * xx + gm.ca * yy
    body = np.exp(-0.5 * ((xr / gm.sig) ** 2 + (yr / (gm.aspect * gm.sig)) ** 2))
    lump = _fbm_ref(BODY_FREQ * dl[:, 0] + 5.0, BODY_FREQ * dl[:, 1] + 5.0,
                    BODY_FREQ * dl[:, 2] + 5.0, 3, sd + 900)  # fmt: skip
    m = _smooth_ref((body * (0.4 + 1.2 * lump) - BODY_LO) / (BODY_HI - BODY_LO))
    if wake_arc > 0.0:
        delta = np.arcsin(np.clip(dl @ gm.tn, -1.0, 1.0))
        dp = dl - (dl @ gm.tn)[:, None] * gm.tn
        sarc = np.arctan2(np.cross(gm.ta, dp) @ gm.tn, dp @ gm.ta) / wake_arc
        wid = gm.tw_w * (1.0 - 0.5 * np.clip(sarc, 0.0, 1.0))
        tr = (np.exp(-0.5 * (delta / wid) ** 2) * _smooth_ref((sarc + 0.15) / 0.15)
              * (1.0 - _smooth_ref((sarc - 0.55) / 0.45)))  # fmt: skip
    else:
        delta = sarc = tr = np.zeros(len(x))
    core = np.exp(-0.5 * (theta / (0.6 * gm.sig)) ** 2)
    # depth
    dep = (_smooth_ref((rho - gm.rho_f + gm.edge) / gm.edge)
           * (1.0 - _smooth_ref((rho - gm.rho_b) / gm.edge)))  # fmt: skip
    zw = (rho - gm.rho_blob) / gm.s_w
    gw = np.where(np.abs(zw) < CUT_SIGMA, np.exp(-0.5 * zw**2), 0.0)
    rk2 = ((x - gm.blob) ** 2).sum(axis=1) / gm.s_k**2
    gk = np.where(rk2 < CUT_SIGMA**2, np.exp(-0.5 * rk2), 0.0)
    # 3D noise points, the depth about the blob's compressed by ``stretch``
    p = FREQ * dl * ((gm.rho_blob + (rho - gm.rho_blob) / gm.stretch) / gm.rho_blob)[:, None]
    px, py, pz = p[:, 0], p[:, 1], p[:, 2]
    qx = px + WARP * _fbm_ref(px * 0.5 + 11.0, py * 0.5 + 11.0, pz * 0.5 + 11.0, 3, sd + 100)
    qy = py + WARP * _fbm_ref(px * 0.5 + 23.0, py * 0.5 + 23.0, pz * 0.5 + 23.0, 3, sd + 200)
    qz = pz + WARP * _fbm_ref(px * 0.5 + 37.0, py * 0.5 + 37.0, pz * 0.5 + 37.0, 3, sd + 300)
    lumps = 0.3 + 2.0 * _fbm_ref(px / 2 + 91.0, py / 2 + 91.0, pz / 2 + 91.0, 5, sd + 800) ** 2
    base = np.maximum(_fbmg_ref(qx, qy, qz, 6, sd, gm.gain) - GAS_CUT, 0.0)
    ridge = 1.0 - np.abs(2.0 * _fbmg_ref(2 * qx, 2 * qy, 2 * qz, 4, sd + 500, gm.gain) - 1.0)
    mat = FILL * lumps + base**GAS_POW * (0.3 + 2.0 * ridge**3)  # the nebula's material
    # the arm (vcfg.arm): the body cut away round the blob's direction, and a tube of the same
    # material from the root to the blob
    cosb = (v @ gm.blob_dir) / np.maximum(rho, 1e-300)
    z = np.clip((gm.cos_carve[0] - cosb) / max(gm.cos_carve[0] - gm.cos_carve[1], 1e-12), 0, 1)
    m = m * np.where(cosb > gm.cos_carve[1], z * z * (3.0 - 2.0 * z), 1.0)
    tube = np.zeros(len(x))
    radius = np.ones(len(x))
    if len(gm.arm_pts):
        d_best = np.full(len(x), np.inf)
        s_best = np.zeros(len(x))
        for k in range(ARM_K):
            a, b = gm.arm_pts[k], gm.arm_pts[k + 1]
            ab = b - a
            t = np.clip(((x - a) @ ab) / (ab @ ab), 0.0, 1.0)
            d = np.linalg.norm(x - (a + t[:, None] * ab), axis=1)
            better = d < d_best
            d_best = np.where(better, d, d_best)
            s_best = np.where(better, gm.arm_s[k] + t * (gm.arm_s[k + 1] - gm.arm_s[k]), s_best)
        radius = vcfg.arm_r_root + (vcfg.arm_r_tip - vcfg.arm_r_root) * s_best**0.7
        if vcfg.arm_wobble > 0.0:  # the point moved by a smooth field: the arm wanders
            amp = 2.0 * vcfg.arm_wobble * radius
            wx, wy, wz = px * WOB_F, py * WOB_F, pz * WOB_F
            xw = x + amp[:, None] * np.stack([
                _fbm_ref(wx + 131.0, wy + 131.0, wz + 131.0, 2, sd + 107) - 0.5,
                _fbm_ref(wx + 151.0, wy + 151.0, wz + 151.0, 2, sd + 108) - 0.5,
                _fbm_ref(wx + 171.0, wy + 171.0, wz + 171.0, 2, sd + 109) - 0.5,
            ], axis=1)  # fmt: skip
            d_best = np.full(len(x), np.inf)
            for k in range(ARM_K):
                a, b = gm.arm_pts[k], gm.arm_pts[k + 1]
                ab = b - a
                t = np.clip(((xw - a) @ ab) / (ab @ ab), 0.0, 1.0)
                d_best = np.minimum(d_best, np.linalg.norm(xw - (a + t[:, None] * ab), axis=1))
        edge_n = _fbm_ref(qx * EDGE_F + 5.0, qy * EDGE_F + 5.0, qz * EDGE_F + 5.0, 4, sd + 104)
        tube = (_smooth_ref((radius * (1.0 - EDGE_AMP / 2 + EDGE_AMP * edge_n) - d_best)
                            / (0.35 * radius))
                * _smooth_ref(s_best / ARM_FADE_IN) * vcfg.arm_gain)  # fmt: skip
    g_b = m * mat
    g_l = g_b * dep / gm.length + tube * (mat + ARM_FILL * lumps) / (ARM_COLUMN * radius)
    if wake_arc > 0.0:
        st = _fbm_ref(STREAK_ALONG * sarc, delta / gm.tw_w * STREAK_PERP, 0.37 * zw, 4, sd + 1000)
        g_l = g_l + TRAIL_GAIN * tr * np.maximum(st - 0.25, 0.0) ** 1.5 * gw / (gm.s_w * SQRT_2PI)
    e_l = KNOT_SCALE * gm.knot * gk * lumps * (0.4 + 1.2 * ridge**2) / (gm.s_k * SQRT_2PI)
    dk = _fbm_ref(1.3 * qx + 51.0, 1.3 * qy + 51.0, 1.3 * qz + 51.0, 5, sd + 600)
    k_l = (
        bcfg.dust
        * np.maximum(dk - DUST_CUT, 0.0)
        * (m * dep / gm.length + tube / (ARM_COLUMN * radius))
    )
    tw = _fbm_ref(0.4 * qx + 71.0, 0.4 * qy + 71.0, 0.4 * qz + 71.0, 2, sd + 700)
    w = np.clip((tw - 0.5) / 0.15 + bcfg.teal, 0.0, 1.0)
    w = w * w * (3.0 - 2.0 * w) * core
    col = (1.0 - w)[:, None] * pink + w[:, None] * teal
    col = 1.0 + bcfg.saturation * (col - 1.0)
    kcol = col + bcfg.knot_white * (1.0 - col)
    out = np.empty((len(x), 4))
    out[:, :3] = g_l[:, None] * col + e_l[:, None] * kcol
    out[:, 3] = (k_l + 0.25 * g_l) * OPACITY
    return out * gm.length


# --------------------------------------------------------------------------- fast (Numba)
# Mirrors field_reference line for line (rule 2; tests/render/test_nebula_volume.py).


@njit(cache=True, parallel=True)
def _field_fast(x, eye, blob, rot, rho_blob, stretch, gain, rho_f, rho_b, edge, length, s_w,
                s_k, sig, aspect, ca, sa, ta, tn, arc, tw_w, knot, dust, teal_bias, sat,
                knot_white, sd, pink, teal, arm_pts, arm_s, arm_lo, arm_hi, r_root, r_tip,
                arm_gain, blob_dir, cc0, cc1, wobble):  # fmt: skip
    n = x.shape[0]
    out = np.zeros((n, 4))
    for i in prange(n):
        v0, v1, v2 = x[i, 0] - eye[0], x[i, 1] - eye[1], x[i, 2] - eye[2]
        rho = math.sqrt(v0 * v0 + v1 * v1 + v2 * v2)
        dep = _smooth((rho - rho_f + edge) / edge) * (1.0 - _smooth((rho - rho_b) / edge))
        zw = (rho - rho_blob) / s_w
        gw = math.exp(-0.5 * zw * zw) if abs(zw) < CUT_SIGMA else 0.0
        b0, b1, b2 = x[i, 0] - blob[0], x[i, 1] - blob[1], x[i, 2] - blob[2]
        rk2 = (b0 * b0 + b1 * b1 + b2 * b2) / (s_k * s_k)
        gk = math.exp(-0.5 * rk2) if rk2 < CUT_SIGMA * CUT_SIGMA else 0.0
        in_arm = (
            arm_pts.shape[0] > 0
            and arm_lo[0] <= x[i, 0] <= arm_hi[0]
            and arm_lo[1] <= x[i, 1] <= arm_hi[1]
            and arm_lo[2] <= x[i, 2] <= arm_hi[2]
        )
        if dep == 0.0 and gw == 0.0 and gk == 0.0 and not in_arm:
            continue  # nothing here (the reference computes exact zeros)
        vl0 = rot[0, 0] * v0 + rot[0, 1] * v1 + rot[0, 2] * v2
        vl1 = rot[1, 0] * v0 + rot[1, 1] * v1 + rot[1, 2] * v2
        vl2 = rot[2, 0] * v0 + rot[2, 1] * v1 + rot[2, 2] * v2
        inv = 1.0 / max(rho, 1e-300)
        d0, d1, d2 = vl0 * inv, vl1 * inv, vl2 * inv
        theta = math.acos(min(max(d2, -1.0), 1.0))
        sint = math.sqrt(d0 * d0 + d1 * d1)
        scale = theta / sint if sint > 1e-12 else 1.0
        xx, yy = scale * d0, scale * d1
        xr, yr = ca * xx + sa * yy, -sa * xx + ca * yy
        body = math.exp(-0.5 * ((xr / sig) ** 2 + (yr / (aspect * sig)) ** 2))
        delta = 0.0
        sarc = 0.0
        tr = 0.0
        if arc > 0.0:
            dn = d0 * tn[0] + d1 * tn[1] + d2 * tn[2]
            delta = math.asin(min(max(dn, -1.0), 1.0))
            e0, e1, e2 = d0 - dn * tn[0], d1 - dn * tn[1], d2 - dn * tn[2]
            cx = ta[1] * e2 - ta[2] * e1
            cy = ta[2] * e0 - ta[0] * e2
            cz = ta[0] * e1 - ta[1] * e0
            sarc = math.atan2(cx * tn[0] + cy * tn[1] + cz * tn[2],
                              e0 * ta[0] + e1 * ta[1] + e2 * ta[2]) / arc  # fmt: skip
            wid = tw_w * (1.0 - 0.5 * min(max(sarc, 0.0), 1.0))
            tr = (math.exp(-0.5 * (delta / wid) ** 2) * _smooth((sarc + 0.15) / 0.15)
                  * (1.0 - _smooth((sarc - 0.55) / 0.45)))  # fmt: skip
        lump = _fbm(BODY_FREQ * d0 + 5.0, BODY_FREQ * d1 + 5.0, BODY_FREQ * d2 + 5.0, 3, sd + 900)
        m = _smooth((body * (0.4 + 1.2 * lump) - BODY_LO) / (BODY_HI - BODY_LO))
        core = math.exp(-0.5 * (theta / (0.6 * sig)) ** 2)
        rs = FREQ * (rho_blob + (rho - rho_blob) / stretch) / rho_blob
        px, py, pz = rs * d0, rs * d1, rs * d2
        qx = px + WARP * _fbm(px * 0.5 + 11.0, py * 0.5 + 11.0, pz * 0.5 + 11.0, 3, sd + 100)
        qy = py + WARP * _fbm(px * 0.5 + 23.0, py * 0.5 + 23.0, pz * 0.5 + 23.0, 3, sd + 200)
        qz = pz + WARP * _fbm(px * 0.5 + 37.0, py * 0.5 + 37.0, pz * 0.5 + 37.0, 3, sd + 300)
        lumps = 0.3 + 2.0 * _fbm(px / 2 + 91.0, py / 2 + 91.0, pz / 2 + 91.0, 5, sd + 800) ** 2
        base = max(_fbmg(qx, qy, qz, 6, sd, gain) - GAS_CUT, 0.0)
        ridge = 1.0 - abs(2.0 * _fbmg(2 * qx, 2 * qy, 2 * qz, 4, sd + 500, gain) - 1.0)
        mat = FILL * lumps + base**GAS_POW * (0.3 + 2.0 * ridge**3)
        cosb = (v0 * blob_dir[0] + v1 * blob_dir[1] + v2 * blob_dir[2]) / max(rho, 1e-300)
        if cosb > cc1:
            zc = min(max((cc0 - cosb) / max(cc0 - cc1, 1e-12), 0.0), 1.0)
            m *= zc * zc * (3.0 - 2.0 * zc)
        tube = 0.0
        radius = 1.0
        if arm_pts.shape[0] > 0:
            d_best = math.inf
            s_best = 0.0
            for k in range(arm_pts.shape[0] - 1):
                a0, a1, a2 = arm_pts[k, 0], arm_pts[k, 1], arm_pts[k, 2]
                e0 = arm_pts[k + 1, 0] - a0
                e1 = arm_pts[k + 1, 1] - a1
                e2 = arm_pts[k + 1, 2] - a2
                ee = e0 * e0 + e1 * e1 + e2 * e2
                t = ((x[i, 0] - a0) * e0 + (x[i, 1] - a1) * e1 + (x[i, 2] - a2) * e2) / ee
                t = min(max(t, 0.0), 1.0)
                f0 = x[i, 0] - (a0 + t * e0)
                f1 = x[i, 1] - (a1 + t * e1)
                f2 = x[i, 2] - (a2 + t * e2)
                d = math.sqrt(f0 * f0 + f1 * f1 + f2 * f2)
                if d < d_best:
                    d_best = d
                    s_best = arm_s[k] + t * (arm_s[k + 1] - arm_s[k])
            radius = r_root + (r_tip - r_root) * s_best**0.7
            if wobble > 0.0:
                amp = 2.0 * wobble * radius
                w0 = x[i, 0] + amp * (
                    _fbm(px * WOB_F + 131.0, py * WOB_F + 131.0, pz * WOB_F + 131.0, 2, sd + 107)
                    - 0.5
                )
                w1 = x[i, 1] + amp * (
                    _fbm(px * WOB_F + 151.0, py * WOB_F + 151.0, pz * WOB_F + 151.0, 2, sd + 108)
                    - 0.5
                )
                w2 = x[i, 2] + amp * (_fbm(px * WOB_F + 171.0, py * WOB_F + 171.0,
                                           pz * WOB_F + 171.0, 2, sd + 109) - 0.5)  # fmt: skip
                d_best = math.inf
                for k in range(arm_pts.shape[0] - 1):
                    a0, a1, a2 = arm_pts[k, 0], arm_pts[k, 1], arm_pts[k, 2]
                    e0 = arm_pts[k + 1, 0] - a0
                    e1 = arm_pts[k + 1, 1] - a1
                    e2 = arm_pts[k + 1, 2] - a2
                    t = ((w0 - a0) * e0 + (w1 - a1) * e1 + (w2 - a2) * e2) / (
                        e0 * e0 + e1 * e1 + e2 * e2
                    )
                    t = min(max(t, 0.0), 1.0)
                    f0, f1, f2 = w0 - (a0 + t * e0), w1 - (a1 + t * e1), w2 - (a2 + t * e2)
                    d_best = min(d_best, math.sqrt(f0 * f0 + f1 * f1 + f2 * f2))
            edge_n = _fbm(qx * EDGE_F + 5.0, qy * EDGE_F + 5.0, qz * EDGE_F + 5.0, 4, sd + 104)
            tube = (_smooth((radius * (1.0 - EDGE_AMP / 2 + EDGE_AMP * edge_n) - d_best)
                            / (0.35 * radius))
                    * _smooth(s_best / ARM_FADE_IN) * arm_gain)  # fmt: skip
        g_b = m * mat
        g_l = g_b * dep / length + tube * (mat + ARM_FILL * lumps) / (ARM_COLUMN * radius)
        if arc > 0.0:
            st = _fbm(STREAK_ALONG * sarc, delta / tw_w * STREAK_PERP, 0.37 * zw, 4, sd + 1000)
            g_l += TRAIL_GAIN * tr * max(st - 0.25, 0.0) ** 1.5 * gw / (s_w * SQRT_2PI)
        e_l = KNOT_SCALE * knot * gk * lumps * (0.4 + 1.2 * ridge**2) / (s_k * SQRT_2PI)
        dk = _fbm(1.3 * qx + 51.0, 1.3 * qy + 51.0, 1.3 * qz + 51.0, 5, sd + 600)
        k_l = dust * max(dk - DUST_CUT, 0.0) * (m * dep / length + tube / (ARM_COLUMN * radius))
        tw = _fbm(0.4 * qx + 71.0, 0.4 * qy + 71.0, 0.4 * qz + 71.0, 2, sd + 700)
        w = min(max((tw - 0.5) / 0.15 + teal_bias, 0.0), 1.0)
        w = w * w * (3.0 - 2.0 * w) * core
        for ch in range(3):
            col = (1.0 - w) * pink[ch] + w * teal[ch]
            col = 1.0 + sat * (col - 1.0)
            kcol = col + knot_white * (1.0 - col)
            out[i, ch] = (g_l * col + e_l * kcol) * length
        out[i, 3] = (k_l + 0.25 * g_l) * OPACITY * length
    return out


def field_fast(x: np.ndarray, bcfg: BackdropConfig, vcfg: VolumeConfig) -> np.ndarray:
    """field_reference, fast (Numba; points in parallel)."""
    gm = geometry(bcfg, vcfg)
    pink, teal = line_colours()
    return _field_fast(np.ascontiguousarray(x, dtype=float), gm.eye, gm.blob, gm.rot,
                       gm.rho_blob, gm.stretch, gm.gain, gm.rho_f, gm.rho_b, gm.edge,
                       gm.length, gm.s_w, gm.s_k, gm.sig, gm.aspect, gm.ca, gm.sa, gm.ta,
                       gm.tn, 0.0 if vcfg.arm else gm.arc, gm.tw_w, gm.knot,
                       float(bcfg.dust), float(bcfg.teal), float(bcfg.saturation),
                       float(bcfg.knot_white), int(bcfg.seed), pink, teal, gm.arm_pts,
                       gm.arm_s, gm.arm_lo, gm.arm_hi, float(vcfg.arm_r_root),
                       float(vcfg.arm_r_tip), float(vcfg.arm_gain), gm.blob_dir,
                       gm.cos_carve[0], gm.cos_carve[1], float(vcfg.arm_wobble))  # fmt: skip


# --------------------------------------------------------------------------- the baked volume
# Stored in eye-centred coordinates that fit the slab: (X, Y, rho), X, Y the azimuthal
# equidistant angles about the nebula's centre direction (the painting's own body coordinates),
# rho the distance from the eye:
#   vl = R (p - eye), s = |vl.xy|, theta = atan2(s, vl.z), (X, Y) = theta vl.xy / s (0 at s = 0)
# Voxel (i, j, k) holds the field at its centre lo + (i, j, k + 0.5) d; texel (i, j, k) of the
# GPU texture (data[k, j, i]). Sampling: 0 outside the box's faces, else trilinear between voxel
# centres with indices clamped to the box (as gpu textures with clamp-to-edge).
# A macro grid (MACRO^3 voxels per cell, the texture's mip level MACRO_MIP) marks cells with
# anything in them or in any of their 26 neighbours: elsewhere the march may step MACRO / 2
# voxels at once without skipping light (the step never crosses a whole macro cell).

MACRO = 8
MACRO_MIP = 3  # 2^3 = MACRO
PAD = MACRO  # empty voxels round the significant region (one macro cell)
BOUND_FRACTION = 1e-3  # the box holds every point above this fraction of the peak j or alpha
OCCUPIED_FRACTION = 1e-5  # a macro cell is occupied above this fraction of the peak
NEB_STEP = 0.5  # march step inside occupied cells: this fraction of the smallest voxel side
# inside the drag map's box (render/nebula_drag.py) the nebula is moved and stretched: no macro
# skips there, and steps of NEB_STEP / DRAG_STEP_DIV voxels (stretching by the flow thins the
# tail across it by up to ~4x)
DRAG_STEP_DIV = 4.0
TAIL_MAX_STEPS = 4096  # backstop for the march beyond the gas grid
CACHE = Path(__file__).resolve().parents[3] / "outputs/cache/nebula_volume"


@dataclass(frozen=True)
class Volume:
    data: np.ndarray  # (nr, ny, nx, 4) float16: j (RGB) and alpha, times scale
    macro: np.ndarray  # (nr, ny, nx) / MACRO float16: 1 occupied (dilated), 0 empty
    eye: np.ndarray  # (3,) in the frame of the render (world, or the hole's frame)
    rot: np.ndarray  # (3, 3): render frame -> the nebula's frame
    lo: np.ndarray  # (X0, Y0, rho0): the box's lower faces
    d: np.ndarray  # (dX, dY, drho)
    scale: float  # stored values / scale = per unit length

    @property
    def dims(self) -> tuple[int, int, int]:
        """(nx, ny, nr)."""
        return self.data.shape[2], self.data.shape[1], self.data.shape[0]

    def turned(self, r_frame: np.ndarray) -> Volume:
        """The same volume seen in a frame where points are r_frame @ p (render/spin_frame.py:
        world -> the hole's frame)."""
        r_frame = np.asarray(r_frame, float)
        return Volume(self.data, self.macro, r_frame @ self.eye, self.rot @ r_frame.T, self.lo,
                      self.d, self.scale)  # fmt: skip


def _angles_to_dirs(xa: np.ndarray, ya: np.ndarray) -> np.ndarray:
    """Unit vectors in the nebula's frame at azimuthal-equidistant angles (X, Y)."""
    th = np.hypot(xa, ya)
    sn = np.where(th > 1e-12, np.sin(th) / np.maximum(th, 1e-300), 1.0)
    return np.stack([xa * sn, ya * sn, np.cos(th)], axis=-1)


def _world(gm: Geometry, xa, ya, rho) -> np.ndarray:
    return gm.eye + (_angles_to_dirs(xa, ya) @ gm.rot) * np.asarray(rho)[..., None]


def _cache_key(bcfg: BackdropConfig, vcfg: VolumeConfig) -> str:
    blob = repr((sorted(asdict(bcfg).items()), sorted(asdict(vcfg).items()))).encode()
    return hashlib.sha256(blob + Path(__file__).read_bytes()).hexdigest()[:16]


def bake(bcfg: BackdropConfig, vcfg: VolumeConfig) -> Volume:
    """The volume of these settings (cached on disk, keyed by both configs and this file)."""
    gm = geometry(bcfg, vcfg)
    return bake_field(lambda x: field_fast(x, bcfg, vcfg), gm.eye, gm.rot, _bounds_rho(gm),
                      vcfg.voxel / gm.rho_blob, vcfg.voxel_depth, gm.length,
                      _cache_key(bcfg, vcfg))  # fmt: skip


def _bounds_rho(gm: Geometry) -> tuple[float, float]:
    """The painted model's depth range to search for its extent (the slab, the wake, the knot)."""
    r_lo = max(gm.rho_f - gm.edge, gm.rho_blob) - CUT_SIGMA * max(gm.s_w, gm.s_k)
    return max(r_lo, 1.0), gm.rho_b + gm.edge + CUT_SIGMA * gm.s_k


def bounds_of(field, eye, rot, rho_range, n_ang: int = 160, n_rho: int = 120):
    """(lo, hi) of (X, Y, rho) holding everything above BOUND_FRACTION of the peak j or alpha
    of ``field`` (world points (n, 3) -> (n, 4)): a coarse search over a hemisphere (1.4 x)
    about the frame's +z and the depth range, plus one search cell of margin."""
    xs = np.linspace(-np.pi / 2 * 1.4, np.pi / 2 * 1.4, n_ang)
    rs = np.linspace(rho_range[0], rho_range[1], n_rho)
    xa, ya, rr = np.meshgrid(xs, xs, rs, indexing="ij")
    pts = np.asarray(eye) + (_angles_to_dirs(xa, ya) @ np.asarray(rot)) * rr[..., None]
    f = field(pts.reshape(-1, 3))
    lum = f[:, :3] @ LUMA
    sel = (lum > BOUND_FRACTION * lum.max()) | (f[:, 3] > BOUND_FRACTION * f[:, 3].max())
    step = np.array([xs[1] - xs[0], xs[1] - xs[0], rs[1] - rs[0]])
    got = np.stack([xa.ravel()[sel], ya.ravel()[sel], rr.ravel()[sel]], axis=1)
    return got.min(0) - step, got.max(0) + step


def bake_field(field, eye, rot, rho_range, voxel_angle: float, voxel_depth: float, scale: float,
               key: str) -> Volume:  # fmt: skip
    """Bake ``field`` (world points (n, 3) -> (n, 4): j RGB and alpha per unit length, times
    ``scale``) into an eye-centred Volume (module notes), cached under ``key`` (callers include
    their settings and source in it)."""
    eye, rot = np.asarray(eye, float), np.asarray(rot, float)
    path = CACHE / f"{key}.npz"
    if path.exists():
        z = np.load(path)
        return Volume(z["data"], z["macro"], eye, rot, z["lo"], z["d"], float(scale))
    lo, hi = bounds_of(field, eye, rot, rho_range)
    d = np.array([voxel_angle, voxel_angle, voxel_depth])
    n = np.ceil((hi - lo) / d).astype(int) + 2 * PAD
    n = (n + MACRO - 1) // MACRO * MACRO  # whole macro cells
    lo = lo - PAD * d
    nx, ny, nr = (int(v) for v in n)
    data = np.zeros((nr, ny, nx, 4), np.float16)
    xa, ya = np.meshgrid(
        lo[0] + (np.arange(nx) + 0.5) * d[0], lo[1] + (np.arange(ny) + 0.5) * d[1]
    )  # fmt: skip  (ny, nx)
    dirs = _angles_to_dirs(xa, ya) @ rot
    for k in range(nr):  # one rho shell at a time (memory)
        rho = lo[2] + (k + 0.5) * d[2]
        data[k] = field((eye + dirs * rho).reshape(-1, 3)).reshape(ny, nx, 4)
    if not np.all(np.isfinite(data)):
        raise ValueError("nebula volume overflows float16")
    macro = occupancy(data.astype(np.float32))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, data=data, macro=macro, lo=lo, d=d)
    return Volume(data, macro, eye, rot, lo, d, float(scale))


def occupancy(data: np.ndarray) -> np.ndarray:
    """Macro grid (nr, ny, nx) / MACRO: 1 where the cell or any neighbour holds anything above
    OCCUPIED_FRACTION of the peak luminance or alpha, else 0 (float16)."""
    from scipy.ndimage import maximum_filter

    lum = data[..., :3] @ LUMA.astype(np.float32)
    a = data[..., 3]
    full = (lum > OCCUPIED_FRACTION * lum.max()) | (a > OCCUPIED_FRACTION * a.max())
    nr, ny, nx = full.shape
    m = MACRO
    cells = full.reshape(nr // m, m, ny // m, m, nx // m, m).any(axis=(1, 3, 5))
    return maximum_filter(cells.astype(np.uint8), size=3, mode="constant").astype(np.float16)


# --------------------------------------------------------------------------- sampling (reference)
# The readable float64 originals of the shader's nebula functions (gas_march.wgsl, #if NEB).


def coords(vol: Volume, p) -> tuple[float, float, float, float]:
    """(u, v, w, rho): p's position in voxel units from the box's lower faces, and its
    distance from the eye."""
    v = np.asarray(p, float) - vol.eye
    vl = vol.rot @ v
    s = math.hypot(vl[0], vl[1])
    th = math.atan2(s, vl[2])
    xa, ya = (th * vl[0] / s, th * vl[1] / s) if s > 0.0 else (0.0, 0.0)
    rho = math.sqrt(float(v @ v))
    return ((xa - vol.lo[0]) / vol.d[0], (ya - vol.lo[1]) / vol.d[1],
            (rho - vol.lo[2]) / vol.d[2], rho)  # fmt: skip


def _inside(vol: Volume, u, v, w) -> bool:
    nx, ny, nr = vol.dims
    return 0.0 <= u <= nx and 0.0 <= v <= ny and 0.0 <= w <= nr


def sample(vol: Volume, p) -> np.ndarray:
    """(j_R, j_G, j_B, alpha) per unit length at p (trilinear; 0 outside the box)."""
    u, v, w, _ = coords(vol, p)
    if not _inside(vol, u, v, w):
        return np.zeros(4)
    nx, ny, nr = vol.dims
    out = np.zeros(4)
    idx, wts = [], []
    for f, n in ((u, nx), (v, ny), (w, nr)):
        g = f - 0.5
        i0 = math.floor(g)
        t = g - i0
        idx.append((min(max(i0, 0), n - 1), min(max(i0 + 1, 0), n - 1)))
        wts.append((1.0 - t, t))
    for a in range(2):
        for b in range(2):
            for c in range(2):
                wt = wts[0][a] * wts[1][b] * wts[2][c]
                out += wt * vol.data[idx[2][c], idx[1][b], idx[0][a]].astype(float)
    return out / vol.scale


def step_limit(vol: Volume, p, drag=None) -> float:
    """Longest march step from p that cannot skip the nebula's light: NEB_STEP voxels inside
    an occupied macro cell; half a macro cell in an empty one or beside the box (its PAD and
    the dilation keep that safe); and outside the box's depth range, the distance to it less
    half a voxel (a ray never lands on the shell's face, where the rule would flip on the last
    bit of rho and the copies could step differently: tests/render/test_nebula_volume.py).
    With a drag map, never past its box's nearest point (nebula_drag.box_distance; at least
    the in-box step): material moved out of the box would otherwise be stepped over."""
    u, v, w, rho = coords(vol, p)
    nx, ny, nr = vol.dims
    r_lo, r_hi = vol.lo[2], vol.lo[2] + nr * vol.d[2]
    vox = min(vol.d[2], max(rho, r_lo) * min(vol.d[0], vol.d[1]))
    half_macro = 0.5 * MACRO * vox
    fine = NEB_STEP * vox / DRAG_STEP_DIV
    cap = math.inf  # moved material can lie outside the box: no step past the drag map's box
    if drag is not None:
        if nebula_drag.inside(drag, p):
            return fine
        cap = max(nebula_drag.box_distance(drag, p), fine)
    if rho < r_lo or rho > r_hi:  # stop half a voxel short of the shell: never on its face
        return min(max(r_lo - rho - 0.5 * vol.d[2], rho - r_hi - 0.5 * vol.d[2], half_macro), cap)
    if not _inside(vol, u, v, w):
        return min(half_macro, cap)
    m = vol.macro[min(int(w) // MACRO, nr // MACRO - 1), min(int(v) // MACRO, ny // MACRO - 1),
                  min(int(u) // MACRO, nx // MACRO - 1)]  # fmt: skip
    return min(NEB_STEP * vox if m > 0.0 else half_macro, cap)


def one_minus_exp_over_x(x: float) -> float:
    """(1 - e^-x) / x, 1 at x = 0 (the shader's one_minus_exp_over_x)."""
    return -math.expm1(-x) / x if x > 1e-6 else 1.0 - 0.5 * x


def sample_dragged(vol: Volume, p, drag=None) -> np.ndarray:
    """sample at p, with the drag map (render/nebula_drag.py): the nebula sampled where the
    material at p came from, times its fade."""
    if drag is None:
        return sample(vol, p)
    q = nebula_drag.source(drag, p)
    return sample(vol, q) * nebula_drag.keep(drag, p, q)


def nebula_step(vol: Volume, mid, ds: float, neb, transmission: float, drag=None):
    """One step of the nebula's light (ds long, sampled at mid): (neb + T j ds (1 - e^-a) / a,
    T e^-a), a = alpha ds. The light of a thin slab with its own absorption (Rybicki & Lightman
    1979 Eq. 1.30 with S = j / alpha); not physics: the painted nebula's glow. ``drag``: the
    nebula moved by the cloud (sample_dragged)."""
    f = sample_dragged(vol, mid, drag)
    a = f[3] * ds
    if f[3] == 0.0 and not f[:3].any():
        return neb, transmission
    neb = neb + transmission * ds * one_minus_exp_over_x(a) * f[:3]
    return neb, transmission * math.exp(-a)


def tail_range(vol: Volume, x0, e) -> tuple[float, float]:
    """(t_in, t_out) of the ray x0 + t e (t >= 0) inside the sphere rho <= the box's far face
    around the eye; (0, 0) if it never is."""
    r_hi = vol.lo[2] + vol.dims[2] * vol.d[2]
    q = np.asarray(x0, float) - vol.eye
    b = float(q @ e)
    c = float(q @ q) - r_hi * r_hi
    disc = b * b - c
    if disc <= 0.0:
        return 0.0, 0.0
    t_out = -b + math.sqrt(disc)
    t_in = max(-b - math.sqrt(disc), 0.0)
    return (t_in, t_out) if t_out > t_in else (0.0, 0.0)


def march_tail(vol: Volume, x0, e, neb, transmission: float, t_stop: float, drag=None):
    """The nebula beyond the gas grid: a straight march from x0 along the escaped ray's sky
    direction e (bending beyond r_max ~ 8,000 is < 2 / r_max rad), until it leaves the sphere
    of the box's far face, its light is gone (T < t_stop) or TAIL_MAX_STEPS."""
    e = np.asarray(e, float)
    t, t_out = tail_range(vol, x0, e)
    n = 0
    while t < t_out and transmission >= t_stop and n < TAIL_MAX_STEPS:
        p = np.asarray(x0, float) + t * e
        ds = min(step_limit(vol, p, drag), t_out - t)
        neb, transmission = nebula_step(vol, p + 0.5 * ds * e, ds, neb, transmission, drag)
        t += ds
        n += 1
    return neb, transmission, n


# --------------------------------------------------------------------------- pixel finish


@dataclass(frozen=True)
class Finish:
    """How a pixel's nebula light becomes sky radiance (as backdrop.baked_faces finished the
    painting): level clear_look(neb / k1, clarity) / k2."""

    level: float  # the painted backdrop's sky level (starfield.backdrop_level)
    k1: float  # 99.5th-percentile luminance of the eye's view
    k2: float  # the same after clear_look
    clarity: float


def finish_pixel(neb, fin: Finish) -> np.ndarray:
    """Sky radiance (linear RGB, the cube map's flux units) of a pixel's mean nebula light."""
    x = clear_look(np.asarray(neb, float)[None, :] / fin.k1, fin.clarity)[0]
    return fin.level * x / fin.k2


def finish_constants(vol: Volume, level: float, clarity: float, face: int = 96) -> Finish:
    """k1, k2 from the eye's whole view (straight rays from the eye through the volume, cube
    directions weighted by solid angle, as backdrop._normalize)."""
    from nebula.render.starfield import texel_directions, texel_solid_angles

    dirs = np.concatenate([texel_directions(f, face).reshape(-1, 3) for f in range(6)])
    w = np.tile(texel_solid_angles(face).ravel(), 6)
    neb = march_many(vol, vol.eye, dirs)

    def pct(x):
        lum = x @ LUMA
        order = np.argsort(lum)
        cum = np.cumsum(w[order]) / w.sum()
        return max(float(lum[order][np.searchsorted(cum, 0.995)]), 1e-30)

    k1 = pct(neb)
    k2 = pct(clear_look(neb / k1, clarity)) if clarity > 0 else 1.0
    return Finish(float(level), k1, k2, float(clarity))


def march_many(vol: Volume, x0, dirs) -> np.ndarray:
    """Nebula light (n, 3) along straight rays from x0 (Numba copy of march_tail from t = 0
    with T starting at 1; tests/render/test_nebula_volume.py)."""
    return _march_many(np.asarray(x0, float), np.ascontiguousarray(dirs, dtype=float),
                       vol.data.astype(np.float32), vol.macro.astype(np.float32), vol.eye,
                       vol.rot, vol.lo, vol.d, float(vol.scale), 0.0)  # fmt: skip


@njit(cache=True)
def _coords_nb(p0, p1, p2, eye, rot, lo, d):
    v0, v1, v2 = p0 - eye[0], p1 - eye[1], p2 - eye[2]
    l0 = rot[0, 0] * v0 + rot[0, 1] * v1 + rot[0, 2] * v2
    l1 = rot[1, 0] * v0 + rot[1, 1] * v1 + rot[1, 2] * v2
    l2 = rot[2, 0] * v0 + rot[2, 1] * v1 + rot[2, 2] * v2
    s = math.sqrt(l0 * l0 + l1 * l1)
    th = math.atan2(s, l2)
    xa, ya = 0.0, 0.0
    if s > 0.0:
        xa, ya = th * l0 / s, th * l1 / s
    rho = math.sqrt(v0 * v0 + v1 * v1 + v2 * v2)
    return (xa - lo[0]) / d[0], (ya - lo[1]) / d[1], (rho - lo[2]) / d[2], rho


@njit(cache=True)
def _sample_nb(data, u, v, w, scale, out):
    nr, ny, nx = data.shape[0], data.shape[1], data.shape[2]
    for c in range(4):
        out[c] = 0.0
    if not (0.0 <= u <= nx and 0.0 <= v <= ny and 0.0 <= w <= nr):
        return
    gu, gv, gw = u - 0.5, v - 0.5, w - 0.5
    iu, iv, iw = math.floor(gu), math.floor(gv), math.floor(gw)
    tu, tv, tw = gu - iu, gv - iv, gw - iw
    for a in range(2):
        ia = min(max(iu + a, 0), nx - 1)
        wa = tu if a else 1.0 - tu
        for b in range(2):
            ib = min(max(iv + b, 0), ny - 1)
            wb = tv if b else 1.0 - tv
            for cc in range(2):
                ic = min(max(iw + cc, 0), nr - 1)
                wc = tw if cc else 1.0 - tw
                wt = wa * wb * wc
                for ch in range(4):
                    out[ch] += wt * data[ic, ib, ia, ch]
    for c in range(4):
        out[c] /= scale


@njit(cache=True)
def _step_nb(macro, u, v, w, rho, lo, d, nx, ny, nr):
    r_lo, r_hi = lo[2], lo[2] + nr * d[2]
    vox = min(d[2], max(rho, r_lo) * min(d[0], d[1]))
    half_macro = 0.5 * MACRO * vox
    if rho < r_lo or rho > r_hi:
        return max(max(r_lo - rho - 0.5 * d[2], rho - r_hi - 0.5 * d[2]), half_macro)
    if not (0.0 <= u <= nx and 0.0 <= v <= ny and 0.0 <= w <= nr):
        return half_macro
    m = macro[min(int(w) // MACRO, nr // MACRO - 1), min(int(v) // MACRO, ny // MACRO - 1),
              min(int(u) // MACRO, nx // MACRO - 1)]  # fmt: skip
    return NEB_STEP * vox if m > 0.0 else half_macro


@njit(cache=True, parallel=True)
def _march_many(x0, dirs, data, macro, eye, rot, lo, d, scale, t_stop):
    n = dirs.shape[0]
    nr, ny, nx = data.shape[0], data.shape[1], data.shape[2]
    r_hi = lo[2] + nr * d[2]
    out = np.zeros((n, 3))
    for i in prange(n):
        e0, e1, e2 = dirs[i, 0], dirs[i, 1], dirs[i, 2]
        q0, q1, q2 = x0[0] - eye[0], x0[1] - eye[1], x0[2] - eye[2]
        b = q0 * e0 + q1 * e1 + q2 * e2
        c = q0 * q0 + q1 * q1 + q2 * q2 - r_hi * r_hi
        disc = b * b - c
        if disc <= 0.0:
            continue
        t_out = -b + math.sqrt(disc)
        t = max(-b - math.sqrt(disc), 0.0)
        tr = 1.0
        f = np.zeros(4)
        k = 0
        while t < t_out and tr >= t_stop and k < TAIL_MAX_STEPS:
            p0, p1, p2 = x0[0] + t * e0, x0[1] + t * e1, x0[2] + t * e2
            u, v, w, rho = _coords_nb(p0, p1, p2, eye, rot, lo, d)
            ds = min(_step_nb(macro, u, v, w, rho, lo, d, nx, ny, nr), t_out - t)
            h = 0.5 * ds
            u, v, w, rho = _coords_nb(p0 + h * e0, p1 + h * e1, p2 + h * e2, eye, rot, lo, d)
            _sample_nb(data, u, v, w, scale, f)
            if f[3] != 0.0 or f[0] != 0.0 or f[1] != 0.0 or f[2] != 0.0:
                a = f[3] * ds
                fac = -math.expm1(-a) / a if a > 1e-6 else 1.0 - 0.5 * a
                for ch in range(3):
                    out[i, ch] += tr * ds * fac * f[ch]
                tr *= math.exp(-a)
            t += ds
            k += 1
    return out


def colour_at(vol: Volume, fin: Finish, centre, radius: float, n: int = 400) -> np.ndarray:
    """The nebula's own colour round ``centre`` (render frame): the mean emission over n seeded
    points in a ball of ``radius``, finished as on screen (finish_pixel: the clarity grade
    strengthens its colour), as linear sRGB of luminance 1 (the target of gas_frames'
    neb_tint). ``vol``: a Volume or nebula_layers.Layers."""
    rng = np.random.default_rng(20261130)
    pts = rng.normal(size=(n, 3))
    pts *= (radius * rng.random(n) ** (1.0 / 3.0) / np.linalg.norm(pts, axis=1))[:, None]
    from nebula.render import nebula_layers

    samp = nebula_layers.sample if isinstance(vol, nebula_layers.Layers) else sample
    j = np.mean([samp(vol, np.asarray(centre, float) + q)[:3] for q in pts], axis=0)
    rgb = finish_pixel(j, fin)
    y = float(rgb @ LUMA)
    if y <= 0.0:
        raise ValueError("no nebula light round the cloud's start")
    return rgb / y
