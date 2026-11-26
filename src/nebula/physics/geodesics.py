"""Light rays around a non-spinning black hole: float64 reference integrators.

Plan: phases/phase-02-blackhole-render.md "Background" and Step 2.1; values in
reference/expected-values.md §3. Units G = c = M = 1; the horizon is at r = 2, the photon
sphere at r = 3, and rays with impact parameter b < 3 sqrt(3) are captured.

A light ray stays in a plane through the hole. With u = 1/r and the polar angle phi in that
plane (any GR text, e.g. Misner, Thorne & Wheeler 1973, ch. 25; Chandrasekhar 1983, ch. 3):

    d^2u/dphi^2 = 3u^2 - u                          (integrated: no stall at turning points)
    (du/dphi)^2 = 1/b^2 - u^2 (1 - 2u)              (first integral; used for initial slope)

Camera: a static observer at distance D. For a viewing direction at angle psi from the
direction *toward* the hole, measured in the observer's own frame,
    b = D sin(psi) / sqrt(1 - 2/D),   u0 = 1/D,   du/dphi(0) = +-sqrt(1/b^2 - u0^2 (1 - 2 u0))
(+ for psi < 90 deg, looking inward). Ray-plane basis: e1 = x_cam/|x_cam| (outward), e2 =
the part of the viewing direction perpendicular to e1. A ray escapes when u returns to 0 at
phi_inf; the sky direction it sees is cos(phi_inf) e1 + sin(phi_inf) e2. It is captured
when u reaches 1/2 (r = 2).

These SciPy (DOP853) integrators are the slow, exact references for the GPU ray tracer
(render/shaders) and its tests. Not for rendering.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

B_CRIT = 3.0 * np.sqrt(3.0)  # critical impact parameter (photon sphere r = 3)
PHI_MAX = 100.0  # rad; a ray still orbiting after this is reported as captured (NaN)
RTOL, ATOL = 1e-12, 1e-15


def _rhs(_phi, s):
    u, du = s
    return [du, 3.0 * u * u - u]


def _event_escape(_phi, s):
    return s[0]


def _event_capture(_phi, s):
    return s[0] - 0.5


_event_escape.terminal = True
_event_escape.direction = -1.0
_event_capture.terminal = True


def _trace(u0: float, du0: float, dense: bool = False):
    """Integrate a ray from (u0, du0) at phi = 0. Returns (phi_inf or NaN, solution)."""
    sol = solve_ivp(
        _rhs,
        (0.0, PHI_MAX),
        [u0, du0],
        method="DOP853",
        rtol=RTOL,
        atol=ATOL,
        events=[_event_escape, _event_capture],
        dense_output=dense,
    )
    if sol.t_events[0].size:
        return float(sol.t_events[0][0]), sol
    return float("nan"), sol  # captured, or still circling the photon sphere at PHI_MAX


def schw_impact_parameter(D: float, psi: float) -> float:
    """Impact parameter b = D sin(psi) / sqrt(1 - 2/D) of the ray a static observer at D sees
    at angle psi from the hole (aberration-free static frame). Units GM/c^2."""
    return D * np.sin(psi) / np.sqrt(1.0 - 2.0 / D)


def _initial_state(D: float, psi: float) -> tuple[float, float]:
    u0 = 1.0 / D
    b = schw_impact_parameter(D, psi)
    slope2 = 1.0 / (b * b) - u0 * u0 * (1.0 - 2.0 * u0)
    du0 = np.sqrt(max(slope2, 0.0))  # exactly 0 at psi = 90 deg (turning point at the camera)
    return u0, (du0 if psi < 0.5 * np.pi else -du0)


def schw_ray_escape_angle(D: float, psi: float) -> float:
    """phi_inf (rad) at which the ray seen at angle psi (rad, 0..pi) from the hole by a static
    observer at r = D escapes to infinity, or NaN if captured. The ray sees the sky in the
    direction cos(phi_inf) e1 + sin(phi_inf) e2 (module docstring). Exactly radial rays:
    psi = 0 is captured; psi = pi sees e1 (phi_inf = 0)."""
    if D <= 3.0:
        raise ValueError(f"camera must be outside the photon sphere, got D = {D}")
    if psi <= 0.0:
        return float("nan")
    if psi >= np.pi:
        return 0.0
    u0, du0 = _initial_state(D, psi)
    return _trace(u0, du0)[0]


def schw_deflection(b: float) -> float:
    """Total deflection (rad) of a ray from infinity with impact parameter b: phi_inf - pi.
    NaN if captured (b < 3 sqrt(3))."""
    phi_inf, _ = _trace(0.0, 1.0 / b)
    return phi_inf - np.pi


def schw_shadow_angle(D: float) -> float:
    """Angular radius (rad) of the shadow seen by a static observer at D >= 3 (Synge 1966):
    sin(psi_sh) = (3 sqrt(3) / D) sqrt(1 - 2/D)."""
    if D < 3.0:
        raise ValueError(f"formula valid for D >= 3, got D = {D}")
    return float(np.arcsin(B_CRIT / D * np.sqrt(1.0 - 2.0 / D)))


def schw_einstein_ring_angle(D: float, order: int = 0) -> float:
    """Viewing angle psi (rad) of the Einstein ring of a source at infinity exactly behind the
    hole (sky direction -e1): the ray with phi_inf = (2 order + 1) pi. order 0 = primary ring,
    1 = secondary (one extra loop around the hole)."""
    target = (2 * order + 1) * np.pi
    psi_sh = schw_shadow_angle(D)
    return brentq(
        lambda psi: schw_ray_escape_angle(D, psi) - target,
        psi_sh * (1.0 + 1e-9),
        0.5 * np.pi,
        xtol=1e-15,
        rtol=1e-15,
    )


def schw_ray_path(D: float, psi: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """n points along the ray seen at angle psi from a camera at D, uniformly spaced in phi
    from the camera to escape (until r = 10 D) or capture (r = 2). Returns (phi, positions)
    with positions (n, 2) in the ray plane: r (cos phi, sin phi) on the (e1, e2) basis
    (3D position = pos[:, 0] e1 + pos[:, 1] e2). Used for plots and Phase 8 tests."""
    u0, du0 = _initial_state(D, psi)
    phi_inf, sol = _trace(u0, du0, dense=True)
    phi_end = sol.t[-1]
    phi = np.linspace(0.0, phi_end, n)
    u = sol.sol(phi)[0]
    if np.isfinite(phi_inf):  # stop where r = 10 D on the way out, not at infinity
        far = u < 0.1 / D
        far[: int(np.argmax(u))] = False
        if np.any(far):
            phi = np.linspace(0.0, phi[np.argmax(far)], n)
            u = sol.sol(phi)[0]
    r = 1.0 / u
    return phi, np.column_stack([r * np.cos(phi), r * np.sin(phi)])


def schw_static_proper_length(dl, dr, r):
    """Proper length [GM/c^2] measured by static observers along a short straight step.

    The spatial Schwarzschild metric (Schwarzschild coordinates, G = c = M = 1; e.g. Misner,
    Thorne & Wheeler 1973, Eq. 31.1) is ds^2 = dr^2 / (1 - 2/r) + r^2 dOmega^2. Splitting a
    step of coordinate (flat) length dl into its radial part dr and the rest
    (r^2 dOmega^2 = dl^2 - dr^2):

        ds = sqrt(dl^2 + dr^2 (1 / (1 - 2/r) - 1)) = sqrt(dl^2 + dr^2 * 2 / (r - 2))

    dl, dr, r in GM/c^2; r > 2 is the step's midpoint radius. Phase 8 simplification of the
    path length in the transfer equation (phases/phase-08-gas-rendering.md 8.4).
    """
    dl, dr, r = (np.asarray(a, float) for a in (dl, dr, r))
    return np.sqrt(dl * dl + dr * dr * 2.0 / (r - 2.0))


def schw_radial_proper_distance(r1, r2):
    """Exact proper distance between radii r1 < r2 (> 2) along a radial line:
    integral dr / sqrt(1 - 2/r) = F(r2) - F(r1), F(r) = sqrt(r (r - 2)) + 2 ln(sqrt r +
    sqrt(r - 2)), from integrating the spatial metric above (dF/dr = sqrt(r / (r - 2)); checked
    against numerical quadrature). Reference value for tests of schw_static_proper_length."""

    def f(r):
        return np.sqrt(r * (r - 2.0)) + 2.0 * np.log(np.sqrt(r) + np.sqrt(r - 2.0))

    return float(f(r2) - f(r1))


# ---------------------------------------------------------------- images of points (preview)
#
# Where a point at finite distance appears to a static camera at D (Hiten 2026-11-24: a quick
# camera-path preview with the light bending). A ray in the plane of camera, hole and point
# sweeps the polar angle phi from the camera (phi = 0, along e1); a point at radius r_p and
# polar angle Phi (in [0, pi], from e1) is imaged by every ray that reaches u = 1/r_p at
# phi = Phi (bending toward the point's side; the primary image) or at phi = 2 pi - Phi (round
# the other side; the secondary image, on the far side of the shadow). Each ray reaches a given
# u at most twice: on its way in (u rising to periapsis) and on its way out; for a fixed u the
# swept angle is monotone in psi on each branch, so each branch gives at most one image per
# target angle. Rays are tabulated on a psi grid crowded at the shadow edge and the images are
# found by linear interpolation in psi between neighbouring rays: accurate to a fraction of the
# grid step there (a preview tool; the renderer traces every pixel's ray on the GPU).


class SchwImageTable:
    """Rays from a static camera at D: psi (n,), and per ray the polar angle phi (n, m) and
    u = 1/r (n, m) sampled uniformly in phi from the camera to escape (r = 10 D) or capture,
    with i_peri (n,) the index of the largest u (periapsis, or the capture end)."""

    def __init__(self, D: float, psi, phi, u, i_peri):
        self.D, self.psi, self.phi, self.u, self.i_peri = D, psi, phi, u, i_peri


def schw_image_table(D: float, n_psi: int = 600, n_phi: int = 1200) -> SchwImageTable:
    """Tabulate rays (integrated with _trace, the float64 reference) for psi from 0.002 rad to
    pi: a quarter of them inside the shadow (captured; they still image points between the
    camera and the hole), the rest crowded (cubically) toward the shadow edge psi_sh."""
    psi_sh = schw_shadow_angle(D)
    n_in = n_psi // 4
    inside = np.linspace(0.002, psi_sh * (1.0 - 1e-4), n_in)
    x = np.linspace(0.0, 1.0, n_psi - n_in + 1)[1:]
    outside = psi_sh * (1.0 + 1e-6) + (np.pi - 1e-6 - psi_sh) * x**3
    psi = np.concatenate([inside, outside])
    phi = np.zeros((n_psi, n_phi))
    u = np.zeros((n_psi, n_phi))
    i_peri = np.zeros(n_psi, int)
    for j, p in enumerate(psi):
        u0, du0 = _initial_state(D, p)
        _, sol = _trace(u0, du0, dense=True)
        end = sol.t[-1]
        f = np.linspace(0.0, end, n_phi)
        uu = np.clip(sol.sol(f)[0], 0.0, 0.5)
        far = uu < 0.1 / D
        far[: int(np.argmax(uu))] = False
        if np.any(far):  # stop at r = 10 D on the way out
            end = f[int(np.argmax(far))]
            f = np.linspace(0.0, end, n_phi)
            uu = np.clip(sol.sol(f)[0], 0.0, 0.5)
        phi[j], u[j], i_peri[j] = f, uu, int(np.argmax(uu))
    return SchwImageTable(D, psi, phi, u, i_peri)


def _branch_phi(table: SchwImageTable, u_p):
    """(phi_in, phi_out) (n_psi, len(u_p)): the polar angle at which each ray reaches u_p on
    its way in / out; NaN where it does not."""
    n = len(table.psi)
    up = np.asarray(u_p, float)
    a_in = np.full((n, len(up)), np.nan)
    a_out = np.full((n, len(up)), np.nan)
    for j in range(n):
        k = table.i_peri[j]
        uj, fj = table.u[j], table.phi[j]
        if k > 0:
            ui, fi = uj[: k + 1], fj[: k + 1]
            ok = (up >= ui[0]) & (up <= ui[-1])
            a_in[j, ok] = np.interp(up[ok], ui, fi)
        uo, fo = uj[k:][::-1], fj[k:][::-1]
        if len(uo) > 1:
            ok = (up >= uo[0]) & (up <= uo[-1])
            a_out[j, ok] = np.interp(up[ok], uo, fo)
    return a_in, a_out


def schw_point_images(table: SchwImageTable, r_p, big_phi):
    """Images of points at radius r_p (> 2) and polar angle big_phi (rad, 0..pi, from the
    camera's direction e1 seen from the hole): list of (index into the points, psi [rad, from
    the direction toward the hole], side +1 = toward the point's side / -1 = the other side).
    Primary images (target angle big_phi) and secondary (2 pi - big_phi), on both ray branches
    (module notes above)."""
    r_p, big_phi = np.asarray(r_p, float), np.asarray(big_phi, float)
    a_in, a_out = _branch_phi(table, 1.0 / r_p)
    # the fold: the ray whose periapsis is exactly r_p (b^2 = r^3 / (r - 2), r > 3), where the
    # two branches meet; images between the last tabulated ray reaching r_p and it are found by
    # interpolating each branch toward the fold angle (mean of the two branches there)
    n = len(table.psi)
    reach = np.isfinite(a_out)
    j_last = np.where(reach.any(0), n - 1 - np.argmax(reach[::-1], axis=0), -1)
    with np.errstate(invalid="ignore", divide="ignore"):
        b_f = np.sqrt(r_p**3 / (r_p - 2.0))
        s_f = b_f * np.sqrt(1.0 - 2.0 / table.D) / table.D
    cols = np.arange(len(r_p))
    has_fold = (r_p > 3.0) & (s_f < 1.0) & (j_last >= 0) & (j_last < n - 1)
    jl = np.clip(j_last, 0, n - 1)
    psi_f = np.where(has_fold, np.arcsin(np.clip(s_f, 0.0, 1.0)), np.nan)
    has_fold &= psi_f > table.psi[jl]
    f_in, f_out = a_in[jl, cols], a_out[jl, cols]
    fold_phi = np.where(np.isfinite(f_in), 0.5 * (f_in + f_out), f_out)
    out_idx, out_psi, out_side = [], [], []
    for target, side in ((big_phi, 1.0), (2.0 * np.pi - big_phi, -1.0)):
        for a in (a_in, a_out):
            g = a - target[None, :]
            s0, s1 = g[:-1], g[1:]
            hit = np.isfinite(s0) & np.isfinite(s1) & (np.sign(s0) != np.sign(s1))
            j, i = np.nonzero(hit)
            w = s0[j, i] / (s0[j, i] - s1[j, i])
            out_idx.append(i)
            out_psi.append(table.psi[j] + w * (table.psi[j + 1] - table.psi[j]))
            out_side.append(np.full(len(i), side))
            # between the last ray reaching r_p and the fold
            e0 = a[jl, cols] - target
            e1 = fold_phi - target
            hit_f = has_fold & np.isfinite(e0) & (np.sign(e0) != np.sign(e1))
            i = np.nonzero(hit_f)[0]
            w = e0[i] / (e0[i] - e1[i])
            out_idx.append(i)
            out_psi.append(table.psi[jl[i]] + w * (psi_f[i] - table.psi[jl[i]]))
            out_side.append(np.full(len(i), side))
    return np.concatenate(out_idx), np.concatenate(out_psi), np.concatenate(out_side)
