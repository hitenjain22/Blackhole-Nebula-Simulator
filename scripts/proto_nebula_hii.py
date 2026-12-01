"""PROTOTYPE (Nebula v2 step 2; docs/research/nebula_v2_plan.md): a star-lit nebula on a coarse
world grid, viewed with straight rays (no gas, no gravity), to judge shape and colour before the
production module. Not used by the renderer. Physics from physics/photoionization.py and
physics/emission_lines.py (line colours).

Layout (code units, world frame; the hole at the origin, the blob starts at (5000, 0, 0)):
- a star cluster S (ionizing budget set by R_S0, the Stromgren radius it would have in gas of the
  wall's mean density) past the hole on the side away from the blob;
- a giant lumpy shell ("bowl") of cloud round S, open toward the camera's side: inner radius
  R_IN (noisy), outer R_OUT, limited to a cone round the direction S -> blob;
- turbulent lognormal density inside it (fBm, domain-warped), clumps cast shadows;
- a pillar from the wall toward S whose head is at the blob's start.
Per voxel: recombination column from S (physics.photoionization.recombination_column, marched
on the density grid) -> ionized fraction x; ionization parameter -> [O III]/H beta, [N II]/H alpha
-> line colour (physics.emission_lines.locked_emissivities_si -> lines_to_xyz -> sRGB);
emission ~ n^2 x; dust scattering ~ albedo n T_star / s^2 (blue, physics.photoionization
.reflection_spectrum); absorption ~ kappa n.

    NUMBA_NUM_THREADS=3 nice -n 10 uv run python scripts/proto_nebula_hii.py OUT.png ['json overrides']
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit, prange
from PIL import Image, ImageDraw

from nebula.physics import photoionization as P
from nebula.physics.colour import xyz_to_linear_srgb
from nebula.physics.emission_lines import EXT_LINE_WAVE_NM, lines_to_xyz, locked_emissivities_si
from nebula.render.backdrop import _fbm
from nebula.render.colour_data import load_cmf, load_emission_tables
from nebula.render.director import Shot, _sample

ROOT = Path(__file__).resolve().parents[1]
CFG = dict(
    centre=[10295.0, -2162.0, 328.0],  # main lobe: right of the blob from the opening camera
    radii=[4200.0, 4200.0, 3600.0],  # main lobe size (each lobe a lumpy ellipsoid)
    lobes=5,  # extra lobes, placed away from the blob (a big irregular complex)
    lobe_spread=1.1,  # how far out (x the main radius)
    lobe_side=1.2,  # sideways share of the lobes' offsets (spreads it up/down/across the frame)
    lump=0.35,  # edge lumpiness (fraction of the radius)
    edge_fine=0.5,  # fine turbulence in the edge (wispy, ragged rims)
    edge_w=0.12,  # edge softness (fraction of the radius; smaller = crisper)
    star=None,  # the cluster (None: inside the main lobe, toward the camera and the arm)
    star_lean=1.0,  # how much the cluster leans toward the arm (0: toward the camera only)
    star_depth=0.45,  # how far out from the main lobe's centre (x its radius)
    cavity=3200.0,  # the hollow its stars blew (radius, noisy)
    blob=[5000.0, 0.0, 0.0],
    scale=3000.0,  # base noise scale
    sigma_ln=2.2,  # lognormal clumpiness
    warp=1.0,
    r_s0=0.25,  # ionizing reach past the cavity wall (mean density), / cavity radius
    front_w=0.25,  # soft front (fractional column)
    log_u_wall=-3.0,  # log U at the cavity wall, mean density
    dust=3.0,  # absorption per unit length at mean density x cavity radius
    scatter=0.12,  # dust-scattered starlight strength
    amb_depth=250.0,  # the outside light bath lights a skin this deep (at mean density)
    amb_gain=0.7,  # its strength (x the cluster's ionized fraction scale)
    log_u_amb=-3.8,  # its ionization (low: red rims)
    arm_r0=1400.0,  # the arm: radius where it leaves the nebula
    arm_r1=200.0,  # and at the tip (the blob)
    arm_head=2.5,  # head density x mean
    arm_lobes=4,  # the arm as a chain of lumps (0: the old tube; arm_r0 / arm_r1 their radii)
    arm_density=0.5,  # the arm's material (x the cloud's mean)
    arm_sigma=0.7,  # its clumpiness (x sigma_ln; the body's is 1)
    arm_floor=0.15,  # a faint floor under its clumps so it stays one connected arm
    saturation=0.75,  # colour strength (0 grey, 1 the line colours)
    clarity=1.3,  # the renderer's crispness grade for the nebula
    exposure=1.0,  # display exposure (1: the 99.5th percentile at the tone curve's knee)
    grid=192,
    box_half=11000.0,
    seed=21,
)


@njit(cache=True)
def _sm(z):
    z = min(max(z, 0.0), 1.0)
    return z * z * (3.0 - 2.0 * z)


@njit(cache=True)
def _density(x, y, z, cx, cy, cz, ra, rb, rc, lumpa, sx, sy, sz, cav, bx, by, bz, scale, sig, warp,
             ar0, ar1, ahead, sd, lobes, arm_lobes, arm_den, edge_fine, edge_w, arm_sig,
             arm_floor):  # fmt: skip
    """Density (units of the cloud's mean) at a world point: a lumpy ellipsoidal cloud complex,
    lognormal turbulence, a hollow round the cluster, an arm from the cloud's edge to the blob."""
    px, py, pz = x / scale, y / scale, z / scale
    wx = warp * (_fbm(px * 0.5 + 11.0, py * 0.5 + 11.0, pz * 0.5 + 11.0, 3, sd + 1) - 0.5)
    wy = warp * (_fbm(px * 0.5 + 23.0, py * 0.5 + 23.0, pz * 0.5 + 23.0, 3, sd + 2) - 0.5)
    wz = warp * (_fbm(px * 0.5 + 37.0, py * 0.5 + 37.0, pz * 0.5 + 37.0, 3, sd + 3) - 0.5)
    qx, qy, qz = px + wx, py + wy, pz + wz
    turb = _fbm(qx * 1.5, qy * 1.5, qz * 1.5, 6, sd + 5)
    lump = _fbm(qx * 0.5 + 5.0, qy * 0.5 + 5.0, qz * 0.5 + 5.0, 3, sd + 4)
    body = 0.0
    # ragged, wispy edges: the big lumps plus the fine turbulence
    edge = 1.0 - lumpa + 2.0 * lumpa * lump + edge_fine * (turb - 0.5)
    for k in range(lobes.shape[0]):  # lobe k: centre (0-2), radii (3-5)
        ex = (x - lobes[k, 0]) / lobes[k, 3]
        ey = (y - lobes[k, 1]) / lobes[k, 4]
        ez = (z - lobes[k, 2]) / lobes[k, 5]
        re = math.sqrt(ex * ex + ey * ey + ez * ez)
        body = max(body, 1.0 - _sm((re - edge) / edge_w))
    dx, dy, dz = x - sx, y - sy, z - sz
    rs = math.sqrt(dx * dx + dy * dy + dz * dz)
    hollow = _sm((rs - cav * (0.75 + 0.5 * lump)) / (0.35 * cav))
    n = body * hollow * math.exp(sig * (turb - 0.5) * 4.0 - 0.5 * sig * sig)
    arm = 0.0
    for k in range(arm_lobes.shape[0]):  # the arm's lumps: smoother, denser material, no hollow
        ex = (x - arm_lobes[k, 0]) / arm_lobes[k, 3]
        ey = (y - arm_lobes[k, 1]) / arm_lobes[k, 4]
        ez = (z - arm_lobes[k, 2]) / arm_lobes[k, 5]
        re = math.sqrt(ex * ex + ey * ey + ez * ez)
        arm = max(arm, 1.0 - _sm((re - edge) / edge_w))
    if arm > 0.0:  # as clumpy as asked (arm_sig x sigma), on a faint floor that keeps it whole
        s2 = arm_sig * sig
        n = max(n, arm * arm_den * (arm_floor + math.exp(s2 * (turb - 0.5) * 4.0 - 0.5 * s2 * s2)))
    # the arm: from the cloud's surface toward the blob (axis: centre -> blob)
    ax, ay, az = bx - cx, by - cy, bz - cz
    al = math.sqrt(ax * ax + ay * ay + az * az)
    ux, uy, uz = ax / al, ay / al, az / al
    t = (x - cx) * ux + (y - cy) * uy + (z - cz) * uz  # along the axis from the centre
    if ar0 > 0.0 and t > 0.3 * al:
        f = min(max((t - 0.55 * al) / (0.45 * al), 0.0), 1.0)  # 0 inside the cloud, 1 at the blob
        rad = ar0 + (ar1 - ar0) * f**0.7
        ox, oy, oz = x - (cx + ux * t), y - (cy + uy * t), z - (cz + uz * t)
        d = math.sqrt(ox * ox + oy * oy + oz * oz)
        e = _fbm(qx * 3.0 + 51.0, qy * 3.0 + 51.0, qz * 3.0 + 51.0, 3, sd + 6)
        prof = _sm((rad * (0.7 + 0.6 * e) - d) / (0.35 * rad))
        if t > al:  # the round tip
            prof *= max(0.0, 1.0 - (t - al) / (1.5 * ar1))
        head = ahead * math.exp(-0.5 * ((t - al) / (1.2 * ar1)) ** 2)
        n = max(
            n, prof * (0.8 + head) * math.exp(0.6 * sig * (turb - 0.5) * 4.0 - 0.18 * sig * sig)
        )
    return n


@njit(cache=True, parallel=True)
def _density_grid(lo, h, nn, args):
    out = np.zeros((nn, nn, nn))
    for i in prange(nn):
        for j in range(nn):
            for k in range(nn):
                out[i, j, k] = _density(lo[0] + (i + 0.5) * h, lo[1] + (j + 0.5) * h,
                                        lo[2] + (k + 0.5) * h, *args)  # fmt: skip
    return out


@njit(cache=True)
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
def _ambient(dens):
    """Per voxel: the smallest of the six recombination columns sum n^2 (grid cells) from the
    voxel to the box edge along +-x, +-y, +-z: how deep it sits below the cloud's surface for a
    light bath from outside (the galaxy's ultraviolet)."""
    nn = dens.shape[0]
    out = np.zeros((nn, nn, nn))
    for i in prange(nn):
        for j in range(nn):
            for k in range(nn):
                best = 1e300
                c = 0.0
                for m in range(i, nn):
                    c += dens[m, j, k] ** 2
                best = min(best, c)
                c = 0.0
                for m in range(0, i + 1):
                    c += dens[m, j, k] ** 2
                best = min(best, c)
                c = 0.0
                for m in range(j, nn):
                    c += dens[i, m, k] ** 2
                best = min(best, c)
                c = 0.0
                for m in range(0, j + 1):
                    c += dens[i, m, k] ** 2
                best = min(best, c)
                c = 0.0
                for m in range(k, nn):
                    c += dens[i, j, m] ** 2
                best = min(best, c)
                c = 0.0
                for m in range(0, k + 1):
                    c += dens[i, j, m] ** 2
                best = min(best, c)
                out[i, j, k] = best
    return out


@njit(cache=True, parallel=True)
def _light(dens, lo, h, s0, s1, s2, steps):
    """Per voxel: recombination column (n^2 s^2 ds, density units x code length^3) and dust
    column (n ds) from the star, marched on the density grid (physics.photoionization notes)."""
    nn = dens.shape[0]
    col = np.zeros((nn, nn, nn))
    dcol = np.zeros((nn, nn, nn))
    for i in prange(nn):
        for j in range(nn):
            for k in range(nn):
                x, y, z = lo[0] + (i + 0.5) * h, lo[1] + (j + 0.5) * h, lo[2] + (k + 0.5) * h
                dx, dy, dz = x - s0, y - s1, z - s2
                L = math.sqrt(dx * dx + dy * dy + dz * dz)
                ds = L / steps
                c, dc = 0.0, 0.0
                for m in range(steps):
                    s = (m + 0.5) * ds
                    n = _tri(dens, lo, h, s0 + dx * s / L, s1 + dy * s / L, s2 + dz * s / L)
                    c += n * n * s * s * ds
                    dc += n * ds
                col[i, j, k] = c
                dcol[i, j, k] = dc
    return col, dcol


def colour_lut(tables, lam, cmf, n=48):
    """Linear sRGB per unit H alpha emission over (log [O III]/H beta, log [N II]/H alpha)."""
    lo3 = np.linspace(-1.5, 1.0, n)
    ln2 = np.linspace(-1.5, 0.7, n)
    lut = np.zeros((n, n, 3))
    for a, x in enumerate(lo3):
        j = locked_emissivities_si(1e8, 1e4, 10**x, 10**ln2, tables)
        xyz = lines_to_xyz(j, 1.0, lam, cmf, EXT_LINE_WAVE_NM)
        ha = j[:, 0:1]
        lut[a] = xyz_to_linear_srgb(xyz) / ha
    return lo3, ln2, lut


def main():
    cfg = {**CFG, **(json.loads(sys.argv[2]) if len(sys.argv) > 2 else {})}
    out = sys.argv[1]
    t0 = time.time()
    blob = np.array(cfg["blob"])
    cen, rad3 = np.array(cfg["centre"]), np.array(cfg["radii"])
    shot0 = Shot.load(ROOT / "configs/shots/full_story_vol.toml")
    eye = _sample(shot0, np.array([0.0]), {})[1][0]
    to_eye = (eye - cen) / np.linalg.norm(eye - cen)
    to_blob0 = (blob - cen) / np.linalg.norm(blob - cen)
    lean = (cfg["star_lean"] * to_blob0 + to_eye) / np.linalg.norm(
        cfg["star_lean"] * to_blob0 + to_eye
    )
    star = (np.array(cfg["star"]) if cfg["star"] is not None
            else cen + cfg["star_depth"] * rad3.mean() * lean)  # fmt: skip
    away = (cen - blob) / np.linalg.norm(cen - blob)
    rng = np.random.default_rng(int(cfg["seed"]))
    lobes = [np.r_[cen, rad3]]
    for _ in range(int(cfg["lobes"])):
        rnd = rng.normal(size=3)
        rnd -= (rnd @ away) * away
        off = (away * rng.uniform(0.1, 0.7)
               + cfg["lobe_side"] * rnd / np.linalg.norm(rnd) * rng.uniform(0.5, 1.0))  # fmt: skip
        c = cen + cfg["lobe_spread"] * rad3.mean() * off
        lobes.append(np.r_[c, rad3 * rng.uniform(0.6, 1.1, 3)])
    # the arm: a knobbly chain of lumpy blobs from the main lobe's surface out to the blob (the
    # last one holds the blob in its outer part), not a tube
    arm_l = []
    if cfg["arm_lobes"] > 0:
        to_blob = (blob - cen) / np.linalg.norm(blob - cen)
        start = cen + to_blob * rad3.mean() * 0.8
        end = blob - to_blob * 0.45 * cfg["arm_r1"]
        m = int(cfg["arm_lobes"])
        for k in range(m):
            f = (k + 1) / m
            r = cfg["arm_r0"] + (cfg["arm_r1"] - cfg["arm_r0"]) * f
            rnd = rng.normal(size=3)
            rnd -= (rnd @ to_blob) * to_blob
            jit = 0.25 * r * rnd / np.linalg.norm(rnd) * (1.0 - 0.7 * f)
            c = start + (end - start) * f + jit
            arm_l.append(np.r_[c, r * rng.uniform(0.85, 1.15, 3)])
    lobes = np.array(lobes)
    arm_l = np.array(arm_l) if arm_l else np.zeros((0, 6))
    nn = int(cfg["grid"])
    half = float(cfg["box_half"])  # the nebula and the blob
    allc = np.vstack([lobes[:, :3], arm_l[:, :3]]) if len(arm_l) else lobes[:, :3]
    lo = 0.5 * (allc.min(0) + allc.max(0)) - half
    h = 2 * half / nn
    args = (cen[0], cen[1], cen[2], rad3[0], rad3[1], rad3[2], cfg["lump"], star[0], star[1],
            star[2], cfg["cavity"], blob[0], blob[1], blob[2], cfg["scale"], cfg["sigma_ln"],
            cfg["warp"], 0.0 if cfg["arm_lobes"] > 0 else cfg["arm_r0"], cfg["arm_r1"],
            cfg["arm_head"], int(cfg["seed"]),
            lobes, arm_l, float(cfg["arm_density"]), float(cfg["edge_fine"]),
            float(cfg["edge_w"]), float(cfg["arm_sigma"]), float(cfg["arm_floor"]))  # fmt: skip
    dens = _density_grid(lo, h, nn, args)
    col, dcol = _light(dens, lo, h, star[0], star[1], star[2], 160)
    print("density + light", round(time.time() - t0, 1), "s", flush=True)
    # ionization: budget so that uniform mean-density gas would be lit to r_s0 x r_in past the wall
    r_in = cfg["cavity"]
    budget = (r_in**3 * ((1 + cfg["r_s0"]) ** 3 - 1)) / 3.0  # n = 1 from r_in out to (1+r_s0) r_in
    x_star = P.ionized_fraction(col, budget, cfg["front_w"])
    # the ambient light bath: a skin ``amb_depth`` deep (at mean density) on every outer surface
    amb = _ambient(dens) * h
    x_amb = P.ionized_fraction(amb, max(cfg["amb_depth"], 1e-9), cfg["front_w"])
    x_ion = np.maximum(x_star, cfg["amb_gain"] * x_amb)
    g = (np.arange(nn) + 0.5) * h
    X, Y, Z = np.meshgrid(lo[0] + g, lo[1] + g, lo[2] + g, indexing="ij")
    r = np.sqrt((X - star[0]) ** 2 + (Y - star[1]) ** 2 + (Z - star[2]) ** 2) + 1.0
    n_safe = np.maximum(dens, 1e-3)
    log_u = cfg["log_u_wall"] + np.log10((r_in / r) ** 2 / n_safe)
    # where the ambient bath does the lighting, low ionization (deep-red [N II] / [S II] rims)
    log_u = np.where(x_amb * cfg["amb_gain"] > x_star, cfg["log_u_amb"] - np.log10(n_safe), log_u)
    tables = load_emission_tables()
    lam, cmf = load_cmf()
    lo3, ln2, lut = colour_lut(tables, lam, cmf)
    ro3 = np.clip(np.log10(P.o3_hbeta_ratio(log_u)), lo3[0], lo3[-1])
    rn2 = np.clip(np.log10(P.n2_halpha_ratio(log_u, x_ion)), ln2[0], ln2[-1])
    ia = np.clip(np.round((ro3 - lo3[0]) / (lo3[1] - lo3[0])).astype(int), 0, len(lo3) - 1)
    ib = np.clip(np.round((rn2 - ln2[0]) / (ln2[1] - ln2[0])).astype(int), 0, len(ln2) - 1)
    rgb_line = lut[ia, ib]
    # colour strength (as the painted backdrop's saturation): toward grey at each voxel's luminance
    yl = rgb_line @ np.array([0.2126, 0.7152, 0.0722])
    rgb_line = yl[..., None] + cfg["saturation"] * (rgb_line - yl[..., None])
    em = (dens**2 * x_ion)[..., None] * rgb_line
    # dust-scattered starlight (blue): albedo x n x starlight (1/r^2, dust-dimmed)
    from nebula.physics.colour import xyz_to_linear_srgb as x2s
    from nebula.physics.photoionization import reflection_spectrum

    spec = reflection_spectrum(lam[(lam >= 330) & (lam <= 1000)], 2.5e4)
    cm = cmf[(lam >= 330) & (lam <= 1000)]
    refl_rgb = x2s((spec[:, None] * cm).sum(0))
    refl_rgb = refl_rgb / (refl_rgb @ np.array([0.2126, 0.7152, 0.0722]))
    kappa = cfg["dust"] / r_in
    star_light = np.exp(-kappa * dcol) * (r_in / r) ** 2
    em += (
        (cfg["scatter"] * dens * star_light)[..., None]
        * refl_rgb
        * em[..., 1].mean()
        / max((dens * star_light).mean(), 1e-30)
    )  # scale relative to the lines
    alpha = kappa * dens
    print("emission", round(time.time() - t0, 1), "s", flush=True)
    if cfg.get("diag"):  # values along the line from the main lobe's centre to the blob
        for f in np.linspace(0.0, 1.1, 23):
            q = cen + (blob - cen) * f
            ijk = np.clip(((q - lo) / h - 0.5).round().astype(int), 0, nn - 1)
            i, j, k = ijk
            print(
                f"  f {f:.2f} n {dens[i, j, k]:.3f} x_star {x_star[i, j, k]:.3f} "
                f"x_amb {x_amb[i, j, k]:.3f} amb_col {amb[i, j, k]:.1f} "
                f"em_Y {em[i, j, k] @ np.array([0.2126, 0.7152, 0.0722]):.3e}"
            )
        print(
            "  em_Y median over n>0.3:",
            np.median((em @ np.array([0.2126, 0.7152, 0.0722]))[dens > 0.3]),
        )
    # views: opening camera, 4 s, from near the hole looking at the blob, a wide look back
    shot = Shot.load(ROOT / "configs/shots/full_story_vol.toml")
    _, allpos, _, _, _ = _sample(shot, np.arange(0.0, shot.duration, 0.25), {})
    ell = np.sqrt((((allpos - np.array(cfg["centre"])) / np.array(cfg["radii"])) ** 2).sum(1))
    cen_r = np.array(cfg["centre"]), np.array(cfg["radii"])
    blob_ell = float(np.sqrt((((blob - cen_r[0]) / cen_r[1]) ** 2).sum()))
    print(
        f"cameras: closest to the cloud at ellipsoid radius {ell.min():.2f} (cloud edge <= "
        f"{1 + cfg['lump']:.2f}); the blob at {blob_ell:.2f}",
        flush=True,
    )
    _, pos, look, vfov, _ = _sample(shot, np.array([0.0, 4.0, 12.0]), {})
    cams = [("opening t=0", pos[0], look[0], vfov[0]), ("t=4 s", pos[1], look[1], vfov[1]),
            ("t=12 s", pos[2], look[2], vfov[2]),
            ("from near the hole, wide", np.array([300.0, -900.0, 300.0]), blob, 100.0)]  # fmt: skip
    W, H = 480, 270
    tiles = []
    em32 = np.ascontiguousarray(np.moveaxis(em, -1, 0), dtype=np.float64)  # (3, n, n, n)
    for name, c, lk, fov in cams:
        f = lk - c
        f /= np.linalg.norm(f)
        rr = np.cross(f, [0, 0, 1.0])
        rr /= np.linalg.norm(rr)
        u = np.cross(rr, f)
        th = np.tan(np.radians(fov) / 2)
        xs = ((np.arange(W) + 0.5) / W * 2 - 1) * th * W / H
        ys = (1 - (np.arange(H) + 0.5) / H * 2) * th
        XX, YY = np.meshgrid(xs, ys)
        d = f + XX[..., None] * rr + YY[..., None] * u
        d = (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3)
        img = _march(c, d, em32, alpha, lo, h, 2.2 * half, h * 0.5)
        tiles.append((name, img, c, f, rr, u, th))
    # grade as the renderer finishes the nebula (nebula_volume.finish_pixel: 99.5th percentile,
    # backdrop.clear_look, renormalise) and shows the sky (frames.tone_map, sRGB)
    from nebula.render.backdrop import clear_look
    from nebula.render.frames import srgb_encode, tone_map

    luma = np.array([0.2126, 0.7152, 0.0722])
    allimg = np.concatenate([t[1] for t in tiles])
    k1 = np.percentile(allimg @ luma, 99.5)
    k2 = np.percentile(clear_look(allimg / k1, cfg["clarity"]) @ luma, 99.5)
    pics = []
    for name, img, c, f, rr, u, th in tiles:
        y = clear_look(img / k1, cfg["clarity"]) / k2
        y = srgb_encode(np.clip(tone_map(y, cfg["exposure"]), 0.0, 1.0))
        im = Image.fromarray((y * 255).astype(np.uint8).reshape(H, W, 3))
        b = blob - c
        z = b @ f
        if z > 0:
            px = ((b @ rr) / z / (th * W / H) + 1) / 2 * W
            py = (1 - (b @ u) / z / th) / 2 * H
            ImageDraw.Draw(im).ellipse([px - 2, py - 2, px + 2, py + 2], outline=(255, 255, 255))
        ImageDraw.Draw(im).text((6, 4), name, fill=(255, 255, 0))
        pics.append(np.asarray(im))
    sheet = np.concatenate([np.concatenate(pics[:2], 1), np.concatenate(pics[2:], 1)], 0)
    Image.fromarray(sheet).save(out)
    print("wrote", out, round(time.time() - t0, 1), "s")


@njit(cache=True, parallel=True)
def _march(c, d, em, alpha, lo, h, t_max, ds):
    n = d.shape[0]
    out = np.zeros((n, 3))
    for i in prange(n):
        tr = 1.0
        t = 0.0
        while t < t_max and tr > 1e-3:
            x, y, z = (
                c[0] + (t + 0.5 * ds) * d[i, 0],
                c[1] + (t + 0.5 * ds) * d[i, 1],
                c[2] + (t + 0.5 * ds) * d[i, 2],
            )
            a = _tri(alpha, lo, h, x, y, z) * ds
            fac = -math.expm1(-a) / a if a > 1e-8 else 1.0
            for ch in range(3):
                out[i, ch] += tr * ds * fac * _tri(em[ch], lo, h, x, y, z)
            tr *= math.exp(-a)
            t += ds
    return out


if __name__ == "__main__":
    main()
