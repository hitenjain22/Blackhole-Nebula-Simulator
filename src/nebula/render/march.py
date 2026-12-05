"""CPU reference ray march through the render grids (phases/phase-08-gas-rendering.md 8.3-8.4).

This is the readable float64 reference that the GPU marcher (step 3) must match (CLAUDE.md
rule 2; 8.6 test 7). It is plain Python on purpose: clarity over speed.

Textures (8.3, changed 2026-11-13, DECISIONS): each grid holds rho and rho (T_em / T_REF)^4 at
cell centres, linear (not log), float32 as the GPU will see them; empty cells hold 0. Linear
interpolation keeps the column density (so alpha ds) and the emission (j = kappa rho sigma T^4 /
pi, linear in rho T^4) of the deposited gas along any ray; interpolating logs shrank every gas
edge by about half a cell (thin emissive sphere: -1 to -2% at the centre, -21% at b = 0.95 R)
and would break thin streams into dots. The temperature at a sample is T = T_REF (rho T^4 /
rho)^(1/4). Sampling is trilinear in index space between cell centres, as GPU texture filtering
does: log grid in (ln r, theta, phi) with theta clamped at the poles and phi wrapping across 0 /
2 pi; outside r_min..r_max the log grid is empty. A detail box is trilinear in (x, y, z),
clamped at its faces, and blends into the log grid over its outer ``BLEND_CELLS`` cells so its
edges leave no seam (8.3).

Marching (8.4): straight sub-steps no longer than half the local cell size of the finest grid
there (log grid: r min(dln r, dth); box: dx), sampled at each sub-step's midpoint, combined with
physics.radiative_transfer.transfer_step. Stops when the transmission falls below ``T_STOP``.
Path lengths are flat, or with ``curved=True`` the static observer's proper length around the
hole (step 3; render/bent_rays.py marches bent rays chord by chord).

The emission model is a separate object (``GreyBlackbody``) so Phase 9 can swap it without
touching the march loop (8 "Done when").
"""

import math
from dataclasses import dataclass
from functools import cache

import numpy as np

from nebula.physics.colour import blackbody_xyz_lut, bolometric_intensity_si
from nebula.physics.emission_lines import (
    EXT_LINE_WAVE_NM,
    drama_tint,
    dust_av_thin_capped,
    dust_transmission,
    hot_fade,
    hydrogen_density_cm3,
    line_emission_code,
    lines_to_xyz,
    locked_emission_code,
    scattered_light_y,
    smooth_weight,
)
from nebula.physics.geodesics import schw_static_proper_length
from nebula.physics.kerr import metric_parts, redshift_factor_kerr, static_frame_direction_kerr
from nebula.physics.opacity import thermal_absorption_code, thin_emission_fraction
from nebula.physics.radiative_transfer import (
    blackbody_intensity_si,
    grey_absorption,
    transfer_step,
)
from nebula.physics.redshift import (
    gas_frame_path_factor,
    redshift_factor,
    static_frame_direction,
)
from nebula.physics.steady_disc import (
    circular_gamma_beta_kerr,
    plane_crossing,
    slab_optical_depth,
)
from nebula.render.bricks import (
    EXIT_EPS,
    BrickTexture,
    entry_distance,
    exit_distance,
    home_allocated,
    sample_bricks,
    sample_bricks_rho_gb,
)
from nebula.render.gasgrid import CartesianBox, GasGrid, LogSphericalGrid

T_REF = 1.0e4  # K; rho T^4 is stored as rho (T / T_REF)^4 to stay well inside float32
BLEND_CELLS = 2.0  # detail boxes fade into the log grid over this many cells at their faces
T_STOP = 1e-4  # stop marching when the transmission falls below this (8.4)
STEP_FRACTION = 0.5  # sub-step <= this fraction of the local cell size (8.4)
# Largest |gamma beta| used by the colour model (beta = 0.995). Real gas stays far below it
# (|gamma beta| ~ 1 at r ~ 4); it only guards rho_gb / rho where both are float32 rounding
# residues at the thin edge of the gas, which on the GPU could give any value.
GB_MAX = 10.0
# Smallest density the colour model treats as gas (code units; real gas here is ~1e-6 and
# above). The colour model divides by rho (temperature, velocity); deposited float32 grids
# can hold subnormal residues (~1e-45) that GPUs flush to zero in some operations but not
# others, giving 0/0 (AI_LOG 2026-11-17). Absorption at 1e-30 is ~1e-23 per unit length:
# nothing visible is lost. The GPU uses the same value (GasParams.colour2.z).
RHO_MIN_COLOUR = 1e-30


@dataclass
class Texture:
    """One grid's fields as the renderer samples them (float32): rho and rho (T_em/T_REF)^4."""

    grid: LogSphericalGrid | CartesianBox
    rho: np.ndarray
    rho_t4: np.ndarray
    rho_gb: np.ndarray | None = None  # (..., 3): rho x mass-weighted gamma beta (Phase 9)
    # N4: with colour tags, rho_gb is (..., 4): rho x (gamma beta, tag), as the GPU texture's
    # rgba (the tag rides in its spare alpha channel)


def _smoothstep01(z: float) -> float:
    z = min(max(z, 0.0), 1.0)
    return z * z * (3.0 - 2.0 * z)


def look_fade(rho: float, d_cam: float, haze_cut: float = 0.0, near_fade: float = 0.0) -> float:
    """Weight on a gas step's path (a labelled look cheat, not physics; Hiten 2026-11-27 "a tad
    bit less hazy", DECISIONS 2026-11-27): scaling the path thins the step's gas, its glow and
    its absorption alike.

    haze: 0 where rho <= haze_cut / 10, 1 where rho >= haze_cut, a smoothstep in rho between
    (the thin, puffed-up gas round the ring that veils the picture); haze_cut 0 = off.
    near: 0 within 0.4 near_fade of the camera, 1 beyond near_fade, a smoothstep between (the
    camera crosses the disc's plane inside the gas); near_fade 0 = off. Code units (rho, d).
    GPU copy: gas_march.wgsl haze_weight x near_weight."""
    w = 1.0
    if haze_cut > 0.0:
        w *= _smoothstep01((rho / haze_cut - 0.1) / 0.9)
    if near_fade > 0.0:
        w *= _smoothstep01((d_cam - 0.4 * near_fade) / (0.6 * near_fade))
    return w


def texture_from_fields(grid, rho, t_em, vel=None, tag=None) -> Texture:
    """Texture from cell fields (rho in code units, T_em in K, optional mass-weighted velocity
    (..., 3) (Phase 9: gamma beta) and N4 colour tag (...,); empty cells rho = 0)."""
    rho = np.asarray(rho, float)
    rt4 = rho * (np.asarray(t_em, float) / T_REF) ** 4
    if not (np.all(np.isfinite(rt4)) and rt4.max(initial=0.0) < 1e37 and rho.max() < 1e37):
        raise OverflowError("texture values would overflow float32; change T_REF or units")
    rgb = None if vel is None else (rho[..., None] * np.asarray(vel, float)).astype(np.float32)
    if tag is not None:
        if rgb is None:
            rgb = np.zeros((*rho.shape, 3), np.float32)
        rgb = np.concatenate([rgb, (rho * np.asarray(tag, float))[..., None].astype(np.float32)],
                             axis=-1)  # fmt: skip
    return Texture(grid, rho.astype(np.float32), rt4.astype(np.float32), rgb)


def temperature_from_sample(rho, rho_t4):
    """T [K] at a sample from interpolated rho and rho (T/T_REF)^4 (0 where rho = 0)."""
    return T_REF * (rho_t4 / rho) ** 0.25 if rho > 0.0 else 0.0


def texture_from_gasgrid(gg: GasGrid) -> Texture:
    return texture_from_fields(gg.grid, gg.rho, gg.t_em, gg.vel, getattr(gg, "tag", None))


@dataclass(frozen=True)
class GreyBlackbody:
    """Phase 8 placeholder emission (8.4): S = sigma T^4 / pi [W m^-2 sr^-1],
    alpha = kappa rho [1/code length], kappa in code units (length^2 / mass)."""

    kappa: float

    def source_and_absorption(self, rho, rho_t4):
        """(S, alpha) from the sampled texture values."""
        t = temperature_from_sample(rho, rho_t4)
        return blackbody_intensity_si(t), grey_absorption(rho, self.kappa)


@dataclass(frozen=True)
class LineLook:
    """Nebula emission lines on top of the blackbody (Phase 14 N1; physics/emission_lines.py),
    with the look knobs (labelled cheats, DECISIONS 2026-11-23):

    gain: multiplies the line glow; continuum_mix: 0 = today's continuum source S = B, 1 = the
    thin-gas form S = sqrt(q/(1+q)) B (physics.opacity.thin_emission_fraction), in between a
    linear blend of the two factors; x_h, x_o3, x_ns: the ionization tags (uniform until N4
    deposits per-particle tags); n_cap, t_fade, fade_power: as line_emissivities_si.
    tables: render.colour_data.load_emission_tables(); lam, cmf: load_cmf()."""

    tables: dict
    lam: np.ndarray
    cmf: np.ndarray
    gain: float = 1.0
    continuum_mix: float = 0.0
    x_h: float = 1.0
    x_o3: float = 0.03
    x_ns: float = 0.3
    n_cap: float = 1e3
    t_fade: float = 4e4
    fade_power: float = 8.0
    # regional variety (labelled look cheat, a preview of N4's per-particle tags): a fixed smooth
    # 3D pattern (tag_noise) scales x_o3 and x_ns by exp(variety n), patches ~variety_scale
    # code lengths across; read as hot stars ionizing some regions more (gas changes colour
    # as it flows through). variety 0 = uniform tags.
    variety: float = 0.0
    variety_scale: float = 300.0
    variety_octaves: int = 1  # layers of finer swirls inside the patches (tag_noise)
    # n_sat [cm^-3]: line brightness saturation (physics.emission_lines.line_emission_code);
    # 0 = none (physical n^2 to any density)
    n_sat: float = 0.0
    # dust: visual extinction A_V [mag] reddening each emitter's own light (CCM89), recipe 1
    # only (N1b's extended palette, which also used it, was retired 2026-11-24)
    dust: float = 0.0
    # round 7 (docs/nebula-plan/08-colour-fixes.md; DECISIONS 2026-11-24), recipe 1 = the
    # locked line recipe (physics.emission_lines.locked_emissivities_si): every line a ratio of
    # H alpha / H beta; the tables' x_o3/x_ns are then unused.
    # [O III]/H beta = o3_base + (o3_teal - o3_base) w, w = smooth_weight(O++ pattern,
    # teal_share, 3 x variety) (variety 0: o3_base everywhere); [N II]/H alpha from n2_lo to
    # n2_hi by a logistic of variety x the N+ pattern (variety 0: the middle).
    # dust (A_V, scaled by its pattern) is capped at av_max and by n_H / n_ref (thin gas);
    # albedo: the share of the light dust takes that comes back, as neutral (D65) light;
    # scatter: dust-scattered starlight ~ n, = scatter x the lines at n_ref, coloured as the
    # 25,000 K reflection glow; n_ref [cm^-3] (0 = n_sat). drama: luminance-preserving tint of
    # the blackbody toward the lines' colour, weight drama x (1 - hot fade) (Fix 4's floor).
    recipe: int = 0
    # N4 (Hiten 2026-11-24: colours "stretching and moving around"): tags 1 = the teal weight w
    # comes from the colour tag carried with the gas (textures' rho_gb 4th component / rho)
    # where the textures have one, instead of the fixed pattern in space
    tags: int = 0
    o3_base: float = 0.5
    o3_teal: float = 2.0
    teal_share: float = 0.2
    n2_lo: float = 0.1
    n2_hi: float = 0.5
    s2_per_n2: float = 0.5
    he1_ratio: float = 0.1
    scatter: float = 0.0
    n_ref: float = 0.0
    albedo: float = 0.0
    av_max: float = 1.0
    drama: float = 0.0
    # the 3D nebula's glow-only material (render/nebula3d.py; DECISIONS 2026-11-29; labelled
    # cheat): particles tagged above 1 (2 + their colour tag) keep NEB_TAU_KEEP of their optical
    # depth (see-through), give no continuum (glow-only: their share is taken off the
    # blackbody) and their lines are scaled by neb_gain; 0 = off (no tag is read that way)
    neb_gain: float = 0.0

    @property
    def n_reference(self) -> float:
        """Density [cm^-3] where scattered light is ``scatter`` x the lines and dust is full."""
        n = self.n_ref if self.n_ref > 0.0 else self.n_sat
        if n <= 0.0:
            raise ValueError("recipe 1 needs n_ref or n_sat > 0 (scattered light, dust cap)")
        return n


NEB_TAU_KEEP = 1.0e-3  # share of its optical depth the 3D nebula's material keeps (LineLook)
REFLECTION_STAR_K = 2.5e4  # colour of the scattered light (starlight of a hot young cluster)
# D65 white, Y = 1: the colour dust's re-emitted (albedo) light comes back as (round 7)
D65_XYZ = np.array([0.3127 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290])
# noise_waves_ext's six patterns (drawn for N1b's retired extended palette; the same seed and
# shape keep them unchanged): index 4 is the round 7 dust pattern
N_EXT_PATTERNS = 6
DUST_PATTERN = 4


# tag_noise: two fixed sets of NOISE_WAVES plane waves (wave vectors of unit length times a
# random factor in [0.5, 1.5], random phases; seed 2026-11-23), the same in the shader
# (gas_march.wgsl LineParams.wave_o / wave_ns)
NOISE_WAVES = 6


@cache
def noise_waves(seed: int = 20261123) -> np.ndarray:
    """(2, NOISE_WAVES, 4): per pattern (O++, N+/S+) and wave: unit direction x factor, phase."""
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(2, NOISE_WAVES, 3))
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    d *= rng.uniform(0.5, 1.5, (2, NOISE_WAVES, 1))
    return np.concatenate([d, rng.uniform(0.0, 2.0 * np.pi, (2, NOISE_WAVES, 1))], axis=-1)


OCTAVE_FREQ = 2.37  # each finer layer of the variety pattern: 2.37x smaller patches
OCTAVE_AMP = 0.55  # ... and 0.55x as strong
OCTAVE_PHASE = 1.7  # ... with its phases shifted (so layers do not line up)


@cache
def noise_waves_ext(seed: int = 20261124) -> np.ndarray:
    """(N_EXT_PATTERNS, NOISE_WAVES, 4): more fixed patterns, drawn as noise_waves with another
    seed (noise_waves' two patterns stay as they were); DUST_PATTERN is the dust's."""
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(N_EXT_PATTERNS, NOISE_WAVES, 3))
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    d *= rng.uniform(0.5, 1.5, (N_EXT_PATTERNS, NOISE_WAVES, 1))
    phase = rng.uniform(0.0, 2.0 * np.pi, (N_EXT_PATTERNS, NOISE_WAVES, 1))
    return np.concatenate([d, phase], axis=-1)


@cache
def reflection_chroma() -> np.ndarray:
    """CIE XYZ of a REFLECTION_STAR_K blackbody, scaled to Y = 1 (the scattered light's colour)."""
    from nebula.physics.colour import blackbody_xyz_si
    from nebula.render.colour_data import load_cmf

    lam, cmf = load_cmf()
    xyz = blackbody_xyz_si(REFLECTION_STAR_K, lam, cmf)
    return xyz / xyz[1]


def tag_noise(p, scale: float, waves, octaves: int = 1) -> np.ndarray:
    """(2,) smooth fixed noise, rms ~1, at point p for the two tag patterns: layer o (0 ..
    octaves-1) is sum_k sin(2 pi f^o (w_k . p) / scale + phase_k + 1.7 o) / sqrt(NOISE_WAVES / 2)
    with f = OCTAVE_FREQ, weighted by OCTAVE_AMP^o; the sum is divided by sqrt(sum of the
    weights squared). octaves 1 = a single smooth pattern of patches ~scale across."""
    p = np.asarray(p, float)
    tot, norm = np.zeros(waves.shape[0]), 0.0
    for o in range(int(octaves)):
        f, a = OCTAVE_FREQ**o, OCTAVE_AMP**o
        arg = 2.0 * np.pi * f * (waves[..., :3] @ p) / scale + waves[..., 3] + OCTAVE_PHASE * o
        tot += a * np.sin(arg).sum(axis=-1) / np.sqrt(0.5 * NOISE_WAVES)
        norm += a * a
    return tot / np.sqrt(norm)


def tag_noise_many(points, scale: float, octaves: int = 1) -> np.ndarray:
    """tag_noise's O++ pattern (noise_waves()[0]) at many points (n, 3) at once (N4 tags)."""
    p = np.asarray(points, float)
    w = noise_waves()[0]
    tot, norm = np.zeros(len(p)), 0.0
    for o in range(int(octaves)):
        f, a = OCTAVE_FREQ**o, OCTAVE_AMP**o
        arg = 2.0 * np.pi * f * (p @ w[:, :3].T) / scale + w[:, 3] + OCTAVE_PHASE * o
        tot += a * np.sin(arg).sum(axis=-1) / np.sqrt(0.5 * NOISE_WAVES)
        norm += a * a
    return tot / np.sqrt(norm)


@dataclass(frozen=True)
class RelativisticBlackbody:
    """Phase 9 emission (phase-09 9.4): gas emits as a blackbody at its temperature T_em in its
    own frame, with grey absorption alpha_gas = kappa rho in its own frame. Seen from a static
    camera at r_cam, a step contributes the blackbody at the observed temperature g T_em
    (physics.redshift.redshift_factor; no extra g^4) and has optical depth
    kappa rho ds_static (gamma - gamma beta . n) (physics.redshift.gas_frame_path_factor).
    Channels: CIE X, Y, Z and the bolometric intensity sigma (g T)^4 / pi [W m^-2 sr^-1].

    log_t, log_chroma: the colour table of physics.colour.chroma_lut.

    opacity: "constant" (kappa rho, phase-09 9.4 option 2; Phase 8's tuned look) or "thermal"
    (option 1: physics.opacity.thermal_absorption_code, free-free + electron scattering at the
    gas's own temperature; kappa is then unused). Hiten 2026-11-17: "thermal" clears the glow of
    thin gas round the ring (DECISIONS)."""

    kappa: float
    r_cam: float
    log_t: np.ndarray
    log_chroma: np.ndarray
    opacity: str = "constant"
    # spinning hole (Phase 11): the Kerr static lapse in the redshift (physics.kerr notes);
    # f_cam = Kerr-Schild f at the camera. spin 0: the Phase 9 formulas unchanged.
    spin: float = 0.0
    f_cam: float = 0.0
    # Phase 14 N1: emission lines (needs opacity "thermal"); None = Phase 9 colours unchanged
    lines: LineLook | None = None
    # round 8: the inner disc as a thin emitting slab (render.inner_disc.DiscSurface), crossed
    # in march_segment; None = no surface disc
    disc: object | None = None
    # look cheats (look_fade; DECISIONS 2026-11-27): thin-gas haze cut [code density] and the
    # fade of gas and disc near the camera [code length] at cam_pos; 0 = off
    haze_cut: float = 0.0
    near_fade: float = 0.0
    cam_pos: tuple | None = None
    # the 3D backdrop nebula (render/nebula_volume.py; DECISIONS 2026-11-30): (Volume, Finish)
    # or (Volume, Finish, DragMap | None) (render/nebula_drag.py) in the render's frame,
    # marched with the gas (march_segment, bent_rays.march_bent_ray); None = off
    nebula: tuple | None = None
    relativistic = True

    def __post_init__(self):
        if self.opacity not in ("constant", "thermal"):
            raise ValueError(
                f'opacity = {self.opacity!r}: use "constant" or "thermal"'
            )  # march_segment: sample velocities and pass the light direction
        if self.lines is not None and self.opacity != "thermal":
            raise ValueError('emission lines need opacity = "thermal" (their continuum blend)')

    channels = 4

    def source_and_dtau(self, mid, e, rho, rho_t4, rho_gb, path_static):
        """(source (4,), optical depth) of a step at mid along the outward direction e."""
        t_em = temperature_from_sample(rho, rho_t4)
        rho_gb = np.asarray(rho_gb, float)
        # N4 colour tag; with LineLook.tags on but no tag in the textures it is 0, as the GPU
        # reads an empty alpha channel
        tags_on = self.lines is not None and self.lines.tags
        tag = float(rho_gb[3]) / rho if rho_gb.shape[0] == 4 else (0.0 if tags_on else None)
        gb = rho_gb[:3] / rho
        gbl = float(np.sqrt(gb @ gb))
        if gbl > GB_MAX:
            gb = gb * (GB_MAX / gbl)
        if self.spin > 0.0:  # approximate Doppler near a spinning hole (physics.kerr notes)
            n_light = -static_frame_direction_kerr(mid, e, self.spin)
            g = float(redshift_factor_kerr(mid, gb, n_light, self.spin, self.f_cam))
        else:
            n_light = -static_frame_direction(mid, e)  # light travels back toward the camera
            r = float(np.sqrt(mid @ mid))
            g = float(redshift_factor(r, gb, n_light, self.r_cam))
        t_obs = g * t_em
        src = np.zeros(4)
        if t_obs > 0.0:
            src[:3] = blackbody_xyz_lut(t_obs, self.log_t, self.log_chroma)
            src[3] = bolometric_intensity_si(t_obs)
        if self.opacity == "thermal":
            alpha = float(thermal_absorption_code(rho, t_em))
        else:
            alpha = float(grey_absorption(rho, self.kappa))
        doppler = float(gas_frame_path_factor(gb, n_light))
        dtau = alpha * path_static * doppler
        neb_line = 1.0
        if self.lines is not None and self.lines.neb_gain > 0.0 and tag is not None:
            # the 3D nebula's glow-only material (LineLook.neb_gain; gas_march.wgsl twin)
            fneb = min(max(tag - 1.0, 0.0), 1.0)
            tag = tag - 2.0 * fneb
            dtau = dtau * (1.0 - (1.0 - NEB_TAU_KEEP) * fneb)
            neb_line = 1.0 + (self.lines.neb_gain - 1.0) * fneb
            src = src * (1.0 - fneb)  # glow-only: no continuum from its share
        if self.lines is not None and dtau > 0.0:
            src = src * self._continuum_factor(rho, t_em)
            lk = self.lines
            if lk.recipe == 1:
                lsrc, xyz_lines, fade = self._locked_source(rho, t_em, g, mid, tag)
                if lk.drama > 0.0:  # tint the blackbody toward the lines' colour (no light)
                    src[:3] = drama_tint(src[:3], xyz_lines, lk.drama * (1.0 - fade))
                return src + lk.gain * neb_line * path_static * doppler * lsrc / dtau, dtau
            src = (
                src + neb_line * self._line_source(rho, t_em, g, path_static * doppler, mid) / dtau
            )
        return src, dtau

    def disc_source_and_tau(self, x, e):
        """(source (4,), optical depth) of the surface disc where the ray step along e crosses
        its plane at x, or None outside the disc (physics.steady_disc slab notes): blackbody
        at g T(r) seen from the camera (redshift with the disc gas on prograde circular
        orbits about the normal, Kerr speeds with spin), tau = tau_perp x path factor /
        |cos i| (steady_disc.slab_optical_depth)."""
        d = self.disc
        x = np.asarray(x, float)
        r = float(np.sqrt(x @ x))
        if r <= 2.0:
            return None
        t_d, tau_p = d.at(r)
        if t_d <= 0.0 or tau_p <= 0.0:
            return None
        n = np.asarray(d.normal, float)
        along = np.cross(n, x / r)
        along = along / np.sqrt(along @ along)
        gb = float(circular_gamma_beta_kerr(r, self.spin)) * along
        if self.spin > 0.0:
            n_light = -static_frame_direction_kerr(x, e, self.spin)
            g = float(redshift_factor_kerr(x, gb, n_light, self.spin, self.f_cam))
        else:
            n_light = -static_frame_direction(x, e)
            g = float(redshift_factor(r, gb, n_light, self.r_cam))
        path_factor = float(gas_frame_path_factor(gb, n_light))
        tau = float(slab_optical_depth(tau_p, float(e @ n), path_factor))
        if self.near_fade > 0.0:  # look_fade near the camera (gas_march.wgsl disc_cross)
            dc = x - np.asarray(self.cam_pos, float)
            tau *= look_fade(1.0, float(np.sqrt(dc @ dc)), 0.0, self.near_fade)
        t_obs = g * t_d
        src = np.zeros(4)
        src[:3] = blackbody_xyz_lut(t_obs, self.log_t, self.log_chroma)
        src[3] = bolometric_intensity_si(t_obs)
        return src, tau

    def _continuum_factor(self, rho, t_em):
        mix = self.lines.continuum_mix
        return (1.0 - mix) + mix * float(thin_emission_fraction(rho, t_em))

    def _line_source(self, rho, t_em, g, path_gas, mid=None):
        """Observed line radiance of the step (X, Y, Z, bolometric) [W m^-2 sr^-1]: g^4 j over
        the gas-frame path (physics/emission_lines.py), times the gain. The caller divides by
        dtau so that transfer_step's S (1 - e^-dtau) gives j path (1 - e^-dtau) / dtau. With
        variety, the tags at ``mid`` are scaled by exp(variety tag_noise) (capped at 1)."""
        lk = self.lines
        x_o3, x_ns = lk.x_o3, lk.x_ns
        if lk.variety > 0.0 and mid is not None:
            n = tag_noise(mid, lk.variety_scale, noise_waves(), lk.variety_octaves)
            x_o3 = min(x_o3 * float(np.exp(lk.variety * n[0])), 1.0)
            x_ns = min(x_ns * float(np.exp(lk.variety * n[1])), 1.0)
        j = line_emission_code(
            rho, t_em, lk.x_h, x_o3, x_ns, lk.tables, n_sat=lk.n_sat, n_cap=lk.n_cap,
            t_fade=lk.t_fade, fade_power=lk.fade_power,
        )  # fmt: skip
        out = np.zeros(4)
        out[:3] = lines_to_xyz(j, g, lk.lam, lk.cmf)
        out[3] = g**4 * float(np.sum(j))
        return lk.gain * path_gas * out

    def _locked_source(self, rho, t_em, g, mid, tag=None):
        """Round 7 locked recipe (LineLook notes): (X, Y, Z, bolometric) per code length before
        gain and path, the lines' observed XYZ before dust (for the drama tint), and the hot
        fade at t_em."""
        lk = self.lines
        r_o3, r_n2 = lk.o3_base, 0.5 * (lk.n2_lo + lk.n2_hi)
        a_v = lk.dust
        if lk.variety > 0.0 and mid is not None:
            n = tag_noise(mid, lk.variety_scale, noise_waves(), lk.variety_octaves)
            w = float(smooth_weight(n[0], lk.teal_share, 3.0 * lk.variety))
            if lk.tags and tag is not None:  # N4: the gas's own colour tag
                w = min(max(tag, 0.0), 1.0)
            r_o3 = lk.o3_base + (lk.o3_teal - lk.o3_base) * w
            r_n2 = lk.n2_lo + (lk.n2_hi - lk.n2_lo) / (1.0 + math.exp(-lk.variety * n[1]))
            if a_v > 0.0:
                nd = tag_noise(mid, lk.variety_scale, noise_waves_ext(), lk.variety_octaves)
                a_v = a_v * math.exp(lk.variety * nd[DUST_PATTERN])
        elif lk.tags and tag is not None:  # N4 without the space patterns
            r_o3 = lk.o3_base + (lk.o3_teal - lk.o3_base) * min(max(tag, 0.0), 1.0)
        j = locked_emission_code(rho, t_em, r_o3, r_n2, lk.tables, n_sat=lk.n_sat, x_h=lk.x_h,
                                 s2_per_n2=lk.s2_per_n2, r_he1=lk.he1_ratio, t_fade=lk.t_fade,
                                 fade_power=lk.fade_power)  # fmt: skip
        xyz = lines_to_xyz(j, g, lk.lam, lk.cmf, EXT_LINE_WAVE_NM)
        out = np.zeros(4)
        out[:3] = xyz
        out[3] = g**4 * float(np.sum(j))
        n_h = float(hydrogen_density_cm3(rho))
        n_line = min(n_h, lk.n_sat) if lk.n_sat > 0.0 else n_h
        if a_v > 0.0:
            a_eff = float(dust_av_thin_capped(a_v, n_h, lk.n_reference, lk.av_max))
            jd = j * dust_transmission(lk.tables["ext_a_over_av"], a_eff)
            xyz_d = lines_to_xyz(jd, g, lk.lam, lk.cmf, EXT_LINE_WAVE_NM)
            back = lk.albedo * (xyz[1] - xyz_d[1])  # luminance dust takes, partly returned
            out[:3] = xyz_d + back * D65_XYZ
            out[3] = g**4 * float(np.sum(jd)) + back
        if lk.scatter > 0.0:
            y_s = float(scattered_light_y(xyz[1], n_line, lk.n_reference, lk.scatter))
            out[:3] += y_s * reflection_chroma()
            out[3] += y_s
        return out, xyz, float(hot_fade(t_em, lk.t_fade, lk.fade_power))


# ---------------------------------------------------------------- sampling


def _trilinear(arr, fi, fj, fk, wrap_k):
    """Trilinear interpolation of arr at fractional indices (cell centres at integers).

    i and j are clamped to the array; k wraps if wrap_k (phi), else is clamped.
    """
    n0, n1, n2 = arr.shape
    i0 = int(np.floor(fi))
    j0 = int(np.floor(fj))
    k0 = int(np.floor(fk))
    ti, tj, tk = fi - i0, fj - j0, fk - k0
    out = 0.0
    for di, wi in ((0, 1.0 - ti), (1, ti)):
        ii = min(max(i0 + di, 0), n0 - 1)
        for dj, wj in ((0, 1.0 - tj), (1, tj)):
            jj = min(max(j0 + dj, 0), n1 - 1)
            for dk, wk in ((0, 1.0 - tk), (1, tk)):
                kk = (k0 + dk) % n2 if wrap_k else min(max(k0 + dk, 0), n2 - 1)
                out += wi * wj * wk * float(arr[ii, jj, kk])
    return out


def sample_log(tex: Texture, p):
    """(rho, rho (T/T_REF)^4) of the log grid at point p; zero outside r_min..r_max."""
    g = tex.grid
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    r = math.sqrt(x * x + y * y + z * z)
    if not (g.r_min <= r <= g.r_max):
        return 0.0, 0.0
    fi = math.log(r / g.r_min) / g.dlnr - 0.5
    fj = math.acos(min(max(z / r, -1.0), 1.0)) / g.dth - 0.5
    fk = (math.atan2(y, x) % (2.0 * math.pi)) / g.dph - 0.5
    return _trilinear(tex.rho, fi, fj, fk, True), _trilinear(tex.rho_t4, fi, fj, fk, True)


def _box_weight(b: CartesianBox, p):
    """Weight of the box at p: 1 inside, falling linearly to 0 over BLEND_CELLS at the faces."""
    inner = np.min(0.5 * b.size - np.abs(p - np.asarray(b.centre, float)))  # distance to a face
    return float(np.clip(inner / (BLEND_CELLS * b.dx), 0.0, 1.0))


def sample_box(tex: Texture, p):
    b = tex.grid
    f = (p - b.lo) / b.dx - 0.5
    return (
        _trilinear(tex.rho, f[0], f[1], f[2], False),
        _trilinear(tex.rho_t4, f[0], f[1], f[2], False),
    )


def _split(textures):
    """(log-grid texture, boxes, brick texture or None) of a texture list."""
    bricks = [t for t in textures[1:] if isinstance(t, BrickTexture)]
    boxes = [t for t in textures[1:] if not isinstance(t, BrickTexture)]
    if len(bricks) > 1:
        raise ValueError("at most one brick texture")
    return textures[0], boxes, (bricks[0] if bricks else None)


def sample(textures, p):
    """Fields at p from the finest grid there: boxes (listed finest first) blended into the log
    grid, plus the sparse bricks if present. ``textures``: the log-grid texture first (or
    None), then box textures and/or one bricks.BrickTexture. Bricks hold particles the log grid
    does not (each particle is deposited once), so their fields simply add (no blending)."""
    base, boxes, bricks = _split(textures)
    lr, lt = sample_log(base, p) if base is not None else (0.0, 0.0)
    if bricks is not None:
        br, bt = sample_bricks(bricks, p)
        lr, lt = lr + br, lt + bt
    for tb in boxes:
        w = _box_weight(tb.grid, p)
        if w > 0.0:
            br, bt = sample_box(tb, p)
            return w * br + (1.0 - w) * lr, w * bt + (1.0 - w) * lt
    return lr, lt


def _trilinear_vec(arr, fi, fj, fk, wrap_k):
    """_trilinear of each component of arr (..., 3)."""
    return np.array([_trilinear(arr[..., c], fi, fj, fk, wrap_k) for c in range(arr.shape[-1])])


def _n_vel(tex) -> int:
    """Components of a texture's rho_gb (3, or 4 with the N4 tag)."""
    return 3 if tex.rho_gb is None else tex.rho_gb.shape[-1]


def sample_log_rho_gb(tex: Texture, p):
    g = tex.grid
    if tex.rho_gb is None:
        return np.zeros(3)
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    r = math.sqrt(x * x + y * y + z * z)
    if not (g.r_min <= r <= g.r_max):
        return np.zeros(_n_vel(tex))
    fi = math.log(r / g.r_min) / g.dlnr - 0.5
    fj = math.acos(min(max(z / r, -1.0), 1.0)) / g.dth - 0.5
    fk = (math.atan2(y, x) % (2.0 * math.pi)) / g.dph - 0.5
    return _trilinear_vec(tex.rho_gb, fi, fj, fk, True)


def sample_box_rho_gb(tex: Texture, p):
    if tex.rho_gb is None:
        return np.zeros(3)
    f = (p - tex.grid.lo) / tex.grid.dx - 0.5
    return _trilinear_vec(tex.rho_gb, f[0], f[1], f[2], False)


def sample_rho_gb(textures, p):
    """rho x gamma beta (3,) at p, combined from the grids exactly as ``sample`` combines rho
    (so rho_gb / rho is the mass-weighted gamma beta of the gas there); (4,) with the N4 tag
    (rho x tag last) when the textures carry it."""
    base, boxes, bricks = _split(textures)
    lv = sample_log_rho_gb(base, p) if base is not None else np.zeros(3)
    if bricks is not None:
        lv = lv + sample_bricks_rho_gb(bricks, p)
    for tb in boxes:
        w = _box_weight(tb.grid, p)
        if w > 0.0:
            return w * sample_box_rho_gb(tb, p) + (1.0 - w) * lv
    return lv


def cell_size(textures, p):
    """Local cell size of the finest grid at p (box dx; the bricks' dx where p's home brick is
    allocated, if finer; else r min(dln r, dth) on the log grid)."""
    base, boxes, bricks = _split(textures)
    for tb in boxes:
        b = tb.grid
        c, half = b.centre, 0.5 * b.size
        if all(abs(float(p[a]) - c[a]) <= half for a in range(3)):
            return b.dx
    g = base.grid
    r = max(math.sqrt(float(p[0]) ** 2 + float(p[1]) ** 2 + float(p[2]) ** 2), g.r_min)
    size = r * min(g.dlnr, g.dth)
    if bricks is not None and home_allocated(bricks, p):
        size = min(size, bricks.lattice.dx)
    return size


def brick_step_limit(textures, p, e):
    """Longest step from p along e allowed by the bricks (inf where there are none): inside the
    box holding the bricks, a point whose home brick is empty steps no further than just past
    that brick's far face, so no allocated brick is jumped over (bricks.py); from outside the
    box, the step ends just inside its face."""
    bricks = _split(textures)[2]
    if bricks is None or not len(bricks.keys):
        return math.inf
    dx = bricks.lattice.dx
    if np.all(p >= bricks.box_lo) and np.all(p < bricks.box_hi):
        if home_allocated(bricks, p):
            return math.inf  # cell_size already holds the step to STEP_FRACTION dx
        return exit_distance(p, e, dx)
    t = entry_distance(p, e, bricks.box_lo, bricks.box_hi)
    return t + EXIT_EPS * dx if math.isfinite(t) else math.inf


# ---------------------------------------------------------------- marching


KERR_F_MAX = 0.99  # spinning hole: gas only where f < this (static lapse > 0.1)


def march_segment(textures, model, a, b, intensity=0.0, transmission=1.0, curved=False,
                  spin: float = 0.0, neb=None):  # fmt: skip
    """March the straight segment a -> b (front to back) and return (I, T, n_steps), or with
    ``neb`` (the 3D nebula's light so far, (3,); needs model.nebula) (I, T, n_steps, neb).

    Each sub-step is at most STEP_FRACTION x the local cell size at both its start and its
    end (cells shrink toward the hole), sampled at its midpoint. ``curved``: optical depth
    uses the static observer's proper length of each sub-step around the hole
    (physics.geodesics.schw_static_proper_length) instead of its flat length.

    With a Phase 9 model (``model.relativistic``) the intensity is an array of
    ``model.channels`` (start it at zeros), and each step also samples the gas velocity and
    passes the step's direction to the model.

    The 3D nebula (``neb`` given): each sub-step is also at most nebula_volume.step_limit at
    its start, and after the step's gas the nebula's light and absorption are added
    (nebula_volume.nebula_step at the same midpoint), before the surface disc.
    """
    rel = getattr(model, "relativistic", False)
    vol = None
    if neb is not None:
        from nebula.render import nebula_layers, nebula_volume

        vol = model.nebula[0]
        drag = model.nebula[2] if len(model.nebula) > 2 else None  # render/nebula_drag.py
        # the painted layers (render/nebula_layers.py) or the baked volume: the same steps
        nv = nebula_layers if isinstance(vol, nebula_layers.Layers) else nebula_volume
        neb = np.asarray(neb, float)
    if rel and np.ndim(intensity) == 0:
        intensity = np.full(model.channels, float(intensity))
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    seg = b - a
    length = float(np.sqrt(seg @ seg))
    if length == 0.0:
        return (intensity, transmission, 0) if vol is None else (intensity, transmission, 0, neb)
    e = seg / length
    # round 8 surface disc: where this segment crosses the disc's plane (in its sub-step, after
    # that sub-step's gas; the shader does the same)
    s_disc = -1.0
    if rel and getattr(model, "disc", None) is not None:
        frac = plane_crossing(a, b, model.disc.normal)
        if np.isfinite(frac):
            s_disc = frac * length
    s = 0.0
    n = 0
    while s < length and transmission >= T_STOP:
        p = a + s * e
        ds = min(STEP_FRACTION * cell_size(textures, p), length - s)
        ds = min(ds, STEP_FRACTION * cell_size(textures, p + ds * e))
        ds = min(ds, brick_step_limit(textures, p, e))
        if vol is not None:
            ds = min(ds, nv.step_limit(vol, p, drag))
        mid = p + 0.5 * ds * e
        lr, lt = sample(textures, mid)
        r_mid = float(np.sqrt(mid @ mid))
        # A step with no gas changes nothing; skipping it also avoids 0 x infinity when a
        # captured ray's last step ends exactly on the horizon, where the proper length
        # diverges (r_mid = 2 happens in float32 on the GPU).
        deep = spin > 0.0 and float(metric_parts(mid, spin)[1]) >= KERR_F_MAX  # ergosphere
        if lr > (RHO_MIN_COLOUR if rel else 0.0) and (not curved or r_mid > 2.0) and not deep:
            path = ds
            if curved:
                q = p + ds * e
                dr = float(np.sqrt(q @ q) - np.sqrt(p @ p))
                path = float(schw_static_proper_length(ds, dr, r_mid))
            haze, near = getattr(model, "haze_cut", 0.0), getattr(model, "near_fade", 0.0)
            if haze > 0.0 or near > 0.0:  # look cheats (look_fade); 1 when both are off
                dc = mid - np.asarray(model.cam_pos if near > 0.0 else mid, float)
                path *= look_fade(lr, float(np.sqrt(dc @ dc)), haze, near)
            if rel:
                src, dtau = model.source_and_dtau(mid, e, lr, lt, sample_rho_gb(textures, mid),
                                                  path)  # fmt: skip
            else:
                src, alpha = model.source_and_absorption(lr, lt)
                dtau = alpha * path
            if dtau > 0.0:
                intensity, transmission = transfer_step(intensity, transmission, src, dtau)
        if vol is not None:
            neb, transmission = nv.nebula_step(vol, mid, ds, neb, transmission,
                                                          drag)  # fmt: skip
        if s <= s_disc < s + ds:
            hit = model.disc_source_and_tau(a + s_disc * e, e)
            if hit is not None and hit[1] > 0.0:
                intensity, transmission = transfer_step(intensity, transmission, *hit)
        s += ds
        n += 1
    if vol is not None:
        return np.asarray(intensity, float), float(transmission), n, neb
    if rel:
        return np.asarray(intensity, float), float(transmission), n
    return float(intensity), float(transmission), n


def march_polyline(textures, model, points):
    """March a ray given as points from the camera outward (front to back); returns (I, T).

    Step 3 feeds the points of a bent light ray; here they may be any polyline."""
    intensity, transmission = 0.0, 1.0
    for a, b in zip(points[:-1], points[1:], strict=True):
        intensity, transmission, _ = march_segment(textures, model, a, b, intensity, transmission)
        if transmission < T_STOP:
            break
    return intensity, transmission
