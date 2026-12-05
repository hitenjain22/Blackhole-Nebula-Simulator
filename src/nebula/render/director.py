"""Camera and shots (phases/phase-08-gas-rendering.md 8.5): a shot file (TOML) -> the list of
frames (video time, simulation time, camera, exposure), computed once, checked, and saved.

Shot file layout (all times in video seconds unless named ``day``):

    name = "orbit_pass"
    fps = 24
    duration = 12.0
    width = 640                 # render settings
    height = 360
    n_sub = 1
    kappa = 1e7

    [[sources]]                 # snapshot runs in time order (8.2)
    run = "R6.1_100k_ph"
    to_day = 96.385             # optional day range of this source (inclusive)
    [[sources]]
    run = "dense_B192"          # e.g. a dense re-run of the hero stretch
    from_day = 96.385
    ease_days = 0.3             # optional: a different run from the one before; spread the
                                # jump between them over this many days (render.junctions)

    [targets.stream]            # named moving targets (besides "hole" and [x, y, z] points)
    type = "group"              # centre of the n particles nearest the hole at pick_day
    n = 2000
    pick_day = 97.0
                                # or type = "com": centre of all gas present

    [[camera]]                  # keyframes; at least one
    t = 0.0
    r = 60.0                    # distance from `around` (GM/c^2)
    elev = 20.0                 # degrees above the x-y plane (|elev| <= 80)
    az = 0.0                    # degrees round z; written unwrapped (0, 180, 360 = a full turn)
                                # or instead of elev/az: dir = [x, y, z], the direction from
                                # `around` to the camera (any, also over the poles; a shot with
                                # any dir key follows render.camera_path.direction_curve)
    around = "hole"             # target the position is measured from (default "hole")
    look_at = "hole"            # target the camera looks at (default "hole")
    vfov = 60.0                 # vertical field of view, degrees

    [camera_roll]               # optional: inside [free_from, free_to] (video s) the camera's
    free_from = 78.0            # up vector is carried along the path (parallel transport,
    free_to = 108.0             # render.camera_path): the camera may pass over the poles and
    blend = 2.0                 # the horizon rolls smoothly; outside, up = world z as before,
                                # with smooth hand-overs of `blend` s at both ends

    [camera_speed]              # optional, with dir keys: inside [from, to] (two key times,
    from = 78.0                 # video s) the camera moves along a smooth (C2) curve through
    to = 103.0                  # the keys at a steady angular speed, easing from its arrival
    ease_in = 4.0               # speed over ease_in s and into its leaving speed over the last
    ease_out = 3.0              # ease_out s (camera_path.retime; Hiten 2026-11-24: no stops)

    [[time]]                    # time warp keyframes: video t -> simulation day, increasing
    t = 0.0
    day = 96.4

    [[exposure]]                # optional: brightness change of the gas in photographic stops
    t = 0.0
    stops = 0.0

    colour = "true"             # optional (top level): "true" = Phase 9 true colour (blackbody
                                # at g T, Doppler and gravitational shifts); default "grey"
                                # (Phase 8 placeholder fire ramp)

    [grid]                      # optional: the global log-spherical grid (gasgrid.py defaults)
    r_max = 8000.0              # rays march out to r_max: must exceed the camera and the gas
    nr = 230                    # shown (8.3: "5,000 for early shots")

    [bricks]                    # optional (not with boxes): sparse fine grid for thin gas
    dx = 1.0                    # (render/bricks.py); cell size and outer radius of the fine
    r_fine = 1000.0             # region

    [auto_exposure]             # optional: smooth automatic exposure over the shot
    every = 1.0                 # probe frames every this many seconds
    smooth = 4.0                # Gaussian smoothing width (s): no sudden changes
    strength = 0.75             # fraction of the change compensated (1 = fully)

    [[boxes]]                   # optional, at most 2: detail boxes of fixed size whose centre
    around = "cloud"            # follows a target (8.3 item 2); n^3 cells
    size = 400.0                # or size_by_day = [[day, size], ...]: a box that grows with
    n = 160                     # the gas (log size, monotone cubic in day; n fixed, so the
                                # cells are finest while the gas is small)

How the path is made smooth: r (as log r), elev, az, vfov, the time warp and the exposure are
each interpolated through their keyframes with monotone cubic (PCHIP) curves. They are smooth
(continuous slope, so no sudden turns) and never overshoot: between two keyframes a value
stays between their values. So r never dips below the smaller keyframe r, and the time warp is
increasing when its keyframes are. When `around` or `look_at` changes between two keyframes the
two targets are blended with a smoothstep weight (zero slope at both ends); when all of a
shot's look-at (or around) targets are fixed points, they are joined by one monotone cubic
instead (no pause at each keyframe). Moving targets are
PCHIP tracks through their position at each snapshot.

Rules checked before any rendering (8.5): camera at r >= 6 from the hole (checked on a grid 8x
finer than the frames), never looking (nearly) straight along the z axis (the camera's up
vector would be undefined and the picture would spin), all simulation times inside the
sources' snapshot range, keyframe times inside the shot and strictly increasing, the camera
and every detail box inside the grid (rays start at the camera and end at r_max), at most two
boxes (the GPU marcher's limit).
"""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from nebula import units
from nebula.physics.orbits import isco_radius
from nebula.render.bricks import BrickLattice
from nebula.render.camera import Camera
from nebula.render.camera_path import (
    direction_curve,
    retime,
    smooth_direction_curve,
    transported_up,
)
from nebula.render.gasgrid import LogSphericalGrid

CODE_DAY = units.DAY / units.BlackHoleUnits().time_s  # one day in code time (GM/c^3)
R_CAMERA_MIN = 6.0  # 8.5: camera stays at r >= 6
ELEV_MAX = 80.0  # keyframe elevation limit (degrees)
MAX_BOXES = 2  # shaders/gas_march.wgsl samples box0 and box1
CAMERA_GRID_FRACTION = 0.9  # camera within 0.9 r_max: rays start inside the grid
VERTICAL_LIMIT = 0.985  # |forward . z| above this: the up vector is too close to the view
CHECK_OVERSAMPLE = 8


# [stars] settings and defaults (final render, DECISIONS 2026-11-19). mode "cube": Phase 2's
# star cube map; "points": pinpoint stars (render/point_stars.py), the cube keeps the Milky Way
# band only. A star of magnitude mag_ref shows at display level ``brightness`` (before the tone
# curve) when unlensed; fluxes are compressed as (F / F_ref)^gamma (gamma 1: true ratios).
# band_exposure: fixed exposure of the band (None: the automatic star exposure).
# size_deg: each star's own size (Gaussian sigma on the sky, degrees; 0: exact points). Far below
# a pixel it still shows as a point, but the hole's magnification stretches it into arcs.
# ref_height (points; Hiten 2026-11-30: the stars of low-res previews were a blanket of dots):
# below this frame height each star is shown as in a ref_height frame scaled down (its light
# shared over the bigger pixel: display level x (H / ref_height)^2), so previews look like the
# final; at ref_height and above, unchanged. 0 = off (every height as at full size).
STAR_SETTINGS = {"mode": "cube", "n_stars": 100_000, "brightness": 1.0, "gamma": 1.0,
                 "ref_height": 1080,
                 "mag_ref": 1.0, "band_exposure": None, "size_deg": 0.0,
                 "band_style": "classic", "band_colour": 1.0,
                 "band_palette": "warm", "backdrop": "none", "backdrop_brightness": 2.0,
                 "backdrop_centre": [85.0, -20.0], "backdrop_size": 45.0,
                 "backdrop_teal": 0.0, "backdrop_dust": 1.0, "backdrop_saturation": 0.7,
                 "backdrop_seed": 11, "backdrop_aspect": 0.6, "backdrop_angle": 0.0,
                 "backdrop_trail": [], "backdrop_trail_width": 3.0, "backdrop_knot": 0.0,
                 "backdrop_knot_width": 4.0, "backdrop_knot_white": 0.6,
                 "backdrop_knot_at": [], "backdrop_clarity": 0.0, "backdrop_edge_lobe": 0.0,
                 "backdrop_edge_width": 6.0, "backdrop_edge_soft": 2.0,
                 "backdrop_edge_margin": 1.5, "backdrop_edge_rag": 0.0}  # fmt: skip
# backdrop_edge_* (Hiten 2026-12-04: the ball "needs to come from the left most edge of the
# nebula"): the cloud cut just past the ball (backdrop_knot_at) along a soft, ragged edge that
# recedes by edge_lobe deg beside it (backdrop.BackdropConfig edge_*; 0 = no cut)
# band_style "classic" (milestone) or "galaxy" (bulge, dust lanes, star clouds, faint colours;
# starfield.galaxy_band); band_colour: scales the galaxy band's faint colours (0 = grey)
# backdrop "nebula" (Hiten 2026-11-27): the painted backdrop nebula baked into the sky
# (render/backdrop.py; labelled cheat); backdrop_brightness: its level relative to the band;
# backdrop_centre [azimuth, elevation] degrees; backdrop_size: Gaussian sigma (degrees);
# backdrop_teal: more (+) / less (-) oxygen glow; backdrop_dust: dark lanes; backdrop_saturation
# 0-1: colour strength; backdrop_seed: the pattern; backdrop_aspect (short / long axis) and
# backdrop_angle (deg): the one connected cloud's shape; backdrop_trail [[az, elev], [az, elev]]
# (or []): a streaky wake from the cloud along that path on the sky (the infalling gas's path in
# the opening, so it looks torn out of the cloud), backdrop_trail_width (deg)
# backdrop_knot (0 = none), _knot_width (deg), _knot_white (0-1): a glow where the wake leaves
# the cloud, pulled toward white to match the infalling gas there (Hiten 2026-11-27)
# backdrop_knot_at [az, elev] (or []: the wake's start): where the knot sits (the blob's start)
# backdrop_clarity 0-1: crisper cloud (backdrop.clear_look: less grey veil, darker fill;
# Hiten 2026-11-27, the background as in the clarity-graded still of frame 2376)


# [gas] look settings (render/gas_look.py; DECISIONS 2026-11-19): h_scale (smoothing length
# factor for drawing), shutter (motion blur, fraction of the frame interval; 0 = none),
# blur_samples (copies per particle while blurring).
GAS_SETTINGS = {"h_scale": 1.0, "shutter": 0.0, "blur_samples": 6, "ring_rays": 0}
# ring_rays: rays per side on photon-ring pixels (render/ring_samples.py; 0 = off). 8 (64 rays)
# turns the dotted 1-px ring into a continuous line but costs ~6 min per 720p frame on the Mac
# (~15 ms per near-critical ray); off by default until the plunging-gas gap is fixed.

# [disc]: the render-time inner accretion disc (render/inner_disc.py; DECISIONS 2026-11-20); on
# when the section is present. r_in: inner edge (None: the ISCO of the shot's spin, 6 without
# spin, 2.32 at spin 0.9); edge: the
# annulus [R1, R2] at the torus's inner edge that feeds it; r_ref: where the disc matches the
# measured edge gas; taper: [R0, R1] the disc fades out between (handing over to the torus);
# smooth_days: full width of the time average of the feed; spacing: particle spacing in units
# of the thickness H; stripes: amplitude of the ring stripes (0 = none); seed: stripe pattern.
# [nebula_volume] (Hiten 2026-11-30: the gas must come out of the painted nebula itself;
# render/nebula_volume.py, DECISIONS 2026-11-30): the painted backdrop's recipe ([stars]
# backdrop_* settings) baked into a real 3D slab seen from ``eye`` (empty: this shot's camera at
# t = 0, where the painting was designed from), the painted copy taken off the sky. front /
# depth / edge: the slab in front of / behind the blob's start ``blob`` and its soft edge;
# voxel / voxel_depth: voxel sizes across / along the line of sight (GPU memory ~ 1 / voxel^2
# voxel_depth: 24 / 60 is ~350 MB); stretch, gain: crispness (nebula_volume.VolumeConfig);
# clarity: backdrop.clear_look strength for its light.
# drag (Hiten 2026-11-30: the ball must be part of the nebula, stretching off it, gooey, no snap;
# render/nebula_drag.py): the cloud drags the nebula out with it; drag_sigma: the flow's reach;
# drag_fade [from, to]: material moved that far fades out; drag_stop_day: the flow stops.
NEBULA_VOLUME_SETTINGS = {"on": 1, "eye": [], "blob": [5000.0, 0.0, 0.0], "front": 300.0,
                          "depth": 4000.0, "edge": 600.0, "voxel": 24.0, "voxel_depth": 60.0,
                          "stretch": 1.5, "gain": 0.71, "clarity": 1.3, "drag": 0,
                          "drag_sigma": 300.0, "drag_fade": [1500.0, 4000.0],
                          "drag_stop_day": 92.0, "arm": 0, "arm_root": [34.0, -12.0, 1000.0],
                          "arm_bend": [0.0, 0.0, 0.0], "arm_r_root": 600.0, "arm_r_tip": 110.0,
                          "arm_gain": 1.0, "arm_carve": 8.0, "knot_gain": 1.0,
                          "arm_wobble": 0.0, "model": "painted", "layers_spacing": 1500.0,
                          "layers_width": 700.0, "layers_texel": 0.09, "layers_ball_sheet": 0,
                          "layers_wave": 0.0, "layers_thick": 0.0,
                          "layers_wave_deg": 4.0}  # fmt: skip
# model "layers" (Hiten 2026-12-04: the old pink painting "exactly but just make it 3D";
# render/nebula_layers.py): the painting's own layers as thin sheets round the eye, the first
# holding the blob; layers_spacing / layers_width (code lengths) / layers_texel (deg);
# layers_ball_sheet (which sheet holds the blob), layers_wave / _thick / _wave_deg (folds and
# thickness, nebula_layers.LayersConfig); only eye,
# blob and the drag settings of this table apply, the look is the [stars] backdrop's.
# model: "painted" (the painted backdrop's recipe, nebula_volume.py) or "hii" (Nebula v2: the
# star-lit nebula of render/nebula_hii.py, its settings in the shot's [nebula_hii] table: any
# nebula_hii.HiiConfig field; voxel / voxel_depth / clarity / drag / eye still from here).
# arm (Hiten 2026-11-30: the ball at the tip of a nebula arm reaching out): arm_root [az, elev,
# distance behind the blob] (az, elev from the eye), arm_bend: control point offset, radii at the
# root and tip, arm_gain: brightness, arm_carve (deg): the body cut away round the blob
# (nebula_volume.VolumeConfig); knot_gain: the painted knot's glow round the blob x this.
DISC_SETTINGS = {"r_in": None, "edge": [40.0, 60.0], "r_ref": 50.0, "taper": [35.0, 50.0],
                 "smooth_days": 10.0, "spacing": 0.6, "stripes": 0.35, "seed": 7,
                 "temperature": 1.0, "density": 1.0, "t_stripes": 0.0,
                 "mode": "particles", "tau": 0.5, "fine_rings": 0.0}  # fmt: skip
# mode "surface" (round 8; Hiten 2026-11-24 "more put together and crisp"): the disc as a thin
# emitting slab crossed by the rays (inner_disc.disc_surface, march / gas_march.wgsl DISC):
# tau = its largest vertical optical depth, fine_rings = fine ring texture (0.6-3% of r);
# temperature, stripes, t_stripes, taper, r_ref, edge as for the particles
# [nebula]: Phase 14 N1 emission-line colours (march.LineLook; DECISIONS 2026-11-23); on when the
# section is present (true colour with opacity "thermal" only). gain: line glow; continuum_mix:
# 0 = today's continuum, 1 = the thin-gas continuum; x_h, x_o3, x_ns: ionization tags (uniform
# until N4); n_cap [cm^-3], t_fade [K], fade_power: line model; saturation: colour richness of
# the gas in the final picture (1 = as rendered; gas_frames.compose_colour). Labelled look knobs.
NEBULA_SETTINGS = {"gain": 1.0, "continuum_mix": 0.0, "x_h": 1.0, "x_o3": 0.03, "x_ns": 0.3,
                   "n_cap": 1e3, "t_fade": 4e4, "fade_power": 8.0, "saturation": 1.0,
                   "variety": 0.0, "variety_scale": 300.0, "n_sat": 0.0,
                   "variety_octaves": 1, "dust": 0.0, "agx": 0, "punchy": 0.0,
                   "bloom": 0.0, "recipe": 0, "o3_base": 0.5, "o3_teal": 2.0,
                   "teal_share": 0.2, "n2_lo": 0.1, "n2_hi": 0.5, "s2_per_n2": 0.5,
                   "he1_ratio": 0.1, "scatter": 0.0, "n_ref": 0.0, "albedo": 0.0,
                   "av_max": 1.0, "drama": 0.0, "blue": 0.0, "tags": 0,
                   "tag_scale": 60.0, "haze_cut": 0.0, "near_fade": 0.0,
                   "neb_gain": 0.0, "neb_tint": 0.0}  # fmt: skip
# neb_tint 0-1 (Hiten 2026-11-30: the ball must look like a part of the nebula until it is
# stretched and heated): the gas graded toward the 3D nebula's own colour where the cloud
# starts (nebula_volume.colour_at; the painted pink without [nebula_volume]) at each pixel's
# own luminance (tone.blue_grade); 0 = off. Keyable: fade it out as the cloud heats.
# haze_cut [code density], near_fade [code length]: look cheats (march.look_fade; DECISIONS
# 2026-11-27, Hiten "a tad bit less hazy"): gas thinner than haze_cut fades out (gone below a
# tenth of it); gas and the surface disc fade out near the camera (gone within 0.4 near_fade,
# full beyond near_fade); 0 = off. Keyable.
# tags 1 (N4, recipe 1): the teal weight is a colour tag carried with the gas, from smooth
# noise (patches ~tag_scale code lengths) at each particle's position in the story's first
# snapshot (ShotRenderer.particle_tags); 0 = the fixed pattern in space
# recipe 1 and o3_base ... drama: round 7's locked line recipe and its look (march.LineLook)
# display step only (gas_frames.compose_colour, render/tone.py), not the line model:
# agx 0 = Phase 9's luminance filmic curve, 1 = round 7's soft gamut compression + AgX;
# punchy 0-1 (AgX's Punchy look); bloom 0-0.5 (strength; Hiten/research start 0.04)
# blue 0-1: display-step grade toward hot blue-white at the same brightness (colour arc's end)
DISPLAY_SETTINGS = ("saturation", "agx", "punchy", "bloom", "blue", "neb_tint")
# dust (A_V, mag; recipe 1): the emitter's own dust (march.LineLook)
# variety, variety_scale: regional variety of the tags (march.LineLook; a preview of N4)
# temperature, density: scale factors on the matched disc (look; inner_disc.disc_particles);
# t_stripes: ring stripes in temperature


class ShotError(ValueError):
    """A shot file that cannot be rendered as written; the message says what to change."""


# settings [[nebula_keys]] may change over the video (Hiten 2026-11-24's colour arc: early
# colourful haze -> bluer as the gas heats -> blue-white at the end); switches stay fixed
NEBULA_FIXED = ("recipe", "agx", "variety_octaves", "tags", "tag_scale")
NEBULA_KEYABLE = tuple(k for k in NEBULA_SETTINGS if k not in NEBULA_FIXED)


def check_nebula(nb: dict) -> None:
    """Raise ShotError unless the merged [nebula] settings nb (NEBULA_SETTINGS + overrides) are
    valid (also used for each [[nebula_keys]] key)."""
    if not 0.0 <= float(nb["continuum_mix"]) <= 1.0:
        raise ShotError("[nebula]: continuum_mix must be 0-1")
    for key in ("x_h", "x_o3", "x_ns", "neb_tint"):
        if not 0.0 <= float(nb[key]) <= 1.0:
            raise ShotError(f"[nebula]: {key} must be 0-1")
    if min(float(nb[k]) for k in ("gain", "n_cap", "t_fade", "fade_power")) <= 0:
        raise ShotError("[nebula]: gain, n_cap, t_fade and fade_power must be positive")
    if min(float(nb["haze_cut"]), float(nb["near_fade"])) < 0:
        raise ShotError("[nebula]: haze_cut and near_fade must be >= 0 (0 = off)")
    if float(nb["saturation"]) < 0:
        raise ShotError("[nebula]: saturation must be >= 0")
    if float(nb["dust"]) < 0:
        raise ShotError("[nebula]: dust must be >= 0")
    if int(nb["variety_octaves"]) not in range(1, 5):
        raise ShotError("[nebula]: variety_octaves must be 1-4")
    if float(nb["n_sat"]) < 0:
        raise ShotError("[nebula]: n_sat must be >= 0 (0 = no saturation)")
    if float(nb["variety"]) < 0 or float(nb["variety_scale"]) <= 0:
        raise ShotError("[nebula]: variety >= 0 and variety_scale > 0 needed")
    if nb["agx"] not in (0, 1) or not 0.0 <= float(nb["punchy"]) <= 1.0:
        raise ShotError("[nebula]: agx must be 0 or 1 and punchy 0-1")
    if float(nb["punchy"]) > 0 and nb["agx"] != 1:
        raise ShotError("[nebula]: punchy needs agx = 1")
    if not 0.0 <= float(nb["bloom"]) <= 0.5:
        raise ShotError("[nebula]: bloom must be 0-0.5")
    if not 0.0 <= float(nb["blue"]) <= 1.0:
        raise ShotError("[nebula]: blue must be 0-1")
    if nb["tags"] not in (0, 1) or float(nb["tag_scale"]) <= 0:
        raise ShotError("[nebula]: tags must be 0 or 1 and tag_scale > 0")
    if nb["tags"] == 1 and nb["recipe"] != 1:
        raise ShotError("[nebula]: tags need recipe = 1")
    if nb["recipe"] not in (0, 1):
        raise ShotError("[nebula]: recipe must be 0 (tables) or 1 (locked ratios)")
    if not 0.0 <= float(nb["o3_base"]) <= float(nb["o3_teal"]) <= 3.0:
        raise ShotError("[nebula]: need 0 <= o3_base <= o3_teal <= 3")
    if not 0.0 < float(nb["teal_share"]) < 1.0:
        raise ShotError("[nebula]: teal_share must be between 0 and 1")
    if not 0.0 <= float(nb["n2_lo"]) <= float(nb["n2_hi"]) <= 1.0:
        raise ShotError("[nebula]: need 0 <= n2_lo <= n2_hi <= 1")
    for key in ("s2_per_n2", "he1_ratio", "scatter", "n_ref", "av_max"):
        if float(nb[key]) < 0:
            raise ShotError(f"[nebula]: {key} must be >= 0")
    for key in ("albedo", "drama"):
        if not 0.0 <= float(nb[key]) <= 1.0:
            raise ShotError(f"[nebula]: {key} must be 0-1")
    needs_ref = nb["recipe"] == 1 and (float(nb["scatter"]) > 0 or float(nb["dust"]) > 0)
    if needs_ref and float(nb["n_ref"]) <= 0 and float(nb["n_sat"]) <= 0:
        raise ShotError("[nebula]: scatter or dust with recipe 1 needs n_ref or n_sat > 0")


def nebula_at(shot, vt: float) -> dict:
    """The merged [nebula] settings at video time vt: NEBULA_SETTINGS, then [nebula], then each
    setting given in [[nebula_keys]] as a monotone cubic (PCHIP: no overshoot) through the keys
    that set it, constant before the first and after the last."""
    nb = {**NEBULA_SETTINGS, **(shot.nebula or {})}
    for name in NEBULA_KEYABLE:
        pts = [(float(k["t"]), float(k[name])) for k in (shot.nebula_keys or []) if name in k]
        if pts:
            nb[name] = float(_curve([p[0] for p in pts], [p[1] for p in pts])(float(vt)))
    return nb


# ---------------------------------------------------------------- curves


def _curve(ts, values):
    """Monotone cubic through (ts, values); constant for one keyframe. Vectorised in t."""
    ts, values = np.asarray(ts, float), np.asarray(values, float)
    if len(ts) == 1:
        return lambda t: np.full(np.shape(t), values[0])
    f = PchipInterpolator(ts, values, extrapolate=False)
    return lambda t: f(np.clip(t, ts[0], ts[-1]))


def smoothstep(z):
    z = np.clip(z, 0.0, 1.0)
    return z * z * (3.0 - 2.0 * z)


def spherical(r, elev_deg, az_deg):
    """(r, elevation, azimuth) -> Cartesian offset, last axis xyz."""
    e, a = np.radians(elev_deg), np.radians(az_deg)
    return np.stack([r * np.cos(e) * np.cos(a), r * np.cos(e) * np.sin(a), r * np.sin(e)], -1)


# ---------------------------------------------------------------- snapshots and targets


@dataclass
class Timeline:
    """Snapshot files of the shot's sources in time order: (t, path) with t in code time."""

    times: np.ndarray
    paths: list

    @classmethod
    def from_sources(cls, sources, runs_dir: Path) -> "Timeline":
        times, paths = [], []
        for src in sources:
            folder = Path(runs_dir) / src["run"] / "snapshots"
            files = sorted(folder.glob("snap_*.npz"))
            lo = float(src.get("from_day", -np.inf)) * CODE_DAY
            hi = float(src.get("to_day", np.inf)) * CODE_DAY
            tol = 1e-6 * CODE_DAY  # day values written to 3-6 decimals in shot files
            kept = [(t, f) for f in files
                    if lo - tol <= (t := float(np.load(f)["t"])) <= hi + tol]  # fmt: skip
            if not kept:
                raise ShotError(f"source run {src['run']!r}: no snapshots in {folder} within "
                                "its day range")  # fmt: skip
            if times and kept[0][0] < times[-1]:
                raise ShotError(
                    f"source run {src['run']!r} starts at day {kept[0][0] / CODE_DAY:.4f}, "
                    f"before the previous source ends (day {times[-1] / CODE_DAY:.4f}): set "
                    "to_day / from_day so the sources follow each other"
                )
            if times and kept[0][0] == times[-1]:
                times.pop()  # shared junction snapshot (a re-run starts from it): use the new run's
                paths.pop()
            times += [t for t, _ in kept]
            paths += [f for _, f in kept]
        return cls(np.array(times), paths)


def target_track(spec, timeline: Timeline):
    """Position of a moving target as a function of code time: PCHIP through its position at
    every snapshot. spec: {"type": "com"} or {"type": "group", "n": N, "pick_day": D}."""
    kind = spec.get("type")
    if kind not in ("com", "group"):
        raise ShotError(f"target type {kind!r}: use 'com' or 'group'")
    ids = None
    if kind == "group":
        t_pick = float(spec["pick_day"]) * CODE_DAY
        if not timeline.times[0] <= t_pick <= timeline.times[-1]:
            raise ShotError(f"target {spec}: pick_day outside the sources' snapshots")
        k = int(np.argmin(np.abs(timeline.times - t_pick)))
        d = np.load(timeline.paths[k])
        r = np.linalg.norm(d["x"].astype(float), axis=1)
        ids = d["ids"][np.argsort(r)[: int(spec["n"])]]
    pts = []
    for f in timeline.paths:
        d = np.load(f)
        x = d["x"].astype(float)
        if ids is not None:
            x = x[np.isin(d["ids"], ids)]
        if len(x) == 0:
            raise ShotError(f"target {spec}: no particles left in {Path(f).name}")
        pts.append(x.mean(axis=0))
    pts = np.array(pts)
    f = PchipInterpolator(timeline.times, pts, axis=0, extrapolate=False)
    lo, hi = timeline.times[0], timeline.times[-1]
    return lambda t: f(np.clip(t, lo, hi))


# ---------------------------------------------------------------- shot


@dataclass
class Shot:
    name: str
    fps: int
    duration: float
    width: int
    height: int
    n_sub: int
    kappa: float
    sources: list
    targets: dict
    camera: list
    time: list
    exposure: list = field(default_factory=list)
    grid: dict = field(default_factory=dict)
    boxes: list = field(default_factory=list)
    bricks: dict | None = None
    auto_exposure: dict | None = None
    colour: str = "grey"
    fade_out: float = 0.0  # seconds: the whole picture fades to black at the end (fade_factor)
    opacity: str = "constant"  # true colour: "constant" (kappa) or "thermal" (march.py)
    stars: dict | None = None  # [stars]: mode = "points" for pinpoint stars (point_stars.py)
    gas: dict | None = None  # [gas]: drawing look (GAS_SETTINGS)
    disc: dict | None = None  # [disc]: render-time inner disc (DISC_SETTINGS); None = off
    spin: float = 0.0  # hole spin a (Phase 11): Kerr light rays (render_gas spin=) and disc edge
    # spin axis tilt from +z and azimuth from +x, degrees (render/spin_frame.py; the Phantom
    # run's nebula_spin_tilt / nebula_spin_phi; DECISIONS 2026-11-29)
    spin_tilt: float = 0.0
    spin_phi: float = 0.0
    nebula: dict | None = None  # [nebula]: emission-line colours and look knobs (NEBULA_SETTINGS)
    camera_roll: dict | None = None  # [camera_roll]: free up-vector window (camera_path.py)
    camera_speed: dict | None = None  # [camera_speed]: steady-speed window (camera_path.py)
    nebula_keys: list | None = None  # [[nebula_keys]]: colour settings over the video
    nebula3d: dict | None = None  # [nebula3d]: the real 3D nebula arm (render/nebula3d.py)
    # [nebula_volume]: the painted backdrop made 3D (NEBULA_VOLUME_SETTINGS); None = off
    nebula_volume: dict | None = None
    # [nebula_hii]: Nebula v2 settings (render/nebula_hii.HiiConfig) when model = "hii"
    nebula_hii: dict | None = None

    def disc_r_in(self) -> float:
        """The inner disc's inner edge: [disc] r_in, or the ISCO of the shot's spin."""
        r_in = {**DISC_SETTINGS, **(self.disc or {})}["r_in"]
        return isco_radius(self.spin) if r_in is None else float(r_in)

    def log_grid(self) -> LogSphericalGrid:
        return LogSphericalGrid(**self.grid)

    def brick_lattice(self, day: float | None = None) -> BrickLattice | None:
        """The [bricks] lattice; a setting given as <name>_by_day = [[day, value], ...]
        (dx, max_support) steps to each value from its day on (``day`` None: the first
        value)."""
        if self.bricks is None:
            return None
        d = dict(self.bricks)
        for key in [k for k in d if k.endswith("_by_day")]:
            keys = sorted((float(a), float(b)) for a, b in d.pop(key))
            chosen = keys[0][1]
            for when, value in keys:
                if day is not None and day >= when:
                    chosen = value
            d[key.removesuffix("_by_day")] = chosen
        return BrickLattice(**d)

    @classmethod
    def load(cls, path) -> "Shot":
        try:
            d = tomllib.loads(Path(path).read_text())
        except tomllib.TOMLDecodeError as e:
            raise ShotError(f"{path}: not valid TOML ({e})") from e
        missing = [k for k in ("name", "duration", "sources", "camera", "time") if k not in d]
        if missing:
            raise ShotError(
                f"{path}: missing {', '.join(missing)} (top-level settings must come "
                "before the first [section]: TOML puts later keys inside it)"
            )
        shot = cls(
            name=d["name"], fps=int(d.get("fps", 24)), duration=float(d["duration"]),
            width=int(d.get("width", 640)), height=int(d.get("height", 360)),
            n_sub=int(d.get("n_sub", 1)), kappa=float(d.get("kappa", 1e7)),
            sources=d["sources"], targets=d.get("targets", {}), camera=d["camera"],
            time=d["time"], exposure=d.get("exposure", []), grid=d.get("grid", {}),
            boxes=d.get("boxes", []),
            bricks=d.get("bricks"),
            auto_exposure=d.get("auto_exposure"),
            colour=str(d.get("colour", "grey")),
            fade_out=float(d.get("fade_out", 0.0)),
            opacity=str(d.get("opacity", "constant")),
            stars=d.get("stars"),
            gas=d.get("gas"),
            disc=d.get("disc"),
            spin=float(d.get("spin", 0.0)),
            spin_tilt=float(d.get("spin_tilt", 0.0)),
            spin_phi=float(d.get("spin_phi", 0.0)),
            nebula=d.get("nebula"),
            camera_roll=d.get("camera_roll"),
            camera_speed=d.get("camera_speed"),
            nebula_keys=d.get("nebula_keys"),
            nebula3d=d.get("nebula3d"),
            nebula_volume=d.get("nebula_volume"),
            nebula_hii=d.get("nebula_hii"),
        )  # fmt: skip
        shot.validate()
        return shot

    def validate(self):
        if self.duration <= 0 or self.fps <= 0:
            raise ShotError("duration and fps must be positive")
        if self.colour not in ("grey", "true"):
            raise ShotError(f'colour = {self.colour!r}: use "grey" or "true"')
        for src in self.sources:
            if float(src.get("ease_days", 0.0)) < 0:
                raise ShotError(f"[[sources]] {src.get('run')!r}: ease_days must be >= 0")
        if self.opacity not in ("constant", "thermal"):
            raise ShotError(f'opacity = {self.opacity!r}: use "constant" or "thermal"')
        if self.opacity == "thermal" and self.colour != "true":
            raise ShotError('opacity = "thermal" needs colour = "true"')
        if not 0.0 <= self.fade_out <= self.duration:
            raise ShotError(f"fade_out = {self.fade_out}: must be between 0 and the duration")
        try:
            self.log_grid()
        except TypeError as e:
            raise ShotError(f"[grid]: {e}") from e
        if self.bricks is not None:
            if self.boxes:
                raise ShotError("[bricks] and [[boxes]]: use one or the other")
            try:
                lat = self.brick_lattice()
            except TypeError as e:
                raise ShotError(f"[bricks]: {e}") from e
            if lat.dx <= 0 or lat.r_fine <= 0:
                raise ShotError("[bricks]: dx and r_fine must be positive")
            steps = self.bricks.get("max_support_by_day", [])
            if any(len(st) != 2 or float(st[1]) <= 0 for st in steps):
                raise ShotError("[bricks]: max_support_by_day needs [day, positive value] pairs")
            steps = self.bricks.get("dx_by_day", [])
            if any(len(st) != 2 or float(st[1]) <= 0 for st in steps):
                raise ShotError("[bricks]: dx_by_day needs [day, positive value] pairs")
        if self.nebula_volume is not None:
            bad = set(self.nebula_volume) - set(NEBULA_VOLUME_SETTINGS)
            if bad:
                raise ShotError(f"[nebula_volume]: unknown settings {sorted(bad)}")
            nv = {**NEBULA_VOLUME_SETTINGS, **self.nebula_volume}
            if int(nv["on"]):
                if self.colour != "true":
                    raise ShotError('[nebula_volume] needs colour = "true"')
                if {**STAR_SETTINGS, **(self.stars or {})}["backdrop"] == "none":
                    raise ShotError(
                        '[nebula_volume] needs [stars] backdrop = "nebula" (its recipe)'
                    )
                if nv["model"] not in ("painted", "hii", "layers"):
                    raise ShotError('[nebula_volume]: model = "painted", "hii" or "layers"')
                half = nv["layers_width"] * (1 + nv["layers_wave"] + nv["layers_thick"])
                if nv["model"] == "layers" and nv["layers_spacing"] < 2 * half:
                    raise ShotError("[nebula_volume]: layers_spacing must be >= 2 layers_width "
                                    "(1 + layers_wave + layers_thick)")
                if self.nebula_hii is not None:
                    from nebula.render.nebula_hii import HiiConfig

                    bad = set(self.nebula_hii) - set(HiiConfig.__dataclass_fields__)
                    if bad:
                        raise ShotError(f"[nebula_hii]: unknown settings {sorted(bad)}")
                if len(nv["eye"]) not in (0, 3) or len(nv["blob"]) != 3:
                    raise ShotError("[nebula_volume]: eye = [] or [x, y, z]; blob = [x, y, z]")
                for key in ("depth", "edge", "voxel", "voxel_depth", "stretch", "gain"):
                    if float(nv[key]) <= 0:
                        raise ShotError(f"[nebula_volume]: {key} must be positive")
        if self.stars is not None:
            bad = set(self.stars) - set(STAR_SETTINGS)
            if bad:
                raise ShotError(f"[stars]: unknown settings {sorted(bad)}")
            st = {**STAR_SETTINGS, **self.stars}
            if st["mode"] not in ("cube", "points"):
                raise ShotError(f'[stars]: mode = {st["mode"]!r}: use "cube" or "points"')
            if st["band_style"] not in ("classic", "galaxy"):
                raise ShotError('[stars]: band_style must be "classic" or "galaxy"')
            if not 0.0 <= float(st["band_colour"]) <= 3.0:
                raise ShotError("[stars]: band_colour must be 0-3")
            if st["band_palette"] not in ("warm", "cool"):
                raise ShotError('[stars]: band_palette must be "warm" or "cool"')
            if st["backdrop"] not in ("none", "nebula"):
                raise ShotError('[stars]: backdrop must be "none" or "nebula"')
            if len(st["backdrop_centre"]) != 2 or not -90 <= float(st["backdrop_centre"][1]) <= 90:
                raise ShotError("[stars]: backdrop_centre must be [azimuth, elevation -90..90]")
            if min(float(st["backdrop_brightness"]), float(st["backdrop_size"])) <= 0:
                raise ShotError("[stars]: backdrop_brightness and backdrop_size must be positive")
            if float(st["backdrop_dust"]) < 0 or not 0 <= float(st["backdrop_saturation"]) <= 1:
                raise ShotError("[stars]: backdrop_dust >= 0 and backdrop_saturation 0-1 needed")
            if not 0 < float(st["backdrop_aspect"]) <= 1 or float(st["backdrop_trail_width"]) <= 0:
                raise ShotError("[stars]: backdrop_aspect 0-1 and backdrop_trail_width > 0 needed")
            tr = st["backdrop_trail"]
            if len(tr) not in (0, 2) or any(len(p) != 2 for p in tr):
                raise ShotError("[stars]: backdrop_trail must be [] or [[az, elev], [az, elev]]")
            if (float(st["backdrop_knot"]) < 0 or float(st["backdrop_knot_width"]) <= 0
                    or not 0 <= float(st["backdrop_knot_white"]) <= 1):  # fmt: skip
                raise ShotError("[stars]: backdrop_knot >= 0, _knot_width > 0, _knot_white 0-1")
            if len(st["backdrop_knot_at"]) not in (0, 2):
                raise ShotError("[stars]: backdrop_knot_at must be [] or [az, elev]")
            if float(st["backdrop_edge_lobe"]) > 0 and len(st["backdrop_knot_at"]) != 2:
                raise ShotError("[stars] backdrop_edge_lobe needs backdrop_knot_at (the ball)")
            if min(float(st["backdrop_edge_width"]), float(st["backdrop_edge_soft"])) <= 0:
                raise ShotError("[stars] backdrop_edge_width and _soft must be > 0")
            if not 0 <= float(st["backdrop_clarity"]) <= 1:
                raise ShotError("[stars]: backdrop_clarity must be 0-1")
            if st["mode"] == "points" and self.colour != "true":
                raise ShotError('[stars]: mode = "points" needs colour = "true"')
            if not 0.0 < float(st["gamma"]) <= 1.0:
                raise ShotError("[stars]: gamma must be in (0, 1]")
            if float(st["brightness"]) <= 0 or int(st["n_stars"]) <= 0:
                raise ShotError("[stars]: brightness and n_stars must be positive")
            if float(st["size_deg"]) < 0:
                raise ShotError("[stars]: size_deg must be >= 0")
            if int(st["ref_height"]) < 0:
                raise ShotError("[stars]: ref_height must be >= 0 (0 = off)")
            if st["band_exposure"] is not None and float(st["band_exposure"]) <= 0:
                raise ShotError("[stars]: band_exposure must be positive")
        if self.gas is not None:
            bad = set(self.gas) - set(GAS_SETTINGS)
            if bad:
                raise ShotError(f"[gas]: unknown settings {sorted(bad)}")
            g = {**GAS_SETTINGS, **self.gas}
            if int(g["ring_rays"]) not in range(0, 9):
                raise ShotError("[gas]: ring_rays must be 0 (off) to 8")
            if float(g["h_scale"]) <= 0 or float(g["shutter"]) < 0 or int(g["blur_samples"]) < 1:
                raise ShotError("[gas]: h_scale > 0, shutter >= 0 and blur_samples >= 1 needed")
        if self.nebula is not None:
            bad = set(self.nebula) - set(NEBULA_SETTINGS)
            if bad:
                raise ShotError(f"[nebula]: unknown settings {sorted(bad)}")
            nb = {**NEBULA_SETTINGS, **self.nebula}
            if self.colour != "true" or self.opacity != "thermal":
                raise ShotError('[nebula] needs colour = "true" and opacity = "thermal"')
            check_nebula(nb)
        if self.nebula_keys is not None:
            if self.nebula is None:
                raise ShotError("[[nebula_keys]] needs a [nebula] section")
            kt = [float(k.get("t", -1.0)) for k in self.nebula_keys]
            if any(t < 0 or t > self.duration for t in kt) or np.any(np.diff(kt) <= 0):
                raise ShotError("[[nebula_keys]]: t must increase, within 0-duration")
            for k in self.nebula_keys:
                bad = set(k) - set(NEBULA_KEYABLE) - {"t"}
                if bad:
                    raise ShotError(f"[[nebula_keys]] t = {k['t']}: settings {sorted(bad)} can't "
                                    "change over time (or are unknown)")  # fmt: skip
            for t in kt:
                check_nebula(nebula_at(self, t))
        if self.camera_roll is not None:
            bad = set(self.camera_roll) - {"free_from", "free_to", "blend"}
            if bad:
                raise ShotError(f"[camera_roll]: unknown settings {sorted(bad)}")
            cr = self.camera_roll
            a, b = float(cr.get("free_from", 0.0)), float(cr.get("free_to", self.duration))
            if not (0.0 <= a < b <= self.duration) or float(cr.get("blend", 2.0)) < 0:
                raise ShotError(
                    "[camera_roll]: need 0 <= free_from < free_to <= duration and blend >= 0"
                )
        if self.camera_speed is not None:
            cs = self.camera_speed
            bad = set(cs) - {"from", "to", "ease_in", "ease_out"}
            if bad:
                raise ShotError(f"[camera_speed]: unknown settings {sorted(bad)}")
            if not any("dir" in k for k in self.camera):
                raise ShotError("[camera_speed] needs dir keys in [[camera]]")
            kt = [float(k["t"]) for k in self.camera]
            a, b = float(cs.get("from", -1)), float(cs.get("to", -1))
            if a not in kt or b not in kt or not a < b:
                raise ShotError("[camera_speed]: from and to must be two [[camera]] key times")
            e_in, e_out = float(cs.get("ease_in", 0.0)), float(cs.get("ease_out", 0.0))
            if e_in < 0 or e_out < 0 or e_in + e_out > b - a:
                raise ShotError("[camera_speed]: need ease_in, ease_out >= 0 within the window")
        if not 0.0 <= self.spin < 1.0:
            raise ShotError(f"spin = {self.spin}: use 0 <= spin < 1")
        if not 0.0 <= self.spin_tilt <= 180.0:
            raise ShotError(f"spin_tilt = {self.spin_tilt}: use 0-180 degrees")
        if self.disc is not None:
            bad = set(self.disc) - set(DISC_SETTINGS)
            if bad:
                raise ShotError(f"[disc]: unknown settings {sorted(bad)}")
            dc = {**DISC_SETTINGS, **self.disc}
            e0, e1 = (float(v) for v in dc["edge"])
            t0, t1 = (float(v) for v in dc["taper"])
            r_in = self.disc_r_in()
            if not (1.0 < r_in < t0 < t1 and 0 < e0 < e1):
                raise ShotError("[disc]: need 1 < r_in < taper[0] < taper[1] and edge[0] < edge[1]")
            if float(dc["r_ref"]) <= r_in or float(dc["smooth_days"]) <= 0:
                raise ShotError("[disc]: r_ref > r_in and smooth_days > 0 needed")
            if float(dc["temperature"]) <= 0 or float(dc["density"]) <= 0:
                raise ShotError("[disc]: temperature and density scales must be positive")
            if dc["mode"] not in ("particles", "surface"):
                raise ShotError('[disc]: mode must be "particles" or "surface"')
            if dc["mode"] == "surface" and self.colour != "true":
                raise ShotError('[disc]: mode = "surface" needs colour = "true"')
            if float(dc["tau"]) <= 0 or not 0.0 <= float(dc["fine_rings"]) < 1.0:
                raise ShotError("[disc]: tau > 0 and 0 <= fine_rings < 1 needed")
            if not 0.0 <= float(dc["t_stripes"]) < 1.0:
                raise ShotError("[disc]: t_stripes 0-1 (less than 1)")
            if not 0.1 <= float(dc["spacing"]) <= 2.0 or not 0.0 <= float(dc["stripes"]) < 1.0:
                raise ShotError("[disc]: spacing 0.1-2 and stripes 0-1 (less than 1)")
        if self.auto_exposure is not None:
            bad = set(self.auto_exposure) - {"every", "smooth", "strength"}
            if bad:
                raise ShotError(f"[auto_exposure]: unknown settings {sorted(bad)}")
            if any(float(v) <= 0 for v in self.auto_exposure.values()):
                raise ShotError("[auto_exposure]: settings must be positive")
        if len(self.boxes) > MAX_BOXES:
            raise ShotError(f"[[boxes]]: at most {MAX_BOXES} detail boxes")
        for b in self.boxes:
            tgt = b.get("around", "hole")
            if isinstance(tgt, str) and tgt != "hole" and tgt not in self.targets:
                raise ShotError(f"[[boxes]]: unknown target {tgt!r}")
            if ("size" in b) == ("size_by_day" in b):
                raise ShotError("[[boxes]]: give either size or size_by_day")
            if "size" in b and float(b["size"]) <= 0:
                raise ShotError("[[boxes]]: size must be positive")
            if "size_by_day" in b:
                keys = np.asarray(b["size_by_day"], float)
                if keys.ndim != 2 or keys.shape[1] != 2 or len(keys) < 1:
                    raise ShotError("[[boxes]]: size_by_day must be a list of [day, size] pairs")
                if np.any(np.diff(keys[:, 0]) <= 0) or np.any(keys[:, 1] <= 0):
                    raise ShotError("[[boxes]]: size_by_day needs increasing days and positive "
                                    "sizes")  # fmt: skip
        for name, keys in (("camera", self.camera), ("time", self.time),
                           ("exposure", self.exposure)):  # fmt: skip
            if name != "exposure" and not keys:
                raise ShotError(f"[[{name}]]: at least one keyframe needed")
            ts = [float(k["t"]) for k in keys]
            if any(b <= a for a, b in zip(ts[:-1], ts[1:], strict=False)):
                raise ShotError(f"[[{name}]]: keyframe times must increase strictly ({ts})")
            if ts and (ts[0] < 0 or ts[-1] > self.duration):
                raise ShotError(f"[[{name}]]: keyframe times must lie in [0, {self.duration}]")
        days = [float(k["day"]) for k in self.time]
        if any(b <= a for a, b in zip(days[:-1], days[1:], strict=False)):
            raise ShotError(f"[[time]]: days must increase strictly ({days})")
        for k in self.camera:
            if "r" not in k:
                raise ShotError(f"[[camera]] at t = {k.get('t')}: missing r")
            if "dir" in k:
                if "elev" in k or "az" in k:
                    raise ShotError(f"[[camera]] at t = {k['t']}: give dir or elev/az, not both")
                d = np.asarray(k["dir"], float)
                if d.shape != (3,) or not np.linalg.norm(d) > 0:
                    raise ShotError(f"[[camera]] at t = {k['t']}: dir must be a nonzero [x, y, z]")
            else:
                for key in ("elev", "az"):
                    if key not in k:
                        raise ShotError(f"[[camera]] at t = {k.get('t')}: missing {key}")
                if abs(float(k["elev"])) > ELEV_MAX:
                    raise ShotError(f"[[camera]] at t = {k['t']}: |elev| must be <= {ELEV_MAX}")
            if k.get("around", "hole") == "hole" and float(k["r"]) < R_CAMERA_MIN:
                raise ShotError(f"[[camera]] at t = {k['t']}: r = {k['r']} < {R_CAMERA_MIN}")
            for role in ("around", "look_at"):
                tgt = k.get(role, "hole")
                if isinstance(tgt, str) and tgt != "hole" and tgt not in self.targets:
                    raise ShotError(f"[[camera]] at t = {k['t']}: unknown target {tgt!r}")


def fade_factor(video_t, t_last: float, fade_out: float) -> np.ndarray:
    """Brightness multiplier of the end fade (Hiten 2026-11-17: the video ends by fading to
    black): 1 until t_last - fade_out, then a smooth step (3u^2 - 2u^3) down to 0 at t_last,
    the last frame's time. fade_out = 0: no fade."""
    t = np.asarray(video_t, float)
    if fade_out <= 0:
        return np.ones_like(t)
    return smoothstep((t_last - t) / fade_out)


@dataclass
class FramePlan:
    """Everything needed to render each frame: arrays of length n_frames."""

    video_t: np.ndarray
    sim_t: np.ndarray
    position: np.ndarray  # (n, 3)
    look_at: np.ndarray  # (n, 3)
    vfov: np.ndarray
    stops: np.ndarray
    box_centres: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 3)))  # (n, boxes, 3)
    box_sizes: np.ndarray | None = None  # (n, boxes); None in plans saved before size_by_day
    up: np.ndarray | None = None  # (n, 3) camera up vectors ([camera_roll]); None: world z

    def boxes(self, i: int, shot: "Shot") -> list[dict]:
        """Detail boxes of frame i as gasgrid.CartesianBox keyword dicts."""
        out = []
        for j, b in enumerate(shot.boxes):
            size = self.box_sizes[i, j] if self.box_sizes is not None else b["size"]
            out.append({"centre": tuple(self.box_centres[i, j]), "size": float(size),
                        "n": int(b.get("n", 160))})  # fmt: skip
        return out

    def camera(self, i: int, width: int, height: int) -> Camera:
        up = (0.0, 0.0, 1.0) if self.up is None else tuple(float(c) for c in self.up[i])
        return Camera(position=tuple(self.position[i]), look_at=tuple(self.look_at[i]),
                      vfov_deg=float(self.vfov[i]), width=width, height=height,
                      up=up)  # fmt: skip

    def save(self, path):
        np.savez(path, **{k: v for k, v in self.__dict__.items() if v is not None})

    @classmethod
    def load(cls, path) -> "FramePlan":
        d = np.load(path)
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


def _target_fn(name_or_point, tracks):
    if isinstance(name_or_point, str):
        if name_or_point == "hole":
            return lambda t: np.zeros((np.size(t), 3))
        track = tracks[name_or_point]
        return lambda t: np.atleast_2d(track(np.atleast_1d(t)))
    p = np.asarray(name_or_point, float)
    if p.shape != (3,):
        raise ShotError(f"target point {name_or_point!r}: give [x, y, z]")
    return lambda t: np.tile(p, (np.size(t), 1))


def _blended(keys, role, tracks, vt, sim_t):
    """Position of the `role` target at video times vt: each key's target, smoothstep-blended
    across each keyframe interval where the target changes. When every key's target is fixed
    (a point or the hole), the points are joined by one monotone cubic per axis instead, so in
    a long shot the aim keeps moving through the keyframes rather than pausing at each one."""
    kt = np.array([float(k["t"]) for k in keys])
    names = [k.get(role, "hole") for k in keys]
    if len(keys) > 1 and all(not isinstance(n, str) or n == "hole" for n in names):
        pts = np.array([np.zeros(3) if isinstance(n, str) else _target_fn(n, tracks)(0.0)[0]
                        for n in names])  # fmt: skip
        return np.stack([_curve(kt, pts[:, a])(vt) for a in range(3)], axis=-1)
    fns = [_target_fn(k.get(role, "hole"), tracks) for k in keys]
    out = fns[0](sim_t)
    for i in range(1, len(keys)):
        if keys[i].get(role, "hole") == keys[i - 1].get(role, "hole"):
            sel = vt >= kt[i]
            out[sel] = fns[i](sim_t[sel])
            continue
        w = smoothstep((vt - kt[i - 1]) / (kt[i] - kt[i - 1]))[:, None]
        sel = vt > kt[i - 1]
        out[sel] = (1 - w[sel]) * fns[i - 1](sim_t[sel]) + w[sel] * fns[i](sim_t[sel])
    return out


def _sample(shot: Shot, vt, tracks):
    kt = [float(k["t"]) for k in shot.camera]
    log_r = _curve(kt, [np.log(float(k["r"])) for k in shot.camera])
    free_dirs = any("dir" in k for k in shot.camera)
    if not free_dirs:
        elev = _curve(kt, [float(k["elev"]) for k in shot.camera])
        az = _curve(kt, [float(k["az"]) for k in shot.camera])
    vfov = _curve(kt, [float(k.get("vfov", 60.0)) for k in shot.camera])
    warp = _curve([float(k["t"]) for k in shot.time], [float(k["day"]) for k in shot.time])
    if shot.exposure:
        stops = _curve([float(k["t"]) for k in shot.exposure],
                       [float(k["stops"]) for k in shot.exposure])(vt)  # fmt: skip
    else:
        stops = np.zeros_like(vt)
    sim_t = warp(vt) * CODE_DAY
    anchor = _blended(shot.camera, "around", tracks, vt, sim_t)
    tau = vt
    if free_dirs:  # any dir key: the whole path through direction vectors (camera_path)
        curve = _direction_path(shot)
        tau = path_parameter(shot, vt, curve)
        pos = anchor + np.exp(log_r(tau))[:, None] * curve(tau)
    else:
        pos = anchor + spherical(np.exp(log_r(vt)), elev(vt), az(vt))
    look = _blended(shot.camera, "look_at", tracks, vt, sim_t)
    return sim_t, pos, look, vfov(tau), stops


def _direction_path(shot: Shot):
    """The shot's direction curve (callable tau -> unit vectors): PCHIP through the dir keys
    (camera_path.direction_curve) or, with [camera_speed], the smooth C2 curve."""
    kt = [float(k["t"]) for k in shot.camera]
    dirs = [
        np.asarray(k["dir"], float)
        if "dir" in k
        else spherical(1.0, float(k["elev"]), float(k["az"]))
        for k in shot.camera
    ]
    if shot.camera_speed is not None:
        return smooth_direction_curve(kt, dirs)
    return lambda tau: direction_curve(kt, dirs, np.atleast_1d(tau))


def path_parameter(shot: Shot, vt, curve=None):
    """The curve parameter tau at video times vt: vt itself, except inside [camera_speed]'s
    window, where camera_path.retime moves the camera at a steady angular speed. The distance
    (r) and field of view follow tau too, so the zoom keeps pace with the re-timed path."""
    vt = np.asarray(vt, float)
    if shot.camera_speed is None:
        return vt
    cs = shot.camera_speed
    a, b = float(cs["from"]), float(cs["to"])
    curve = curve or _direction_path(shot)
    tau_of_t, _, _, _ = retime(curve, a, b, float(cs.get("ease_in", 0.0)),
                               float(cs.get("ease_out", 0.0)))  # fmt: skip
    inside = (vt > a) & (vt < b)
    return np.where(inside, tau_of_t(vt), vt)


def plan_frames(shot: Shot, timeline: Timeline) -> FramePlan:
    """Frame list of the shot, after checking the rules (raises ShotError with the reason)."""
    t_lo, t_hi = timeline.times[0], timeline.times[-1]
    tracks = {name: target_track(spec, timeline) for name, spec in shot.targets.items()}
    n = int(round(shot.duration * shot.fps))
    fine = np.linspace(0.0, (n - 1) / shot.fps, (n - 1) * CHECK_OVERSAMPLE + 1)
    sim_t, pos, look, _, _ = _sample(shot, fine, tracks)
    tol = 1e-9 * max(abs(t_lo), abs(t_hi))
    if sim_t.min() < t_lo - tol or sim_t.max() > t_hi + tol:
        raise ShotError(
            f"simulation days {sim_t.min() / CODE_DAY:.3f}-{sim_t.max() / CODE_DAY:.3f} are "
            f"outside the sources' snapshots ({t_lo / CODE_DAY:.3f}-{t_hi / CODE_DAY:.3f})"
        )
    r = np.linalg.norm(pos, axis=1)
    if r.min() < R_CAMERA_MIN:
        i = int(np.argmin(r))
        raise ShotError(f"camera comes to r = {r[i]:.2f} < {R_CAMERA_MIN} at video "
                        f"t = {fine[i]:.2f} s")  # fmt: skip
    fwd = look - pos
    dist = np.linalg.norm(fwd, axis=1)
    if dist.min() < 1e-6:
        raise ShotError(f"camera sits on its look-at point at t = {fine[np.argmin(dist)]:.2f} s")
    vert = np.abs(fwd[:, 2]) / dist * (roll_weight(shot, fine) < 1.0)  # free window: no limit
    if vert.max() > VERTICAL_LIMIT:
        raise ShotError(f"camera looks almost straight up or down at t = "
                        f"{fine[np.argmax(vert)]:.2f} s: lower the elevation")  # fmt: skip
    r_max = shot.log_grid().r_max
    if r.max() > CAMERA_GRID_FRACTION * r_max:
        raise ShotError(f"camera reaches r = {r.max():.0f}, beyond {CAMERA_GRID_FRACTION} x the "
                        f"grid's r_max = {r_max:g}: raise [grid] r_max")  # fmt: skip
    boxes, sizes = _box_centres(shot, tracks, sim_t), box_sizes(shot, sim_t)
    for j in range(len(shot.boxes)):
        far = np.linalg.norm(boxes[:, j], axis=1) + 0.5 * np.sqrt(3) * sizes[:, j]
        if far.max() > r_max:
            raise ShotError(f"detail box {j} reaches r = {far.max():.0f}, beyond the grid's "
                            f"r_max = {r_max:g}: rays never get there")  # fmt: skip
    vt = np.arange(n) / shot.fps
    sim_t, pos, look, vfov, stops = _sample(shot, vt, tracks)
    sim_t = np.clip(sim_t, t_lo, t_hi)
    return FramePlan(vt, sim_t, pos, look, vfov, stops, _box_centres(shot, tracks, sim_t),
                     box_sizes(shot, sim_t), camera_up(shot, vt, look - pos))  # fmt: skip


def roll_weight(shot: Shot, vt) -> np.ndarray:
    """1 inside [camera_roll]'s free window, 0 outside, smoothstep hand-overs of `blend` s
    (the first `blend` s inside each end of the window); 0 everywhere without the section."""
    vt = np.asarray(vt, float)
    if shot.camera_roll is None:
        return np.zeros_like(vt)
    cr = shot.camera_roll
    a, b = float(cr.get("free_from", 0.0)), float(cr.get("free_to", shot.duration))
    bl = float(cr.get("blend", 2.0))
    if bl <= 0:
        return ((vt >= a) & (vt <= b)).astype(float)
    up_in = smoothstep(np.clip((vt - a) / bl, 0.0, 1.0)) if a > 0 else (vt >= a) * 1.0
    down = smoothstep(np.clip((b - vt) / bl, 0.0, 1.0)) if b < shot.duration else (vt <= b) * 1.0
    return np.where((vt < a) | (vt > b), 0.0, np.minimum(up_in, down))


def camera_up(shot: Shot, vt, forward) -> np.ndarray | None:
    """Up vectors per frame: world z (projected) outside the free window, the transported up
    (camera_path.transported_up, started from world z at the window's first frame) inside,
    blended by roll_weight (normalised lerp, then made perpendicular to the view). None
    without [camera_roll] (Camera's default world z)."""
    if shot.camera_roll is None:
        return None
    f = forward / np.linalg.norm(forward, axis=1, keepdims=True)
    w = roll_weight(shot, vt)
    world = np.array([0.0, 0.0, 1.0])
    up_world = world - (f @ world)[:, None] * f
    nw = np.linalg.norm(up_world, axis=1, keepdims=True)
    up_world = np.where(nw > 1e-9, up_world / np.maximum(nw, 1e-300), 0.0)
    up = up_world.copy()
    inside = np.nonzero(w > 0)[0]
    if len(inside):
        i0 = inside[0]
        tr = transported_up(f[i0:], up0=up_world[i0] if nw[i0, 0] > 1e-9 else (1.0, 0.0, 0.0))
        fs, uw = f[i0:], up_world[i0:]
        # signed roll from the transported up to world up, about the view axis; the camera is
        # turned by (1 - w) of it (a smooth roll, also when the two are nearly opposite: a
        # straight blend of opposite vectors passes through zero and snaps)
        phi = np.arctan2(np.sum(np.cross(tr, uw) * fs, axis=1), np.sum(tr * uw, axis=1))
        ang = (1.0 - w[i0:]) * np.where(np.any(uw != 0, axis=1), phi, 0.0)
        rolled = tr * np.cos(ang)[:, None] + np.cross(fs, tr) * np.sin(ang)[:, None]
        up[i0:] = rolled / np.linalg.norm(rolled, axis=1, keepdims=True)
    return up


def hand_over_roll(shot: Shot, vt, forward) -> float:
    """Degrees the camera rolls back to world up in the hand-over at the free window's end
    (0 without [camera_roll] or when the window runs to the end of the shot): a large value
    (> ~90) needs a long `blend` to look graceful."""
    if shot.camera_roll is None or roll_weight(shot, vt)[-1] > 0:
        return 0.0
    f = forward / np.linalg.norm(forward, axis=1, keepdims=True)
    w = roll_weight(shot, vt)
    i0 = int(np.nonzero(w > 0)[0][0])
    j = int(np.nonzero(w > 0)[0][-1])
    world = np.array([0.0, 0.0, 1.0])
    uw = world - (f[i0] @ world) * f[i0]
    tr = transported_up(f[i0 : j + 1], up0=uw / np.linalg.norm(uw))[-1]
    ue = world - (f[j] @ world) * f[j]
    return float(np.degrees(np.arccos(np.clip(tr @ (ue / np.linalg.norm(ue)), -1.0, 1.0))))


def box_sizes(shot: Shot, sim_t) -> np.ndarray:
    """(n, boxes): each box's edge length at the simulation times (fixed `size`, or log size
    through the `size_by_day` keys with the same monotone cubic as the camera, so it never
    overshoots between keys and is held at the end values outside them)."""
    out = np.zeros((len(sim_t), len(shot.boxes)))
    for j, b in enumerate(shot.boxes):
        if "size_by_day" in b:
            keys = np.asarray(b["size_by_day"], float)
            out[:, j] = np.exp(_curve(keys[:, 0], np.log(keys[:, 1]))(sim_t / CODE_DAY))
        else:
            out[:, j] = float(b["size"])
    return out


def _box_centres(shot: Shot, tracks, sim_t) -> np.ndarray:
    """(n, boxes, 3): each box's centre (its target's position) at the simulation times."""
    out = np.zeros((len(sim_t), len(shot.boxes), 3))
    for j, b in enumerate(shot.boxes):
        out[:, j] = _target_fn(b.get("around", "hole"), tracks)(sim_t)
    return out
