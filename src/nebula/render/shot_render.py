"""Render the frames of a planned shot (phases/phase-08-gas-rendering.md 8.1 pipeline, 8.5):
frame time -> gas state between snapshots (interpolate.py) -> textures (snapshot_scene.py) ->
GPU march along bent rays with the stars behind (gpu_march.py) -> display (gas_frames.py).

One exposure for the whole shot (no pumping): the median of the automatic exposures of a few
probe frames spread over the shot, times 2^stops from the shot's exposure keyframes.
"""

import contextlib
import dataclasses
import fcntl
import json
import os
from pathlib import Path

import numpy as np

from nebula.analysis.cloud_metrics import snapshot_temperature
from nebula.physics.colour import chroma_lut, srgb_decode, srgb_encode
from nebula.physics.emission_lines import smooth_weight
from nebula.physics.redshift import gn_static_frame_velocity
from nebula.render.backdrop import BackdropConfig
from nebula.render.colour_data import load_cmf, load_emission_tables
from nebula.render.director import (
    CODE_DAY,
    DISC_SETTINGS,
    DISPLAY_SETTINGS,
    GAS_SETTINGS,
    NEBULA_SETTINGS,
    NEBULA_VOLUME_SETTINGS,
    STAR_SETTINGS,
    FramePlan,
    Shot,
    Timeline,
    fade_factor,
    nebula_at,
)
from nebula.render.frames import to_uint8
from nebula.render.gas_frames import (
    Exposure,
    auto_gas_exposure,
    auto_star_exposure,
    compose,
    compose_colour,
)
from nebula.render.gas_look import motion_blur_copies
from nebula.render.gpu_march import (
    OUT_COLOUR_PICTURE,
    OUT_PICTURE,
    OUT_SKY_DIR_T,
    render_gas,
    upload_scene,
)
from nebula.render.inner_disc import (
    FEED_STEP_DAYS,
    EdgeFeed,
    blend_feeds,
    disc_particles,
    disc_surface,
    edge_feed,
    feed_snapshots,
    triangle_weights,
)
from nebula.render.interpolate import load_snap
from nebula.render.junctions import JunctionEaser, eased_state
from nebula.render.march import GreyBlackbody, LineLook, RelativisticBlackbody, tag_noise_many
from nebula.render.point_stars import (
    build_star_index,
    gauss_stars,
    splat_stars,
    star_grid_camera,
)
from nebula.render.ring_samples import ring_subsample_map
from nebula.render.snapshot_scene import inside_boxes, run_eos_and_mass, textures_from_particles
from nebula.render.spin_frame import rotate_camera, world_to_hole
from nebula.render.starfield import (
    StarFieldConfig,
    backdrop_level,
    build_cube_map,
    generate_stars,
    placeholder_blackbody_rgb,
    upload_cube_map,
)
from nebula.sim.runcache import ROOT, fingerprint

GAS_PERCENTILE, GAS_LEVEL = 99.9, 1.0  # as scripts/phase8_step4_first_frame.py
N_PROBES = 5


def adaptation_stops(probe_t, probe_gas_exposure, frame_t, smooth_s: float, strength: float):
    """Exposure change per frame, in stops, from automatic exposures measured at probe times:
    strength x log2(probe exposure / median probe exposure), smoothed by a Gaussian of width
    smooth_s seconds of video time (an eye adapting: no sudden changes) and read at the frame
    times. strength < 1 adapts only partly, so very hot gas still looks brighter than cool."""
    pt = np.asarray(probe_t, float)
    stops = strength * np.log2(np.asarray(probe_gas_exposure, float))
    stops -= np.median(stops)
    # Odd reflection at both ends (t -> 2 t_end - t, s -> 2 s_end - s): a plain Gaussian mean
    # near an end only sees one side and flattens a trend there (first low-res final render:
    # half the needed correction in the first 3 s); with the reflection a steady trend is
    # followed exactly up to the ends.
    # reflected over 6 widths: a steady trend is then followed to ~1e-8 of a stop, and steps
    # farther away than that are not mirrored back in (no overshoot)
    near0 = pt[1:] <= pt[0] + 6.0 * smooth_s
    near1 = pt[:-1] >= pt[-1] - 6.0 * smooth_s
    t_all = np.concatenate([2 * pt[0] - pt[1:][near0], pt, 2 * pt[-1] - pt[:-1][near1]])
    s_all = np.concatenate([2 * stops[0] - stops[1:][near0], stops,
                            2 * stops[-1] - stops[:-1][near1]])  # fmt: skip
    ft = np.asarray(frame_t, float)
    w = np.exp(-0.5 * ((ft[:, None] - t_all[None, :]) / smooth_s) ** 2)
    return (w @ s_all) / w.sum(axis=1)


def camera_in_gas(plan: FramePlan, timeline: Timeline, margin: float = 1.5) -> np.ndarray:
    """Frames whose camera sits inside gas: within `margin` x h of a particle of the snapshot
    nearest in time. A ray then starts inside the gas, and nearby gas fills the frame as a
    blur (or blocks it), so shots should avoid it (director_preview.py reports these)."""
    return camera_gas_clearance(plan, timeline, margin)[1]


def camera_gas_clearance(plan: FramePlan, timeline: Timeline, margin: float = 1.5):
    """(distance from the camera to the nearest particle, inside-gas flag) per frame, from the
    snapshot nearest in time. Gas a few units from the camera fills the frame with large, fast,
    blurry blobs where the global grid's coarse cells show (first orbit_pass draft)."""
    dist = np.zeros(len(plan.sim_t))
    inside = np.zeros(len(plan.sim_t), bool)
    k_near = np.abs(timeline.times[None, :] - plan.sim_t[:, None]).argmin(axis=1)
    for k in np.unique(k_near):
        d = np.load(timeline.paths[k])
        x, h = d["x"].astype(float), d["h"].astype(float)
        for i in np.nonzero(k_near == k)[0]:
            r = np.linalg.norm(x - plan.position[i], axis=1)
            dist[i] = r.min()
            inside[i] = bool(np.any(r < margin * h))
    return dist, inside


def gas_outside_boxes(plan: FramePlan, shot: Shot, timeline: Timeline) -> np.ndarray:
    """Per frame: the fraction of particles of the snapshot nearest in time that are NOT deep
    inside a detail box (so they go to the coarse log grid). A box that follows a far cloud
    must hold nearly all of it, or the outside part shows as a blurry fog (approach drafts).
    0 when the shot has no boxes is meaningless: returns ones then."""
    out = np.ones(len(plan.sim_t))
    if not shot.boxes:
        return out
    k_near = np.abs(timeline.times[None, :] - plan.sim_t[:, None]).argmin(axis=1)
    for k in np.unique(k_near):
        d = np.load(timeline.paths[k])
        x, h = d["x"].astype(float), d["h"].astype(float)
        for i in np.nonzero(k_near == k)[0]:
            out[i] = 1.0 - inside_boxes(x, h, plan.boxes(i, shot)).mean()
    return out


@contextlib.contextmanager
def gpu_turn():
    """Hold the file lock named by NEBULA_GPU_LOCK (if set) while using the GPU. Render
    workers sharing the cloud L4 hit NVIDIA Xid 109 (context switch timeout) within minutes
    when they submitted work at the same time (AI_LOG 2026-11-19); taking turns, the GPU never
    has to preempt one worker for another. The CPU work (particles -> textures) stays parallel."""
    path = os.environ.get("NEBULA_GPU_LOCK")
    if not path:
        yield
        return
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def backdrop_config(stars: dict) -> BackdropConfig | None:
    """The painted backdrop nebula of merged [stars] settings (None when backdrop = "none")."""
    if stars["backdrop"] == "none":
        return None
    az, el = (float(v) for v in stars["backdrop_centre"])
    tr = [tuple(float(v) for v in p) for p in stars["backdrop_trail"]]
    return BackdropConfig(centre_az_deg=az, centre_elev_deg=el,
                          size_deg=float(stars["backdrop_size"]),
                          aspect=float(stars["backdrop_aspect"]),
                          angle_deg=float(stars["backdrop_angle"]),
                          trail_from=tr[0] if tr else None, trail_to=tr[1] if tr else None,
                          trail_width_deg=float(stars["backdrop_trail_width"]),
                          teal=float(stars["backdrop_teal"]),
                          dust=float(stars["backdrop_dust"]),
                          saturation=float(stars["backdrop_saturation"]),
                          seed=int(stars["backdrop_seed"]), knot=float(stars["backdrop_knot"]),
                          knot_width_deg=float(stars["backdrop_knot_width"]),
                          knot_white=float(stars["backdrop_knot_white"]),
                          knot_at=tuple(float(v) for v in stars["backdrop_knot_at"])
                          or None, clarity=float(stars["backdrop_clarity"]),
                          edge_lobe=float(stars["backdrop_edge_lobe"]),
                          edge_width_deg=float(stars["backdrop_edge_width"]),
                          edge_soft_deg=float(stars["backdrop_edge_soft"]),
                          edge_margin_deg=float(stars["backdrop_edge_margin"]),
                          edge_rag_deg=float(stars["backdrop_edge_rag"]))  # fmt: skip


LOOK_FADE_SETTINGS = ("haze_cut", "near_fade")  # [nebula] keys for the model (march.look_fade)


def star_display_omega(tan_half_vfov: float, height: int, ref_height: int) -> float:
    """The pixel solid angle the pinpoint stars' display level is set with: this frame's,
    or below ``ref_height`` that of a ref_height frame (each star then looks as in that frame
    scaled down: its light shared over the bigger pixel; [stars] ref_height)."""
    h = max(int(height), int(ref_height))
    return (2.0 * float(tan_half_vfov) / h) ** 2


def line_look_knobs(nb: dict) -> dict:
    """march.LineLook keyword settings from merged [nebula] settings (the display-step ones
    left out; integer switches as int)."""
    knobs = {k: float(v) for k, v in nb.items()
             if k not in DISPLAY_SETTINGS + LOOK_FADE_SETTINGS and k != "tag_scale"}  # fmt: skip
    knobs["variety_octaves"] = int(nb["variety_octaves"])
    knobs["recipe"] = int(nb["recipe"])
    knobs["tags"] = int(nb["tags"])
    return knobs


class ShotRenderer:
    def __init__(self, shot: Shot, plan: FramePlan, timeline: Timeline, width=None, height=None,
                 n_sub=None, sky=None):  # fmt: skip
        self.shot, self.plan, self.timeline = shot, plan, timeline
        self.width, self.height = width or shot.width, height or shot.height
        self.n_sub = n_sub or shot.n_sub
        self.colour = shot.colour == "true"
        if self.colour:  # Phase 9 true colour; r_cam is the GPU's own camera distance
            lam, cmf = load_cmf()
            lt, lc = chroma_lut(1e3, 1e8, 4096, lam, cmf)
            lines = None
            if shot.nebula is not None:  # Phase 14 N1: emission-line colours (LineLook)
                knobs = line_look_knobs({**NEBULA_SETTINGS, **shot.nebula})
                lines = LineLook(tables=load_emission_tables(), lam=lam, cmf=cmf, **knobs)
            self.model = RelativisticBlackbody(kappa=shot.kappa, r_cam=float("inf"), log_t=lt,
                                               log_chroma=lc, opacity=shot.opacity,
                                               lines=lines)  # fmt: skip
        else:
            self.model = GreyBlackbody(kappa=shot.kappa)
        self.grid = shot.log_grid()  # same grid settings every frame (8.8: no flicker)
        self.stars = {**STAR_SETTINGS, **(shot.stars or {})}
        # tilted spin: every frame is rendered in the hole's frame (render/spin_frame.py)
        self.rot = world_to_hole(shot.spin_tilt, shot.spin_phi) if shot.spin_tilt else None
        self.points = self.stars["mode"] == "points"
        nv = shot.nebula_volume
        # the painted backdrop made 3D (render/nebula_volume.py): its painted copy leaves the sky
        self.vol_on = bool(self.colour and nv is not None
                           and int({**NEBULA_VOLUME_SETTINGS, **nv}["on"]))  # fmt: skip
        cfg = StarFieldConfig(n_stars=int(self.stars["n_stars"]), cube_stars=not self.points,
                              band_style=str(self.stars["band_style"]),
                              band_colour_amount=float(self.stars["band_colour"]),
                              band_palette=str(self.stars["band_palette"]),
                              backdrop=backdrop_config(self.stars),
                              backdrop_brightness=float(
                                  self.stars["backdrop_brightness"]),
                              rotation=None if self.rot is None
                              else tuple(map(tuple, self.rot)))  # fmt: skip
        self._sky_level = backdrop_level(cfg) if self.vol_on else 0.0
        if self.vol_on:
            cfg = dataclasses.replace(cfg, backdrop=None)
        self.sky = sky if sky is not None else upload_cube_map(build_cube_map(cfg))
        if self.points:  # pinpoint stars: the same catalogue, drawn through the lens map
            st = generate_stars(cfg)
            f_ref = 10.0 ** (-0.4 * float(self.stars["mag_ref"]))
            flux = (st.flux / f_ref) ** float(self.stars["gamma"])
            sdir = st.direction if self.rot is None else st.direction @ self.rot.T
            self.star_index = build_star_index(sdir,
                                               placeholder_blackbody_rgb(st.temperature)
                                               * flux[:, None])  # fmt: skip
        self._probing = False  # exposure probes skip the pinpoint stars (gas only)
        self._snaps = {}
        self._runs = {}
        self._feeds = {}  # inner disc: edge measurement per snapshot index (inner_disc.py)
        self._x0 = None  # N4: (sorted ids, tags) from the story's first snapshot
        nb = {**NEBULA_SETTINGS, **(shot.nebula or {})}
        self._tags_on = bool(self.colour and shot.nebula is not None and int(nb["tags"]))
        self.easer = JunctionEaser(shot.sources, timeline, load_snap)  # joins between runs
        self._neb = None  # the 3D nebula's (box, cached deposit), built on the first frame
        self._vol = None  # the 3D backdrop nebula's (Volume, Finish), built on the first frame
        self.base = None
        self.adapt = np.zeros(len(plan.video_t))  # automatic exposure stops (adapt_exposure)

    def _snap(self, k):
        if k not in self._snaps:
            if len(self._snaps) >= 4:
                self._snaps.pop(min(self._snaps))  # frames move forward in time
            self._snaps[k] = load_snap(self.timeline.paths[k])
        return self._snaps[k]

    def _eos_mass(self, k):
        run_dir = Path(self.timeline.paths[k]).parent.parent
        if run_dir not in self._runs:
            self._runs[run_dir] = run_eos_and_mass(run_dir)
        return self._runs[run_dir]

    def _edge_feed(self, k: int):
        """Edge measurement of snapshot k (inner_disc.edge_feed), kept in memory and on disk
        (outputs/cache/edge_feeds/, keyed by the snapshot file, its size, the annulus and a
        hash of the code that computes it), so every render process measures each snapshot
        once at most (optimization review 2026-11-23)."""
        if k not in self._feeds:
            dc = {**DISC_SETTINGS, **self.shot.disc}
            r_lo, r_hi = (float(v) for v in dc["edge"])
            path = Path(self.timeline.paths[k])
            code = fingerprint(("render/inner_disc.py", "analysis/cloud_metrics.py",
                                "physics/eos.py", "render/interpolate.py"))  # fmt: skip
            cache = (ROOT / "outputs" / "cache" / "edge_feeds" / code / path.parent.parent.name
                     / f"{path.stem}_{path.stat().st_size}_{r_lo:g}_{r_hi:g}.json")  # fmt: skip
            if cache.exists():
                d = json.loads(cache.read_text())
                self._feeds[k] = EdgeFeed(d["sigma"], d["t_em"], d["h_over_r"],
                                          np.array(d["lvec"], float))  # fmt: skip
            else:
                snap = load_snap(path)
                eos, mass = self._eos_mass(k)
                temp = snapshot_temperature(eos, snap.scalars["rho"], snap.scalars["u"])
                f = edge_feed(snap.x, snap.p, mass, temp, r_lo, r_hi)
                self._feeds[k] = f
                cache.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache.with_suffix(f".tmp{os.getpid()}")
                tmp.write_text(json.dumps({"sigma": f.sigma, "t_em": f.t_em,
                                           "h_over_r": f.h_over_r,
                                           "lvec": [float(c) for c in f.lvec]}))  # fmt: skip
                tmp.rename(cache)  # atomic: workers may race; either copy is the same
        return self._feeds[k]

    def disc(self, t: float):
        """The inner disc's particles at sim time t (None: no [disc] or no torus yet): the
        edge feed averaged over smooth_days (triangle weights) around t."""
        if self.shot.disc is None:
            return None
        dc = {**DISC_SETTINGS, **self.shot.disc}
        if dc["mode"] == "surface":  # drawn as a surface (surface_disc), not as particles
            return None
        feed = self._disc_feed(t, dc)
        return disc_particles(feed, self.shot.disc_r_in(), float(dc["r_ref"]),
                              [float(v) for v in dc["taper"]], float(dc["spacing"]),
                              float(dc["stripes"]), int(dc["seed"]), self.shot.spin,
                              float(dc["temperature"]), float(dc["density"]),
                              float(dc["t_stripes"]))  # fmt: skip

    def _disc_feed(self, t: float, dc: dict):
        """The torus edge feed averaged over smooth_days (triangle weights) around t."""
        width = float(dc["smooth_days"]) * CODE_DAY
        ks = feed_snapshots(self.timeline.times, t, width, FEED_STEP_DAYS * CODE_DAY)
        w = triangle_weights(self.timeline.times[ks], t, width)
        return blend_feeds([self._edge_feed(int(k)) for k in ks], w)

    def surface_disc(self, t: float):
        """The round 8 surface disc at sim time t ([disc] mode = "surface"; None otherwise or
        before the torus forms)."""
        if self.shot.disc is None:
            return None
        dc = {**DISC_SETTINGS, **self.shot.disc}
        if dc["mode"] != "surface":
            return None
        return disc_surface(self._disc_feed(t, dc), self.shot.disc_r_in(), float(dc["r_ref"]),
                            [float(v) for v in dc["taper"]], float(dc["stripes"]),
                            int(dc["seed"]), self.shot.spin, float(dc["temperature"]),
                            float(dc["tau"]), float(dc["t_stripes"]),
                            float(dc["fine_rings"]))  # fmt: skip

    def particle_tags(self, ids) -> np.ndarray:
        """N4 colour tags (teal weight in [0, 1]) of particles by id: march.smooth_weight of the
        O++ noise pattern (march.tag_noise, patches ~[nebula] tag_scale across, its octaves)
        at each particle's position in the story's first snapshot, so a parcel keeps its colour
        as it stretches and mixes (ids not found there: the share's quantile, i.e. w = 1/2)."""
        nb = {**NEBULA_SETTINGS, **(self.shot.nebula or {})}
        if self._x0 is None:
            s0 = load_snap(self.timeline.paths[0])
            order = np.argsort(s0.ids)
            n = tag_noise_many(s0.x[order], float(nb["tag_scale"]), int(nb["variety_octaves"]))
            w = smooth_weight(n, float(nb["teal_share"]), 3.0 * max(float(nb["variety"]), 1.0))
            self._x0 = (s0.ids[order], np.asarray(w, float))
        sid, w = self._x0
        ids = np.asarray(ids, np.int64)
        k = np.clip(np.searchsorted(sid, ids), 0, len(sid) - 1)
        found = sid[k] == ids
        return np.where(found, w[k], 0.5)

    def picture(self, i: int) -> np.ndarray:
        """Linear GPU picture of frame i: grey (H, W, 4) = (gas I, T x star RGB); true colour
        (H, W, 8) = (X, Y, Z, bolometric, T x star RGB, 0)."""
        t = float(self.plan.sim_t[i])
        times = self.timeline.times
        k = min(max(int(np.searchsorted(times, t, side="right")) - 1, 0), len(times) - 2)
        a, b = self._snap(k), self._snap(k + 1)
        r_drop = 4.0  # accretion radius of every run so far (manifest config r_acc)
        tc = min(max(t, a.t), b.t)
        ids, x, p, s = eased_state(a, b, tc, self.easer.at(tc), r_drop=r_drop, with_p=True)
        # the gas velocity (gamma beta) feeds the Doppler colours; grey ignores it
        v = gn_static_frame_velocity(x, p)[1] if self.colour else np.zeros_like(x)
        bad = ~np.isfinite(v).all(axis=1)
        if bad.any():  # no velocity inside r = 2; reported, not hidden (AI_LOG 2026-11-18)
            r_bad = np.linalg.norm(x[bad], axis=1)
            print(f"  frame {i}: dropped {bad.sum()} particle(s) with no velocity, "
                  f"r = {r_bad.min():.2f}", flush=True)  # fmt: skip
            x, p, v, ids = x[~bad], p[~bad], v[~bad], np.asarray(ids)[~bad]
            s = {k: val[~bad] for k, val in s.items()}
        if self._tags_on:  # N4: the colour tag rides with the velocity (4th column)
            v = np.c_[v, self.particle_tags(ids)]
        eos, mass = self._eos_mass(k)
        temp = snapshot_temperature(eos, s["rho"], s["u"])
        boxes = self.plan.boxes(i, self.shot)
        look = {**GAS_SETTINGS, **(self.shot.gas or {})}
        h = s["h"] * float(look["h_scale"])
        if float(look["shutter"]) > 0:  # motion blur: copies along the path (gas_look.py)
            n_f = len(self.plan.sim_t)
            dt_frame = (self.plan.sim_t[min(i + 1, n_f - 1)] - self.plan.sim_t[max(i - 1, 0)]) / (
                min(i + 1, n_f - 1) - max(i - 1, 0)
            )
            nb = int(look["blur_samples"])
            x = motion_blur_copies(x, p, float(look["shutter"]) * dt_frame, nb)
            h, temp, v = np.tile(h, nb), np.tile(temp, nb), np.tile(v, (nb, 1))
            mass = mass / nb
        mass = np.full(len(h), float(mass))
        dp = self.disc(t)
        if dp is not None:  # the render-time inner disc (inner_disc.py), drawn like the gas
            x, h = np.concatenate([x, dp.x]), np.concatenate([h, dp.h * float(look["h_scale"])])
            mass, temp = np.concatenate([mass, dp.m]), np.concatenate([temp, dp.temp])
            vd = dp.gamma_beta if self.colour else np.zeros_like(dp.x)
            if v.shape[1] == 4:  # N4: the disc's particles carry the neutral tag 1/2
                vd = np.c_[vd, np.full(len(vd), 0.5)]
            v = np.concatenate([v, vd])
        if self.rot is not None:  # into the hole's frame (spin on +z; render/spin_frame.py)
            x = x @ self.rot.T
            v = np.c_[v[:, :3] @ self.rot.T, v[:, 3:]]
            boxes = [{**b, "centre": tuple(self.rot @ np.asarray(b["centre"], float))}
                     for b in boxes]  # fmt: skip
        extra = [None] * len(boxes)
        neb = self._nebula3d()
        if neb is not None:  # the 3D nebula arm: its own box, its deposit cached (static)
            boxes, extra = [*boxes, neb[0]], [*extra, neb[1]]
        texs = textures_from_particles(x, h, mass, temp, v, self.grid, boxes,
                                       self.shot.brick_lattice(t / CODE_DAY),
                                       box_extra=extra)  # fmt: skip
        cam = self.plan.camera(i, self.width, self.height)
        if self.rot is not None:
            cam = rotate_camera(cam, self.rot)
        mode = OUT_COLOUR_PICTURE if self.colour else OUT_PICTURE
        # photon-ring pixels get ring_rays^2 rays (render/ring_samples.py: the ring is thinner
        # than a pixel; 4 rays drew it as a dotted line). Not for the low-res exposure probes.
        rr = int({**GAS_SETTINGS, **(self.shot.gas or {})}["ring_rays"])
        ring = ring_subsample_map(cam, n_ring=rr) if rr and not self._probing else None
        with gpu_turn():  # several render workers share one cloud GPU: one at a time
            scene = upload_scene(texs, self.model_at(i))
            pic, _ = render_gas(cam, scene, n_sub=self.n_sub, sky=self.sky, out_mode=mode,
                                sub_map=ring, spin=self.shot.spin)  # fmt: skip
            node = None
            if self.points and not self._probing:
                node, _ = render_gas(star_grid_camera(cam), scene, n_sub=1,
                                     out_mode=OUT_SKY_DIR_T, spin=self.shot.spin)  # fmt: skip
        if not np.isfinite(pic).all():
            raise FloatingPointError(f"frame {i}: {(~np.isfinite(pic)).sum()} non-finite values")
        if node is not None:  # channels 8-10: pinpoint stars x T
            size = np.radians(float(self.stars["size_deg"]))
            if size > 0:  # stars with a small size: points in open sky, arcs near the hole
                pts = gauss_stars(node[..., :3], node[..., 3], self.star_index, size)
            else:
                pts = splat_stars(node[..., :3], node[..., 3], self.star_index)
            pic = np.concatenate([pic, pts.astype(np.float32)], axis=-1)
        return pic

    def _nebula3d(self):
        """(box dict, cached GasGrid) of the shot's 3D nebula arm, or None (render/nebula3d.py;
        DECISIONS 2026-11-29). Built once: particles in the world frame, turned into the hole's
        frame with everything else, at 10^4 K, at rest, tagged 2 + colour tag (glow-only); the
        density scale is the cloud's mean starting density: the story's first snapshot's
        particles over a ball of [nebula3d] cloud_radius (the same for every clip)."""
        nd = self.shot.nebula3d
        if not nd or not int(nd.get("on", 1)):
            return None
        if self._neb is None:
            from nebula.render.gasgrid import CartesianBox, deposit_box
            from nebula.render.nebula3d import box_around, config_from_settings, sample

            cfg, box_n = config_from_settings(nd)
            first = load_snap(self.timeline.paths[0])
            m0 = float(np.mean(self._eos_mass(0)[1]))
            rho0 = m0 * len(first.ids) / (4.0 / 3.0 * np.pi * cfg.cloud_radius**3)
            p = sample(cfg, cloud_mean_rho=rho0)
            xn = p.x if self.rot is None else p.x @ self.rot.T
            # at rest; the tag channel always: 2 + its colour tag marks the glow-only material
            # (march.LineLook.neb_gain; gas merged into the box counts as neutral 1/2)
            vn = np.c_[np.zeros((len(xn), 3)), 2.0 + p.tag]
            box = box_around(xn, p.h, box_n)
            g = deposit_box(xn, p.h, p.mass, np.full(len(xn), 1e4), vn, CartesianBox(**box))
            self._neb = (box, g)
            print(f"  3D nebula: {len(xn)} particles, box {box['size']:.0f} units / {box_n} "
                  f"cells ({box['size'] / box_n:.1f} per cell)", flush=True)  # fmt: skip
        return self._neb

    def calibrate(self, probes=None):
        """Base exposure: median of the auto exposures of N_PROBES frames over the shot."""
        n = len(self.plan.video_t)
        idx = np.linspace(0, n - 1, N_PROBES).astype(int) if probes is None else probes
        pics = [self.picture(int(i)) for i in idx]
        gas = [auto_gas_exposure(self._gas_level(p), GAS_PERCENTILE, GAS_LEVEL) for p in pics]
        stars = [auto_star_exposure(self._stars(p)) for p in pics]
        self.base = Exposure(float(np.median(gas)), float(np.median(stars)))
        return self.base

    def _gas_level(self, pic):
        """The gas brightness the exposure is set on: grey I, or luminance Y in true colour."""
        return pic[..., 1] if self.colour else pic[..., 0]

    def _stars(self, pic):
        return pic[..., 4:7] if self.colour else pic[..., 1:4]

    def adapt_exposure(self, every_s=1.0, smooth_s=4.0, strength=0.75, probe_size=(320, 180)):
        """Base exposure (median of the probes) plus a smooth automatic exposure curve
        (adaptation_stops) from low-resolution probe frames every ``every_s`` seconds; for long
        shots whose gas brightness changes by orders of magnitude (cool cloud -> hot pass)."""
        n = len(self.plan.video_t)
        idx = np.unique(np.round(np.arange(0.0, self.shot.duration, every_s) * self.shot.fps)
                        .astype(int).clip(0, n - 1))  # fmt: skip
        size, n_sub = (self.width, self.height), self.n_sub
        self.width, self.height = probe_size
        self.n_sub = 1
        self._probing = True
        try:
            pics = [self.picture(int(i)) for i in idx]
        finally:
            (self.width, self.height), self.n_sub = size, n_sub
            self._probing = False
        gas = np.array([auto_gas_exposure(self._gas_level(p), GAS_PERCENTILE, GAS_LEVEL)
                        for p in pics])  # fmt: skip
        stars = [auto_star_exposure(self._stars(p)) for p in pics]
        self.base = Exposure(float(np.median(gas)), float(np.median(stars)))
        self.adapt = adaptation_stops(self.plan.video_t[idx], gas, self.plan.video_t, smooth_s,
                                      strength)  # fmt: skip
        return self.base, self.adapt

    def _nebula(self, i: int) -> dict:
        """Merged [nebula] settings at frame i ([[nebula_keys]] over the video)."""
        return nebula_at(self.shot, float(self.plan.video_t[i]))

    def model_at(self, i: int):
        """The emission model of frame i: self.model, with the line look of the colour arc at
        that time when the shot has [[nebula_keys]] (line settings go to the GPU every frame)."""
        model = self.model
        if self.shot.nebula_keys and getattr(model, "lines", None) is not None:
            lines = dataclasses.replace(model.lines, **line_look_knobs(self._nebula(i)))
            model = dataclasses.replace(model, lines=lines)
        if self.colour and self.shot.nebula is not None:  # look cheats (march.look_fade)
            nb = self._nebula(i)
            pos = np.asarray(self.plan.position[i], float)
            if self.rot is not None:  # the hole's frame (render/spin_frame.py)
                pos = self.rot @ pos
            cam = tuple(float(v) for v in pos)
            model = dataclasses.replace(model, haze_cut=float(nb["haze_cut"]),
                                        near_fade=float(nb["near_fade"]), cam_pos=cam)  # fmt: skip
        if self.vol_on:  # the painted backdrop made 3D (render/nebula_volume.py)
            vol, fin = self.nebula_volume()
            model = dataclasses.replace(model, nebula=(vol, fin, self.drag_map(i)))
        if self.colour:  # the round 8 surface disc of this frame's time ([disc] mode)
            disc = self.surface_disc(float(self.plan.sim_t[i]))
            if disc is not None:
                if self.rot is not None:  # its plane turned into the hole's frame
                    disc = dataclasses.replace(disc, normal=tuple(self.rot @ np.asarray(
                        disc.normal, float)))  # fmt: skip
                model = dataclasses.replace(model, disc=disc)
        return model

    def nebula_volume(self):
        """(Volume in the render's frame, Finish) of the shot's [nebula_volume]: the painted
        backdrop's recipe baked in 3D (cached on disk), seen from ``eye`` (default: the camera
        at t = 0), finished to the painted backdrop's sky level (DECISIONS 2026-11-30)."""
        if self._vol is None:
            from nebula.render import nebula_volume as NV

            nv = {**NEBULA_VOLUME_SETTINGS, **self.shot.nebula_volume}
            eye = nv["eye"] or self.plan.position[0]
            vcfg = NV.VolumeConfig(eye=tuple(float(v) for v in eye),
                                   blob=tuple(float(v) for v in nv["blob"]),
                                   front=float(nv["front"]), depth=float(nv["depth"]),
                                   edge=float(nv["edge"]), voxel=float(nv["voxel"]),
                                   voxel_depth=float(nv["voxel_depth"]),
                                   stretch=float(nv["stretch"]), gain=float(nv["gain"]),
                                   clarity=float(nv["clarity"]), arm=int(nv["arm"]),
                                   arm_root=tuple(float(v) for v in nv["arm_root"]),
                                   arm_bend=tuple(float(v) for v in nv["arm_bend"]),
                                   arm_r_root=float(nv["arm_r_root"]),
                                   arm_r_tip=float(nv["arm_r_tip"]),
                                   arm_gain=float(nv["arm_gain"]),
                                   arm_carve=float(nv["arm_carve"]),
                                   knot_gain=float(nv["knot_gain"]),
                                   arm_wobble=float(nv["arm_wobble"]))  # fmt: skip
            if nv["model"] == "layers":  # the painting's own layers as sheets (nebula_layers)
                from nebula.render import nebula_layers as NL

                bc = backdrop_config(self.stars)
                lcfg = NL.LayersConfig(eye=vcfg.eye, blob=vcfg.blob,
                                       spacing=float(nv["layers_spacing"]),
                                       width=float(nv["layers_width"]),
                                       texel_deg=float(nv["layers_texel"]),
                                       ball_sheet=int(nv["layers_ball_sheet"]),
                                       wave=float(nv["layers_wave"]),
                                       thick=float(nv["layers_thick"]),
                                       wave_deg=float(nv["layers_wave_deg"]))  # fmt: skip
                vol = NL.bake(bc, lcfg)
                fin = NL.finish_constants(bc, self._sky_level, bc.clarity)
                print(f"  nebula layers: {vol.dims} texels x {vol.maps.shape[0]}, "
                      f"{vol.maps.nbytes / 1e6:.0f} MB, sheets at rho {np.round(vol.rho)}, "
                      f"k1 {fin.k1:.3g}, k2 {fin.k2:.3g}", flush=True)  # fmt: skip
                self._vol = (vol if self.rot is None else vol.turned(self.rot), fin)
                return self._vol
            if nv["model"] == "hii":  # Nebula v2 (render/nebula_hii.py)
                from nebula.render import nebula_hii as NH

                hd = {k: (tuple(v) if isinstance(v, list) else v)
                      for k, v in (self.shot.nebula_hii or {}).items()}  # fmt: skip
                vol = NH.bake(NH.HiiConfig(**hd), vcfg.eye, vcfg.voxel, vcfg.voxel_depth)
            else:
                vol = NV.bake(backdrop_config(self.stars), vcfg)
            fin = NV.finish_constants(vol, self._sky_level, vcfg.clarity)
            print(f"  3D nebula: {vol.dims} voxels, {vol.data.nbytes / 1e6:.0f} MB, "
                  f"k1 {fin.k1:.3g}, k2 {fin.k2:.3g}", flush=True)  # fmt: skip
            self._vol = (vol if self.rot is None else vol.turned(self.rot), fin)
        return self._vol

    def drag_map(self, i: int):
        """The nebula pulled out by the cloud at frame i (render/nebula_drag.py), or None
        ([nebula_volume] drag = 0, or day 0). The cloud's path: its centre of mass at every
        snapshot up to drag_stop_day (+ 2 days), computed once."""
        from nebula.render import nebula_drag as ND

        nv = {**NEBULA_VOLUME_SETTINGS, **self.shot.nebula_volume}
        if not int(nv["drag"]):
            return None
        cfg = ND.DragConfig(sigma=float(nv["drag_sigma"]), fade_from=float(nv["drag_fade"][0]),
                            fade_to=float(nv["drag_fade"][1]),
                            stop_day=float(nv["drag_stop_day"]))  # fmt: skip
        if getattr(self, "_drag_path", None) is None:
            t_end = (cfg.stop_day + 2.0) * CODE_DAY
            days, cs = [], []
            for t, f in zip(self.timeline.times, self.timeline.paths, strict=True):
                if t > t_end:
                    break
                days.append(t / CODE_DAY)
                cs.append(np.load(f)["x"].astype(float).mean(axis=0))
            self._drag_path = ND.path_table(np.array(days), np.array(cs), days[-1])
        return ND.build_map(self._drag_path, float(self.plan.sim_t[i]) / CODE_DAY, cfg,
                            rot=self.rot)  # fmt: skip

    def _display(self, i: int) -> dict:
        """compose_colour's display-step settings at frame i (director.DISPLAY_SETTINGS)."""
        nb = self._nebula(i)
        tint = float(nb["neb_tint"])
        return {"saturation": float(nb["saturation"]), "agx": int(nb["agx"]),
                "punchy": float(nb["punchy"]), "bloom": float(nb["bloom"]),
                "blue": float(nb["blue"]), "neb_tint": tint,
                "neb_tint_rgb": self.tint_rgb() if tint > 0.0 else None}  # fmt: skip

    def tint_rgb(self) -> np.ndarray:
        """The neb_tint target (gas_frames.compose_colour): the 3D nebula's own colour within
        its knot's width of the cloud's start (nebula_volume.colour_at), else the painted
        backdrop's pink (backdrop.line_colours at its saturation), luminance 1."""
        if getattr(self, "_tint", None) is None:
            if self.vol_on:
                from nebula.render import nebula_volume as NV

                vol, fin = self.nebula_volume()
                nv = {**NEBULA_VOLUME_SETTINGS, **self.shot.nebula_volume}
                blob = np.asarray(nv["blob"], float)
                if self.rot is not None:
                    blob = self.rot @ blob
                bc = backdrop_config(self.stars)
                radius = np.radians(bc.knot_width_deg) * float(np.linalg.norm(blob - vol.eye))
                self._tint = NV.colour_at(vol, fin, blob, radius)
            else:
                from nebula.render.backdrop import LUMA, line_colours

                pink = line_colours()[0]
                sat = float(self.stars["backdrop_saturation"])
                rgb = 1.0 + sat * (pink - 1.0)
                self._tint = rgb / float(rgb @ LUMA)
        return self._tint

    def frame(self, i: int) -> np.ndarray:
        """uint8 sRGB frame i."""
        if self.base is None:
            self.calibrate()
        # Stops change the gas only: the stars stay a steady backdrop (opening up 2 stops for
        # the cooling stream made the star field noisy and over-bright; orbit_pass draft 3).
        stops = float(self.plan.stops[i]) + float(self.adapt[i])
        exp = Exposure(self.base.gas * 2.0**stops, self.base.stars)
        if self.stars["band_exposure"] is not None:
            exp = Exposure(exp.gas, float(self.stars["band_exposure"]))
        if self.points:
            # an unlensed star of magnitude mag_ref shows at display level `brightness`, at
            # any zoom: the splat gives it F / Omega_sky = F / Omega_pix
            cam = self.plan.camera(i, self.width, self.height)
            omega_pix = star_display_omega(cam.tan_half_vfov, self.height,
                                           int(self.stars["ref_height"]))  # fmt: skip
            pic = self.picture(i)
            img = compose_colour(
                pic[..., :8],
                exp,
                points=pic[..., 8:11],
                point_exposure=float(self.stars["brightness"]) * omega_pix,
                **self._display(i),
            )
        else:
            img = (compose_colour(self.picture(i), exp, **self._display(i)) if self.colour
                   else compose(self.picture(i), exp))  # fmt: skip
        fade = float(fade_factor(self.plan.video_t[i], self.plan.video_t[-1], self.shot.fade_out))
        if fade < 1.0:  # end fade, in linear light so it darkens evenly (stars too)
            img = to_uint8(srgb_encode(srgb_decode(img / 255.0) * fade))
        return img
