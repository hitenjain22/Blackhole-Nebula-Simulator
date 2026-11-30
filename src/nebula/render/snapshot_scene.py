"""Render textures from a saved run snapshot (phases/phase-08-gas-rendering.md 8.3): load the
particles, take temperatures from the run's equation of state, deposit onto the log grid
(and optional detail boxes) and build march.Texture objects."""

import json
from pathlib import Path

import numpy as np

from nebula.analysis.cloud_metrics import snapshot_temperature
from nebula.physics.redshift import gn_static_frame_velocity
from nebula.render.bricks import deposit_bricks, fine_particles, texture_from_bricks
from nebula.render.gasgrid import (
    R_SUPPORT,
    CartesianBox,
    LogSphericalGrid,
    deposit_box,
    deposit_log_split,
    merge_grids,
)
from nebula.render.march import BLEND_CELLS, T_REF, Texture, texture_from_gasgrid


def snapshot_textures(
    run_dir: Path, snap: int, grid: LogSphericalGrid | None = None, boxes=()
) -> tuple[list[Texture], float]:
    """([log-grid texture, box textures...], snapshot time in code units).

    Particle mass: the cloud is 1 code mass unit split equally (sim/cloud.py), so
    m = 1 / N(snapshot 0)."""
    run_dir = Path(run_dir)
    eos, mass = run_eos_and_mass(run_dir)
    d = np.load(run_dir / "snapshots" / f"snap_{snap:05d}.npz")
    x, h = d["x"].astype(float), d["h"].astype(float)
    t = snapshot_temperature(eos, d["rho"].astype(float), d["u"].astype(float))
    m = np.full(len(h), mass)
    # Phase 9: grids carry the gas velocity as gamma beta in the static frame (phase-09 9.2)
    v = gn_static_frame_velocity(x, d["p"].astype(float))[1]
    texs = textures_from_particles(x, h, m, t, v, grid, boxes)
    return texs, float(d["t"])


def run_eos_and_mass(run_dir: Path) -> tuple[str, float]:
    """(equation of state name, particle mass) of a run: the manifest's particle_mass (written
    by scripts/ph_to_snapshots.py from Phantom's massoftype) if present, else 1 / N(snapshot 0)
    (our runs: the cloud is 1 code mass unit split equally and snapshot 0 is the start)."""
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "manifest.json").read_text())["config"]
    if "particle_mass" in config:
        return config.get("eos", "gasrad"), float(config["particle_mass"])
    n0 = len(np.load(run_dir / "snapshots" / "snap_00000.npz")["h"])
    return config.get("eos", "gasrad"), 1.0 / n0


def inside_boxes(x, h, boxes) -> np.ndarray:
    """Particles whose whole footprint lies deep inside a detail box: kernel support (or one
    cell, for the trilinear fallback) plus the box's blending zone plus one cell of margin.
    Where they deposit, the sampled field is the box's alone (box weight 1)."""
    deep = np.zeros(len(h), bool)
    for b in boxes:
        box = CartesianBox(**b)
        reach = np.maximum(R_SUPPORT * h, box.dx) + (BLEND_CELLS + 1.0) * box.dx
        off = np.abs(x - np.asarray(box.centre, float)).max(axis=1)
        deep |= off + reach <= 0.5 * box.size
    return deep


def textures_from_particles(x, h, m, t, v, grid=None, boxes=(), bricks=None,
                            box_extra=None) -> list:  # fmt: skip
    """[log-grid texture, box textures...] from particle arrays (code units; t in K); with
    ``bricks`` (a bricks.BrickLattice) [log-grid texture, box textures..., brick texture]:
    the fine particles (bricks.fine_particles) go to the bricks only, the rest to the log grid
    only, so each particle is deposited exactly once. The log grid uses
    gasgrid.deposit_log_split (very wide particles via a coarser grid: ~4x faster late frames,
    density within ~1%, ledger exact; optimization review 2026-11-23).

    Particles deep inside a detail box go into the box only. In the log grid their mass would
    be spread over its cells, which far from the hole are hundreds of units wide, so a cloud at
    r = 5,000 became a glowing fog around the box (and the camera) in the first approach
    preview, with the box showing as a bright square. Inside the box nothing changes (the box
    alone is sampled there); outside, those particles have no mass. ``box_extra``: per box, a
    cached GasGrid on that box merged into it (gasgrid.merge_grids) or None. An additive box
    (``"add": True``, CartesianBox.add; the 3D nebula) holds only its ``box_extra`` deposit:
    the particles go to the log grid and bricks as if it were not there, and the renderer adds
    its fields on top (march.sample), so gas inside it keeps the bricks' fine cells."""
    grid = grid or LogSphericalGrid()
    m = np.broadcast_to(np.asarray(m, float), (len(h),)).copy()
    detail = [b for b in boxes if not b.get("add", False)]
    keep = ~inside_boxes(x, h, detail) if detail else np.ones(len(h), bool)
    extra = list(box_extra) if box_extra is not None else [None] * len(boxes)
    box_texs = []
    for b, ex in zip(boxes, extra, strict=True):
        if b.get("add", False):
            if ex is None:
                raise ValueError("an additive box needs its box_extra deposit")
            box_texs.append(texture_from_gasgrid(ex))
            continue
        g = deposit_box(x, h, m, t, v, CartesianBox(**b))
        if ex is not None:  # a cached static deposit on the same box
            g = merge_grids(ex, g)
        box_texs.append(texture_from_gasgrid(g))
    if bricks is not None:
        # with boxes too (the 3D nebula's box, DECISIONS 2026-11-29): particles deep inside a
        # box go to the box only, the rest as before (fine ones to the bricks, others to the
        # log grid), so each particle is still deposited once outside the boxes
        fine = fine_particles(x, h, bricks, grid) & keep
        rest = ~fine & keep
        log = deposit_log_split(x[rest], h[rest], m[rest], t[rest], v[rest], grid)
        # velocities only when there are any (Phase 9 colour); zeros skip the extra passes
        vf = v[fine] if np.any(v) else None
        bg = deposit_bricks(x[fine], h[fine], m[fine], t[fine], bricks, v=vf)
        return [texture_from_gasgrid(log), *box_texs, texture_from_bricks(bg, T_REF)]
    texs = [texture_from_gasgrid(deposit_log_split(x[keep], h[keep], m[keep], t[keep], v[keep],
                                                   grid))]  # fmt: skip
    return texs + box_texs
