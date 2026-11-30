# The real 3D nebula (Hiten 2026-11-29: "the ball of gas looks 3d while the background doesn't")

Problem: the painted backdrop (render/backdrop.py) lives on the sky cube, infinitely far away, so
it shows no parallax: when the camera moves or turns, the cloud (real 3D gas at r ~5,000) slides
across the painting and visibly does not come out of the arm. Hiten chose "real 3D cloud".

## Approach (Go Attack choice, DECISIONS 2026-11-29)

**Static nebula particles through the gas renderer.** A procedural 3D field (the painted
backdrop's recipe: a lumpy body, folded fbm filaments, an arm whose tip wraps the cloud's start)
is sampled into fixed "nebula particles" (positions, smoothing lengths, 10^4 K, colour tags) that
are drawn by the same pipeline as the simulated gas (textures_from_particles -> gas_march.wgsl):

- correct 3D and parallax, lensed by the hole like everything else;
- the same emission-line colours as the blob (it looks like the same material tearing off);
- no new shader code (rule 2 risk stays low): only particles on the CPU side.

Labelled cheats (as the painted backdrop): the nebula does not feel gravity or move; it is
procedural, not simulated (phase-14 N3 would simulate it).

Geometry: the cloud starts at apocentre (5,000, 0, 0) moving +y; the opening camera sits near
(1,900, -6,600, 2,400) looking toward (2,500, 0, 0). The nebula body lies behind the cloud as
seen from there (x ~ 4,000-12,000, y ~ -1,000-8,000), the arm's tip around the cloud's start, so
the blob tears out of its tip. The log grid then has to reach ~16,000 (r_max 8,000 today): nr
scaled so the cell size near the hole is unchanged.

Cost: ~10^5-10^6 particles with large h (50-300): they land on the log grid; their deposit is the
same every frame (static particles, static grid), so it is cached once and added to each frame's
log texture.

## Steps

1. **render/nebula3d.py**: the generator (settings in the shot's `[nebula3d]`, off by default):
   deterministic particles from a seed; tests: reproducible, count, tip at the cloud's start,
   no particles inside the cloud's own volume (the blob is the simulated gas), field statistics.
2. **Renderer**: nebula particles appended in ShotRenderer.picture (world frame, before the spin
   frame turn), log grid only, cached deposit; tests: nebula off = unchanged frames; on = its
   particles reach the textures; cached = uncached deposit.
3. **Look round** (Mac stills, full frames): opening frames t = 0, 6, 12 s and a side swing that
   shows the parallax, painted backdrop on / dimmed / off.
4. **Cloud clip** of the opening (L4, 720p, every other frame) once the new production run's
   early dumps exist.
