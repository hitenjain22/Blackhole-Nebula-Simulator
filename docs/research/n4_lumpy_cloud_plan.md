# N4 lumpy, turbulent cloud: proposed step plan (2026-11-27 night, for Hiten's OK)

Phase-14 N4 (phases/phase-14-nebula.md) asks for a turbulent, lumpy cloud in the close-up story.
Built tonight (tested, not yet used by any run):
- physics/turbulence.py: solenoidal_field (k^-4, divergence-free, rms 1), lognormal_density,
  shell_spectrum, divergence_ratio. Tests: slope -4 and -11/3 by a per-mode fit with the exact
  sampling error (unbiased over 20 seeds), compressive share 1e-15, mean/rms exact, lump
  correlation exp(-1/2) at the set length (unbiased over 20 seeds).
- sim/turbulent_cloud.py: turbulent_velocities (field laid over the cloud, read at each
  particle, net momentum and spin removed: the tested orbit is kept; rms set). Tests pass.
- Pictures: outputs/checks/turbulent_cloud_first_look.png, lumpy_cloud_density_options.png.

## Numbers for our cloud (production radius 60, orbit r_p 25 / r_a 5000)

- Sound speed at 10^4 K: c_s = 5.05e-5 c (15 km/s; plan N4).
- Apocentre to pericentre: half the orbit, pi a^1.5 with a = 2512.5: 3.96e5 GM/c^3 = 97 days.
- Mach 1.5 turbulence moves gas ~1.5 x 5.05e-5 x 3.96e5 ~ 30 units by pericentre: the cloud
  (radius 60) puffs out by about half and develops lumps; matches the plan's "20-40 units".

## Key finding

The two papers our plan follows start with turbulent VELOCITIES on a smooth cloud and let the
turbulence make the clumps (Bonnell & Rice 2008; Mapelli & Trani 2016). Hand-placed density lumps
(lognormal, equal-mass particles) need a particle-placement method we have not built or tested
(a random placement adds Poisson noise and spurious pressure kicks). So:

## Proposed steps (each ends with pictures for Hiten)

1. **Turbulent velocities only** in scripts/phantom_ic.py (options turb_mach=, turb_seed=; off by
   default so old runs reproduce). Test: the written dump's centre of mass, its velocity and spin
   equal the smooth cloud's (1e-12). Free.
2. **Small trial runs** of the first ~20 days at 10k particles, Mach 0 / 1 / 2, to see the lumps
   form (the Phantom build is on the sim VMs: a few $ of cloud time; or our own code on the Mac,
   free but slower). Hiten picks the lumpiness from stills.
3. **(Optional) hand-placed density lumps** if the turbulence alone is not lumpy enough: build and
   test an equal-mass placement first.
4. **Production 100k run** with the chosen settings (cost estimate from R6.1/R6.6 history before
   starting; Hiten's OK). It replaces the story's sources, so the whole video is re-rendered from
   it: a big step, best combined with the spin-in-gas run (docs/research/spin_in_gas.md), since
   both need a new simulation.

Recommendation: do steps 1-2 next; plan ONE new production run that carries both the turbulence
and the spin (tilted), after the spin benchmark.

## Step 2 result (2026-11-28 04:50 PST, nebula-sim-2 ~/runs_ph/N4_trials_10k, commit 85155df)

10k particles, Mach 0 / 1 / 2 (same seed), R6.1_100k_ph_b physics, apocentre to day 93: ~84 s
each. Picture: outputs/checks/turbulent_cloud_trials_zoom.png (and _mach0-1-2.png, wide).
Mach 0 stays a smooth egg; Mach 1 roughens; **Mach 2 tears the edges and grows a dense filament
by day ~56** that runs along the stream at day 84. At 10k the lumps are coarse: 100k will show
finer ones. Suggested (Hiten's pick): Mach 2 (or 1.5) for the production run; hand-placed density
lumps (step 3) look unnecessary.
