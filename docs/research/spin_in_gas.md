# Spin in the gas: research notes (2026-11-27 night)

Question from Hiten (2026-11-27): will the wobbling and tilting of the gas around the spinning
hole be implemented properly? Today the light is exact Kerr (spin 0.9) but the gas was simulated
around a non-spinning hole (Phantom iexternalforce = 12, generalised Newtonian, Tejeda & Rosswog).

## What Phantom offers (read in the source, github danieljprice/phantom @ 99a3154, 2026-11-27)

| Option | Gravity | Spin effects | Notes |
|---|---|---|---|
| iexternalforce = 12 (ours) | generalised Newtonian: exact Schwarzschild orbit shapes, ISCO 6 | none | what all story runs use |
| iexternalforce = 9 | Newtonian point mass | Lense-Thirring torque (extern_lensethirring.f90, Nelson & Papaloizou 2000 form, spin vector at blackhole_spin_angle) | wrong orbit shapes near the hole (no relativistic precession), so no crash where ours crashes |
| iexternalforce = 11 | Newtonian + an Einstein-precession term | Lense-Thirring as 9 | used by Nealon, Price & Nixon 2015 (Bardeen-Petterson); approximate apsidal precession |
| GR build (GR=yes, METRIC=kerr) | full general-relativistic SPH (Liptai & Price 2019), Kerr metric in Boyer-Lindquist coordinates | everything: frame dragging, oblateness, the ISCO moves to 2.32 at a = 0.9 | eos 12 (our gas + radiation) is allowed with GR (eos_works_with_gr: 2, 4, 10, 11, 12); cooling is called in the GR force loop (substepping.get_force -> cooling_abundances_update). Our patch (nebula_cool, nebula_recon) must be checked against the GR paths |

There is no built-in "generalised Newtonian + Lense-Thirring"; that would be a patch (our
phase-11 plan 11.3: a_LT + quadrupole added to the GN force, tested to 1% of the exact Kerr
nodal rate).

## Our Phantom patch vs the GR build (phantom/nebula_phantom.patch, 859 lines, vs @0855f82)

| Patch part | Files | In the GR build |
|---|---|---|
| nebula_cool (beta cooling with our floor) | cooling.f90, cooling_gammie.f90, checksetup | GR calls the same energ_cooling (substepping.get_force -> cooling_abundances_update): port needed but small; check its dt is the right clock (coordinate vs proper time: a few % near r ~ 10, labelled) |
| nebula_recon (reconstructed velocity jump in the shock viscosity) | dens.F90, force.F90 | **not needed**: the GR force has its own reconstruction switch `ireconav` (force.F90 reconstruct_dv_gr; needs maxdvdx = maxp), the same idea |
| gas + radiation EOS tweaks | eos.f90 | eos 12 is allowed with GR; our tweak to port |
| GN velocity tolerance | extern_gnewton.f90 | not used (no external force in GR) |

The patch is against @0855f82; Phantom has moved on (@99a3154 today): rebase or pin. GPL: stays a
patch file.

## The closest published work

Liptai, Price, Mandel & Lodato 2019 (arXiv:1910.10154): Phantom GRSPH, a star disrupted on an
e = 0.95 orbit by a spinning (a = 0.99) 10^6 M_sun hole, spin tilted 0-89 deg, ~0.5 M particles,
accretion radius 5. Results: tilted spin makes the stream miss itself at first (Lense-Thirring
nodal precession), so the crash is delayed; with efficient cooling ("isentropic": shock heating
removed) a narrow ring forms that precesses ~4 turns in ~40 hours (period ~10 h at ~15 R_g);
adiabatic: a thick torus precessing slowly (~4 deg in 120 h). No cost figures given.

## How big the wobble is in OUR story (exact Kerr nodal rate, a = 0.9, M = 4.3e6 M_sun)

Omega_nod = Omega_phi [1 - sqrt(1 - 4a r^-1.5 + 3a^2/r^2)], Omega_phi = 1/(r^1.5 + a);
GM/c^3 = 21.18 s (phases/phase-11-spin.md 11.1).

| ring radius r | wobble period | turn in the last 60 days of the story (torus, days 260-320) |
|---|---|---|
| 10 | 1.1 days | many turns (the inner disc twists fast: a warp) |
| 25 | 15.5 days | ~4 turns |
| 50 (our torus) | 118 days | **~180 deg: half a turn** |
| 60 | 203 days | ~107 deg |
| 1664 (the crash point) | ~11,000 years | none (but each pericentre passage twists the stream's plane by ~1.6-1.8 deg at 30 deg tilt: the streams can miss) |

So if the spin is tilted against the cloud's orbit, our ring visibly turns its tilt by about half
a turn over the story's last minute of video: a slow, clearly visible wobble, not an invisible
effect. Inside r ~ 25 (the render-time surface disc) it would twist much faster (a warp).

## Options (for Hiten's decision; cost to be measured, not guessed)

A. **Patch GN + Lense-Thirring + quadrupole into Phantom** (plan 11.3). Cheapest; precession
   rates within ~1% of exact Kerr; ISCO stays 6 (gas inner edge does not move). Same run cost as
   today (~$20-30 for a 100k story run on the sim VMs, from the R6.6 history). Patch stays a
   GPL patch file (rule).
B. **Phantom full GR (Kerr)**. "Proper": all spin effects, the inner edge moves in (matches the
   r_in the renderer already shows). Unknown cost: needs a benchmark (a short 10k run on a sim
   VM, ~$1) before any decision; our two patches need porting/checking on the GR paths.
C. **Look-only**: precess the render-time disc and tilt the rendered torus by the exact rate
   (no new run). Free, fast, but a labelled cheat.

Recommendation: benchmark B first (~$1, with Hiten's OK); if its cost is within ~2x of today's
runs, B is the honest "properly" answer; else A. C can be layered on either for the inner disc.

Sources: Liptai & Price 2019 (arXiv:1901.08064); Liptai, Price, Mandel & Lodato 2019
(arXiv:1910.10154); Nealon, Price & Nixon 2015 (arXiv:1501.01687); Phantom source (GPL-3.0,
read only, not copied).

## Benchmark result (2026-11-28 night, nebula-sim-2, ~/bench_spin, manifest.json)

Same start for all: R6.6 torus dump 600 (day ~300, 90k live particles), 8 threads, c4d-highcpu-8.

| Run | Build | Wall time per 1000 code units (~5.9 h of story) | Step |
|---|---|---|---|
| GN, with cooling (production settings) | ours (patched) | 492 s | 0.12 (our orbit limit) |
| GN, no cooling | ours (patched) | 447 s (536 s for 1200) | 0.12 |
| GR Kerr a = 0.9, aligned, no cooling | Phantom GR, unpatched | 2,798 s | 0.24 |
| GR Kerr a = 0.9, tilted 30 deg, no cooling | Phantom GR, unpatched | 2,630 s | 0.24 |

**GR is ~5.5-6x slower** (each step ~11x dearer; it takes steps twice as long). Tilt changes nothing.

Found on the way (AI_LOG 2026-11-28):
- Our nebula patch does not compile in the GR build (uses the GN external-force module). Port needed.
- Phantom GR refuses Gammie beta cooling (it assumes Omega = r^-1.5): our beta cooling needs a GR
  version (cooling time from the Kerr orbital frequency) before any GR production run.

## Cost estimate for the combined turbulence + tilted-spin run (100k, days 0-316)

From the story runs' history: days 0-104 a few hours, days 104-235 ~25 h (R6.1_100k_ph_b),
days 235-316 ~23.5 h (R6.6): **~55 h of VM time on GN today (~$20 at ~$0.35/h)**.

| Option | How | Wall time | Cloud cost | Code work first |
|---|---|---|---|---|
| A. GN + Lense-Thirring patch | whole run in our patched GN build | ~2.5 days | ~$20-25 | LT + quadrupole force in the patch, tested vs the exact Kerr nodal rate (1-2 days) |
| B. Full GR all the way | GR build for days 0-316 | ~12-13 days | ~$100-110 | port patch + GR beta cooling (2-3 days) |
| **B'. Hybrid** | GN days 0-235 (infall, crash; spin effects there are tiny: ~1.7 deg per pericentre at 30 deg tilt), then GR from day 235 (torus) | ~1.3 + 5.4 days | **~$55** | as B, plus a GN -> GR dump hand-over test |

Measured, not guessed, except: the turbulent cloud may change the step sizes (the 10k trials will
show), and the GR inner edge (ISCO 2.3 vs 6) is cut by the accretion radius 15 in both.
Recommendation: **A** if the wobble is the goal (it gives the ring's slow half-turn tilt at ~1% of the
exact rate, cheapest, soonest); **B'** if Hiten wants "proper" full GR for the torus phase.
