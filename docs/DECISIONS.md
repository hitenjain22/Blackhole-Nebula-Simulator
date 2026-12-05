# Decisions

Agreed changes and choices not fixed by the plan, with the reason (CLAUDE.md rule 7). Newest last.

---

## 2026-10-14: Python 3.12 pinned (Step 0.1)

Pinned with `uv python pin 3.12` (`.python-version`). 3.12 is the newest Python with Intel-Mac (x86_64) wheels for every package we need, in particular Numba/llvmlite (below). Fallback if a later step fails: 3.11.

## 2026-10-14: Numba pinned to 0.62.x (Step 0.1)

Numba 0.63 and later depend on llvmlite ≥ 0.46, and llvmlite published no `macosx_*_x86_64` wheels after **0.45.1** (checked on PyPI's file lists). Without a wheel, uv tries to build llvmlite from source, which needs LLVM and fails on this Mac. So `pyproject.toml` requires `numba>=0.62.1,<0.63` (llvmlite 0.45.1).

Consequence: Numba 0.62 supports NumPy only up to 2.3, so uv resolved **NumPy 2.3.5** (not the latest 2.5). Never run `uv lock --upgrade` without checking this pin still holds.

Resolved versions at the time: numba 0.62.1, llvmlite 0.45.1, numpy 2.3.5, scipy 1.18.1, matplotlib 3.11.2, wgpu 0.32.0, imageio 2.38.1, imageio-ffmpeg 0.6.0, pytest 9.1.1, ruff 0.17.0 (exact versions are locked in `uv.lock`).

## 2026-10-14: Numba speed calibration (Step 0.3)

Stand-in neighbour sum (`nebula._bench.pairs`, `scripts/numba_bench.py`), ~55 neighbours per point, short burst (not sustained; Phase 10 measures throttling over 60 minutes):

| N | 1 thread | 2 threads | 4 threads | speed-up at 4 |
|---|---|---|---|---|
| 10,000 | 1.67 × 10⁷ pairs/s | 3.33 × 10⁷ | **4.33 × 10⁷** | 2.59× |
| 50,000 | 1.31 × 10⁷ | 2.53 × 10⁷ | **3.08 × 10⁷** | 2.35× |

Results were bit-identical for 1, 2 and 4 threads. 50k is slower per pair, probably because its data no longer fits in the CPU cache (not investigated). Phases 3–7 recalibrate their time estimates from the 4-thread figures; the real SPH rate is measured in Phase 3 (§3.4).

## 2026-10-14: GPU check (Step 0.4)

wgpu 0.32 on the Iris Plus (Metal) works. Check pattern (2,000 loop iterations per pixel) at 1280 × 720 in 256 × 256 tiles: **~150 ms per image, ≤ 12 ms per tile** (first tile ~0.3 s including shader compilation). GPU matches the float32 CPU reference to 1.5 × 10⁻⁶ (tolerance 10⁻⁵). No fallback needed; Phase 2 proceeds on the GPU path. Readback uses `queue.read_buffer` once per tile.

## 2026-10-14: "Relative error" of a vector means per vector (Step 1.2)

For vector results (velocities, accelerations), a relative tolerance is applied to the length of the error vector divided by the length of the vector (`check(..., per_vector=True)`), not to each x, y, z component separately. Component-wise relative error depends on how the coordinate axes happen to point: a component that is nearly zero makes a perfect result look bad. Evidence from the first run: v → p → v round trip 4.0 × 10⁻¹⁶ per vector but 7.9 × 10⁻¹⁴ on one component 3,000× smaller than its vector; Hamilton's-equations check 1.1 × 10⁻⁸ per vector, 1.0 × 10⁻⁵ on one component 2,700× smaller than its vector. The tolerance numbers themselves are unchanged. Scalars are still compared element by element.

## 2026-10-14: GN formulas checked against the paper (Step 1.2)

`physics/gravity.py` was checked against Tejeda & Rosswog 2013 (arXiv:1303.4068): the Lagrangian (Eq. 2.11; Cartesian form A.4) and the Cartesian acceleration (Eq. A.5) match the plan's formulas with r_g = GM/c² = 1. The independent finite-difference test was confirmed to catch three deliberate typos (a 3 → 2 coefficient, a sign flip, a wrong power).

## 2026-10-14: Orbit time-step parameter η_orb = 0.00125 (Step 1.4)

Requirement (phase-01 Step 1.4, test 4): over 3 radial periods of the cloud orbit (r_p = 25, r_a = 5,000) with quantized adaptive steps η r^(3/2), |ΔH/H| < 10⁻⁴. Tested as the **maximum** over the run (the leapfrog's energy error swings up at each pericentre and returns; expected-values §2 warns to test the maximum).

| η | steps (3 orbits) | max \|ΔH/H\| | end \|ΔH/H\| | radial period error | precession |
|---|---|---|---|---|---|
| 0.005 (plan's suggestion) | 10,295 | 1.05 × 10⁻³ ✗ | 4.2 × 10⁻⁵ | 2.6 × 10⁻⁵ ✗ | 24.0395° |
| 0.0025 | 20,577 | 2.6 × 10⁻⁴ ✗ | 5.5 × 10⁻⁶ | 2.3 × 10⁻⁶ | 24.0397° |
| **0.00125** | 41,155 | **6.4 × 10⁻⁵** ✓ | 5.1 × 10⁻⁷ | 5.6 × 10⁻⁷ | 24.0398° |

The plan's "η = 0.005 gave 4 × 10⁻⁵" was the end-of-run value; the maximum is 25× larger. Relative to |H| the error is amplified because the orbit is nearly parabolic (|H| = 2 × 10⁻⁴ while the potential at pericentre is 0.04). **Chosen: η_orb = 0.00125** (also the value Phase 4's ledger test already specifies). Consequence: ~13,700 orbit steps per radial orbit per particle instead of the ~3,400 the plan assumed; Phase 4–7 cost estimates must use this. Option to revisit in Phase 4 (via rule 7, with tests): time-symmetric step selection (Hut, Makino & McMillan 1995), which may allow a larger η. Fixed-step tests use η = 0.02 for the circular orbit (plan's reference value; max |ΔH/H| 5.6 × 10⁻⁹ over 1,000 orbits).

## 2026-10-14: ISCO demo uses a radial push, not a slow-down (Step 1.5)

The plan's ISCO demo ("circular orbits at r = 6.2 and 5.8 with a 0.1% velocity nudge") doesn't say which way to nudge. A 0.1% slow-down makes **both** particles plunge: it lowers L² below 12, the minimum for any circular orbit (r = 6.2: L² 12.0125 → 11.9885), so the stable "valley" outside r = 6 disappears. Used instead: the same small inward radial push for both (radial velocity 0.1% of the orbital speed, L unchanged). Result: r = 6.2 oscillates between 6.165 and 6.234 to t = 2,500; r = 5.8 plunges at t ≈ 320. The plot title states the push.

## 2026-10-14: Star field look (Step 2.4; artistic, not physics)

Procedural sky (no catalogue): 100,000 stars, magnitudes −1 to 8 with N(<m) ∝ 10^(0.5 m), temperatures 3,000–30,000 K (placeholder colours until Phase 9), Gaussian spots of 1.5 texels; cube map 2048² × 6 faces, rgba16float with mips, 268 MB on the GPU (plan: ≈ 270 MB). **Milky Way band included (Hiten's choice).** Brightness chosen by eye from a comparison of 0.08 / 0.6 / 15 / 40: **15** (soft glow; 40 looks foggy). Preview exposure: the 99.98th-percentile pixel luminance maps to display 0.5 (the 99th percentile over-exposed faint stars into "snow"). Final shots set exposure by keyframes (Phase 9); star brightness is an artistic multiplier, labelled in the credits (phase-09 §9.5). Building the map takes ~25 s; worth caching once videos need it.

## 2026-10-14: Renderer timing and Phase 8–9 budget (Step 2.6)

Star field + black hole (no gas), Iris Plus GPU, `scripts/render_benchmark.py`:

| Resolution | Rays/px | GPU render | Tone map + encode (CPU) | Per frame | 2-min video (3,600 frames) |
|---|---|---|---|---|---|
| 1280×720 | 1 | 0.10 s | 0.41 s | 0.51 s | 31 min |
| 1280×720 | 4 | 0.16 s | 0.46 s | 0.62 s | 37 min |
| 1280×720 | 16 | 0.46 s | 0.30 s | 0.76 s | 46 min |
| 1920×1080 | 1 | 0.21 s | 0.76 s | 0.97 s | 58 min |
| 1920×1080 | 4 | 0.41 s | 0.71 s | 1.12 s | 67 min |
| 1920×1080 | 16 | 1.02 s | 0.71 s | 1.73 s | 104 min |

Slowest GPU tile 0.074 s (limit ~1 s): 256 × 256 tiles are fine. Not yet measured: 4K (~4× 1080p).

**Notes.** (1) At low ray counts the CPU tone-mapping step costs more than the GPU render; moving it to the GPU (Phase 9 or 10) would cut ~0.4–0.7 s per frame. (2) Phase 8–9 estimate: the plan expects gas to make each ray ~10–50× more expensive. At 1080p, 4 rays/px that is ~4–20 s per frame of GPU time, plus < 1 s of particle deposition: a 2-minute video takes ~4–20 hours, i.e. one or two overnight renders, consistent with the plan's budget (phase-08 §8.7: ~20 s/frame, two nights).

## 2026-10-14: Shock capturing and the energy-conservation test (Step 3.5)

**Formulas** copied from Phantom (Price et al. 2018) Eqs. 39–54: Monaghan signal-velocity viscosity with α on the sound-speed part only and β = 2; viscous heating on approaching pairs only (matches the viscous work exactly); Price 2008 conductivity with α_u = 1; Phantom's variant of the Cullen & Dehnen switch (α_max = 1, σ_decay = 0.1, Balsara-type limiter, backward-Euler decay), gradients with the linear-exact matrix correction.

**Plan test 8** (isolated box, full scheme, energy < 10⁻⁶ over 1,000 fixed steps). The equations conserve energy exactly at every instant (measured 7 × 10⁻¹⁸ relative); what remains is the second-order time-stepping error of the kick-drift-kick integrator with predicted velocities, falling 3.8× per halving of dt. Setup: an isolated sphere cut from the glass (738 particles), random velocities 0.3 c_s, u in 0.5–1.5. Max |ΔE/E| over 1,000 steps: 2.1 × 10⁻⁶ at dt = Courant/16 (fails), **5.0 × 10⁻⁷ at Courant/32 (passes)**. Chosen: Courant/32 for this test. Caveat: 1,000 such steps cover the time of ~31 normal steps. Production runs use Phase 4's block steps and their own ledger tests (phase-04 test 4).

**Open for Phase 4/5 (rule 7, to agree with Hiten):** Phantom uses a different conductivity signal speed when external forces act (|v_ab · r̂_ab|, its Eq. 44, after Wadsley et al. 2008) because the pressure-based one conducts heat spuriously in hydrostatic gas held up by gravity. Both are implemented (`COND_PRESSURE`, `COND_VELOCITY`); Phase 3 tests use the plan's pressure-based form.

## 2026-10-14: Default SPH kernel changed to Wendland C4 (Step 3.6; Hiten's decision)

**What the plan said:** cubic spline, η = 1.2 (≈ 58 neighbours) by default; Wendland C4 "as an alternative selected by config" (phase-03 §3.1).

**What happened:** plan test 4 (sound wave, amplitude 10⁻⁴, on a relaxed glass) requires the L1 error to decrease with resolution. With the cubic spline it did not: slice-averaged L1 6.2% at 32 particles per wavelength, 7.7% at 64. Diagnosis: (1) the loss is not time-step error (halving dt changed nothing) and not dissipation (≈ 6% height loss per period with viscosity and conductivity both off); (2) on a regular lattice the same wave keeps its height (99.3% → 99.9%), so it is scattering by the glass's disorder; (3) the cubic-spline glass cannot be relaxed below a noise floor of 0.34% (50, 400 or 1,500 extra settling steps: 0.34–0.39%), 34× the wave's amplitude. This is SPH's known resolution-independent ("E0") error, which depends on neighbour number, not particle count.

**Wendland C4, η = 1.6 (≈ 137 neighbours):** glass noise floor 0.13%; L1 2.3% → 1.3% (32 → 64 per wavelength; decreasing, as required); phase error 0.32% → 0.17% (limit 1%). Cost: ≈ 2.4× more neighbour pairs per step.

**Decision (Hiten, 2026-10-14):** Wendland C4 with η = 1.6 is the project default (`physics.kernels.DEFAULT_KERNEL`). Both glasses in `data/` were regenerated with it (noise 0.13%). The cubic spline stays available by name. The Sod shock tube passed with the cubic spline (plateaus within 1.5%) and is re-run with Wendland C4.

**Update to the Step 3.5 energy test after the kernel change (2026-10-14):** with Wendland C4 (larger h, so a longer Courant step) and the regenerated glass, the 1,000-step test gave max |ΔE/E| = 1.16 × 10⁻⁶ at Courant/32 (fails) and **2.6 × 10⁻⁷ at Courant/64 (passes)**; the step is now Courant/64. Same caveat as before: the equations conserve energy to round-off; this test bounds the time-stepping error only.

## 2026-10-15: Gresho criterion, Sedov constant, and Sedov after the speed-up (Step 3.7; decided overnight, Hiten asleep)

- **Gresho "substantially":** the plan asks the switch to "cut the error substantially". Made quantitative as: velocity L1 at t = 1 with the switch ≤ 70% of the L1 with constant α = 1, and falling with resolution. Measured: 0.143 / 0.255 = 0.56 (16 per unit length), 0.091 / 0.195 = 0.47 (32 per unit); switch L1 0.143 → 0.091 with resolution. The vortex is 2D, run as a slab periodic in z (thickness 1/2).
- **Sedov constant verified:** new script `reference/scripts/22_sedov_constant.py` integrates the self-similar equations: ξ₀ = 1.151666 for γ = 5/3 (quoted 1.1517), 1.032777 for γ = 1.4 (classic 1.033). Noted in expected-values §4 without changing the value.
- **Order:** the Sedov blast needs ~110,000 particles (R ≥ 10 h inside the periodic box) with one global time step; at the measured speed (~7 minutes per time unit for 16,000 particles) that is many hours. Step 3.8 (speed) is done first, then the Sedov test. Nothing is skipped.

## 2026-10-15: SPH speed work and measured speed (Step 3.8; done overnight)

Profiling first (plan: "measure before optimizing"): the cKDTree neighbour lists took ~4× longer than the density and force passes together. Changes, each tested for identical results:
1. **Numba cell-grid neighbour search** (`find_neighbours_numba`), identical lists to the cKDTree reference in 6 cases (open/periodic, a 16:1 periodic box, isolated particles, a 100× smoothing-length range). ~1.5–2.7× faster than the cKDTree.
2. **List reuse between steps** (`NeighbourCache`): lists built with a search margin are reused while provably complete (each particle's usable margin shrinks by the largest displacement since the build; the density solver flags any particle that would exceed it, and the lists are rebuilt). Margin 1.4 (fastest of 1.25 / 1.4 / 1.6 on the Gresho and Sod set-ups); rebuilt on ~10–30% of steps.
3. **Distances computed once per particle** in the density solver (not per Newton iteration).
4. **Tightened lists** for the force and gradient passes (only r < 2 max(h_i, h_j)): bit-identical forces, ~half the pairs. Courant's v_sig,max is now taken over interacting neighbours only (as intended).
5. The density solver's list growth was made more robust (doubling, up to 12 rounds), after a test with 25× undersized starting h failed with the old 1.5× / 8 rounds.

**Measured** (`outputs/checks/sph_benchmark.txt`; varies ±15% with the Mac's temperature): density + force passes ≈ 70,000–83,000 particle-updates/s at 8k and ≈ 58,000–67,000 at 49k; a full hydro step (with the switch's gradient pass and list rebuilds) ≈ 30,000 updates/s at both sizes. Gresho vortex at 16k: 0.53 s per step (was ~1.8 s).

**Against the plan's target (≥ 2 × 10⁵ updates/s at 10k for density + force):** not met; ≈ 2.5–3× short. Most of the gap is the kernel: Wendland C4 has ≈ 2.4× the cubic spline's neighbours (Hiten's Step 3.6 decision, for accuracy). Not pursued further now (plan: "if far below, profile and fix before Phase 5"; the plan's main rule is never to trade accuracy for speed). Remaining options, in order of payoff: (a) Phase 4's block time steps (most particles in the real problem take far fewer steps; the plan's main speed lever); (b) merge the gradient pass into the force pass; (c) a faster list build (single pass, per-thread buffers). Phase 4–7 time estimates must use these measured rates.

## 2026-10-15: Sedov blast settings and the run cache (Step 3.7b; decided overnight, Hiten asleep)

- **Background energy:** the plan says "u_background ~10⁻⁶ of the blast". The first set-up gave the cold gas u = 10⁻⁶ × the hottest particle's u, which added up to 1.2% of the blast energy (it is spread over 110,592 particles). Now the background is u = 10⁻⁶ per unit mass, i.e. total background energy 10⁻⁶ of E = 1.
- **Step size for the Sedov test: Courant 0.075 (a quarter of 0.3).** With the usual 0.3 the shock radius passed easily (−0.5% to −0.6%, limit 5%), but total energy fell by 0.26% (my own extra check asks for < 0.1%; the plan only asks for the radius). The loss happens in the first few steps of the explosion and is time-step error, not a bug: on 32,768 particles it was 0.16%, 0.064% and 0.020% at Courant 0.3, 0.15 and 0.075 (falling ~3× per halving), and constant afterwards. Following the Step 3.5 precedent (conservation tests use smaller steps; tolerances are never loosened), the test runs at 0.075. Phase 4's block steps give the hot centre its own short steps, which is the real fix in production.
- **Run cache:** the 110,592-particle run (~8 minutes at Courant 0.3, ~4× that at 0.075) is shared by the slow test and the plot script through `testproblems.cached`, keyed by a hash of the source files the run depends on (`FINGERPRINT_FILES`) and the stored glasses. Any change to those files makes the test recompute; a cached result is never reused for different code.

## 2026-10-15: Conductivity signal speed with the hole (Phase 4; decided overnight)

Open question from Step 3.5. **Decision:** runs with the black hole use Phantom's velocity-based conductivity signal speed |v_ab · r̂_ab| (`COND_VELOCITY`, Phantom Eq. 44), the form Phantom itself uses whenever external forces act; the pressure-based one conducts heat in gas held up against gravity. The Phase 3 test problems (no gravity) keep the plan's pressure-based form. `CoupledConfig` defaults to `COND_VELOCITY`.

## 2026-10-15: Block time-step design choices (Steps 4.1–4.4; decided overnight)

- **Steps stored as [n_beg, n_end] on the integer timeline** (int64 ticks, K_MAX = 40), not as "level + phase". Every particle step is a plain kick–flow–kick of length L = n_end − n_beg; with one level for all particles the scheme reproduces the Step 4.2 shared-step scheme bit-for-bit (tested).
- **Inactive neighbours are predicted from their step start** with a gravity-only GLF flow over the elapsed time (plan 4.1), not by drifting everybody step by step. Momentum and internal energy use the standard predictors (p_flow + a(s − L/2), u_half + du/dt(s − L/2)).
- **Density, h and Ω of inactive neighbours are computed exactly**, every system step, for every neighbour of an active particle (forces still only for the active ones). First tried: GADGET-2's predictor ρ e^(−∇·v s). It fixed the plan's mixed-level sound wave (error 35% above the one-level run → 4% below), but a stricter check showed the scheme was still only *first order* in energy on mixed levels: an isolated ball with random motions, half the particles 4× shorter steps, energy error falling only 2× per halving of the step. Cause, found by switching pieces off: (1) the gradient-pass ∇·v is not exactly the rate at which the SPH density sum changes, and (2) the neighbours' grad-h factor Ω is stale. With exact neighbour densities and Ω, pure pressure is cleanly second order (3.9×, 3.95×, 3.97× per halving), as is the full scheme with constant α. With the Cullen–Dehnen switch on, a first-order residue remains (an inactive neighbour's α is held at its last value while its own heating uses the updated value); this is inherent to individual steps with a switch that jumps, and is small (measured below).
- **Only active particles are computed:** the density, gradient and force passes and the list tightening take an optional `rows` argument; row for row they are bit-identical to the full passes (tested), and with `rows` omitted the old results are reproduced bit-for-bit (checked on Sod, Gresho and Sedov before the change was kept). Reused neighbour lists are also checked to be complete for every inactive neighbour.
- **Limiter and wake-up:** neighbouring levels differ by at most 2 (Saitoh & Makino 2009). An inactive neighbour more than 4× slower than an active particle is woken by Durier & Dalla Vecchia's App. C rule (end no later than n + T′, opening kick corrected by a(L′ − L)/2). Their App. D ("time-step update" for instantaneous energy injection) is not needed until a feedback-like event exists (none in this project so far); noted for later phases.
- **Mixed-level Sod and sound wave tests** (plan test 2): half the particles forced 2 levels shorter. Marked slow (~70 s together), like Phase 3's Sod test.

## 2026-10-15: Hot-blob ledger test: blob 100× cooler than the plan's (Step 4.2; decided overnight — please review)

**What the plan says** (phase-04 test 4): u = 4 × 10⁻⁶ (sound speed ≈ 2 × 10⁻³), "enough pressure to matter, but not so much that the blob blows apart during the orbit". The expected-values numbers for this orbit come from a gravity-only calculation, so the second half of that sentence was never checked.

**What happened:** with u = 4 × 10⁻⁶ the blob has no self-gravity to hold it, so it expands freely at up to ~3 c_s. By t ≈ 10,000 its smoothing lengths had grown from ~1 to ~20–60 (a diffuse cloud, not a blob), and the expansion changed some particles' angular momentum from 7.20 to as low as 3.18. Below 4 the hole captures a particle: one did, and the run stopped at t = 12,595 with "particle inside r = 2.5" (the integrator's refusal, working as intended). Eight of 505 particles had dropped below 5.

**Decision (recommended option, taken while Hiten was asleep):** keep the plan's intent, change the number: u = 4 × 10⁻⁸ (sound speed ≈ 2 × 10⁻⁴). Free expansion then changes angular momentum by at most ~4%, and the blob only grows a few times its size by pericentre. Every requirement of the test (ledger < 10⁻⁵, factor 3–5 per halving, angular momentum < 10⁻¹⁰, wrong coupling flat and much larger) is unchanged, and each run now records the lowest particle angular momentum and the largest smoothing length so that it proves the blob held together. The alternative, removing particles that come within r_acc = 4 (Phase 5's accretion, with ledger entries), was not chosen because the plan says this test runs without accretion.

**Update, same night (the cooler blob alone was not enough):** a tracked run with u = 4 × 10⁻⁸ passed pericentre cleanly (t ≈ 13,500; lowest particle angular momentum 6.69, gas heated ~2,000×), but then failed at t = 22,720 in the same way. Cause: at r_p = 25 the tides tear a blob this size apart. The spread of orbital energy across it (~R/r_p² ≈ 0.005) exceeds its binding energy (0.0019), so its most bound debris returns for a second pericentre from t ≈ 19,000 while the centre is still outbound. That debris meets the stream (u jumps 100×), loses its angular momentum (6.7 → 0.15), and falls in. ~~This is real physics (the stream collisions of Phase 6), not a code error.~~ **Corrected 2026-10-15 (review `docs/review-2026-10-15-plunge.md` §2e): this is numerical, not real physics.** The returning debris is so sparse that its SPH smoothing lengths span the hole (2h/r = 5–18, 32–100% of neighbour pairs across the hole), and the artificial viscosity brakes gas moving in opposite directions against each other. With viscosity off the same blob runs to t = 26,000 with every particle's angular momentum above 7.03. The first pass (to t = 18,000) is fully resolved (2h/r ≤ 0.5, no pairs across the hole), so the Phase 4 ledger test stopped there remains valid. With the plan's u = 4 × 10⁻⁶ the swollen blob (size ~100 at pericentre) already collides with itself on the way in, which explains the first failure at t = 12,595.

**Revised decision:** keep u = 4 × 10⁻⁸ and measure from apocentre through pericentre to **t = 18,000** (`blob.T_END_BLOB`), instead of one full radial orbit. This includes the whole squeeze-and-heating episode and the largest gravity error (at pericentre), and stops before any debris returns. Each run checks that no particle's angular momentum falls below 5 (capture happens below 4). Requirements and tolerances are unchanged. **Hiten:** if you would rather keep the plan's full orbit, the alternative is to add accretion (r_acc = 4, with ledger entries) to this test; it is a Phase 5 feature anyway.

## 2026-10-15: Block-step hot-blob ledger: angular momentum (Step 4.5; overnight — please review)

With block steps the hot-blob ledger passes the plan's energy requirements (max error 4.06 × 10⁻⁶ < 10⁻⁵; 1.63 × 10⁻⁵ → 4.06 × 10⁻⁶, ratio 4.0). Total angular momentum drifts by 3.1 × 10⁻¹⁰ (coarse 1.1 × 10⁻⁹): exact conservation (the shared step gives 2 × 10⁻¹⁵) needs every pair force to act on both particles at the same instant, which individual time steps give up by design (GADGET-2 and Phantom have the same property). The plan's 10⁻¹⁰ requirement belongs to its test 4 (shared step) and is kept there. The block-step variant (added in the Phase 4 breakdown) instead checks that the drift is time-step error, falling ≥ 3× per halving (measured 3.5×). Before the exact-neighbour-density fix the drift was 7.5 × 10⁻⁷, so this check is what caught that problem.

**Sedov energy on block steps (same night):** with exact neighbour densities the block-step Sedov energy error converges with the step (32,768 particles, t = 0.002, Courant and force criteria scaled together: +1.05%, +0.27%, +0.085% at Courant 0.3, 0.15, 0.075; similar with the switch off). It is larger than with one shared step (−0.16% at 0.3) because the limiter lets cold neighbours of the hot centre take steps up to 4× the hot particles' steps, and time-step error grows with the square of the step. Plan test 3 checks the shock radius (within 0.2% with the limiter); the energy figure is reported, not tested.

## 2026-10-15: The 1k cloud loses a particle into the hole at t = 386,646 (found in Step 4.5; for Phase 5)

Running the minimal Phase 5 cloud (1k glass particles, radius 100, 10⁴ K, r_a = 5,000 → r_p = 25) for the speed-up test, one particle fell inside r = 2.5 at t = 386,646, before the centre's pericentre (396,224). Tracked: (1) during the approach the stream is stretched (its leading edge reaches pericentre ~11,000 before the centre), compressed and warmed (u 2.3 × 10⁻⁹ → 3 × 10⁻⁷), and pressure forces slowly lower the leading particles' angular momentum (7.25 → 6.3); (2) as the leading edge swings through pericentre (t ≈ 385,000–386,000) it is violently heated (u → 4 × 10⁻³ to 2.6 × 10⁻²), and one particle's angular momentum collapses (5 → 0.26), so it plunges. **The same particle falls in at the same time with one shared time step** (angular momenta agree to 0.1% at t = 386,134), so this is not a block-step error. The plan says a crash before t = 500,000 "means a bug, or a pressure effect worth investigating": this is the first thing Phase 5 must investigate (candidates: crossing of trajectories with different precession, viscosity in the converging stream, resolution of a stream thinner than h). Phase 4's speed-up test stops at t = 385,000, when the leading edge has reached pericentre.

## 2026-10-15: Hiten's review of the overnight decisions

1. **Hot-blob test:** approved as is (cooler blob, run to t = 18,000: the clean coupling check). Once Phase 5 has accretion (r_acc = 4, removed particles written into the ledger), a second version runs the plan's original blob (u = 4 × 10⁻⁶) for one full orbit with gas allowed to fall in, which also checks the accretion bookkeeping. Hiten: gas completing its orbit and then being swallowed is realistic and fine.
2. **Cloud particle falling in at t = 386,646:** investigated as the first step of Phase 5 (Step 5.0), before anything is built on top. Not to be rushed: the heating it shows (u ≈ 0.025, i.e. ~10¹¹ K) is not believable for this set-up and may point to a numerical problem.
3. **Conductivity signal speed with the hole (`COND_VELOCITY`, Phantom Eq. 44):** approved (plan change). Both forms are compared in Step 5.0, since conduction is one possible source of the heating.

Standing guidance from Hiten: take as long as needed (days or weeks) to find and fix problems properly; cross-checking against open-source codes is welcome (check licenses before copying any code: Phantom is GPL).

## 2026-10-15: External review of the plunge; decisions D1–D11 (review: `docs/review-2026-10-15-plunge.md`, scripts: `scripts/review-2026-10-15/`)

**Finding (replaces the planned Step 5.0 investigation):** the cloud plunge, the ~13% angular-momentum drift on the way in and the hot blob's late plunge are numerical, not physical. (1) On the long fall the cold gas (sound speed 5 × 10⁻⁵) is squeezed sideways supersonically; Phantom's viscosity mistakes the smooth squeeze for a shock (the switch is fully on from t ≈ 150,000) and heats and stirs the gas (25–34× too hot, angular momentum smeared 4–6% rms against ~1% from pressure). (2) Near the hole the cloud is under-resolved: at 1k the smoothing lengths span the hole even with viscosity off, so the viscosity brakes gas moving in opposite directions against each other. Gravity, pressure, conduction and block steps are not the cause.

**Confirmed on this Mac (review §2a, §2b), with the review's scripts unchanged:**

| Run (1k cloud, to t = 390,000) | Review | This Mac |
|---|---|---|
| A, gravity only | no plunge; lowest L 7.213; hottest u 2.3 × 10⁻⁹ | identical (7.213; 2.3 × 10⁻⁹) |
| B, viscosity off | no plunge; 7.077; 2.3 × 10⁻⁸ | identical (7.077; 2.3 × 10⁻⁸) |
| C, as in the repo | plunge t = 386,646 (particle 146); 0.26; 2.6 × 10⁻² | identical (t = 386,645.9, particle 146; 0.255; 2.6 × 10⁻²) |
| Across the hole, C (r < 60) | 2h/r 9.1 → 3.0; 90% → 35% of pairs | 9.07 → 3.04; 90% → 35% |
| Across the hole, B | 10.2 → 1.7; 87% → 21% | 9.64 → 1.66; 86% → 21% |

**Decisions (Hiten, 2026-10-15):**
- **D1** approved: the 1k cloud is a smoke test only (does it run, are the ledgers flat), never used for anything near the hole.
- **D2** approved as a method change: slope-limited velocity reconstruction in the artificial viscosity (Frontiere, Raskin & Owen 2017, J. Comput. Phys. 332, 160; Rosswog 2020, MNRAS 498, 4230, MAGMA2 Eqs. 17–18), written as a reference and a Numba version, and every Phase 3 and 4 test rerun with unchanged tolerances. If the block-step angular-momentum check cannot reach its 3× fall per halving, stop and ask Hiten.
- **D4** approved as a scenario change: **cloud radius 25 instead of 100** (phase-05 §5.1 table). A 4× smaller cloud has ~4× smaller smoothing lengths at the same particle count (as good as ~64× more particles near the hole). Trade-off: a narrower stream and less spread-out gas forming the disk; the real G2 cloud is far larger than either, so neither is "more realistic".
- **D5** approved: every run records, for particles at r < 60, the median and largest 2h/r and the percentage of neighbour pairs more than 90° apart around the hole, plus the typical and hottest-1% u at closest approach against the gravity-only ceiling (review §2d); a warning when the across-the-hole percentage exceeds 1%.
- **D6** approved: accretion at r_acc = 4 now, with full ledger entries (m, H, u, x × p); any particle swallowed on its first pass is listed with its history.
- **D7** approved: velocity-based conductivity signal with the hole (`COND_VELOCITY`).
- **D8** approved: the cooler blob stopped at t = 18,000 stays the Phase 4 ledger test (its pass is fully resolved); the warm-blob full-orbit variant with swallowing is **not** run (it would only measure this artefact). This replaces item 1 of the entry "Hiten's review of the overnight decisions".
- **D9** approved: keep Wendland C4, η = 1.6 (the cubic spline's particle fell in even earlier, review run H).
- **D11** approved: fix the gradient-pass crash when the correction matrix is near-singular (h_max capped, too few neighbours): fall back to the uncorrected gradient.
- D3 (resolution) and D10 (speed-up) follow from the runs below: 10k radius-25 with D2 and swallowing, then 50k overnight, temperatures at closest approach compared with the gravity-only ceiling (radius 25: typical ~2 × 10⁻⁸, hottest 1% ~1–3 × 10⁻⁶).

## 2026-10-15: D2 implemented: velocity reconstruction in the viscosity, with a continuous gate (please review the gate)

**What was built** (`physics/viscosity.py`, `sim/sph.py`): the pair's velocity jump is reconstructed to the midpoint with each particle's corrected velocity gradient and the van Leer limiter with the closeness factor (Frontiere, Raskin & Owen 2017 Eqs. 48–53 = the linear part of Rosswog 2020 MAGMA2 Eqs. 17, 21–23, both read from the papers; η_crit = 1/hfact = 0.625, η_fold = 0.2). A readable reference and a Numba version agree to 10⁻¹²; the readable formulas live in `physics/viscosity.py`. On by default (`HydroConfig.reconstruction`). In a smooth supersonic squeeze it removes the viscous heating (2.8 × 10⁻² → 1.6 × 10⁻¹⁹ without the closeness factor, 2.2 × 10⁻⁵ with it); pair forces stay antisymmetric (momentum, angular momentum and energy conserved to round-off).

**The gate: this project's choice, not the papers'.** Which velocity jump drives the viscous pressure q:
- the review's prototype used the reconstructed jump only when both the reconstructed and the actual jump say "approaching". q then snaps off when the actual jump crosses zero. On block steps (pair forces act at different times) this made the angular-momentum drift fall only **1.90×** per halving (the check needs ≥ 3×; reproduced here exactly as in the review);
- MAGMA2's own gate (reconstructed jump only) is continuous but allows negative viscous heating, and in the block-step blob it **drove one particle's internal energy below zero** (run stopped);
- **chosen: the "min-mod" gate**, μ = max(reconstructed, actual) when both are approaching, else 0: the less compressive of the two. It is continuous, never heats negatively, and never gives more viscosity than the plain form. Block-step blob: energy 1.63 × 10⁻⁵ → 4.06 × 10⁻⁶ (ratio 4.01), **angular momentum 1.49 × 10⁻¹⁰ → 2.6 × 10⁻¹¹ (ratio 5.7)**, 12× smaller than the plain viscosity's 3.1 × 10⁻¹⁰. So the review's stop condition (cannot reach 3×) did not arise. All three gates remain selectable (`ShockCapturing.recon_gate`) for the record.

**D11 implemented:** a near-singular correction matrix (fewer than 4 neighbours, or |det R| < 10⁻⁶ (tr R/3)³) falls back to the uncorrected gradient G/(tr R/3) in both gradient passes (switch and reconstruction), instead of crashing. Results elsewhere are bit-identical.

**D4 recorded (scenario change, approved by Hiten):** the cloud radius becomes 25 (was 100). Expected values that scale with the radius (tidal energy spread ±R/r_a², arrival-time spread ~21,800, expansion before pericentre) were computed for radius 100 in expected-values §2/§2b and are not changed; for radius 25 they scale down ~4× and are reported, not tested, until recomputed with a reference script. The 1k cloud is a smoke test only (D1).

**D6 implemented** (`sim/accretion.py`): particles inside r_acc = 4 are removed at the end of their own step (their state is then true, not predicted); mass, m(H + u), m(x × p) and m p go into a removed ledger that `blocks.ledger` adds back. The removal is exact (totals unchanged to 10⁻¹⁴); a plunge on the first approach is flagged (the plan's alarm). **D5 implemented** (`sim/diagnostics.py`): matches the review's across-the-hole numbers exactly on run C. Run folders, manifests and 15-minute checkpoints: `sim/runio.py`, `scripts/cloud_run.py` (resume is bit-identical).

**Hiten's approval of the min-mod gate (2026-10-15), conditional.** Our own choice, not from Frontiere et al. 2017 or Rosswog 2020:

    μ_ab = max(v*_ab · r̂_ab, v_ab · r̂_ab)   if both are negative (approaching), else 0
    q_a = −½ ρ_a v_sig,a μ_ab,   v_sig,a = α_a c_s,a + β |μ_ab|
    du_a/dt (shock heating) = −Σ_b m_b v_sig,a ½ μ_ab (v_ab · r̂_ab) F_ab(h_a) / (Ω_a ρ_a)

where v*_ab is the reconstructed jump (Frontiere Eqs. 48–53). Reason: q must change smoothly with time for the block-step angular-momentum error to shrink as fast as the steps (q switching off abruptly gave 1.9× per halving; this gives 5.7×), must never heat negatively (MAGMA2's gate drove a particle's u below 0), and should never exceed the plain viscosity. Approved on two conditions; if either fails, stop and tell Hiten: (1) the full slow suite passes with tolerances unchanged; (2) the 10k radius-25 run matches the review: 0 swallowed, lowest L about 5, 0% of pairs across the hole, typical gas near the hole about 1.5 × 10⁻⁶.

## 2026-10-15: Hiten's decisions on the Phase 5/6 update list

1. **Phase 6 runs use 10k, not 1k** (R6.1, R6.3a–d, R6.4, R6.5). 1k stays a smoke test only (D1).
2. **Snapshots follow Phase 10.2a's rule from Phase 5 on**: Δt_snap = clamp(T_orb(r_med)/40, 10, 10⁴), T_orb(r) = 2π r^(3/2), r_med = median radius of the gas inside r = 2,000 (all gas if none), plus event snapshots.
3. **Shock marker:** the viscous heating rate after reconstruction replaces "α_AV > 0.5" (the switch's α is ~1 for all the cold gas and no longer marks shocks).
4. After the slow suite passes: update the Phase 5 and 6 files for the other items of the list; no existing expected value is changed.
5. **On hold until Hiten picks the Phase 6 cloud size** (review §7: first crash vs radius; a radius-50 test is running in the review session): the crash timing, a new expected-values table, the tidal-spread check and the scenario-knob note.
6. The 10k radius-25 run goes ahead once the suite passes (it is the check of D2 against the review). The updated review (with §7 and `crash_by_radius.py`) replaced the old copy.

## 2026-10-15: Gresho test baseline after D2 (Hiten approved the recommended option)

With D2 the low-resolution Gresho ratio (switch / constant α = 1) came out at 0.713 against the 0.70 limit, although both errors fell: constant α = 1 from 0.255 to 0.174, the switch from 0.143 to 0.124 (review: 0.123). Reconstruction removes most of the viscosity in the vortex's smooth shear even at α = 1, so the comparison run improved most. That is expected from the sources: Frontiere et al. 2017 find their limited viscosity, without a switch, preserves the Gresho vortex best ("the dominant effect"), and Rosswog 2020 runs every test with α = 1 plus reconstruction. **Decision:** the yardstick stays the *standard* scheme (constant α = 1, no reconstruction), as in the plan's wording; the 0.70 limit is unchanged; and a new check requires that reconstruction does not make the vortex worse (switch + reconstruction ≤ switch alone). Cross-check of the implementation against open source: PySPH's MAGMA2 module has the same midpoint reconstruction, limiter, closeness factor and raw-velocity heating; the differences are its optional second-derivative term and its published gate (ours: min-mod, approved above with conditions).

**Min-mod gate: both of Hiten's conditions met (2026-10-15).** (1) Full slow suite passes with tolerances unchanged (with the Gresho baseline decision above). (2) 10k radius-25 run with D2 and swallowing (`runs/cloud10k_r25_D2`, commit 06b238a, 1 h 43 min), compared with the review's run:

| 10k, radius 25, with the fix | This run | Review | Match? |
|---|---|---|---|
| Swallowed by t = 400,000 | 0 of 9,992 | 0 | yes |
| Lowest angular momentum at the end | 5.13 | 5.2 | yes |
| Pairs across the hole | 0% (every snapshot) | 0% | yes |
| 2h/r near the hole at closest approach | median 0.12, max 0.54 | about 0.1–0.3 | roughly (our max is higher) |
| Typical u near the hole, t ≈ 396,9xx | 1.39 × 10⁻⁶ | 1.4 × 10⁻⁶ | yes |
| Hottest 1% | 8.9 × 10⁻⁶ | 8.6 × 10⁻⁶ | yes |
| Hottest | 4.9 × 10⁻⁴ | 4.6 × 10⁻⁴ | yes |
| Angular-momentum spread at the end | 3.0% rms, worst 1% −8.4% | 3% rms, worst 1% −8% | yes |

Also: centre of mass at pericentre at t = 396,236 (expected 396,224); energy ledger at most 3.3 × 10⁻⁵ during the passage (the gravity integrator's own pericentre error at η_orb = 0.00125 is up to 6.4 × 10⁻⁵), 1.8 × 10⁻⁵ at the end; angular momentum to 10⁻⁹. **Not visible in the review's table:** three hot outlier particles (u ≈ 10⁻³, ~300× the gravity-only ceiling, h ≈ 50 at r ≈ 200–330) had their angular momentum dip temporarily (lowest 1.18) and recover (5.6–8.0 at the end); none came near the hole. The gas temperatures at closest approach remain far above the gravity-only ceiling (typical ~70×), as the review expected at 10k; that is what the 50k run checks (D3).

## 2026-10-16 (night): Hiten's instructions for the night

Hiten (asleep): after the 50k analysis, finish Phase 5 and continue with as much of Phase 6 as possible; **do not start Phase 7**. Decisions are taken with the option judged best and most correct, recorded here; everything is fact-checked against the papers and cross-checked with open-source codes; any failure is diagnosed and fixed, never tolerated or hidden. Items that depend on the Phase 6 cloud size stay on hold (his decision of 2026-10-15).

## 2026-10-16 (night): Phase 6 steps 6.2–6.4 (EOS, opacity, cooling) — overnight decisions

- **Gas + radiation EOS** (`physics/eos.py`): u, P, β_gas, Γ₁, c_s = √(Γ₁P/ρ); T from (ρ, u) by Newton on log T inside a bisection bracket [1, 10¹³] K. Cross-checked with Phantom's open-source `eos_idealplusrad.f90`: the same u and P; Phantom solves for T by Newton without a bracket and uses 1 + P/(ρu) as the sound-speed index. We keep the plan's true adiabatic index Γ₁ (Chandrasekhar 1939; equal to Clayton 1968 Eq. 2-145, (32 − 24β − 3β²)/(24 − 21β), for γ = 5/3, checked algebraically); the two agree in both limits. Tests 1–3 pass first time (all §9 values to 10⁻⁸; round trip 10⁻¹² against the 10⁻¹⁰ limit).
- **Opacity** (`physics/opacity.py`): the plan's free–free coefficient (written from memory) is confirmed as the standard Kramers form 3.68 × 10²² g_ff (1 − Z)(1 + X) ρ T^(−7/2) cm²/g (ρ in g/cm³); SI 3.68 × 10¹⁸ … m²/kg. X = 0.70, Z = 0.02 added to `units.py` (consistent with κ_es = 0.02(1 + X) = 0.034). The plan-time torus gives τ_eff = 3.0 over its thickness, consistent with "a few to ~15". Metal bound-free absorption is not included (τ is a lower bound), as the plan states.
- **Cooling** (`physics/cooling.py`): exact β-cooling toward the floor u_floor(ρ) at 10⁴ K from the active EOS. **Decision:** gas below the floor relaxes *up* to it with the same law (the floor is photo-ionization heating), booked as negative radiated energy so the ledger stays exact; nothing else touches u. Applied in the middle of each particle's step (Strang split) in both the shared-step and block-step integrators; inactive neighbours get the cooling of their elapsed time in their predicted u. Tests 6, 7, 9 pass; with hydro, cooling adds no ledger error of its own (error with cooling / without = 1.09 shared step, 1.02 block steps; both fall ≥ 3.5× per halving).
- **The EOS is now chosen in `HydroConfig.eos`** ("ideal", "gasrad", "radiation" for test 4); one function serves all integrators. The ideal-gas path is bit-identical to before (Sod, Gresho, Sedov checked).

## 2026-10-16 (night): Phase 6 steps 6.1, 6.7 and the control gravity — overnight decisions

- **Escape radius** (`BlockConfig.r_escape`, phase-06 6.4: 50,000): removals logged as "escaped" alongside "accreted", with per-reason totals; ledger exact (test: energy error is the orbits' own, 4.0× per halving).
- **Seeded clouds for R6.5:** `cloud_ic(..., seed=k)` carves the ball from a randomly shifted (the glass is periodic) and randomly rotated glass; seed None keeps the standard cloud bit-for-bit.
- **Orbit elements** (`physics/orbits.turning_points`): the exact Schwarzschild turning points from (E, L) as the roots of 2L²u³ − L²u² + 2u + (E² − 1) = 0. **Bug caught and fixed before commit:** for nearly circular orbits the two outer roots nearly coincide and an eigen-solver can return them as a complex pair, which misclassified circular (ring!) gas as "plunging". Now the largest real root is taken and the other two follow exactly from Vieta's relations, with a round-off-level negative discriminant set to zero. Round trips to 10⁻¹³ (cloud orbit, blob orbit, near-ISCO, near-circular at r = 51).
- **Diagnostics** (`analysis/torus_metrics.py`): eccentricity histogram, ring/torus measures (e < 0.3, r < 200: mass fraction, radius, H/r, extent), unbound fraction, luminosity in W, accretion rate in M☉/yr and Eddington units (Ṁ_Edd = 0.0955 M☉/yr and L_Edd = 5.41 × 10³⁷ W reproduced; σ_T added to `units.py`), temperature histogram, optical-depth fractions.
- **Shock marker (Hiten's decision 3):** the force pass now also returns the viscous heating rate alone (bit-identical other outputs). **Threshold (overnight decision):** a particle is "in a shock" when that rate exceeds Ω_K(r) u, i.e. viscous heating would double its internal energy within one orbital time unit at its radius: scale-free, no tuning per run.
- **Newtonian control gravity** (`CoupledConfig.gravity = "newton"`, for R6.4): H = p²/2 − 1/r with an exact symplectic kick-drift-kick (reference + Numba, agree to 10⁻¹⁴); both integrators now get gravity through one set of helpers (GN path bit-identical). Kepler period to 5 × 10⁻⁸; energy error 4.0× per halving; precession −0.00001° per orbit against GN's 24.0398° from the same start.

## 2026-10-16 (night): Phase 6 tests 4–5 set-up decisions

- **Test 5 geometry:** slabs 1.0 long each (tube length 2, 32,768 particles), t_end = 0.6: the shocks (v/3 at most) would reach the slabs' receding outer ends only at t = 0.75. (A first version with 0.5-long slabs let the shocks overrun the slabs before the measurement; see AI_LOG.)
- **Shock speed** is measured between t_end/2 and t_end, so the shock's formation time is not counted. Result at the usual step (γ = 5/3): compression 3.930 (exact 4), post-shock u 0.509 (exact 0.5), |v| 0.012, shock speed 0.3341 (exact 1/3, +0.24%): D2 captures the strong shock correctly. γ = 4/3 (radiation limit): compression 6.91 (exact 7), u 0.506, |v| 0.018, shock speed 0.1648 (exact 1/6, −1.1%), all PASS.
- **Energy (1e-6):** this is the time-stepping error of kick-drift-kick through a strong shock (4.3 × 10⁻⁴ over the full run at the usual step; at t = 0.05: 1.5 × 10⁻⁵, 1.4 × 10⁻⁷, 2.6 × 10⁻⁸ at 1, 1/4, 1/16 of the step). As with Phase 3's energy test (Courant/64), the energy requirement is tested with small steps: 1/16 of the usual step, on a run to t = 0.15 (shocks fully formed): measured 3.5 × 10⁻⁸ (PASS, 63 min). The full-length run at 1/16 step would take several hours per test.

## 2026-10-16 (morning): 10k run extended past t = 400,000: tail particles swallowed (numerical)

- **Seen:** between t = 404,098 and 404,338 three particles (6019, 7881, 5791) were swallowed, each with L falling 7.39 → ~3.5 and u ~10⁻² (≈10¹¹ K).
- **Diagnosis:** they belong to the stream's sparse trailing tail (63 particles within r = 100 at t = 401,090, 0.6% of the mass). Density there is 10⁻⁹–10⁻¹⁰, so h grows to 35–140 at r = 27–83 (2h/r up to 3.6; the D5 warning fired: 23% of pairs across the hole). They exchange pressure forces with already-shocked gas (u ~10⁻⁴) up to ~200 away, lose angular momentum steadily over ~3,000 time units, and heat ~100×. Same failure the review identified (kernels larger than the distance to the hole), now in the under-resolved tail rather than the body of the stream. The 50k run's tail at t = 400,000 is better resolved (2h/r max 0.51, 0% across).
- **Decision (overnight, Claude):** let the extension run to t = 500,000 unchanged and account for every removal in the ledger. It measures how much mass this artifact affects (so far 0.03%). No method change without Hiten (rule 7). Options for him: accept it (ledgered, tiny mass); run Phase 6 at higher resolution; or a method change near the hole (e.g. a cap on h relative to r, or treating particles whose kernel spans the hole specially), which would need its own literature check and tests.

## 2026-10-16: D4 updated: Phase 6 cloud radius 60 (Hiten's decision)

Source: review §7 (`docs/review-2026-10-15-plunge.md`, updated 16 Oct; runs with `scripts/review-2026-10-15/run_cloud_acc.py`, crash times with `crash_by_radius.py`).

- **Phase 6 and later use cloud radius 60.** It is the smallest cloud whose first stream crash falls inside Phase 6 (passage 4, t ≈ 2.8 million, 10% of the stream still incoming at first contact). Radius 25 crashes only at passage 8 (t ≈ 5.9 million); radius 75 and 100 lose far more gas at 10k.
- **Radius 25 stays only for the 10k check run** (`runs/cloud10k_r25_D2`) that compares the min-mod D2 with the review. Phase 5's own expected values are not changed.
- **Known numerical effect: ~0.13% of the gas is lost at 10k, radius 60** (review: 3 swallowed + ~10 below the capture line L < 4 after the first pass, most in a late wave at t ≈ 401,500–403,000 as the back of the cloud rounds the hole). Same cause as the tail particles in the radius-25 extension (entry above): smoothing lengths larger than the distance to the hole where the gas is sparse. Every lost particle is in the removal ledger. Hiten accepted Claude's recommendation: accept it, track it, and check that it shrinks with resolution; no method change near the hole.
- **Check (resolution):** the lost fraction (swallowed + below L < 4) after the first pass must be smaller in a 50k radius-60 run than in the 10k one. Implemented as `scripts/loss_check.py` (see Phase 6 file). Every run's log reports the lost fraction; a run where it exceeds 1% of the gas is flagged for Hiten (threshold: Claude's choice, Hiten may change it).

## 2026-10-16: Phase 6 end time at radius 60: t = 3.8 × 10⁶ (Hiten approved Claude's suggestion)

- **Test-particle first contact** (expected-values §2c): radius 60 at t = 2,765,139 (passage 4); the plan's radius 100 at t = 1,964,230 (passage 3).
- **Time left before the planned end t = 3.0 × 10⁶:** radius 100 left 1,035,770 after first contact (1.3 cloud orbits: the rest of the crossing passage and the whole next passage, 4, arrive inside the run). Radius 60 leaves only 234,861: about 23% of that margin, under 2 orbits of the post-crash gas (period ~1.4 × 10⁵, §6.1), and passage 5 (t ≈ 3.56 × 10⁶) falls outside. Circularization takes several crash cycles, so **by the test-particle estimate 3.0 × 10⁶ is not enough to watch the disk start forming.**
- **Suggestion (Claude):** end at **t = 3.8 × 10⁶**, the plan's own margin after first contact (2,765,139 + 1,035,770 = 3,800,909), keeping the plan's early stop "torus formed + 10 ring orbits" and checkpoints (a run that forms its torus early stops early). Caveat in the other direction: pressure adds energy spread (Phase 5: ±14% at 50k), and at radius 60 passage 3 misses by only 8,700, so the hydro crash may well start at passage 3 (t ≈ 2.0 × 10⁶), when 3.0 × 10⁶ would already be enough. Cost: the extra 0.8 × 10⁶ lies in the expensive part (crashes, torus); measure on R6.1 before the rest.
- **Decision (Hiten, 2026-10-16):** end at t = 3.8 × 10⁶ ("better accurate than rushed"), with the early stop and checkpoints unchanged. Phase file updated (R6.1 and, through "same", R6.2–R6.5; run budget; risk table).

## 2026-10-16: R6.1 first pass: hot bands in the outgoing stream (diagnosed; known numerical effect, run continues)

- **Seen** (Hiten, from `outputs/checks/R6.1_r60_panels.png`): two slices of the outgoing stream (x ≈ 125–175 and 275–350 at t = 399,320; together ~10% of the stream) are 3–8× hotter and ~2× less dense than the rest (T ≈ 2 × 10⁵ K against 1.3 × 10⁵ K with the gas + radiation EOS).
- **Cause, traced particle by particle:** a dozen particles from the cloud's outer surface on its leading side (57–60 from the centre of the radius-60 cloud, offsets −46 to −57 towards the hole) form the thin tip of the stream, pass the hole first and are overheated there (u 10⁻³–2 × 10⁻², by t ≈ 389,100), with smoothing lengths 40–90 (the stream's: ~3.5). They linger near the hole. Each band is the slice of stream that passed the hole while one of them was there: band 2 (pericentre at t ≈ 396,100–396,300) with particles 1491 and 728; band 1 (t ≈ 397,700–398,500) with 191 and 1265; band 1 heated 2.3 × 10⁻⁶ → 8.7 × 10⁻⁵ within one snapshot interval, while gas passing between those times (the calm slice) heated only to 8 × 10⁻⁶. All four were then swallowed (the 4 removals so far).
- **Interpretation:** the same resolution effect as the swallowed tail particles, at the front of the cloud instead of the back: where the stream is thinnest, SPH's few large particles over-heat at pericentre (review §2). Not physical.
- **Decision (Claude; Hiten agreed 2026-10-16):** let R6.1 run on; it tells us the effect's size and the run time. Track it: the heated slices' energy and the crash time. The planned 50k radius-60 run (loss check) also checks whether the bands shrink with resolution. If they matter for the crash, options include higher resolution or a method change near the hole (Hiten's decision, rule 7).

## 2026-10-16: R6.1 paused for a resolution check of the energy spread (Hiten agreed)

- **Seen in R6.1 (10k, radius 60) after the first pass:** the middle half of the gas spans ±43% in orbital energy (test-particle tidal spread: ±1.1%), and the unbound share grew 2.5% → 10.9% between t = 393,745 and 402,955. Phase 5 for comparison: radius 25 gave ±33% / 5% at 10k and ±14% / 0.7% at 50k.
- **Interpretation (Claude):** mostly numerical. Over-heated gas (Phase 5: typical gas ~30× above the gravity-only ceiling even at 50k) expands, and at pericentre speeds small pressure pushes change orbital energies a lot. It is worse at 10k than 50k and worse at radius 60 than 25 at the same N (coarser particles). Converged studies find the stream's energy spread barely changes at pericentre. With ±43% R6.1's crash would come at passage 2 for numerical reasons.
- **Decision:** R6.1 paused at its t = 403,901 checkpoint (resume: `cloud_run.py R6.1_r60 --resume`). Run `R6.1_r60_50k` (same settings, 50k) to t = 410,000 and compare spread, unbound share and lost gas at the same time. If they shrink strongly with resolution, the 10k Phase 6 results are not trustworthy as they stand, and Hiten decides between higher resolution and a method change against the over-heating; if not, R6.1 resumes.
- **Result (2026-10-17, results log):** at the same time after the pass, 50k has 15× less unbound gas (0.75% vs 10.9%), a 3× smaller energy spread (±13% vs ±43%) and 10× less heating; lost-gas check PASS. The 10k results are mostly numerical. 50k costs ~6× more (29 h vs 5 h for the first pass). Options for Hiten in the morning report.

## 2026-10-18: Speed work for Phase 6 (Hiten: "make the code run faster"; physics unchanged)

Measured on the 50k radius-60 state at the end of its first pass (150 system steps, this Mac): 2,381 → 6,308 particle-steps/s (2.65×).
1. **EOS only where needed:** pressure and sound speed were evaluated for all N particles every system step; the gas + radiation EOS solves for T per particle, so this was 59% of the run. Now only for the active particles and their interacting neighbours (the only ones the forces read; NaN elsewhere). **Bit-identical** on the 50k and 10k states; 1.7×.
2. **Neighbour-list reuse:** the old validity rule (h ≤ hs − max displacement of any particle) let one fast particle near the hole force a full rebuild (~2 s at 50k) every ~30 steps (37% of the time). New rule, still exact: h_i ≤ hs_i − (d_i + d_rest)/2, with d_rest the largest move outside a small set of the fastest particles, whose own lists are checked directly against the current positions (proof in sph.NeighbourCache). Brute-force test over all pairs (61 reuse decisions, 41 with far-moving particles: 0 pairs missing; a deliberately loosened rule is caught, 72 missing). Not bit-identical: the density solver's bracket depends on the search limit, so h changes within the solver tolerance (≤ 3 × 10⁻⁴ relative in h); positions differ by ≤ 1.3 × 10⁻¹¹ relative after 150 steps. Same size as the noise the old rebuilds already caused.
3. **Numba copies (rule 1 exception) of two formulas evaluated for many particles every step,** in `sim/fastphys.py`: GN velocity from momentum (mirrors physics.gravity.gn_v_from_p; agrees to 1.4 × 10⁻¹⁶) and the gas + radiation temperature solve (mirrors physics.eos.gasrad_temperature_si, same iteration element by element; both within 1.00 × 10⁻¹² of the true T, the solver tolerance, so they differ by ≤ 2 × 10⁻¹²; tests `tests/sim/test_fastphys.py`). They also run on all cores.
- **Measured total (50k state, 150 steps):** 2,381 → 6,640 particle-steps/s on 4 threads (2.8×); 1 thread 3,777. The physics, time-step criteria and tolerances are unchanged (rule 6). Phase 3–6 slow suite re-run on the new code: all 21 slow tests pass (80 checks), tolerances unchanged (2 h 55 min).

## 2026-10-18: Cloud machine for Phase 6 (Hiten's choice: Google Cloud free trial)

- **Why:** the 50k Phase 6 runs would take weeks on this Mac (Intel i3, 2 cores). Rule 7: the machine changes, the method does not.
- **Machine:** Google Cloud `c4d-highcpu-8` (AMD EPYC 9B45 "Turin", 4 cores / 8 threads, 15 GB), us-central1-b, Ubuntu 24.04, same uv lock (Python 3.12, NumPy 2.3.5, Numba 0.62.1). Free-trial terms cap concurrent use at 8 vCPUs; the trial cannot bill (it ends at $300 or 90 days unless upgraded).
- **Checks there:** all 168 non-GPU tests pass (the 9 GPU/render tests cannot run: no GPU). The 50k benchmark agrees with this Mac to 2 × 10⁻¹⁵ (positions) and 2 × 10⁻¹⁴ (u) after 150 steps (floating-point rounding of a different CPU).
- **Speed (50k state, 150 steps):** 32,304 particle-steps/s with 8 threads (26,576 with 4), against 6,640 on this Mac with the same code (4.9×) and 2,381 before the speed work (13.6×). Each run's manifest records the machine.
- Machine stopped after the benchmark (stopped machines cost only disk).
- **R6.1 at 50k started on the cloud machine (Hiten, 2026-10-18 18:10 local):** `runs/R6.1_50k` on the VM, commit 9e66ce4 (clean), radius 60, gas + radiation EOS, β = 230, r_escape 50,000, t_end 3.8 × 10⁶; fresh from t = 0 (one code version, one machine). Resilience: the VM live-migrates during maintenance; a cron @reboot helper (`~/resume_if_needed.sh`) resumes the run from its checkpoint after a restart unless it finished or stopped with an error (errors need a diagnosis, never an automatic restart); `cloud_run.py --resume` now drops records written after the checkpoint (tested on a small run).
- **Auto-shutdown:** `~/shutdown_when_done.sh` on the VM (also @reboot, after the resume helper) powers the VM off ~10 min after R6.1_50k's process ends, finished or not, so an idle VM uses no credit; the disk keeps everything. Note for whoever restarts the VM to diagnose a stopped run: kill that watcher first (`pkill -f shutdown_when_done`), or the VM powers off 12 minutes after boot.

## 2026-10-18: Heat budget per particle (overheating investigation, Hiten agreed: "option C")

- **Built:** the force pass also returns the conductivity part of du/dt (separate sum, so du/dt is bit-identical; Numba vs reference 6 × 10⁻¹⁶); block steps book every kick into per-particle totals heat_visc, heat_cond, heat_pdv (the rest of du/dt: reversible P dV work) and heat_cool, saved in snapshots. Exact by construction: u_half − u_0 = visc + cond + pdv − cool to 3 × 10⁻¹⁵ (with cooling and gas + radiation EOS) and 1 × 10⁻¹⁵ (with 44 wake-ups); tests `tests/sim/test_heat_budget.py`. The 50k comparison stays bit-identical. Observation only: no physics changed.
- **Use:** a 10k radius-60 first pass on this Mac (`runs/heat10k_r60`, R6.1's settings) to measure where the excess heat near the hole comes from (viscosity vs conductivity vs compression), against the gravity-only ceiling of review §2d.

## 2026-10-19: R6.1 stalled after the first pass (diagnosis; paused at t ≈ 446,000)

- **Cause, measured:** a few percent of the gas is over-heated at pericentre and sprays into a near-vacuum halo (density 10⁻⁴–10⁻⁶ of the stream); those particles' h grows to 2,000–2,800, so each neighbours ~the whole cloud. With the neighbour level limiter this held ~49,000 particles at level 14 (dt 0.25) instead of 6–10. Real stream h: median 10, p99.9 88, max 233 at t = 437,000 (growing as the stream spreads).
- **Benchmark (R6.1 state, 15 min each on the VM):** without a cap 174 time units/hour; with h_max = 50/100/200 the cloud returns to level 2, but progress stayed ~100/hour because one capped straggler next to the hole forced a full neighbour rebuild every step. **Bug fixed:** the search radius now keeps its skin margin above h_max (bit-identical results; test reproduces the old behaviour).
- **Heat budget of the 10k first pass (`runs/heat10k_r60`):** the median particle's extra heat near the hole comes ~90% from artificial **conductivity**, which pumps heat from ~30 over-heated front-edge particles (heated by artificial viscosity to u ~10⁻²) into the stream. Our conductivity (Phantom: α_u = 1, signal |v_ab·r̂| with external forces) is ~20× stronger than MAGMA2's (α_u = 0.05, pressure signal, reconstructed u difference; Rosswog 2020, PySPH `magma2.py`) and is switched on hardest by the large velocity differences at the bend around the hole.
- **Next (investigation, then Hiten decides the method):** 10k first-pass experiments with conductivity variants and the h cap; R6.1 restarts from t = 0 once the method is agreed.

## 2026-10-19: Conductivity experiments (10k, radius 60, first pass; `scripts/investigations/compare_cond_runs.py`)

Runs cond_x1–x4 on the VM, R6.1's settings with h_max = 200, to t = 420,000; baseline `heat10k_r60` (no cap). At t ≈ 404,000:

| run | u_med near hole | spread (mid 50% / mid 90%) | unbound | halo (h > 100) |
|---|---|---|---|---|
| baseline (velocity signal, α_u = 1, no cap) | 4.7 × 10⁻⁵ | ±43% / ±174% | 11.1% | 92 |
| x1 = baseline + h_max 200 | identical to the baseline through t = 403,000 (digit for digit) | | | |
| x2 velocity signal, α_u = 0.05 (MAGMA2 value) | 1.3 × 10⁻⁵ | ±42% / ±120% | 5.8% | 84 |
| x3 pressure signal, α_u = 1 | 0.9 × 10⁻⁵ | ±42% / ±113% | 5.2% | 95 |
| x4 no conductivity | 0.6 × 10⁻⁵ | ±43% / ±117% | 5.0% | 83 |

- **The cap does not change the physics** (x1 = baseline) and removes the stall.
- **Weaker conductivity halves the unbound gas** and cuts the pre-pericentre heating of typical gas ~10× (2.7 × 10⁻⁶ → 3 × 10⁻⁷ at t = 393,745), but **the middle-50% energy spread (±42%) does not depend on conductivity**: it comes from viscosity and pressure during the pass and falls with resolution (±13% at 50k).
- **Open for Hiten:** conductivity setting for runs with the hole, and the cap. Claude's recommendation: α_u = 0.05 with the velocity signal (MAGMA2's coefficient; the velocity form is kept because the pressure form conducts in pressure-supported gas such as the torus), h_max = 200; R6.1 restarted at 50k.

## 2026-10-19: Conductivity strength and h cap for runs with the hole (Hiten approved Claude's recommendation)

- **Conductivity: α_u = 1 → 0.05** for runs with the hole (`CoupledConfig`; constant `physics.viscosity.ALPHA_U_MAGMA2`), keeping Phantom's velocity signal |v_ab · r̂_ab|. Source: Rosswog 2020 (MAGMA2, MNRAS 498, 4230) §2.2.2, Eqs. 24–26: "we choose a low value of α_u = 0.05 as default choice" (checked in the paper's text 2026-10-19; PySPH `magma2.py` uses the same default). Only the coefficient is adopted: MAGMA2 also reconstructs the u difference (and uses |ṽ_a − ṽ_b| with gravity); not done here. Why: the heat budget showed conductivity pumping over-heated particles' heat into the stream; the 10k experiments halved the unbound gas (11% → 5.8%) and cut pre-pericentre heating ~10×. The test problems (no hole: `HydroConfig`) keep α_u = 1 with the pressure signal.
- **h cap 200** for runs with the hole (`coupled.H_MAX_HOLE`): numerical, to stop near-vacuum halo particles neighbouring the whole cloud; shown neutral on the 10k first pass; the neighbour search keeps its skin above the cap (bug fixed earlier today).
- **Option C (early removal of escaping gas) not adopted:** the cap removes the stall, and a radius-only cut could remove bound gas that returns. r_escape stays 50,000.
- **Older runs resume unchanged:** configs without alpha_u / h_max map to α_u = 1, no cap (`cloud_run.block_config`); tested (`tests/sim/test_hole_defaults.py`).
- **R6.1 restarts from t = 0 at 50k** with these settings (`runs/R6.1_50k_v2` on the VM); the stalled `R6.1_50k` stays as the record of the old settings.

## 2026-10-20/21: R6.1 v2 after the first pass: gas loss and ledger drift (diagnosis in progress)

- **Seen** (`runs/R6.1_50k_v2`, synced from the VM): between the passes gas keeps being swallowed (t = 1,144,475: 1,391 removed = 2.8%, lost incl. L < 4: 4.8%, above the 1% flag) and the ledgers drift (dE 6.1 × 10⁻⁴, dL 6.3 × 10⁻⁴ relative; Phase 6 asks |ΔE|/Σm|H| < 10⁻⁴). dL jumped at t ≈ 913,000–921,000 (+3.7 × 10⁻⁴) during a burst of 15 removals.
- **Exact (synced) ledger** from the VM checkpoint brought to a sync point on the Mac (t = 1,077,248): dE 4.79 × 10⁻⁴, dL 4.98 × 10⁻⁴ (same as the snapshot values): the drift is real, not a prediction artefact.
- **Per 256-unit synced interval** (12 intervals): dE ~ ±10⁻⁶, dL up to 1.3 × 10⁻⁶, also in intervals without removals; every removed particle is extremely hot (u 0.02–0.1).
- **Half time steps** (all criteria × 0.5, 4 intervals): dL shrinks 4–5× in quiet intervals, dE barely changes, and an interval with a very hot removal gets worse (chaotic divergence). Not a step-size problem; tightening the criteria would not fix it.
- **Interpretation:** a few hundred over-heated particles (viscosity at the bend, resolution) orbit near the hole, are re-heated each pass, lose angular momentum and are swallowed; their huge forces carry the ledger error. Same root as the stall and the halo.
- **Plan (Claude, 2026-10-21; for Hiten's decision):** let R6.1 v2 run through its second pass (data); then compare options for these particles with evidence (physically justified cooling of hot thin gas; a principled limit; more particles), measuring how much of the loss and drift each removes.

## 2026-10-21: R6.1 v2 through its 2nd pass: the stream crash has started; plan (Hiten agreed)

- **Crash at passage 2:** from t ≈ 930,000 early-returning gas passes the hole and meets the incoming stream at r ≈ 1,600–1,800 (r_SI = 1,664): shock-heated gas (viscous heating > Ω_K u) grows 0.3% → 6.6% (t = 801,218 → 1,189,279), median radius 1,200–1,800 (`docs/figures/R6.1_v2_shocks.png`). Earlier than the test-particle passage 4, as phase-06 §6.1 anticipated (pressure adds energy spread).
- **Unbound gas 15.1%** at t = 1,265,645 (0.6% at t = 543,000): 76% of it first seen unbound at r = 300–2,500 (crash region and just after pericentre), 8% at r < 300. Mostly crash-driven outflow (a real effect, reported in TDE simulations), its amount inflated by the numerically heated, spread stream.
- **Numerical problems remain near the hole:** swallowed 4.0% (lost 5.4%) and ledger drift 8.9 × 10⁻⁴ (criterion 10⁻⁴), both from a few hundred over-heated particles near the hole (~90% of the viscous heating rate is at r < 300).
- **Plan (Hiten agreed):** R6.1 v2 runs to the end (~1.5–2 days) for the full Phase 6 story with stated caveats; in parallel, on the Mac, candidate fixes for the over-heated near-hole particles are tested on saved states and measured before one is recommended.

## 2026-10-21: How the energy ledger is judged once the crash has started (Hiten's decision)

- **Measured (R6.1 v2):** |ΔE| = 1.8 × 10⁻⁷ at t = 1,265,645, i.e. 8.9 × 10⁻⁴ of Σm|H| (1.99 × 10⁻⁴, small because the cloud's orbit is only just bound), but **0.02%** of the heat the shocks have made by then (Σ m heat_visc = 8.3 × 10⁻⁴: the crash turns ~4× the cloud's binding energy into heat as gas falls deep into the potential). Before the crash the error stayed below 2 × 10⁻⁵ of Σm|H|.
- **Decision (Hiten approved Claude's recommendation):** before the crash, the plan's limit stays (|ΔE|/Σm|H| < 10⁻⁴). Once the crash has started, the energy error is also judged against the energy the shocks process, |ΔE| / Σ m heat_visc < 10⁻³ (0.1%, a common standard for SPH energy conservation); a run passes if it meets the limit that applies. The angular-momentum ledger is reported alongside (R6.1 v2: 6.6 × 10⁻⁴ of |L|). Phase-06 "Done when" annotated; no tolerance was changed for tests.
- **Swallowed gas:** ~0.6% before the crash (numerical, near-hole resolution, known); ~3.4% since the crash started, a mix of real accretion (colliding gas trades angular momentum) and the same resolution limit (kernels across the hole for 15–24% of near-hole pairs). Reported with that caveat; the honest remedy is more particles near the hole, weighed later against cost.
- **No fix is applied now** for the hot gas near the hole: after the crash it is mostly real collision heating (returning gas meeting already-turned gas at ~0.1c), not a bug.

## 2026-10-21: R6.1 v2 pace in the crash phase; automatic "torus formed + 10 ring orbits" end (Claude, Hiten away)

- **Measured pace after the crash started:** ~13,000 time units per hour (t = 1,266,000 → 1,290,000 in 1.9 h): reaching t = 3.8 × 10⁶ would take ~8 more days (~$65 of the trial credit), not the 2–3 days estimated from the first pass (the crash keeps many particles near the hole on small steps).
- **Decision:** implement the plan's alternative end (phase-06 6.4: "t = 3.8 × 10⁶ or torus formed + 10 ring orbits"; torus formed = ≥ 50% of the remaining bound mass with e < 0.3 and r < 200, recorded as t_circ) as `scripts/torus_stop_watch.py`, running on the VM (also @reboot): it logs t_circ, and 10 ring orbits (23,033) later stops the run right after a checkpoint and writes "finished at …" (the resume helper then leaves it; the shutdown helper powers the VM off). Tested on a synthetic ring run. Ring fraction at t = 1,288,095: 0.000.
- If no torus forms well before the credit or time budget matters, ask Hiten before letting it run the full ~8 days.

## 2026-10-21: Phase 7 breakdown approved; cloud and accounts

- **Phase 7:** Hiten approved the breakdown (`docs/phase-07-breakdown.md`) with Claude's recommended answers: 50k science runs, reduced α scan (0.03, 0.1, 0.3), R7.1 from an R6.1 v2 torus checkpoint, `mpmath` as a test dependency. Steps 7.1–7.2 (1D model, disk profiles) start on the Mac while R6.1 v2 runs.
- **Multiple Google accounts for more free credit: advised against** (Google's free trial is one per customer; risk of suspension affecting Hiten's main Google account). Legitimate options told to Hiten: pay after the credit (~$8/day per 8-vCPU machine), other providers' own new-customer credits in his name, student compute programs.
- **Shortening R6.1 v2 (~8 days at the crash-phase pace):** the automatic torus-formed end; profiling the crash-phase cost (next); a larger machine needs a paid account (the trial caps 8 vCPUs).

## 2026-10-21: Phase 7 step 7.1, the 1D disk model (built; test-setup decisions)

`physics/disk1d.py`: finite volume in √r cells, zero-torque inner edge, closed outer edge, Crank–Nicolson with a Rannacher start (backward-Euler half steps), accreted mass booked with the same time weighting (mass ledger exact). Tests `tests/physics/test_disk1d.py`, all pass with the plan's tolerances. Set-up choices where the plan's text and its own requirements disagreed (evidence from convergence runs):
- **LBP ring inner edge 10⁻⁶ R₀, not 0.01 R₀:** the exact solution lets gas reach r = 0; with the edge at 0.01 R₀ the disk holds 1.3% less mass than the exact solution at τ = 1 at any resolution (L1 1.39% for 400–3,200 cells, mass 0.919 vs 0.932: both requirements fail regardless of the code). At 10⁻⁶ R₀ the boundary error is below the discretization error, which falls ~4× per doubling.
- **3,200 cells (1,600 for the "falls with resolution" check):** the finite-volume scheme conserves mass exactly but angular momentum only to its (second-order) discretization error: dJ/J at τ = 1 = 1.3 × 10⁻³, 3.3 × 10⁻⁴, 8.3 × 10⁻⁵, 2.1 × 10⁻⁵ at 800–6,400 cells. The J ledger counts what the accreted gas carries across r_in (√r_in per unit mass; zero torque there).
- **Steady-state test outer edge 200, run 30 viscous times of r_out:** with r_out = 2,000 the region outside r_feed takes ~250 viscous times (at r_feed) to fill, so after 30–60 the inner disk is only 87–91% fed. With r_out = 200 the profile matches (Ṁ/3π)(1 − √(r_in/r)) to 2 × 10⁻⁴ and Ṁ_in = supply exactly.
- Results: LBP L1 ≤ 1.1 × 10⁻⁴; mass at τ = 1 0.932107 (exact 0.932079); drain half-mass 0.6589 t_ν (0.659), peak Ṁ t_ν 1.9615 (1.945, +0.85%; independent plan-time solver).

## 2026-10-21: Phase 7 step 7.3 (in progress): Navier-Stokes viscosity, Option A

- **Built:** `physics/navier_stokes.py` (ν = α c_s²/Ω_K, viscous stress Eq. 129, heating Eq. 136, dt limit Eq. 145; Phantom §2.6.2–2.7, checked in the paper's text) and in `sim/sph.py` the difference-operator gradient (Eq. 131) and the conjugate viscous force (Eq. 130), each with a reference and a Numba twin (agree to 10⁻¹⁶).
- **Measured:** energy is conserved exactly (kinetic energy lost = heat made, to round-off; Eq. 132) and linear momentum exactly; the gradient of a linear field is recovered to 0.5% (median, glass interior). **Angular momentum is not conserved by this form:** for a rotating ball with small velocity noise the net viscous torque is 2.7% of the sum of the particle torques. The plan anticipated this (phase-07 7.2: measure; symmetrize or switch to Option B, Lodato & Price 2010 disc viscosity through the AV, which conserves J exactly). The ring-spreading test (step 7.5) decides; this early number favours Option B for production.
- **Shear-decay test (shared-step hydro, `ns_nu`):** a shear wave in a periodic isothermal box decays at the measured rate minus the no-viscosity baseline (glass-disorder decay, 0.075 at 4,096 particles and 0.048 at 32,768). Viscous part / νk² = 0.949 at k h = 0.63 and 0.987 at k h = 0.31: second order (measured order 1.97). Tolerances 8% (fast test, 4,096) and 2% (slow test, 32,768) come from these measurements.
- **Hooked into all three integrators** (shared-step hydro, coupled, block steps; config `ns_nu` or `ns_alpha`, off by default, results bit-identical when off). On block steps each active particle's viscous force needs its neighbours' stresses, so the gradients are computed for the active particles *and* their neighbours at the current time (a mutation that computes them only for the active ones is caught: decay rate off by 19%). Viscous time-step limit dt ≤ 0.25 h²/ν per particle. The heat budget gains `heat_disk` (u_half − u₀ = visc + cond + disk + pdv − cool still exact).

## 2026-10-21: Phase 7 step 7.4: Option B, disc viscosity through the AV form

- **Built:** `physics/disc_viscosity.py` (Phantom §2.6.1 Eqs. 120–124, checked in the paper's text; Lodato & Price 2010) and in `sim/sph.py` the pair sum (reference + Numba twin, agree to 2 × 10⁻¹⁵), config `disc_alpha_av` in all three integrators, off by default, booked in `heat_disk`.
- **Choice (rule 7 note):** Phantom's disc mode *replaces* the shock viscosity by Eq. 120 (constant α_AV, β term on approaching pairs). Ours *adds* the linear (α_AV c_s) term of Eq. 120 on every pair and keeps our shock viscosity (switch, reconstruction, β) unchanged. Reason: our torus forms in a crash with real shocks, and the shock viscosity was tuned and tested in Phases 3–6; Phantom's own text says the β term has no noticeable effect on the disc dissipation. The plan's description ("the AV term applied to approaching and receding pairs with a fixed α_AV") is met by the added term; the ring test (7.5) measures the effective α, as the plan asks.
- **Measured:** energy exact (round-off), linear and **angular momentum exact (net torque 4 × 10⁻¹⁷ vs Option A's 2.7%)**, heating ≥ 0 per particle. Eq. 121's ν_AV = α_AV c_s h/10 re-derived by hand (continuum limit: (α c_s h/10)(∇²v + 2∇(∇·v)), any normalized kernel). Shear-wave decay vs ν_AV k²: 0.960 at 4,096 particles, 1.063 at 32,768. It does not converge to 1 at a fixed neighbour number (an AV-type pair sum keeps a sampling error), so Option B's α_SS must be *measured* (ring test), not taken from Eq. 124. Tests: 10% at 4,096; block steps on mixed levels equal one level to 0.08%.

## 2026-10-21: gravity sub-stepping (RESPA) built, off by default; awaiting Hiten (rule 7)

- **Why:** the ring test (7.5) costs ~75 h per 10k run on the Mac: the orbit criterion (0.00125 r^1.5 = 0.45 at r = 50) is ~30x below the gas's Courant step (median 14). The plan's 40-minute estimate assumed ~4x larger orbit steps and ~15x faster code than measured (13k particle-steps/s on the Mac).
- **What:** `BlockConfig(respa=True, respa_eta=...)`, after Phantom (Price et al. 2018 §2.3.3; Tuckerman et al. 1992): the hole's gravity flow in power-of-two sub-steps that each keep eta_orb r^1.5 (re-evaluated every sub-step, aligned to the block grid); the gas step from the gas criteria plus the cap respa_eta r^1.5. Bit-identical to the ordinary scheme when the cap equals eta_orb (test, wake-ups included; a first version split steps whose level label had been refined by a wake-up, caught by that test at 6e-14).
- **Measured:** hot blob (plan test 4): energy 4.06e-6 ordinary, 4.20e-6 (cap 0.02), 5.70e-6 (cap 0.05), all < 1e-5; particle-steps 10-12x fewer. 10k ring to t = 400: Sigma difference 0.0002 vs a change of 0.0123, 9.6x faster. **But angular momentum** drifts more, because neighbours no longer share steps (pair forces at different instants): 2k ring, 0.003 t_nu: 3.8e-8 ordinary; 2.8e-6, 8.3e-7, 2.6e-7 for caps 0.02, 0.01, 0.005 (order ~1.7; the same without disc viscosity, so it is the ordinary gas forces). Being measured over longer times before choosing.
- **Not used for production** without Hiten's approval.
- **Resolution note (ring test):** <h>/H at r0 is 1.31 at 2k particles and ~0.73 at 10k: vertically unresolved by the plan's own flag (> 0.5), where Option B's alpha mapping is invalid; ~0.43 expected at 50k.

## 2026-10-21 (Hiten): gravity sub-stepping approved; cloud and high resolution preferred

Hiten approved (1) gravity sub-stepping (RESPA) for the ring tests and the main runs, with the cap chosen by accuracy tests (angular-momentum drift), and (2) the ring test at 50k on the cloud VM. Standing preference: heavy runs on the VM rather than the Mac, particle counts as high as practical.

## 2026-10-21: 10k ring comparison, Option A vs B (to 0.01 t_nu; RESPA cap 0.005)

| | L1 vs 1D (target nu) | swallowed (1D: 0.025%) | dJ/J |
|---|---|---|---|
| A (Navier-Stokes) | 6.2%, 5.1% | 0.45% | 6.1e-4 (growing ~linearly) |
| B (disc viscosity via AV) | 8.7%, 7.0% | 1.54% | 1.7e-6 |
| none | - | 0.02% | 3.5e-7 |

B's excess swallowing is explained by its nu ~ h (5x target in the sparse inner tail; the 1D model with B's measured nu(R) predicts 1.36%). A matches the spreading better and swallows 3x less, but leaks angular momentum (the two-first-derivatives operator; the plan's fallback "symmetrize" applies). Figure outputs/checks/ring10k_A_vs_B.png. Not decided yet: next, see whether A's spin leak can be removed (symmetrized form) and run both at 50k on the VM.

## 2026-10-26 (Hiten): open-source reuse; project may become GPL

Hiten's mentor: using open-source code is fine (no different from using AI). Hiten: reuse open-source fixes and methods as much as possible, and it is OK for the project to become open source under the GPL, so Phantom's GPL code may be ported directly (with credit). To do before the first copied GPL code lands: add a GPL-3.0 LICENSE file and note the origin of each ported routine in its docstring. Every ported formula still follows the project's rules (physics/ original, reference test).

## 2026-10-26: R6.4 Newtonian control launched on a second VM (Hiten: "start on the runs")

Second VM `nebula-sim-2` (c4d-highcpu-8, us-central1-b, same image, uv 0.13.1, Python 3.12.3, NumPy 2.3.5, Numba 0.62.1), possible after the account upgrade (CPU quota 16). 205 non-GPU tests pass there (9 GPU tests cannot run: no GPU, as on the first VM). Reproducibility check: commit 9c52998 re-run of R6.1 v2's settings reproduces R6.1 v2 (commit ffcd410) bit for bit (x, p, u, h, rho) at its snapshots to t = 30,976, so the code added since (disk viscosity, RESPA, isothermal options, all off by default) does not change the default scheme. `R6.4_50k_newton`: R6.1 v2's settings with gravity = newton (phase-06 control, check 6.7), started 22:24 UTC; resume/shutdown helpers armed. Not yet decided: the 100k run (proposed: R6.1 v2's settings at 100k to t ~ 1.3M, through the crash, on the first VM once R6.1 v2 ends; extend if useful).

## 2026-11-03: Energy-consistent removal of swallowed and escaping gas (`removal_sync`)

Decided overnight under Hiten's standing instruction (decide with the recommended option, record it). **Cause of the R6.1 v2 ledger drift found:** the block integrator removed a particle after the opening kicks of that system step. Its neighbours' opening kicks contained its push (pressure, viscosity, conductivity), while its own matching kick was discarded (booked state before it). Each removal so left the survivors with a half-kick that nothing paid for: an energy and angular momentum error of order dt per removal, unaffected by making the other gas's steps smaller. Evidence: (1) the SPH forces conserve energy at an instant to 1e-17 on the real day-416 state, with every option on or off (scratch check), so the leak is not in the forces; (2) on a test ball the old removal's error halves with each halving of dt (first order), and goes away with consistent booking; (3) restart experiments: drift reproduced from day 416 (1.165e-3 vs 1.200e-3 over 8 days), not at the removal steps themselves, about halved with neighbours on equal steps.

**Fix (blocks.py, module docstring "Removal"):** (a) removal right after the closing kicks, closed state booked, then the forces of all remaining active particles recomputed without the removed ones (same predicted velocities and u; switch not advanced twice) before their opening kicks: no pair gets a kick for after the removal; all active rows, because the removal changes their neighbours' densities and so the pairs among them too. (b) A particle whose gravity flow over its new step ends inside r_acc or beyond r_escape is flagged; its neighbours (cached lists with the search margin, so gas coming within reach during the step is included), and any particle that opens a step next to it later, are cut to end exactly at its step end (Durier wake-up, opening kick corrected), so they are at a sync point at its removal. Alternatives tried: booking the removed particle's state after its opening kick (exact on one level, but survivors' next kicks still differ when levels differ); recomputing only the removed particle's direct neighbours (left a first-order error from the density change).

Tests (tests/sim/test_removal.py): one level, removals: angular momentum change 3.8e-16 (old 1.3e-4), energy error equal to the no-removal run's to 0.7% (old 4.3x); mixed levels: removal adds 0.5% of the old energy error and 8% of the old angular momentum error. Mutation checks: disabling (a) or (b) each fails a test. Default on (`BlockConfig.removal_sync = True`); cloud_run.py and ring_run.py pin it off for runs whose config lacks it, so older runs resume bit for bit. Note: the cloud restart rx416_sync (commit e8c8b1f) has (a) and (b) with the interacting-pair lists only (before the cached-list improvement).

## 2026-11-03: Capped smoothing length uses Omega = 1 (the cause of the R6.1 v2 ledger drift)

Decided overnight under Hiten's standing instruction (decide with the recommended option, record it); a bug fix, not a method change.

- **Diagnosis (one-day restarts from R6.1 v2 day 416, scripts/energy_steps.py):** the drift is time-step error. With the orbit criterion eta_orb at 1, 1/2 and 1/4 of the run's value, the ledger change after one day was +1.125e-4, +3.84e-5 and +1.10e-5 (/ sum m|H| at day 416); dt_max 512 and Courant/force x 0.5 changed it by only ~10%. All of the step-dependent part sits in gas beyond r = 1000, mostly at r = 3000-5000 (outflow with 0-2 neighbours, h at the cap 200). The gas beyond r = 1000 alone reproduces it (+1.16e-4 / +3.42e-5 / +1.04e-5 in 4-9 minutes on the Mac). A single grazing pair (ids 44483, 7797) alone with the hole: +1.95e-6 in one encounter, and its push switched on abruptly (0 to 2.9e-5) at the kernel edge and stayed flat inside.
- **Cause:** `sph.py` computed Omega = 1 + h/(3 rho) sum m dW/dh also for particles whose h is capped at h_max. For a nearly isolated particle its own term cancels the 1, so Omega -> 0 (1.1e-8 for a pair 395 apart with h = 200): a grazing neighbour's push is multiplied by up to 1e8 and becomes a near step function at r = 2h. Energy is still conserved at each instant (force and du/dt use the same Omega, hence the 1e-17 balance check), but such a force is integrated badly over the long orbit-limited steps of far gas. The grad-h term comes from h = h(rho); a capped h is fixed, and fixed-h SPH has Omega = 1 (Price 2012 §2.3).
- **Fix:** Omega = 1 when the density solve flags the particle at h_max (reference and Numba kernel). SWIFT does the same (SPHENIX hydro.h: `grad_h_term = 0` when h > 0.9999 h_max; method reused, no code copied).
- **Measured:** far-gas test bed, one day: +1.16e-4 -> +1.5e-7 (orbit factor 1), +1.04e-5 -> +2.5e-8 (1/4). Test `test_capped_pair_force_fades_at_kernel_edge` (fails on the old code). 220 fast tests pass.
- **Consequences:** R6.1 v2, R6.1_100k and R6.4_50k_newton all ran with spuriously strong pushes between sparse, capped particles (capped fraction 4% at day 200, 63% at day 400, 95% late in v2), so their outflow and halo gas dynamics are affected, and their ledger drift is this bug. Whether to re-run them is Hiten's decision. Old runs are reproduced by checking out the commit in their manifest (no option kept for the old formula).

## 2026-11-04: Phantom as the production engine (trial), with two nebula patches

**Why:** Hiten wants Phase 6 finished in days, not weeks, and approved reusing open-source code (GPL OK). Phantom (github danieljprice/phantom @0855f82, GPL-3.0) has the same generalised-Newtonian force (iexternalforce = 12), gas + radiation EOS, beta-cooling, temperature floor and accretion radius as our code, and runs ~10x more particle-steps per second.

**Changes to Phantom (phantom/nebula_phantom.patch; kept as a patch file, not copied into src/):**
1. `orbfac`: time step <= C_force*orbfac*r^1.5 for the GN force. Without it Phantom's force step (~0.25 r^1.5) let a particle jump to r ~ 2 and the GN velocity iteration failed (crash at t = 405,000). orbfac 0.005 (= our eta_orb) and 0.04 gave the same result through the pass (to 1%); 0.04 is used.
2. `nebula_recon = 1`: the shock viscosity uses our reconstructed, min-mod-gated velocity jump (sim/sph.py; Frontiere et al. 2017), computed from Phantom's own exact-linear velocity gradients. Without it Phantom's switch sits at alpha = 1 across the whole cloud before the pass (tidal compression), the gas is ~12x hotter after the pass and 652 particles are swallowed by day 108 (ours 5). With it: 13, and positions, temperatures and closest approach agree with our R6.1 v2 to a few per cent (outputs/checks/phantom_vs_ours_recon.png).
3. The Gammie-cooling centre-of-mass check is a warning, not an error (our cooling is about the hole at the origin).

**Speed measured:** day 0 to 108 (including the close pass) in 20 min on 8 threads (c4d-highcpu-8), vs about a day for our code.

**Still to do before Phase 6 production:** the full 50k run to day 931 against R6.1 v2 (running: ~/ph_r1 on nebula-sim-2); a test comparing Phantom's per-particle viscosity heating with our Python reference on sample particles (rule 2).

### 2026-11-04 (later): the full set of nebula options, and the rule-2 test

Production Phantom runs use all of these (input file phantom/cloud.in.txt plus the lines below; the patch is phantom/nebula_phantom.patch):

| Option | What it makes Phantom do (same as our code) | Why it was needed |
|---|---|---|
| `orbfac = 0.04` | time step <= C_force*orbfac*r^1.5 near the hole | crash at the first pass without it |
| `nebula_recon = 1` | reconstructed, min-mod-gated viscosity jump | 100x too much swallowing without it |
| `nebula_hmax = 200` | h cap, summed density, Omega = 1 (and rho written to dumps) | lone particles' kernels held ~49,000 neighbours; run slowed ~7x |
| `nebula_cond = 1` | conductivity signal |v.r|, jump u_a - u_b | Phantom used sqrt(dP/rho) and temperature jumps |
| `nebula_grad = T` | near-singular gradient fallback (D11); div v, curl v for the switch from the corrected gradient | sparse particles got unreliable gradients |
| `nebula_gamma1 = T` | sound speed from Gamma_1 (gas + radiation) | Phantom used 1 + P/(rho u) |
| `nebula_dumpderivs` | (testing only) writes a, du/dt, dv/dx to dumps | the rule-2 test |

**Rule-2 test:** tests/sim/test_phantom_patch.py on tests/data/phantom_force_sample.npz (Phantom's day-300 state, 2,203 particles near the hole compared, 93 of them capped, with Phantom's pressure): acceleration median 2e-6, 99th percentile 8e-5; du/dt 8e-7 and 1.2e-4 (tolerances 1e-5 and 1e-3), recon on and off. With each code's own pressure the difference is ~2e-4 (median) from the physical constants (Phantom physcon.f90 vs our CODATA 2018 values), not the formulas.

**Whole-run comparison** (ph_r2 vs our R6.1 v2, outputs/checks/phantom_vs_ours_full_run.png; ph_r2 predates nebula_cond, nebula_grad and nebula_gamma1): agreement to ~day 250; afterwards Phantom keeps a coherent stream longer, a denser warm halo, and ~20% fewer particles swallowed by day 931. Not yet separated: our R6.1 v2 had the h-cap Omega bug (affects exactly the far gas), different time-step schemes, and run-to-run scatter (R6.5 will measure the scatter).

### 2026-11-04 (night): orbfac = 0.005 (our eta_orb), set by an accuracy test

orbfac 0.04 (chosen earlier from pictures only: a rule-6 breach, AI_LOG) drifted 1.8e-4 of sum m|H| by day 90 (Phantom's own energy agreed: 0.17% by day 80). Tests to day 90 (50k, scripts/phantom_ledger.py): orbfac 0.04: 1.8e-4; 0.005: 5.6e-6 (tolv 1e-2 and 1e-6 identical, so the GN velocity tolerance is not a factor); 0.00125: 8.6e-7; our code (eta_orb = 0.00125 = 0.25 x 0.005): 2.1e-6. Production uses 0.005, our own accuracy-tested criterion; the ledger of the 50k baseline is checked through the crash. Also new: nebula_cool (our beta-cooling with the gas + radiation floor, exact relaxation in the substep, radiated energy total nb_erad in the dump header) with Phantom's Tfloor clamp off.

### 2026-11-04 (morning): four more patch options, after the close-pass energy test failed

**Why:** the Phase 6 runs (orbfac 0.005) were stopped when the 50k baseline's ledger gained +3.4% of sum m|H| across the first close pass (day 90 to 100.4); our code's drift over the same pass is 8.6e-6. Tests restarting Phantom from its day-90 state (scripts/phantom_ledger.py, AI_LOG 2026-11-04 morning):

| Run (day 90 to 100.4) | dE / sum m\|H\| |
|---|---|
| P1: production options | 3.36e-2 |
| P5/P8/P10: pkick / vsync / orbdt alone | 3.40e-2 / 3.31e-2 / 3.01e-2 |
| P9: all three | 1.53e-2 |
| P12: pkick + vsync + gn_tolv 1e-10, no orbdt | 1.57e-3 |
| **P11: all four** | **6.3e-6** (radiated 9.1e-5, all books balance) |
| our code, same pass | 8.6e-6 |

**Cause:** Phantom solves the GN velocity implicitly in its drift step with a hard-coded tolerance `tolv = 1e-2` (extern_gnewton.f90, update_gnewton), so it always stops after one iteration. The leftover error gains energy along the velocity on every step near the hole. (The `tolv` in the .in file is the SPH corrector's, a different loop.)

**Options added to phantom/nebula_phantom.patch (each makes Phantom do what our code does):**

| Option | What it does | Our code |
|---|---|---|
| `nebula_gn_tolv = 1e-10` | tolerance of the GN velocity solve (Phantom's default 1e-2 unchanged when absent) | the leapfrog solves to round-off |
| `nebula_pkick = T` | hydro acceleration a becomes the force on the canonical momentum, Minv(x) a | phase-04 4.1: the hydro force acts on p |
| `nebula_vsync = T` | velocity-dependent GN force recomputed at the start of each substep (it was stale after hydro kicks) | forces use the current v |
| `nebula_orbdt = T` | the orbit criterion C_force orbfac r^1.5 limits the whole (hydro) step, not only the gravity substeps | eta_orb limits every step |

**orbdt is required:** without it (P12) the pass drifts 1.6e-3, over the 1e-4 limit; with it, 6.3e-6. The cost is wall time: P11 took 64 min vs P12's 22 min (4 threads, 50k, 10 days at pericentre). Also used for the Newtonian control R6.4 (iext_star; pkick, vsync and gn_tolv don't apply to it).

**Rule 2:** `test_phantom_pkick_matches_gn_mass_matrix_inv` (tests/sim/test_phantom_patch.py; sample from Phantom's day-96 state, r down to 22): Phantom's Minv a matches physics/gravity.gn_mass_matrix_inv to 4e-16; the transform itself changes a by up to 17% there. orbdt reuses the existing orbfac formula; vsync and gn_tolv call Phantom's own GN force and solve.

**Known small difference kept:** Phantom's shock switch uses the time derivative of div v from fxyzu + fext (hydro + gravity); ours uses the hydro acceleration only. It affects only the switch's trigger, and the close-pass ledger is now at our code's level.

### 2026-11-09: h prediction respects the h cap (patch fix)

**Why:** R6.1_100k_ph's ledger grew with swallowing after day 105 (4.8e-3 of sum m|H| by day 143; our R6.1_100k ~1e-5; paused 2026-11-04 at Hiten's request). Per-particle audit: each jump came from a few sparse particles 50-300 from the hole, most with h above the 200 cap (266, 343, 367). Phantom predicts h every step from div v (step_leapfrog.f90 predict_sph) without the cap; a particle that is not recomputed that step acts on its neighbours with the over-cap h, then snaps back to 200 at its next density solve (a sudden force change). Over-cap particles first appear at day 104.4 (dump 208) and grow with the drift (1, 4, 9, 11 at days 105, 115, 120, 144).

**Fix (part of nebula_hmax, no new option):** the predicted h is capped, min(h_pred, nebula_hmax), as in our code (inactive particles keep their solved, capped h).

**Test (restart from day 115, 100k, to day 121; tests_ph/HA, HB on nebula-sim):** old build 7.5e-4 (reproduces the main run's growth); fixed build 4.7e-5, of which 4.8e-5 is the first half day (the start dump already held 4 over-cap particles from the old run) and flat afterwards; fixed build also 1.8x faster (45 vs 81 min).

**Consequence:** the main run continues from dump 207 (day 103.9, the last dump with no over-cap h) as a new run R6.1_100k_ph_b (rule 8: R6.1_100k_ph kept as it is). The paused 50k runs (stopped at day 103-104) restart from their last dump with no over-cap h.

### 2026-11-09 (night): the video comes first; Phantom's remaining ledger drift accepted for the video run

**Hiten (with the mentor's view):** "our results dont really matter much ... as long as the video looks good, it is all good. It should still be realistic to some extent and look nice ... if the science is the problem, that is fine."

**State:** the remaining Phantom drift (after the two h-cap fixes) is a deficit in the hydro work of the few particles nearest the hole (about 10 of 100,000, r < ~100) when nebula_orbdt is combined with individual time steps; not yet explained (four hypotheses ruled out; HANDOFF 2026-11-09). It reaches ~1e-3 of sum m|H| by day 150, comparable to the radiated energy, so energy and light-curve numbers from Phantom runs are not science-grade; the gas distribution (what the video shows) is set by the other 99.99% of particles.

**Decision:** R6.1_100k_ph_b (h-prediction cap fix, commit fa69dcc patch) is resumed from its day-150.6 dump and run to the end for the HD video; its ledger is still computed and reported, with this caveat. Rule 9 exception for this run only, by Hiten's decision. Science runs (R6.2-R6.5) stay on hold.

## 2026-11-10: video run R6.1_100k_ph_b ends at day 500, not 931 (Hiten)
The run was slower than estimated (4-9 min per half day once gas piled up near the hole). The video does not need the full 931 days, so ~/cut_500.sh on nebula-sim-2 stops phantom after dump 996 (day 500), notes it in the manifest (cut_note) and queue.log; ~/video_job2.sh (replaces video_job.sh) accepts that end and uses dumps up to 996. Saves several days and roughly half the remaining cost.

## 2026-11-12: faster Phantom settings for video runs (Hiten: "that's fine"; video first)

**Why:** R6.1_100k_ph_b slowed to ~45 min per half day after day 250. A derivative dump of day 280 (with the new ibin output) showed every particle's time-step bin = 17 - (neighbour hops from the single particle at r = 5.6), for ~40,000 particles: Phantom's Saitoh-Makino limiter allows only a factor 2 per neighbour hop (force.F90), and with h capped at 200 one hop reaches 400. Bin tables also showed Phantom's per-substep work over all particles dominates, so the cost is set by the smallest step anywhere (the innermost particle's orbit criterion C_force*orbfac*r^1.5).

**Tests** (one dump from day 279.6, 100k; CPU s; and the close pass day 90-100.4, 50k, ledger dE/sum m|H| at 100.4):

| Settings | speed-up | close-pass drift |
|---|---|---|
| production (binlim 1, accradius 4, orbfac 0.005) | 1 | 1.13e-4 |
| nebula_binlim 2 | 1.37 | 1.14e-4 |
| binlim 2 + orbfac 0.01 | 2.2 | 1.23e-4 |
| binlim 2 + accradius 15 | 2.9 | - |
| **binlim 2 + accradius 15 + orbfac 0.01** | **5.5** | (1.23e-4 without the accradius change, which does not act at the pass) |

Pictures at day 280.1 indistinguishable (outputs/checks/speed_settings_compare_day280.png).

**Decision:** video runs use `nebula_binlim = 2` (new patch option: neighbour steps may differ by 4, the ratio Saitoh & Makino 2009 used; also applied to Phantom's wake-up), `orbfac = 0.01`, `accradius1 = accradius1_hard = 15`. This is a corner cut accepted for the video (gas inside r = 15 is swallowed early; orbit steps twice as long, +8% close-pass drift). Science-grade runs, if any, revisit this. Patch regenerated (also includes the 2026-11-09 hconv fix and the ibin dump output).

**Open:** the production settings now give 1.1e-4 on the close-pass test, not P11's 6.3e-6 (2026-11-04; radiated energy also differs, 1.7e-4 vs 9.1e-5), so P11's setup or the h-cap fixes differ. Not chased (drift accepted for the video).

## 2026-11-13: render textures hold rho and rho T^4, linear (not log10 rho, log10 T) (Phase 8 step 2)

**Why:** phase-08 8.3 stores log10 rho and log10 T and lets the sampler interpolate the logs. Interpolating logs between a filled cell and an empty one is effectively a step, so every gas edge shrinks by about half a cell: the thin emissive sphere test (8.6 test 3, R = 51 cells) came out 1-2% dim at the centre and 21% dim at b = 0.95 R, and a stream one or two cells wide would render as dots (the 8.8 failure "thin stream vanishes or looks dotted"). The logs were chosen for range (float16 can't hold the densities); in our gas units (cloud mass = 1, lengths in M) linear float32 covers rho and rho (T / 10^4 K)^4 comfortably, and texture_from_fields refuses values that would overflow.

**Decision:** textures hold rho and rho (T_em / T_REF)^4 with T_REF = 10^4 K, both linear float32, trilinear interpolation; the sample temperature is T_REF (rho T^4 / rho)^(1/4). Linear interpolation keeps the column density (alpha ds) and the emission (j proportional to rho T^4) of the deposited gas along any ray. Result: test 3 within 0.45% (limit 1%), test 4 within 0.01%, test 5 within 0.005% (scripts/phase8_step2_test_images.py). Texture B (velocities, Phase 9) unchanged.

Also: the CPU reference marcher (render/march.py) is plain Python rather than Numba (8.1 says a Numba twin): it is the readable reference, fast enough for the 64 x 64 GPU comparison; Numba only if test 7 needs it.

## 2026-11-15: GPU gas marcher details (Phase 8 step 3)

**Texture filtering:** the Iris Plus does report `float32-filterable`, but the shader samples with 8 `textureLoad` calls and does the trilinear weights itself (8.3 names this as the fallback). Hardware filter weights carry only about 8 bits of fraction (1/256), which is coarser than test 7's 1e-3 GPU-vs-CPU limit in steep gas; with manual weights the GPU matches the CPU reference to 1.9e-4 (worst pixel, real snapshot). Textures are rg32float (rho, rho (T/T_REF)^4): 8 bytes per cell, so the default log grid is 28 MB and a 160^3 box 33 MB.

**Captured rays at the horizon:** steps with no gas are skipped, and so are steps whose midpoint is not above r = 2. Neither changes any result: a gas-free step adds nothing, and there is no gas inside r_min = 2. Skipping them avoids 0 x infinity when a float32 step lands exactly on r = 2, where the proper length diverges. Without the skip, 8 of 1M rays came out NaN; the CPU and GPU apply the same rule.

**Test 7 split:** the CPU reference takes ~0.1 s per ray in plain Python on this Mac. The default suite checks 256 pixels spread evenly over the 64 x 64 GPU image (~1 min). The full 64 x 64 check (~6 min) is marked slow and is run at the end of every Phase 8 step. Both use the same tolerance.

**Test 6 secondary ring:** it lies 0.005-0.007 deg outside the shadow and is only 3.5e-5 to 3.4e-4 deg wide, so a 512-pixel image cannot place it. It is measured on a camera zoomed to +-0.004 deg around the expected angle (pixel 7.8e-6 deg). The limit is still 1 full-image pixel; a ring outside the zoom window gives no light and fails the test.

**Test 7 opacity:** kappa_grey = 1e7 (code units) for the R6.1_100k day-273 snapshot; transmission across the image runs from 0.001 to 0.88 (5th to 95th percentile). This is a test choice only; step 4 chooses the look.

## 2026-11-15: first lensed frame: placeholder look (Phase 8 step 4)

**Colour (placeholder until Phase 9):** the gas is grey, and its brightness goes through the ACES tone curve and the matplotlib "afmhot" fire ramp. Stars are dimmed on the GPU by the gas transmission (T x star radiance), tone mapped as in Phase 2, and added in linear light (render/gas_frames.py). Exposures are automatic per frame: gas, the 99.9th brightness percentile maps to aces(1) = 0.6; stars, Phase 2's rule (99.98th luminance percentile -> 0.5). Per-frame auto exposure would pump in a video; the director (step 6) will use exposure keyframes instead.

**Opacity:** kappa_grey = 1e7 code units for R6.1_100k (chosen by eye from 3e6, 1e7, 3e7; outputs/checks/phase8_step4_variants_R6.1_100k.png). The ring of gas around the hole reads as solid while the debris stream is partly see-through; 3e7 fogs the view and 3e6 washes it out.

**Frame:** R6.1_100k snapshot 170 (day 306), camera r = 40, 5 deg above the orbit plane, 60 deg view. It shows a clearer ring around the hole than days 273 or 290. The torus gas near the hole is sparse in this run (~300 particles inside r = 100), so the frame is soft.

**Picture output mode:** gas_march.wgsl continues escaped rays to infinity for the star field, with the same RK4 and Hermite root as Phase 2's trace_ray. A pixel-by-pixel brightness comparison with the Phase 2 star renderer differs by up to 1e-3 at star edges: identical maths, different float rounding by the shader compiler, made visible by sharp stars. So the test checks the sky directions themselves against physics.geodesics with Phase 2's limits (2e-4 rad); measured 1.8e-5 rad.

## 2026-11-15: in-between gas and test 8b reference (Phase 8 step 5)

**Method (as 8.2):** render/interpolate.py advances particles along gravity-only GN orbits with the Phase 1 generalized leapfrog (the same Numba step and quantized eta_orb r^1.5 ticks as integrate_orbit; equal to it bit for bit, test 8a). Backward advances use time reversal ((x, -p) forward). Positions follow the forward state and cross-fade to the backward state over the last 20% of each interval (smoothstep). Scalars blend linearly; swallowed particles follow their orbit to r_drop and are then dropped. Cost: 3-6 s per 100k-particle frame on the Mac (not yet incremental; step 6 can carry state from frame to frame).

**Test 8b reference (plan change):** 8.6 wants `nebula resim` snapshots written exactly at the frame times. That tool was never built, and the video runs are Phantom runs. Between snapshots the interpolation is gravity-only, so the reference is a gravity-only "run" of the same particles with 16x finer steps, stored in float32 like real snapshots. With 2,133 real particles (R6.1_100k snap 160, all 136 inside r = 60) over the run's 1.67-day interval: worst error at mid-interval 4.5e-6 of r (limit 1e-5); halving eta_orb gives 1.1e-6 (ratio 4.06, second order). What this does not cover: pressure forces between snapshots, which the plan's resim would include. They are visible as forward/backward disagreement, which the cross-fade smooths.

**Velocity texture:** in-between frames deposit zero velocities for now (the velocity texture is only used from Phase 9). Phase 9 will need p from the interpolation (advance returns it).

## 2026-11-15: dense re-run of the hero stretch for the video (Hiten: "lets do the first option", "go for both")

**Problem:** the step 5 test clip (R6.1_100k snaps 165-168, 1.67 days apart) flickered. Gravity-only orbits from one snapshot miss the next by a median 7-16% of r for the gas in view (r 20-300). The snapshots are ~40x coarser than the cadence phase-08 assumes (1/40 orbit of the gas in view). Pressure, not the interpolation code, is the cause.

**Decision:** for the video's close-up stretches, re-run that stretch of the Phantom video run (R6.1_100k_ph, faster video settings of 2026-11-12) from a saved dump, writing dumps close together. Step A measures the spacing needed: interpolation miss vs spacing from a 0.25-day test with dumps every 16 code units. The interpolation (step 5) then only fills short gaps. Stretch: the first close pass, days ~96.5-99.5. It has ~65x more gas near the hole than day 296, and the sheet outputs/checks/phase8_stretch_choice_R6.1_100k.png shows the stream wrapping the hole with its lensed image. Rejected for now: a video-only "smooth circling" interpolation (plausible but made-up motion). Cost estimate under $2 of cloud time.

**Fix made alongside (GPU marcher):** emission is computed as s_scale rho_t4 kappa path (1 - e^-dtau)/dtau instead of s_scale (rho_t4/rho)(1 - e^-dtau). This is the same quantity without dividing by a float32 rho that can be a rounding residue at thin gas edges, which gave infinite pixels. Test test_no_invalid_pixels_at_thin_gas_edges.

**Spacing chosen (autonomous, Hiten away; 2026-11-15):** test run dense_A195 (Phantom from R6.1_100k_ph dump 195, day 97.9, 1024 code time, dumps every 16; 5 min on 8 threads). The interpolation rebuilt the skipped dumps; worst miss for the ~36,500 particles within r = 300: spacing 32: 0.0, **64: 0.2**, 128: 0.6, 256: 1.7, 512: 5.2, 1024: 12.4 GM/c^2 (99th percentile 0.00 / 0.00 / 0.01 / 0.03 / 0.13 / 0.48). Chosen: 64, the largest spacing where even the worst particle moves less than the smallest gas blob, at small cost (~1 GB). Hero run dense_B192: from dump 192 (t = 393,216, day 96.38) to t = 406,528 (day 99.64), dtmax 64, 208 dumps, same input as R6.1_100k_ph otherwise. Preview from the test data (scripts/phase8_hero_preview.py): frame-to-frame change steady 3.3-4.1 / 255, vs spikes of 20-66 in the old clip.

## 2026-11-16: the director (Phase 8 step 6a; Hiten: "do it the best way possible", then "Go Attack!")

- **Shot files** (TOML, configs/shots/) as 8.5: camera keyframes (r, elevation, azimuth around a target; look-at target; vfov), a time warp (video t -> simulation day), optional exposure keyframes in stops, render settings, sources. render/director.py turns a shot into a FramePlan (saved .npz), render/shot_render.py renders it, scripts/director_preview.py draws the path and a quick clip.
- **Curves:** monotone cubic (PCHIP) per quantity (log r, elevation, azimuth, vfov, time warp, stops). Chosen over Catmull-Rom / natural splines because PCHIP never overshoots its keyframes: r cannot dip below the smallest keyframe r (so r >= 6 holds by construction when every keyframe obeys it), and the time warp is increasing whenever its keyframes are. Continuous slope (no corners: tested). Target changes (look_at / around) blend with smoothstep.
- **Targets:** "hole", fixed points, "com" (centre of all gas), "group" (centre of the n particles nearest the hole at pick_day: follows a piece of gas). Tracks are PCHIP through each snapshot's centre.
- **Checked before rendering** (ShotError with the reason): r >= 6 on a grid 8x finer than the frames (also catches a camera around a moving target passing the hole), view not within ~10 deg of vertical (camera up = z would be undefined; picture would spin), |keyframe elevation| <= 80, simulation days inside the sources, keyframe times increasing and inside the shot, known targets, sources not overlapping (each source has from_day / to_day; a shared junction snapshot is taken from the later source, the re-run).
- **Camera inside gas** (within 1.5 h of a particle): reported by director_preview.py (the first orbit_pass draft flew through the stream at 4-8 deg elevation; raised to 12-25 deg).
- **Particle mass of a re-run:** run_eos_and_mass used 1 / N(snapshot 0), wrong for a re-run whose first dump already lacks swallowed particles. ph_to_snapshots.py now writes Phantom's massoftype as config particle_mass and that is preferred. dense_B192 itself is unaffected (no particle came within r = 22 during the stretch; N constant at 100,027 = N0).
- **Exposure stops change the gas only** (stars stay a steady backdrop): orbit_pass opens 2 stops over its last 4 s for the cooling stream, and applying that to the stars made the star field noisy and over-bright.
- **orbit_pass camera:** three drafts. 1: 4-25 deg elevation flew through the stream (inside-gas check). 2: 12-25 deg passed within 7.5 of the stream (big blurry foreground showing the global grid's coarse cells; empty frames on the far side). 3 (kept): 22-38 deg, r 58-80, a full turn looking down on the wrap; nearest gas 22; frame-to-frame change max 8.8 / 255, no spikes.

## 2026-11-16: keep the video on one run after the pass (autonomous, "Go Attack!")

The dense re-run (dense_B192) starts exactly on the original run (dump 192, identical positions), but it drifts from the original afterwards. Positions at the same times, all particles: median difference 0.01 (day 96.9), 0.95 (97.9), 3.0 (98.9), 4.2 GM/c^2 (99.4), up to 120 for the farthest gas. The cause is the different dump spacing (dtmax 64 vs 2048), which changes Phantom's step sequence, together with a slightly chaotic flow. Switching back to the original run's dumps after day 99.66 would make the gas jump. Decision: continue the re-run itself (dense_C400, from its last dump, days 99.66-104.0, dumps every 128; all gas beyond r = 180 by then). The video's post-pass shots use it. The approach (days 0-96.39) uses the original run's dumps (R6.1_100k_ph_approach, dumps 0-192), which join the re-run exactly.

**Approach shots need a larger grid:** rays march only to the log grid's r_max (2,000 by default), and the cloud starts at r = 5,000, ~120 across. Shots get grid settings (r_max up to ~8,000, as 8.3 allows "5,000 for early shots") and detail boxes that follow a target (step 6b).

## 2026-11-16: grids and boxes in shots; particles deep inside a box skip the log grid (step 6b, "Go Attack!")

- Shots may set [grid] (LogSphericalGrid fields, fixed for the whole shot: 8.8 "same grid settings every frame") and up to 2 [[boxes]] (fixed size and n; centre follows a target; the GPU marcher samples two boxes). The planner refuses a camera beyond 0.9 r_max (rays start at the camera and end at r_max) and a box reaching past r_max (rays would never reach it).
- **Particles whose footprint lies deep inside a box are deposited into the box only** (snapshot_scene.inside_boxes: kernel support 2h or one box cell, plus the 2-cell blending zone, plus one cell margin, all inside). Found by the first trailer smoke render: at r = 5,000 the log grid's cells are ~200 wide, and the cloud's copy in them glowed as a fog filling the frame around the camera, with the box showing as a bright square. Inside the box the result is unchanged (box weight 1 there); outside, those particles have no mass, which is right. Test tests/render/test_far_boxes.py: a ray 100 beyond the box face sees I = 0, T = 1 (the old behaviour gave I = 8.5e5, T = 0.995). Particles near a face stay in both grids (they are blended there).
- **Exposure across the orbit -> aftermath dissolve:** reusing the orbit's exposure made the aftermath black (the stream has cooled by days 99-104). Each shot sets its own; match_exposure stays available in render_trailer.py.
- **Trailer renders** (scripts/render_trailer.py): outputs/renders/<name>_<tag>_<time>/ with manifest (git commit, trailer and shot texts, settings, versions, machine, start/end, resumes), frame lists, exposures and every frame as a PNG written atomically (resume=<folder> continues after a crash or reboot; tested by killing a render after 19 frames). The video is assembled by streaming frames (a 1080p trailer held in memory would need ~4 GB).
- **Trailer shots, final drafts:** approach (days 0-95.8; ends before the stream's tip heats at the hole, because the half-day dumps of the approach data made the last frames jump; box 1,000 wide, since at 400 the stream outgrew it and the box edge showed; -2 stops at the start, where the evenly hot cloud was near-white). aftermath (redesigned: camera on the far side of the hole looking past it at the departing gas, so the hole lenses it into an arc below; from day 99.3, since at 98.9 part of the stream was 84 from the camera; eases in 1.5 stops). Frame-to-frame change: approach max 7.1, orbit 8.8, aftermath 6.2 / 255, no spikes.

## 2026-11-16: timing table and tonight's render setting (step 6d, "Go Attack!"; Hiten: finish by 2 pm)

Measured (scripts/phase8_timing.py; orbit_pass frame 144, 100,027 particles; this Mac). CPU part per frame: 0.2 s state between snapshots + 1.5 s deposition; the approach shot (8,000-wide grid, 1,000-wide box) costs ~4 s. GPU per frame:

| size | 1 ray | 4 rays | 16 rays |
|---|---|---|---|
| 720p | 2.9 s | 18.1 s | 214.7 s |
| 1080p | 5.8 s | 38.6 s | 466.0 s |
| 4K | 22.5 s | 144.6 s | 1753.1 s |

Slowest tile at most 0.67 s (limit 1 s). **Found:** 16 rays/pixel costs ~12x 4 rays, not 4x. Tiles shrink to 16 x 16 pixels at n_sub = 4 (64 // n_sub), so each dispatch has only 256 threads, each looping over 16 sub-rays: the GPU sits mostly idle (per-ray cost ~3x higher). Later fix (needs a shader change and its test): one thread per sub-ray with a reduction, or tiles sized by ray count. Budget for the 26 s trailer (624 frames): 720p x 4 ~3.5 h, 1080p x 4 ~7.5 h, 4K x 4 ~26 h, 1080p x 16 ~81 h. **Tonight: 1080p x 4 rays** (~7.5 h, ends ~8 am; margin for thermal throttling before Hiten's 2 pm limit). Colours are still the Phase 8 placeholder; the render is repeated after Phase 9.

## 2026-11-16: approach box grows with the cloud; reuse of finished shots ("Go Attack!")

The overnight 1080p render (outputs/renders/trailer_v1_1080p_20261116-021814, started 02:18, ~48 s/frame) showed the cloud's edge as a staircase in the approach shot: the fixed 1,000-wide box with n = 200 has 5-unit cells, larger than the gas's smoothing length (~3.3), and kappa 1e7 makes the visible surface a sharp level set of the trilinear field. Not visible at the 640x360 previews. Chosen (recommended option): let a box's size follow keys in simulation day (`size_by_day`, log size, monotone cubic, n fixed). For approach: 165 at day 0 (0.8-unit cells, 6x finer) growing to 1,000 by day 94, keyed from the cloud's measured extent on every snapshot so that 99.95% of particles sit deep inside the box with >= 15% to spare (director_preview now prints the share of gas outside the boxes: median 0.000%, worst 1.9% at day 95.1, where the box is 1,000 as before). Rejected: n = 320 at fixed size (only 1.6x finer, ~2.5 GB extra memory). The overnight render was left running (restarting would have risked an untested change overnight); in the morning only approach is re-rendered: render_trailer.py `reuse=<old folder>` hard-links the frames of shots whose text and settings are unchanged into a new folder (old folder untouched, rule 8) and re-renders the rest.

## 2026-11-16: sparse brick grid for thin streams (Hiten approved, option 1 of 3)

Problem: in orbit_pass the stream at r > 50 lies in log-grid cells 3-8x its smoothing length (r 50-100: h 0.6, cell 2.7; r 200-500: h 1.6, cell 12; frame day 97.7), so it renders as blocks (trailer_v1, frame orbit_pass/00150). A uniformly finer log grid would need ~100x the cells; one detail box cannot follow a curved arc. Options put to Hiten: (1) sparse brick grid, (2) several boxes along the stream, (3) softer gas to hide the blocks. Chosen: (1). Budget: 1-2 days; checkpoint at ~3 days, fallback to (2).

Design (render/bricks.py, readable reference + Numba; shader copy with a GPU-vs-CPU test):
- A lattice of cubic cells of size dx with cell centres at (i + 1/2) dx, stored only in 8^3-cell bricks that hold gas (index texture of brick slots + an atlas texture of bricks with a one-cell apron on the high side so trilinear sampling never needs a second brick).
- Each particle is deposited exactly once: into the bricks if it is "fine" (2h <= 4 bricks, r >= r_in where the log cells are finer than dx, r <= R_fine), otherwise into the log grid. Same deposition rule as gasgrid (kernel weights over cell centres, normalised; trilinear fallback), so the bricks equal deposit_box on any box containing the particles: that is the reference test. rho and rho (T/T_REF)^4 are additive, so the sample is log + bricks with no blending and no seams; total mass is conserved by construction.
- Bricks are allocated over each fine particle's support grown by one cell, so wherever the brick sample is non-zero the point's own brick is allocated; there the march step is <= STEP_FRACTION dx, and in empty space a step never crosses more than one brick, so no brick is jumped over.
- A shot uses either detail boxes or bricks (not both, to keep the change small); approach keeps its growing box.
Measured memory (rg32float atlas with apron): dx 1: 51-348 MB over approach day 50 to dense_C400 day 104; dx 0.5: 373-778 MB. Particles too large for bricks: 0-3.4% at dx 1.

## 2026-11-16 late: fast-cooling case for the crash and disk (Hiten approved the trial)

Hiten wants the video to continue past the first swing into the return, crash and disk, and to look as disk-like as possible. The production runs use Gammie (2001) beta-cooling with beta = 230 (the planning estimate for optically thick gas, phase-06). But R6.1_50k_v2's own diagnostics (outputs/checks/R6.1_50k_v2_torus.png) show that by the crash ~100% of the mass has tau_eff,h < 1: the gas is optically thin to its own emission, so the beta = 230 premise does not hold and phase-06 asked to stop and discuss exactly this case. Faster cooling is therefore the more defensible setting, and Bonnerot et al. 2016 show efficient cooling gives a thin ring and inefficient cooling a thick torus. Decision: restart R6.1_100k_ph_b from a pre-crash dump (day ~250) with smaller beta (trial: two values side by side), the video-run speed settings of 2026-11-12, and compare thickness / ring mass / ledger before a long run. Labelled "fast-cooling case" in all text; no render-only flattening. Trial budget ~$5; main run to be costed from the trial's measured speed.

## 2026-11-17: Phase 9 approved; true colour only (Hiten)

Hiten approved the Phase 9 breakdown (9a colour tables, 9b hue-preserving tone curve, 9c 4-velocity and g, 9d CPU relativistic colour transfer, 9e GPU twin, 9f multi-band, 9g looks for review) and chose **true colour (blue-white)** for the videos: "keep the realistic colors", no orange. So the cinematic grade of phase-09 §9.6 item 3 is dropped (not built); multi-band (§9.6 item 2, test 14) is kept as science output at lower priority, after the true-colour pipeline is in the video. 9g becomes a true-colour review sheet (exposure/star-brightness choices) instead of three looks.

## 2026-11-17: Phase 9 steps 9d-9e choices ("Go Attack!")

- **Opacity:** the colour model keeps Phase 8's grey constant kappa per shot (phase-09 9.4 option 2, "a documented constant"), now applied in the gas frame (kappa rho ds_static (gamma - gamma beta . n)). Reason: the look (how deep into the gas the camera sees) was tuned in Phase 8 with this kappa and Hiten approved those frames; the free-free option 1 changes the look a lot and needs its textbook coefficient re-checked (phase-09). Revisit after the true-colour frames are reviewed.
- **Velocity field:** each grid stores rho x mass-weighted gamma beta (static frame, from the GN momenta: physics.redshift.gn_static_frame_velocity), interpolated linearly like rho T^4; the gas velocity at a sample is rho_gb / rho. |gamma beta| is capped at GB_MAX = 10 in both CPU and GPU (only float32 residues at thin edges can exceed ~1).
- **Bricks:** velocity deposition in passes of fields (PASS_BYTES 1.2 GB of accumulators) so memory stays at the Phase 8 level; without velocities only the two old fields are deposited.
- **GPU:** grey and colour are two shaders built from one file (`// #if COLOUR` blocks, gpu_march.shader_source; one combined shader hung the Iris Plus, AI_LOG 2026-11-17); the colour table is an rgba32float texture of ln chroma; the colour shader samples density and velocity together (one Pair per grid); the camera factor sqrt(1 - 2/r_cam) comes from the camera position in the shader. Tone mapping stays in NumPy (render.tone) on the downloaded XYZ image: no second copy to keep in step.

## 2026-11-17: Fast-cooling run stopped at day 320; ring confirmed (Hiten)

R6.6_100k_cool_b1 slowed from ~5 to ~12 min per dump as the ring formed (smaller steps near the hole), so reaching day 360 would cost ~$17-20 instead of the ~$8-9 told to Hiten. Hiten chose to stop after dump 640 (day 320): ~/stop_at_640.sh on nebula-sim-2 kills phantom once dump 640 is complete, records "stopped_early" in the manifest, and off_after_cool.sh powers the VM off 10 min later. Checks so far (outputs/checks/ring_radius_vs_prediction_day274-296.png, scripts/ring_check.py): the round-orbit gas collects at median radius 48 (day 281), 52 (289), 57 (296) against the predicted circularisation radius 50.89 (expected-values); the share of near gas puffed above |z|/R > 0.2 falls 0.19 -> 0.07 (fast) while the slow run's rises 0.20 -> 0.30. Ledger (scripts/phantom_ledger.py): |dE| / sum m|H|_0 = 5.4e-3 by day 297 while 12.5 x sum m|H|_0 was radiated (drift 4e-4 of the radiated energy, used here as the measure of energy processed: the gas radiates heat made by shocks and compression plus its starting heat; the viscous-heat total itself is not in the dumps; post-crash limit 1e-3 judged against processed energy, DECISIONS 2026-10-21; parent run already carries the rule-9 caveat of DECISIONS R6.1_100k_ph_b).

## 2026-11-17: The final video continues into the ring (Hiten)

Hiten approved the four-part story: A (0-50 s, days 0-104) as now; B "the long wait" (~10 s, days 104-245, time sped up, camera pulled far back so the whole loop of gas fits); C "the crash" (~18 s, days 245-281, slower, camera swings to a view from above and to the side); D "the ring" (~22 s, days 281-320, slow arc round the ring). Ending: the camera slowly pulls back and around, then the picture fades to black (his choice; the "no cuts or fades" rule of 2026-11-16 is about the middle of the video, a final fade-out ends it). Data: R6.1_100k_ph_b (beta 230) to day 235, then the fast-cooling R6.6_100k_cool_b1 (beta 1) from day 235 (labelled "fast-cooling case", DECISIONS 2026-11-17).

## 2026-11-17: Easing the joins between different runs ("Go Attack!"; display only)

Where a shot switches between two different runs of the same particles (dense_P188a -> dense_C400 at day 99.66, video 37.5 s: the known blip; dense_C400 -> R6.1_100k_ph_b_to235 at day 103.92, video 50 s: median offset 15, 99% 58 units, 4x a normal frame step), the offset is now spread over `ease_days` before the new run starts (render/junctions.py; [[sources]] ease_days; tests/render/test_junctions.py). Each particle of the old run moves by w(t) x (new run's first snapshot - old run's last carried along its orbit), w a smoothstep 0 -> 1, so the old state becomes the new one exactly at the join; momenta eased the same way, positive scalars (h, rho, u) as ratios. Measured on full_story: the 37.5 s join's largest step 2.1x -> 1.0x typical; the 50 s join 4.1x -> none above natural motion. A display choice (Hiten: the video comes first): the simulation data are untouched, only frames inside the ~1 s windows show gas moved by part of its offset. Joins where the new run restarted from the old one's snapshot (approach -> dense_P188a; R6.1_100k_ph_b -> R6.6 at dump 470, day 235.96) need no easing. Also fixed in full_story.toml: R6.1_100k_ph_b_to235 now runs to day 235.96 (dump 470, R6.6's start), not 234.96 (that left a 1.5-day gap).

## 2026-11-17: Automatic exposure every 0.5 s, smoothed 0.5 s (flare fix)

The first low-res render faded the gas at 16-17 s and flared it white at 17-18 s. Readings every 0.1 s (outputs/logs/dense_probes_10-24s.json) show the gas brightening ~9.4 stops (80x) between 15.5 and 17.5 s as the stream head whips round the hole. Scored on those readings (on-screen gas brightness against an eye that follows exactly at strength 0.9): probes every 1 s + 2 s smoothing are 1.3 stops too dark before and 2.3 too bright after; denser probes alone change nothing (the 2 s smoothing is the cause); every 0.5 s + 0.5 s smoothing keeps within 0.8 stops and moves as smoothly (within 0.04 stops of 0.1 s probes). full_story.toml uses it (outputs/checks/flare_exposure_fix.png). Cost: ~216 probe frames (320x180) at the start of a render.

## 2026-11-17: Physical absorption for the true-colour story (Hiten)

The ring frames were fogged (outputs/checks/story_colour_stills.png). Diagnosis (fog_test_t86.png, fog_test2_t86.png): thin gas near the hole (rho < 1e-7 code, ~3,300 particles within r 200, ~1e5 K) glowing at the constant kappa 1e7 (each particle opaque over its own h); removing it showed the disk, shadow and lensing. Hiten approved switching to phase-09 9.4 option 1 ("implementing the absorption does make sense"): alpha = sqrt(kappa_ff (kappa_ff + kappa_es)) rho at the gas's own temperature (physics.opacity.thermal_absorption_si/_code; Kramers coefficient checked 2026-10-16). Effect at 86 s: ring alpha 4x lower but still opaque (tau over h ~40), the thin gas 20x lower (tau over h 2.7 -> 0.12). Shot setting opacity = "thermal" (true colour only); march.RelativisticBlackbody(opacity=...), GPU colour2.x/.w. Tests: physics limits and wrapper; CPU semi-transparent shell (transmission and glow within 0.3%); GPU vs CPU on the real snapshot (worst 1.6e-4). The earlier "keep constant kappa" choice (2026-11-17, 9d-9e) is replaced for the story; constant stays the default.

## 2026-11-17 late: R6.6 stopped at day 316.3; fine-grid rule by day ("Go Attack!")

- R6.6_100k_cool_b1 had slowed to ~22 min per dump; at 23:13 PST it was at dump 630 (day 316.3). Day 320 would have finished ~3 am and pushed the overnight render to the afternoon, so it was stopped after dump 630 (manifest stopped_early) and nebula-sim-2 stopped by hand. full_story ends at day 316.2 (part D ~1.2 days/s throughout).
- Ring frames took 150-210 s each: 84,000-94,000 bricks from spread-out particles with h 4-16 (each up to ~800 bricks), and GPU tiles up to 8.7 s (over the 1 s rule). New [bricks] max_support_by_day (BrickLattice.max_support): full_story keeps 4 bricks (the approved look) to day 105, then 1 (support 2h <= 8 cells): 973-2,518 bricks, 15-40 s per frame, slowest tile 0.35 s; near the hole the log grid's cells (1.6-6.5) resolve those particles. Ring stills before/after look alike (outputs/checks/story_thermal_t*.png vs story_fast_t*.png). Tests: test_bricks_max_support_by_day, test_max_support_sends_wide_particles_to_the_log_grid.

## 2026-11-18: in-between cross-fade blends length and direction (render.interpolate)

Phase 8.2's cross-fade from the forward to the backward orbit state was a straight blend of positions. In the fast-cooling run the two states can sit on opposite sides of the hole and the straight blend went through it (AI_LOG 2026-11-18, frame 2016 NaN). Now render.interpolate.blend_vectors: length blended linearly, direction along the great circle (slerp); positions and momenta. Same cross-fade window and weights; for nearby states (the usual case) identical to the straight blend to second order (test: < 0.01 for 0.5 apart). A forward path that fell in uses the backward state alone. Display only; simulation data untouched.

## 2026-11-18: fine-grid cells 2 units after day 105 (full_story; replaces the 1-brick rule)

The 2026-11-17 rule (support limit 4 -> 1 brick at day 105) popped the far gas into a blob at 50.4 s (AI_LOG 2026-11-18). Now from day 105: [bricks] dx_by_day = [[0, 1], [105, 2]] and max_support_by_day = [[0, 4], [105, 2]] (the same 32-unit support limit, so the same particles as through the pass, on cells twice as big: ~8x fewer bricks). Same-frame checks: step at the switch 2.76 (neighbours 2.8; old rule 5.6); 86 s ring frame within 0.12/255 mean of the slow 1-unit, 4-brick setting; 16-25 s per frame. Director: any [bricks] setting can be given as <name>_by_day. Frames 0-1208 (before day 105, unchanged settings) are reused from the stopped render via render_trailer reuse_frames=, only if the new exposure matches within 1e-3 stops.

## 2026-11-19: Milky Way band neutral white; snapshot tick left as is

- **Band colour:** Hiten noticed a yellowish haze (the warm-tinted band, lensed round the shadow). From `outputs/checks/milkyway_options.png` (4 frames x as-is / neutral / dimmer / none, same exposures) he chose **neutral white at the same luminance** (option 2). `StarFieldConfig.band_colour` (default (0.939, 0.939, 0.939) = luminance of the old (1.0, 0.93, 0.85)); `WARM_BAND` keeps the old tint. Frame 2352 with the new default equals the approved option-2 image exactly. Test: `test_band_is_neutral_with_the_old_brightness`.
- **Snapshot tick (96-101 s):** the frame-step scan of the low-res full story shows the step on each snapshot frame ~1.5x its neighbours there. Hiten watched the video and sees no problem: left as is (recheck in the full-quality render).
- Hiten on the low-res full story (`final_story_v1_lowres_20261118-145413`): "looks amazing", no problems seen.

## 2026-11-19: pinpoint stars, adaptive GPU tiles, final render on a cloud L4

- **Pinpoint stars (Hiten's request):** the cube-map stars (1.5-texel Gaussians) were 5-6 px soft discs at 1080p and smeared into arcs near the hole. Now every star is a point drawn through the lens map: a node grid of pixel-centre rays gives each pixel's sky patch and gas transmission (GPU mode OUT_SKY_DIR_T); a star in a patch gives the four surrounding pixels F T w / Omega_sky (physics/lensing.py; flux conserved, lensed brightening = point-lens formula within 1%, smooth motion within 0.05%). The cube keeps the Milky Way band only. Shot setting `[stars]` (mode, n_stars, brightness, gamma, mag_ref, band_exposure). full_story: option D of outputs/checks/pointstars_options.png (300,000 stars, gamma 0.4, brightness 5), chosen by Claude under "Go Attack" (Hiten busy; one-line change if he prefers another). The band keeps its approved brightness at any star count (BAND_REF_STARS).
- **Adaptive GPU tiles:** fixed 32-px tiles of heavy 1080p x 4-ray frames ran for seconds; macOS's WindowServer watchdog killed the screen three times on 2026-11-19 (AI_LOG). run_tiled now times each tile and sizes the next to ~0.25 s (NEBULA_TILE_TARGET; 2 s on the headless L4). Same pixels for any tiling (test).
- **Final render on the cloud:** Hiten OK'd the GPU quota (granted 1) and testing; L4 (g2-standard-8, us-east4-c; us-central1 stocked out) measured ~20x the Mac's GPU, but the per-frame CPU work (~19 s) is single-threaded, so render_trailer gained worker=k/N (frames i % N == k in parallel processes), probes_only=1 and exposures_from=<folder> (gas exposure from the low-res render; the probes measure gas only). Hiten (2026-11-19): "lets not worry about" 4K; draft final at 1080p, 4 rays per pixel (n_sub 2), with pinpoint stars.
- **Stars with a small size (Hiten, 2026-11-19: option D "looks so good, but there's no warp"):** each star is now optionally a small Gaussian on the sky (`[stars] size_deg`, sigma in degrees) seen through a 0.6-px pixel filter: C = sigma_star^2 I + sigma_pix^2 J J^T (physics.lensing.gaussian_source_radiance; point_stars.gauss_reference / gauss_stars). In open sky it stays a ~1 px point (flux steady within 0.3% as it moves); where the hole magnifies the sky it is stretched into thin arcs exactly as lensing stretches a source with a size (arc widths match mu_t, mu_r of the point lens within 0.6%). Options sheet: outputs/checks/stars_size_options.png (sizes 0.004, 0.008, 0.016 deg; brightness 10 because the 0.6-px filter spreads a star over more pixels than the bilinear splat).
- **Hiten's star choice (2026-11-19, after the 4-s clips outputs/checks/stars_s2.mp4 / stars_s3.mp4):** size 3 (size_deg 0.016) "more than 2", with 15-20% fewer stars: n_stars 250,000 (brightness 10, gamma 0.4). Set in full_story.toml; the Milky Way band keeps its brightness (BAND_REF_STARS).
- **Star count final (2026-11-19):** Hiten compared 250k / 175k / 150k (outputs/checks/stars_250k_175k_150k.png) and chose **150,000** (size 3).
- **Gas look options (2026-11-19):** `[gas]` h_scale (draw each particle with h x factor) and shutter / blur_samples (motion blur: copies along gn_v_from_p over a fraction of the frame interval, streak capped at 0.2 r); render/gas_look.py. Sheet outputs/checks/gas_look_options.png. Mac time per frame vs now: soft 1.5x ~1.6x, blur 0.5 ~2.8x, both ~6x. Hiten: softer blobs look best for the cost; wants a 4-s motion clip (as now vs soft, 70-74 s) before committing.
- **Final 1080p settings (2026-11-19):** [gas] h_scale 1.5 added to full_story.toml; Hiten asked to queue the final render on the VM right after the 1080p check and the 4K clip (fresh probes for the softer gas).

## 2026-11-19: how we spend from now on (Hiten)

- **No more full-length cloud renders until the very end of the project** (one final render of everything), except tonight's milestone 1080p render. Changes are judged with short (~4 s) high-quality clips of the hardest moments on the cloud GPU; timeline-wide problems (like the 50.4 s pop, the frame-2016 NaN, the 96-101 s tick: none would show in a chosen clip) are caught by free low-res full passes on the Mac overnight.
- **Realism "to some extent":** visual-only approaches are welcome when they give most of the effect (e.g. a spinning hole in the light bending only, gas dynamics unchanged), stated as such. Nebula work may add new physics later.
- **Compute split:** Google Cloud for GPU work; free services for CPU work when needed (Oracle Always Free, Azure for Students on Hiten's own account, GitHub Student Pack, UC Davis computing, Kaggle) — to be evaluated when we get there (terms checked, one account each, Hiten's name).
- Cost estimates for the next work (2026-11-19 chat): look upgrades ~$15-30; + spin in light bending + new cloud runs ~$50-90; full spin physics ~$90-160 (full renders included; now lower with clips only).
- **The very last render of the project will be 4K (Hiten 2026-11-19, after outputs/checks/clip_4k_94-98s.mp4: "gorgeous").** One time only, at the very end, with everything in it. Note for then: at 4K the stars look finer and fainter (each star covers about the same number of pixels); raise [stars] brightness slightly for 4K and check with a clip.

## 2026-11-19: roadmap after the 1080p milestone (Hiten agreed; "as perfect as possible")

Order: (1) photon ring looks fake (diagnose what lights it; gas-lit, varying, subtle bloom); (2) spinning black hole, light first: Kerr rays on the GPU (Kerr-Schild Hamiltonian, phase-11 11.2), judged with close-up clips; cross-check against open-source Kerr tracers (licences to confirm); (3) nebula: turbulent, clumpy, colourful cloud (basis: Bonnell & Rice 2008 and follow-ups: turbulent clouds falling onto Sgr A*, clumps survive disruption), per-clump tags + temperature -> emission-nebula palette shifting to hot blue-white, dust lanes via absorption; art-direction rounds with Hiten; (4) spin in the gas cheaply (Phantom's gravitomagnetic Lense-Thirring term; tilt -> precession/warp), inner edge closer by a simple accretion-radius change; (5) finishing: bloom/glare, grading, film grain, render-time fine detail (crisper disc); (6) one final 4K render. Also: one consistent sim for the whole story (no 37.5 s run switch), denser dumps near the hole, 2-4x particles on free CPU services if available, self-gravity for nebula clumps. Realism "to some extent": corners cut where invisible, stated as such.
- **Photon ring supersampling (2026-11-19):** `[gas] ring_rays` (default 0 = off): pixels within 2 px of b_crit (render/ring_samples.py, float64) get ring_rays^2 sub-rays in a second GPU pass of 1-pixel dispatches; GPU = CPU reference on ring pixels within 2e-5. Continuous ring instead of a dotted line, but ~15 ms per near-critical ray (6 min per 720p frame on the Mac, est. ~20 s on the L4), so off until tuned together with the plunging-gas gap.

## 2026-11-20: render-time inner accretion disc ([disc]; Hiten agreed 2026-11-19, "Go Attack!" 2026-11-20)

The photon ring looked fake mainly because the region around the hole is empty: the simulated torus sits at r ~ 45-70 and the runs remove gas inside r_acc = 4, so r = 6-45 (where a real disc is hottest) has no gas and the ring shows only the distant torus. Chosen: a **steady thin disc drawn at render time** (physics/steady_disc.py: zero-torque Shakura-Sunyaev shapes, T ~ r^-3/4 (1 - sqrt(r_in/r))^1/4, Sigma from nu Sigma = Mdot (1 - sqrt(r_in/r))/3 pi with alpha viscosity; Newtonian, Novikov-Thorne factors left out). **Fed by the simulation**: an annulus at the torus's inner edge (R 40-60) is measured in every snapshot (Sigma, emission T, H/R, plane) and averaged over 10 days (triangle weights; a real disc responds on the viscous time; raw edge T jumps +-30% between dumps); the disc matches it at r_ref = 50 and fades out between R 35 and 50 (handing over to the torus). So there is no disc before the torus forms (crash ~60 s), it grows through the crash and is fully there from ~83 s; hottest ring ~0.9-1.1 million K at r = 8.2 (2.66 x the edge temperature). Drawn as ~23,000 extra particles through the normal deposit and GPU march (no shader change: colours, Doppler, opacity and GPU-vs-CPU tests apply unchanged); azimuthally smooth and static in position (a late frame spans ~350 time units, more than an orbit inside r ~ 15: lumps would strobe), rotation carried by the velocities (circular orbits, gamma beta = 1/sqrt(r-3)); faint ring stripes (Sigma x (1 + 0.35 n(ln r))). Alternatives not taken: hand-set brightness/temperature (not physically tied; flicker-free but arbitrary); a new SPH run with a smaller accretion radius (days of cloud time; the GN inner edge is still r = 6; planned with the spin work). Spin moves r_in inward later (Phase 11). Look to be judged on stills and close-up clips.
- **2026-11-23: inner disc look C3 (Hiten: "I like that the most").** configs/shots/full_story.toml [disc] temperature 0.5, density 0.0067, stripes 0.5, t_stripes 0.1: cool, nearly see-through glow inside the ring; the hole and its shape stay clear (outputs/checks/inner_disc/v4_*). Chosen over the matched disc (a solid washed-out plate) and the denser B / C2 looks.

## 2026-11-23: Phase 14, the nebula (Hiten approved docs/nebula-plan/, including its five decisions)

Source: docs/nebula-plan/ (Hiten's planning doc, merged as PR #1); spec: phases/phase-14-nebula.md. Reason throughout: the video must look realistic and stunning; labelled cheats are allowed (Hiten: "it just needs to look realistic, doesn't need to be realistic").
- **Two-clock story (option C; Hiten decision 1):** Act 1, a time-lapse of a whole nebula (Mapelli & Trani 2016 scale: 1.28 × 10⁵ M☉, 15 pc) torn into streamers and a clumpy ring over ~10⁵ years; a nested-scale camera dive; Act 2, today's close-up story with one streamer tip falling in. The time jump is stated by an on-screen clock (years → days). Alternatives not taken: a frozen painted nebula around today's cloud (A), or gravity-only streamers only (B): both cheaper, neither shows the whole nebula being ripped apart.
- **Length (decision 2):** no limit; don't trim the current story; time-lapse *start* 45-60 s.
- **Teal (decision 3):** a clear accent against the pink, not half and half (*start* ~15-25 % of the glowing area, near hot stars and inner streamer faces). Real Galactic Centre gas is low-excitation (pink/red dominated): more teal than nature is a mild, labelled style choice.
- **Size (decision 4):** real parsec scale; physical size costs nothing, particle count and grid detail are the dials.
- **Self-gravity off in Act 1 (decision 5):** softer, wispier streamers, cheaper, no collapsing knots stalling the run; lumpy starting density still gives clumps. Optional 50k comparison with it on.
- **Emission-line colour model:** Hα/Hβ/Hγ recombination (Dong & Draine fit, case-B ratios), [O III], [N II], [S II] (PyNeb tables) with tags for ionization and abundances, dust extinction (dust_extinction curves, none above *start* 2 × 10⁴ K), blackbody kept on top. Which gas is ionized is set by tags and an "ionized skin" (exp(−column/N₀)) model, not computed: labelled.
- **Gravity-only streamer particles and the 2,000-unit split rule:** the gas around the Act 2 cloud is drawn by 0.4-2 M particles on GN orbits with no pressure (the "frozen-in" approximation), valid away from the hole and the crash; any particle coming within 2,000 units (outside the crash radius ~1,664) leaves this set (or joins the SPH run).
- **Rest-field noise (labelled cheat):** sub-particle wisps from noise sampled at each gas parcel's start position X₀, band-limited per pixel and faded where streams overlap. Detail finer than the simulation resolves: plausible, not computed. Chosen over flow-aligned noise (slides under time warps) and advected textures (regeneration pulses).
- **Nebula exposure gain (labelled cheat):** the nebula gets its own exposure, because no camera can show a dim nebula and the white-hot stream (~20 stops brighter) at once.
- **LICENSE:** GPL-3.0 added (verbatim gnu.org text) before more open-source code goes in, as agreed 2026-10-26 (the repo holds a Phantom patch).
- **N1 colour model choices (2026-11-23, Go Attack mode; to confirm with Hiten from outputs/checks/nebula_colour_swatches.png):** (a) **n_cap**: forbidden lines' emissivity looked up at min(n_e, 10³ cm⁻³). The simulated cloud is ~10¹³-10¹⁴ cm⁻³, where [O III], [N II], [S II] are physically quenched; at a nebula's density their colour balance (the teal accent, the deep pink) survives. Labelled cheat. (b) **hot fade**: every line × 1/(1 + (T/4 × 10⁴ K)⁸): hot gas stops glowing in lines (Guillochon et al. 2014) so the blackbody takes over and the stream turns white-hot. Labelled model. First tried 5 × 10⁴ K / power 4: [O III] brightens with T, so dense 10⁵ K gas stayed teal (lines 88 % of its light); 4 × 10⁴ / 8 gives 93 % at 5 × 10⁴ K, 7.5 % at 10⁵ K, 0 at 3 × 10⁵ K (N1 test 6). (c) **thin-gas continuum for Act 1 only**: the renderer's continuum uses source S = B with the effective (absorption + scattering) opacity, which overstates thin, scattering-dominated gas by 1/√q (q = κ_ff/κ_es): at nebula density it drowned the lines (the first swatch row was plain blue-white). physics.opacity.thin_emission_fraction gives S = √(q/(1+q)) B (thin: κ_ff B; thick: √ε B). Applying it everywhere would dim the approved close-up's hot gas 60-1,000× (torus q ~ 3 × 10⁻⁴, inner disc ~ 3 × 10⁻⁷), so Act 2 keeps S = B (the approved look) and the Act 1 nebula / backdrop uses the thin-gas form. Seam between them checked in N7. (d) Teal is very strong to the eye: ~20 % O⁺⁺ already turns 10⁴ K gas teal; the accent needs x(O⁺⁺) ~ 2-5 % and shows mainly where the gas is warmer (2-5 × 10⁴ K: collisional [O III] grows with T).

## 2026-11-23: optimization review, part 1 (Hiten: "is there any way to optimize everything to make everything run faster and/or better?")

Measured first (scripts/profile_frame_cpu.py; CPU stages of frames 575 and 2112, with the orbit clip sharing the CPU). (1) **Inner disc edge feeds**: at most one snapshot per 0.25 day enters the 10-day average and each measurement is cached on disk (outputs/cache/edge_feeds/): day 97 went from 430 s to ~40 s per render process (then ~0 from the cache); unchanged where snapshots are ≥ 0.25 day apart (the approved late story; identical disc at frame 2112). (2) **Disc fed only by near-circular gas** (a bug the review found: the first pass's stream made a bogus disc at 24 s). (3) **Wide particles on a coarser grid** (`gasgrid.deposit_log_split`, now used by `snapshot_scene.textures_from_particles`): particles whose support spans ≥ 24 fine angular cells are deposited on a grid coarser by (2, 4, 4) and interpolated back (mass rescaled: the ledger stays exact). 1% of the particles made 84% of the deposition work. Frame 2112: 78 s → 19 s (4.1×); density vs the exact deposit: median 0.03%, 99th percentile 0.7%, max 1.5% (cells > 10⁻³ of the max). Tried 16 cells (4.5×, 99th pct 2.9%, max 6.5%), 32 (2.5×, 0.3% / 0.8%), coarsening 2,2,2 (3.1×, 1.2% / 2.3%). A full-frame GPU comparison old vs new is to be shown to Hiten before the next render.
- **2026-11-23 ~22:50, Hiten (look round 1 at 88 s): "tone back on the realism just a tad", put colour into the torus and disc instead of blue-white heat, and "more colours ... soft and mixed around ... getting thin and pulled around and whipping around", especially for the giant nebula.** Decided (labelled cheats, video first): (1) the hot fade moves up (t_fade 2-4 × 10⁵ K tried in look round 3) so the torus keeps its line colours; (2) regional variety of the tags (`LineLook.variety`, a fixed 3D sine-wave pattern per tag: gas changes colour as it flows through regions, read as hot stars ionizing some regions more; a preview of N4's per-particle tags); (3) **extended palette (N1b)**: He I 587.6 nm (yellow), He II 468.6 nm (blue), [O I] 630.0/636.4 nm (deep red), [Ne III] 386.9/396.8 nm (violet) from PyNeb; dust reddening per emitter (gold/amber/brown; A(λ) from CCM89) and a reflection-nebula component (soft blue scattered starlight); each with its own variety pattern so the colours mix softly. Planned build: tables in data/emission_lines.npz (new keys, old ones unchanged), physics/emission_lines.py functions, march.LineLook knobs, shader, GPU-vs-CPU tests, look sheets.

## 2026-11-24: colour round 7 (Hiten approved, via the Claude app; research docs/nebula-plan/08-colour-fixes.md)

Hiten on rounds 4-5: the colours themselves are "stunning, kind of what I imagined", but too neon, black between the glows, "glowing wrong", cartoonish; and the story should go from colour toward bluish-white as the gas heats (some colour kept for drama). Round 7 compares A (round 5 soft_mix) with B (locked line ratios + AgX), C (B + scattered light, dust albedo, bloom) and D (C + smooth hot fade with a drama floor) at frames 575 and 2112.
- **Rule 7: AgX and bloom run on the CPU only** (render/tone.py). The research assumed a WGSL display step; there is none (gas_frames.compose_colour does tone and gamut in NumPy after the GPU picture), so there is no GPU twin to test (rule 2 covers GPU/Numba copies). Hiten approved 2026-11-24.
- **AgX display (labelled look):** soft gamut compression (ACES RGC curve, threshold 0.8, power 1.2, per-channel limits = the palette's most saturated line, expected-values §13) then AgX (three.js port, MIT, credited in tone.py) with exact sRGB ↔ Rec.2020 matrices (three.js's 4-digit ones tinted greys by 2e-4). Reason: bright colours get a path to white (the neon fix) and faint gas isn't crushed by the filmic toe. Optional Punchy look (power 1.35, saturation 1.4 at punchy 1), default off. [nebula] agx = 0 keeps Phase 9's curve: old shots render exactly as before (tested).
- **Bloom (labelled look):** threshold-free, energy-conserving glow on the exposed linear gas light (down/up-sample chain, 5 levels from height/360 px, renormalised to the input's light), [nebula] bloom = strength, start 0.04.
- **Drama floor = a luminance-preserving tint** (Hiten approved): hot gas keeps a fraction of the line colour as a tint on the blackbody, adding no light (round 3's lines ~ n² blow-out can't return).
- **2026-11-24 morning, Hiten (round 7 + plan for steps 1-5):** approved retiring the N1b extended palette and committing. Colour arc: early = D's haze with a little more colour; middle = gradually bluer as the gas heats; final seconds = almost fully blue-white, tint faded to zero. 88 s: D best (haze looks natural), wants more colours stretching/moving (N4). Camera: re-time the loop by arc length (no stops at turning keys) and close the loop back to the start angle by ~103 s, then pull back and fade. Disc: keep the **real lopsided Doppler-beamed look** (not Interstellar's beaming-off look); crisper disc via a thin-sheet option etc. (stills first). **Video length is free** ("whatever the time needs to be"): the 108 s milestone timings no longer bind; the giant-nebula story sets its own pacing.
- **2026-11-24: N1b extended palette retired** (Hiten approved). Removed: emission_lines.extended_emissivities_si / extended_emission_code / ABUND_NE, LineLook x_o1 / x_ne3 / x_he1 / x_he2 / reflection and _extended_source, the shader's extended block and its LineParams rows (look3, abund2, wave3, refl_av), the 6 extra line-table rows, [nebula] keys, scripts/palette_swatches.py, the two `extended` GPU test cases. Kept: the 15-line layout (round 7 uses it), noise_waves_ext (dust pattern 4), reflection_chroma (scattered light). data/emission_lines.npz keeps its unused log_coll2 / log_rec2. Round 7's A pictures remain as rendered.
- **2026-11-24: steady-speed camera window ([camera_speed])** (Hiten: the loop "comes to a stop" on the diagonal and over the hole). Cause: PCHIP per direction component has zero slope at each component's turning key. With [camera_speed] the dir-key path is a C2 cubic spline (natural ends) re-timed by arc length inside [from, to]: smoothstep ramps from the arrival speed to a constant cruise and into the leaving speed. Loop shot: from 78 to 108 s, ease_in 4, ease_out 5 -> 6.5 deg/s in, 11.5 deg/s cruise (82-103 s, spread 0.03%), 2.2 deg/s at the end; the loop returns to its start angle (elev 32, az 315) at ~104.2 s; [camera_roll] hands up back to world z over 100-103 s (same horizon as the start); fade_out 4 s. Shots without the section are unchanged (PCHIP).
- **2026-11-24: colour arc ([[nebula_keys]] + `blue`)** (Hiten: early = D's haze with a little more colour, gradually bluer, final seconds almost fully blue-white). Any [nebula] setting except the switches (recipe, agx, variety_octaves) may be keyed over video time (PCHIP, no overshoot; constant outside the keys); each key's merged settings pass the same checks. `blue` (0-1, display step): luminance-preserving grade toward a 100,000 K blackbody's colour (labelled look; tone.blue_grade). First proposal (scripts/look_arc.sh): D with variety_scale 100 (smaller patches: at 24 s the lower arm was one big teal block); saturation 1.15 -> 0.85, drama 0.25 -> 0, blue 0 (to 30 s) -> 0.15 (60 s) -> 0.3 (88 s) -> 0.7 (100 s) -> 0.95 (106 s).
- **2026-11-24: background** (Hiten: milestone star amount "a tad more", pinpoint + lensed arcs unchanged; a band that looks like a galaxy, not a yellowish haze). The milestone and current [stars] are identical; the crowded look was the 640-px previews (stars cover 15.3% of the sky vs 1.8% at 1920 px). New [stars] band_style "galaxy" (starfield.galaxy_band; labelled artistic): disc brighter toward the core, a bulge, star clouds, meandering dust lanes with filaments that redden (more blue absorbed), very faint colours (warm bulge, cool outer, rare pink specks; band_colour scales them), total light = the classic band's; band stars: 25% in the bulge, thinned by exp(-tau) in the dust. Proposed n_stars 175,000 (+15%). Classic stays the default.
- **2026-11-25/26: chosen looks.** Sky: [stars] band_style "galaxy", band_palette "cool" (new: faintly warm bulge, blue-white disc, lanes that barely redden; the warm palette read tan), band_colour 1.5, n_stars 175,000 (Hiten: "perfect, don't change anything"). Late colours: arc2 (scatter 0.2 -> 0.03 and bloom 0.04 -> 0.02 after 60 s; preferred over arc3's dimmed line gain). Early colours: saturation 0.4 to 30 s, 0.7 at 60 s, then arc2 (Hiten: "remove a lot more color"; arc4 right column; chosen in Go Attack mode as he went to bed, provisional). All in configs/shots/full_story_loop.toml.
- **2026-11-26: round 8 surface disc ([disc] mode = "surface")** (Hiten approved the "flat-surface" disc 2026-11-24; labelled look). The particle disc copied the torus edge's thickness and the log grid (~3.3% of r per cell near the hole) smeared it to ~2 cells; a finer grid would need ~400 MB of GPU memory. Now an infinitely thin slab in the measured orbital plane: each ray chord crossing it between r_in and the taper adds a blackbody at the Doppler-shifted g T(r) through tau = tau_perp(r) x gas-frame path factor / |cos i| (grazing factor capped at 50) and dims what lies behind by e^-tau (physics.steady_disc.plane_crossing / slab_optical_depth; march.RelativisticBlackbody.disc_source_and_tau; gas_march.wgsl DISC block). Radial table (2048 samples in ln r, shared by CPU and GPU): steady-disc T x temperature scale x (1 + t_stripes), tau shaped like the steady-disc Sigma x taper x (1 + stripes + fine_rings at 0.6-3% of r), scaled to a maximum `tau`. Real lopsided Doppler beaming kept (Hiten). The particle disc stays the default. Rule 2: GPU vs CPU 1e-3 on disc-only scenes (tilted, edge-on, spin 0.9).
- **2026-11-26: accurate sin/cos in the Schwarzschild ray geometry** (AI_LOG 01:40): ray_point and the escape direction now use sin_turns (~1e-7) instead of Metal's fast sin/cos (6e-5); every non-spinning shader changed (more accurate), full suite passed.
- **2026-11-26: N4 colour tags carried with the gas ([nebula] tags = 1, tag_scale)** (Hiten 2026-11-24: colours "stretching and moving around", "mixed around within each other"). Each particle's teal weight w (0-1) = smooth_weight of the O++ noise pattern (patches ~tag_scale code lengths, the shot's octaves, teal_share) at its position in the story's first snapshot, looked up by its Phantom id (ids not found: 1/2), so a parcel keeps its colour as it stretches, shears and mixes. Deposited mass-weighted as a 4th velocity column (gasgrid N_FIELDS 7; bricks generalised), stored in the velocity texture's spare alpha channel (CPU rho_gb 4th component), read by the locked recipe instead of the space pattern (march._locked_source, gas_march.wgsl locked_source; LineParams.lock5.y). The [N II] and dust variety stay space patterns. Labelled look: the tag is assigned, not computed from ionisation.

## 2026-11-26 Loop goes under the disc; round 9 look (Hiten: "Go Attack", fake what helps)
- Hiten: the loop "never goes under it to show the switch ... the accretion disk flipping".
  The old loop's lowest point was elev +10. New loop (full_story_loop.toml): over the top
  (elev 82) -> far side (35) -> through the plane side-on at r 170 (elev -5, ~100 s) ->
  underneath (elev -45) -> back up through the plane (-10) -> start angle (elev 32) at ~110 s
  -> pull back; shot 108 -> 115 s, the gas's clock slowed over 98-115 s (sim data ends day 316);
  late colour keys 100 -> 104, 106 -> 112. Test: lowest elevation < -40 deg.
- Why it looked hazy near the plane: the gas is a thin ring (r 40-100) that flares outward
  (median |z| 10 at r 200, 36 at r 600-1000), so a camera near the plane looks through all of
  it. The plane crossings are kept quick, at r 170-220.
- Hiten: disc ripples. They are our fake fine_rings + stripes; the disc reaching nearly to the
  shadow is real (ISCO 2.32 at spin 0.9). Round 9 tries the solid disc (tau 1.2) without them.

## 2026-11-27 Painted backdrop nebula (Hiten: "lets do the painted one for right now")
- Rule 7 change, agreed with Hiten 2026-11-27: the build spec's backdrop (N3: bake a simulated
  Act 1 nebula from a multi-day Phantom run) is replaced **for now** by a painted one
  (render/backdrop.py): layered, domain-warped value noise (filaments, ridges, separate dust
  lanes, a teal oxygen-rich core, a faint diffuse glow) in the locked recipe's own line colours
  (H-dominated pink, O III-rich teal at 10^4 K, pulled into the sRGB gamut). Labelled cheat: not
  simulated, feels no gravity, at infinity (no parallax). The simulated N3 bake can replace it.
- It is baked once (CPU, Numba; cached in outputs/cache/backdrop) into the sky cube map, so the
  existing GPU sky lookup lenses it exactly as it lenses the galaxy band: no new shader code.
  NumPy reference vs Numba agree to ~1e-16 (tests/render/test_backdrop.py).
- Layers instead of a march in depth: any continuous depth march (radial or along a fixed axis)
  smeared the far-away shapes into streaks (outputs/checks/backdrop_t2/t3 views); a zero-depth
  test showed none (t4), so the "depth" is 3 decorrelated layers with front dust dimming back.
- Settings in [stars]: backdrop = "nebula", backdrop_brightness (vs the band), backdrop_centre
  [az, elev] (default [85, -20]: behind the hole in the opening view), backdrop_size (sigma,
  45 deg), backdrop_teal, backdrop_dust, backdrop_saturation (0.7), backdrop_seed.

## 2026-11-27 Round 10: end upside down; one-piece disc; haze and camera fades
- Hiten: "for the ending, just leave it upside down and zooming out" (the climb back to the
  start angle and the roll back to world up at 110 s looked "wack and rushed"). New ending: the
  camera stays under the disc (elev -45 -> -57) and pulls back 70 -> 1100 while drifting ~2
  deg/s; [camera_roll] free to the end (no hand-over); the steady-speed window ends at 103.5 s
  (a re-timed tail would rush the zoom). The test "loop comes back to the start angle" is
  replaced (Hiten's request reversed it) by "stays under the disc from 103.5 s" and "no roll
  back at the end".
- Hiten: disc, gap, ring -> "make sure that its all one thing, not too close to the hole, but
  not far". The gap was round 9b's taper [22, 32] (so the side-on crossing at r 38 missed the
  disc). The disc goes back to the default taper [35, 50] (meets the ring), and a new look
  cheat fades gas and surface disc near the camera ([nebula] near_fade), so the crossing
  through the disc shows no slab. Inner edge: ISCO vs r_in 10, Hiten picks (r10_strip).
- Hiten: "a tad bit less hazy". The haze is the thin gas (rho 1e-10 to 1e-7, r > 100) that
  flares round the ring: faint per step, but a camera near the plane looks through much of it.
  Look cheat [nebula] haze_cut: gas thinner than it fades out (gone below a tenth). Both cheats
  scale the step's path (glow and absorption alike): march.look_fade, GPU copy in
  gas_march.wgsl, tests/render/test_look_fade.py. Keyable, 0 = off.
- Outcome (Hiten, r10 / r10b stills, 15:20): the disc joins the ring (taper [35, 50], near_fade
  25) with its **inner edge at r 10** (he picked it on all three frames: the dark gap round the
  shadow reads well and the hole is less milky). **No haze cut**: haze_cut 1e-9..3e-6 tried;
  1e-6 and up clear the veil but take the pink/teal glow with it, and he preferred the r_in 10
  look as is. haze_cut stays as an option (off).
- Backdrop (bd3 -> bd4): brightness 5; then "bigger" and "match the gas cloud ... colour and glow
  from when it is coming out of it": the cloud grows (size 42, centre az 20 elev -5, aspect
  0.55) and gets a **knot**, a whiter glow just behind the blob's start (backdrop_knot 2, width
  2.5 deg, knot_white 0.6; emission only), where the wake now starts (az 45, elev -14.5): the
  white blob looks like it bursts out of a bright patch of the pink cloud. Painted, labelled
  cheat as before.

- **2026-11-27: clarity grade for show-off stills** (Hiten, frame 2376 in 4K for posting: "keep how it looks ... bring the clarity up ... crystal clear", not the haze cuts that lose colour). A labelled look cheat on the finished 8-bit still: dark-channel-prior dehaze (He, Sun & Tang 2009) removes a grey veil equally from R, G, B (hue kept, saturation up), then luminance-only local contrast. render/clarity.py, scripts/still_clarity.py. Stills only; the video is not graded with it unless Hiten asks.
- 2026-11-27 ~20:00: **loop5 approved** (Hiten: the flip under the disc and the start of the zoom-out look right; rest of the zoom-out not needed). Stopped at 107.2 s; outputs/checks/clip_full_story_loop5.mp4 (76-107 s). Ending path + round-10 disc are final.
- **2026-11-27 night: the opening (0-12 s), Hiten's notes + Go Attack picks.** Colours: tip1 "tip_pink" (Hiten's pick: saturation 0.8, teal_share 0.05, o3_teal 1.0 to 30 s; back to 0.2 / 2.0 by 60 s). The blob must come off the cloud's EDGE, not sit mid-arm: the backdrop wake now ends at the blob's start (backdrop_trail [[38, -13], [54, -16.6]]). Glow: knot 0.4, knot_white 0.3 (edge1); the blob's halo is the soft-glow looks, so bloom 0.01 / scatter 0.05 at 0 s, back to 0.04 / 0.2 by 12 s (edge2 middle; a lower gas gain was undone by auto exposure). Background: backdrop_clarity 1.0 (new setting, backdrop.clear_look: per-texel grey removal + luminance power, no cube seams; bdc_strip right column; matches Hiten's 4K mix of frame 2376). The video itself is NOT clarity-graded (Hiten: the ungraded look "looks the least fake").
- **2026-11-27 23:40, Hiten:** (3) yes to the ~$1 Phantom GR (Kerr) speed benchmark; (4) yes to planning ONE new production run carrying both the turbulent cloud and the tilted spin (cost estimate first). (2) lumpiness "whichever looks best": medium (sigma ln rho 1.2, lumps ~16 units; lumpy_cloud_density_options.png middle) if hand-placed lumps are used at all (N4 step 3; the plan starts with turbulent velocities only, as Bonnell & Rice 2008 / Mapelli & Trani 2016).

## 2026-11-29 Hiten's answers to the night report
- Spin: **option A** (GN + Lense-Thirring + quadrupole, physics/spin.py) for the new production run
  (estimate ~$20-25, ~2.5 days; run starts only after its final cost check with Hiten).
- Turbulence: **Mach 2** for the production cloud (turbulent_cloud_trials_zoom.png bottom row).
- Opening clip problem: the blob looks 3D but the painted backdrop does not; when the camera turns,
  the blob visibly does not come from the arm (sky-cube backdrop has no parallax). Fix to agree.
- Slow down the camera moves near the hole ("we barely see it because the camera goes fast"):
  keep the moves, show things off longer.
- Backdrop fix: **real 3D cloud** (Hiten 2026-11-29): the nebula arm as a 3D gas volume around the blob's start, marched like the gas (parallax correct); painted sky-cube backdrop kept only far away.
- Spin tilt: **30 deg** (Hiten 2026-11-29; recommended option). Before the production run: cheap 10k trials (Mach 2, tilt 30 vs no spin) to check the crash is not delayed. Renderer must match: its Kerr rays have the spin on +z; with the gas orbit kept in x-y (camera paths unchanged) the renderer needs the spin axis tilted (frame rotation) - to build and test.
- 3D nebula approach (Go Attack choice, 2026-11-29): static procedural nebula particles drawn by the gas renderer (same emission-line colours as the blob, true 3D parallax and lensing, no new shader code); labelled cheat: it does not feel gravity or move. Plan: docs/research/nebula3d_plan.md.
- Glow-only 3D nebula material (2026-11-29, Go Attack): a real-density nebula is invisible next to the cloud and a visible one is optically thick (white-hot); labelled cheat: arm particles keep 1e-3 of their optical depth and their line glow is scaled by [nebula] neb_gain (march.LineLook.neb_gain, gas_march.wgsl).
- Pace: 1.5x slower near the hole approved (Hiten 2026-11-29, after path_full_story_slow.mp4): configs/shots/full_story_slow.toml is the new timing.
- Tilt check (2026-11-29, 10k Mach 2, ~/runs_ph/N4_tilt_trials_10k, outputs/checks/spin_tilt30_vs_none_crash_10k.png): no spin vs tilt 30 heat at the same moment (first pericentre spike day 95.0 in both) and their heating curves track each other to day 110: the tilt does not delay the crash; production run uses tilt 30.
- 2026-11-30 00:25 Hiten on the 3D arm stills (arm3d6): 'why is it coming in diagonally, what's the random giant spread of gas, it's not even coming from the nebula ... its own gas cloud, not something we want; it needs to match the colour and genuinely come from the nebula'. **3D nebula work paused tonight** (no overnight decisions or cloud runs on it). Code stays in, off by default ([nebula3d] absent = off).

## 2026-11-30: spin torque ledger test criterion replaced (Hiten approved)
The ring test's L-ledger check (drift <= 2x the no-spin drift + 1e-7, set before the run) failed at 1.18e-6. Evidence that this is time-step error, not a bug: the same ring at half the step (orbfac 0.005, ~/runs_ph/spin_ring_check4_halfdt) gives 5.96e-7, ratio 1.98 (first order), and with the torque left out the drift is 0.309. So the tally accounts for the spin torque to 4e-6 of its effect. New criterion (Hiten 2026-11-30): dt / (dt/2) residual ratio in [1.6, 2.4], and the residual < 1e-5 of the spin's L change. The forces themselves are unaffected (node rate 1.0025, E ledger 5e-9 / 2.4e-9 at dt/2). Data: tests/data/phantom_spin_ring_halfdt.npz.

## 2026-11-30: 3D backdrop nebula (the painted nebula made real 3D)
Hiten (after the arm2 clip): "the gas isn't even coming from the nebula ... It needs to come from the nebula itself, the one that seems to be painted into the background", and approved restarting the approach ("make sure things are done right"). The 3D arm tries (nebula3d.py, arm2 branch) added a second nebula beside the painting; dropped (code stays, off). New: render/nebula_volume.py + gas_march.wgsl `#if NEB`, shot table [nebula_volume] (off by default; trial shot configs/shots/full_story_vol.toml).
- The painting was designed from the opening camera at t = 0 (the blob sits on the painted knot to 0.1 deg there). The same recipe fills a real slab of space seen from that eye: slab from 300 in front of the blob to 4,000 behind (soft 600 edges), noise in 3D, the painted wake a tube at the blob's depth, the knot a glowing pocket round the blob's start (it stays when the blob leaves). Its light is integrated along every ray with the gas (front to back, lensed), finished per pixel as the painting was (99.5th percentile of the eye's view, clear_look, the painted backdrop's sky level); its absorption dims gas and stars behind. The painted copy leaves the sky; the galaxy band stays.
- Crispness: plain 3D noise averaged along the line of sight came out half as crisp as the painting (Laplacian measure 0.018 vs 0.036): fine octaves average over ~85 independent samples in depth. Fixed by octave persistence 0.71 for the detail (base, ridge) and a 1.5x depth stretch (0.040 exact field); "threads" (two crossing ridge sheets) tried, no gain, removed. Clarity 1.3 for its light (painting 1.0).
- Storage: eye-centred (X, Y, rho) voxels 24 units across x 60 deep (792 x 464 x 120, 353 MB float16; a plain box would need ~3x the memory); crispness 0.031 (exact 0.0375); light within 0.5% of the exact field. Finer voxels for the final 4K on the L4 are one setting.
- Labelled cheats: painted, not simulated (static, no gravity); from the eye it is the painting's style and place, elsewhere a 3D slab of the same recipe; clarity is graded per pixel after gas in front has dimmed it; flat path lengths in the nebula (r > 3,000: proper length within 3e-4); beyond the gas grid (r 8,000) the nebula is marched straight along each escaped ray's last chord (bending there < 2 / 8,000 rad).
- Checked: no nebula at or within 150 of any camera position of the whole shot; nebula material stays > 3,100 from the hole.

## 2026-11-30: nebula drag and the cloud's nebula colour (Hiten: "the ball of gas actually BE A PART of the nebula ... ripping and stretching off of the nebula itself"; "a gooey stretch works better than a snap"; "the ball has to be the same color ... until it starts getting very stretched and heated"; video first, faking OK if it looks right)
- render/nebula_drag.py (labelled cheat): the static 3D nebula is moved at render time by a flow that follows the cloud's real path (centre of mass per snapshot): v = curl curl(phi U), phi = sigma^2/2 exp(-r^2/2 sigma^2), i.e. v = U at the cloud, falling off over sigma = 300, divergence-free (the pulled material keeps its volume: it stretches long and thin like taffy, with a slight swirl at the sides). Each frame: the backward map X0(p, t) (RK4, fixed schedule) on a node grid every 0.1 sigma over the path's box +- 5 sigma; the nebula is sampled at X0 and faded with the distance moved (1,500 -> 4,000): the tail and the glow riding with the cloud thin away as it nears the hole, so nothing snaps. The flow stops at day 92. Prototype: a release in time (days 60-85) made the tail's end visibly let go (a snap); the distance fade does not.
- Checks: divergence < 2e-7 |U|/sigma; det dX0/dp = 1 within 6e-6; forward from X0 returns to p within 1e-5 sigma; Numba = NumPy exactly; map node spacing 0.1 sigma keeps the gridded map within one nebula voxel of the exact one (max 12, median < 1 unit; 0.2 sigma gave max 72); GPU = CPU with the drag on (8e-6), and the drag changes the test picture by > 5%.
- Inside the drag map's box the nebula march takes NEB_STEP / 4 voxel steps and no macro skips (the stretched tail is thinner than the voxels across it).
- neb_tint (display step, keyable): the gas graded toward the 3D nebula's own finished colour within the knot's width of the cloud's start, at each pixel's luminance (tone.blue_grade, the existing tested grade). Trial keys: 0.75 at 0 s (Hiten: "keep the colors still to some extent"), 0.4 at 12 s, 0 at 16 s (heated near the hole).

## 2026-12-01: the nebula arm (Hiten 2026-11-30: "have the ball come from the end of the nebula ... a nebula arm stretching further out, and the ball comes from the tip of that"; Go Attack overnight)
- nebula_volume VolumeConfig arm (off by default): a curved tube of the nebula's own material (same noise, colours, dust) from a root inside the body (az 22, elev -9 from the eye, 600 behind the blob) to the blob, radius 900 -> 150 (^0.7), quadratic-Bezier axis (48 segments) bent by (0, -500, 300), fading in over its first quarter; its light per length = material / (1.6 R) x arm_gain so seen across it it is as bright as the body seen through the slab; a ragged edge (EDGE_AMP 0.8, noise features ~1,300) and a wobbling axis (arm_wobble 0.5 x R, features ~900); a faint own fill (ARM_FILL 0.015 x lumps) so the thresholded filaments do not break it into chunks. The body is cut away within arm_carve 14 deg of the blob (eye's view) so the ball sits at the arm's tip in open space; the painted wake is off with the arm (it was the painting's stand-in for one); knot_gain 0 (the round knot glow read as "a premade ball").
- Prototype rounds (outputs from scratchpad/arm_views.py, real frames from vol_options.py): short arm (root 1,000 behind) foreshortened into a stalk -> root swung across the sky (az 22); knot glow ball -> off; wobble at the noise's base frequency invisible -> 3x finer; filament gaps cut the arm into chunks -> own fill 0.08 (too bright, a smooth glowing tube) -> 0.015.
- Checks: Numba = NumPy (arm with wobble 6e-14), light all along the axis, the body behind the blob cut away exactly, arm = 0 leaves the field bit-identical.

## 2026-12-01: Nebula v2 (star-lit nebula; Hiten: pink + teal, big, beside the blob, not near the hole, arm a knob at t = 0)
- Research: docs/research/nebula_v2_plan.md (two passes; HII ionization stratification from IFU maps, pillars by shadowing, dust scattering (Draine), curl-noise / advected detail, light volumes).
- physics/photoionization.py: case-B alpha_B (OF06 Table 2.1, within 1.7%), Stromgren balance as a recombination column, softened ionized fraction, ionization parameter, [O III]/H beta and [N II]/H alpha trends (labelled approximations of the observed/modelled trends, not a fit to one table), CCM89 A/A_V (equals the tabulated curve), reflection spectrum.
- Rejected on the way (Hiten): a star-blown shell round the hole ("if it's near or around it then it doesn't make sense why isn't the rest of it falling in"); a tapered spike arm ("at 0 seconds it shouldn't look like there is something elongating"). Kept: a lobed cloud complex beside and beyond the blob (main lobe at az 22, elev -10 from the opening camera, ~11,900 deep), its own cluster in a hollow facing the camera, an ambient light bath (the galaxy's UV) lighting every outer skin (low ionization: red rims), the arm a knobbly chain of lumps of less clumpy material on a floor (the ball in the last lump), pink + teal colours (direction B, more colours), saturation 0.85, clarity 0.4 (clear_look at 1.3 drew dark seams where colours mix).
- Production: render/nebula_hii.py baked into the nebula_volume Volume (generic bake_field), [nebula_volume] model = "hii" + [nebula_hii]; trial shot configs/shots/full_story_v2.toml. Labelled cheats: not simulated, static; the line-ratio trends are approximations; the ambient bath's column is the smallest of six axis columns; the light grid is coarse (~190 units).

## 2026-12-04: Nebula layers (Hiten rejected Nebula v2's look: "cartoonish ... looks like a water painting"; "I like the super old pink one ... just model like the old one exactly but just make it 3D"; "have it look like a part of the nebula is out ... have the stretch be nice and natural")
- The approved painted backdrop (backdrop.py, full_story_slow's [stars] settings) is composited from N_STEPS = 3 see-through layers per sky direction. Each layer becomes a thin curved sheet (a spherical shell round the opening camera at t = 0, the "eye"): its light over [rho_k - w, rho_k], its dust just behind over [rho_k, rho_k + w] (sin^4 bumps of unit area; first tried raised-cosine, replaced so folded sheets sum exactly), sheets >= 2H apart; the sheet holding the cloud's start set by ball_sheet; optional folds (wave) and varying thickness (thick) keep the eye's view exact. From the eye the march reproduces the painting exactly (tested); elsewhere the sheets give real parallax. render/nebula_layers.py; shader gas_march.wgsl `#if NEBL`; [nebula_volume] model = "layers".
- Storage separable: 3 angular maps (float16, ~0.09 deg texels) + analytic bumps; a voxel volume at that resolution would need ~600 MB.
- Labelled cheat (as the painted backdrop): painted, static, not simulated; the drag (nebula_drag.py) pulls the material round the ball out over time.
- Thin sheets (w 700, spacing 1500) chosen over thick (w 2000): thick ones smear into streaks seen from aside (outputs/checks/layers_views_1.png).
- Nebula v2 (nebula_hii.py) stays in the repo, unused.
