# Nebula arm and opening: diagnosis and fixes (2026-11-30)

Written for BRIEF.md (same folder) after reading the code at 1d26f07. Branch
`nebula-arm-fixes`. Every number here comes from the repo's own formulas
(`scripts/arm_density_window.py`) or from renders made with `scripts/opening_stills.py` on a
stand-in run (`scripts/synthetic_opening_run.py`: the story's start cloud moved ballistically,
because the real Phantom runs are not on the cloud machine).

## What was actually wrong

| # | Symptom (BRIEF.md) | Root cause, measured | Fix on this branch |
|---|---|---|---|
| 1 | The arm is a white/grey wall, the same at every gain (g 0.0003-0.003) | The arm was given **0.3x the cloud's density**. The cloud is 0.1 M_sun in radius 60 (n_H ~ 3.6e14 cm^-3, optical depth ~4e4: a star-like surface). At 0.3x that, the arm is 235 cloud masses and its lines are capped at n_sat, so per unit length it glows as hard as the cloud's own gas. Seen through ~1,000 units, the glow-only material comes out **1e5x brighter than the cloud** before neb_gain (so 30-750x after it). It is also not see-through: even keeping 1e-3 of its optical depth, tau across it is **7-23**. Auto exposure (99.9th percentile of the gas) then sets the exposure on the arm, which cancels any gain change, and AgX's path to white makes it white. | Plain material (no glow-only cheat) at **6e-4 of the cloud's density**: optically thin (tau ~1 across the tip, less further out) and about as bright as the cloud, see the table below. |
| 2 | "Giant random spread", reads as its own cloud | Brightness grows toward the root: the line glow goes as density^2 x the width, the density was uniform, and the tube widens 7x. Root chords came out 3x brighter than the tip, and the root ended in a visible lump. | `taper` (density x (r_tip / R)^0.5: the glow across the arm stays even) and `end_fade` (the last 45% fades to nothing, so there is no visible end). Longer arm (3,500) pointing at the painted body, so it runs out into it. |
| 3 | The arm still doesn't match the cloud's colour | Two things. The arm's light was all from the separate glow-only material; and, once the arm is thin, the [nebula] scattered-light knob (`scatter`, set relative to n_ref = n_sat = 3e13) makes thin gas glow **20-90x more in bluish scattered light than in its lines** (scattered light ~ n, lines ~ n^2). The first fixed render showed exactly that: a blue-grey sleeve. | Same material as the cloud. `n_ref` keyed to 2e11 cm^-3 while the arm is on screen (0-10 s), back to n_sat by 17 s, so the stream's approved look after the pass is unchanged. The arm is now pink. |
| 4 | The blob sits on the arm, doesn't come out of it | Nothing connected them, and nothing moved out of the arm. Also a real bug: the arm's detail box **replaced** the bricks inside it, so the cloud's particles inside the box were drawn at 14-unit cells instead of 1-unit bricks (the cloud is ~8 cells across there), with a seam as it left the box. | Additive box (`CartesianBox.add`, WGSL twin): the arm's fields add on top, so the cloud keeps its fine bricks. Tear-off strands (`render/tear.py`): gravity-only gas from the blob's back into the arm's tip, anchored in the arm, stretching and thinning as the blob falls away. This is the on-screen tear. |
| 5 | Two nebulae that don't line up | The painted wake and knot are near-field features baked at infinity: they duplicate the 3D arm and slide against it when the camera moves. | Painted wake and knot off when the 3D arm is on. The painted body stays (it is meant to be far away), and the arm points at it (az 19, elev -8 from the blob). |
| 6 | Early glow (~12 s) too strong | `[[nebula_keys]]` ramp bloom 0.01 -> 0.04 and scatter 0.05 -> 0.2 between 0 and 12 s: both peak at 12 s. Bloom also spreads an over-exposed core into the round halo at 4 s. | Ramp ends at 17 s instead. |
| 7 | Image dims ~17 s | Auto exposure at 90%: HANDOFF records the gas brightening ~80x in 1.5 s as the stream head whips round, and the exposure follows it. Not a bug. | Not changed. Lower `[auto_exposure] strength`, or add a manual `[[exposure]]` key there, if Hiten wants it brighter. |
| 8 | The cloud is white at 4-8 s | Physical in the current model: at 6,000-10,000 K and tau ~4e4 it is a blackbody surface, white; lines/continuum is only ~2. | Not changed here. Options: more `drama` early (tints the continuum toward the line colour at the same brightness), or a lower opening exposure. Both are look choices for Hiten. |

### The arm's density window (`scripts/arm_density_window.py`, path 300 units)

| Arm density / cloud mean | Lines / cloud brightness | Continuum / cloud | Optical depth |
|---|---|---|---|
| 0.3 (2026-11-29 arm) | 5.5 (opaque surface) | 0.28 | 14,000 |
| 3e-3 | 8.6 | 0.19 | 11 |
| 1e-3 | 4.4 | 0.16 | 2.2 |
| **6e-4 (arm2)** | **2.5** | 0.12 | **1.0** |
| 2e-4 | 0.40 | 0.03 | 0.20 |
| 1e-4 | 0.11 | 0.01 | 0.07 |

DECISIONS 2026-11-29 said "a real-density nebula is invisible next to the cloud and a visible one
is optically thick". That turns out to be false: line glow goes as n^2 and the optical depth as
~n^1.5, so there is a window (~2e-4 to 1e-3 of the cloud's density) where the arm is both
see-through and about as bright as the cloud. No glow-only cheat is needed. In the stand-in
render the cloud's limb is ~25x brighter than this slab estimate (its thin edge), so 6e-4 was
picked over 2e-4: at 2e-4 the arm sat ~5 stops below the auto-exposed cloud and vanished.

## What to look at

- `3_now_vs_arm2_standin.png` (this folder): left today's full_story_slow, right the arm2 trial
  shot, at 0 / 6 / 12 s, then the same three with the camera swung 25 degrees (parallax check).
  Without the 3D arm the swung camera loses the painted nebula and the cloud floats alone; with
  it the pink arm stays behind the blob and runs out of frame. Still weak: the arm is a muted
  mauve next to the vivid painted pink, and the tear-off strands are too faint to read as
  strands at 480 px; both need the real run and a short clip to judge.

These are stand-in renders (ballistic cloud, 480 px, cloud machine). The real check is on the
Mac with the real runs (about 1-2 minutes per frame there):

    uv run python scripts/opening_stills.py configs/shots/full_story_arm2.toml 0,6,12 640 arm2 \
        "arm2:" --swing=25

and the same for `configs/shots/full_story_slow.toml` as "now" for the side-by-side.

## Knobs (all in full_story_arm2.toml)

- Arm brightness: `[nebula3d] density` (6e-4; x2 = ~4x brighter, ~2.5x more opaque).
- Arm shape: `length`, `r_tip`, `r_root`, `taper`, `end_fade`, `direction`.
- Tear: `[tear] neck` (how dense the strands are by the blob), `reach`, `f_anchor`, `fade`
  (days over which the strands fade), `n_strands`.
- Colour: `n_ref` keys (lower = less bluish scattered light in thin gas).

## Labelled cheats added (DECISIONS 2026-11-30)

- The arm is static gas, held in place (in reality anything at rest at r ~5,000-8,000 falls in on
  the same ~100-day timescale as the blob).
- Tear-off strands: gravity only, anchored to the arm at their far end, faded out by day 85.
- n_ref keyed per time for the scattered-light and dust look.
