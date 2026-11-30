# Help wanted: making the gas cloud genuinely come out of the nebula

Attached:
- `1_opening_clip_painted_backdrop.png`: the current opening clip at t = 0, 4, 8, 12, 16, 19 s.
- `2_3d_arm_attempt_latest.png`: last night's attempt at a real 3D nebula arm (paused).

## The project in brief

A short film of a gas cloud being torn apart by a spinning black hole. It is made from a real gas
simulation (SPH, 100,000 particles, Phantom code). Video quality comes first: cheats are fine if
they look right and are labelled.

- **Units:** the black hole sits at the origin, and 1 unit is about 1.5 km for a 1-solar-mass hole.
  The cloud starts as a ball of radius 60 at (5,000, 0, 0), moving in +y. It falls in and swings
  around the hole at about day 95, makes a hairpin-shaped stream (frames at 12–16 s), then forms a
  disc.
- **Renderer:** our own GPU ray marcher (WGSL via wgpu). Each frame, the particles are spread onto
  3D grids: a log-spherical grid around the hole, a detail box, and bricks. Rays are bent by the
  hole's gravity and marched through the gas. Colour comes from temperature (blackbody) plus
  emission lines (pink hydrogen, teal oxygen), with a per-particle "colour tag".
- **The nebula today** is a **painted backdrop**: a procedural 3D noise nebula baked onto the sky
  cube, i.e. infinitely far away.
- **Constraints:**
  - It renders on a 2020 MacBook Air (integrated GPU, 8 GB) or a cloud L4 GPU.
  - Static extra particles are cheap: their grid deposit is cached once.
  - Simulating the whole nebula is too expensive.

## What is going wrong (owner's critique and my diagnosis)

1. **The cloud does not come out of the nebula.** The backdrop is painted at infinity, so it has
   no parallax. When the camera moves, the cloud (real 3D gas at r ~ 5,000) visibly slides across
   the painting. It reads as a ball in front of a picture.
2. **Colour mismatch.** The nebula is pink, but the cloud is white or blue-white (t = 4 s and 8 s).
   The cloud is dense and optically thick, so its blackbody continuum swamps the line colours. At
   4 s it also has a large white glow halo. The two look like different materials.
3. **The 3D arm attempt** (picture 2: top row at t = 0, bottom row at t = 6 s, each across four
   brightness settings). I placed static procedural particles in a tube with noise filaments, its
   tip wrapped around the cloud's start, drawn as "glow-only" emission material (see-through, line
   colour only). Problems:
   - **It comes in diagonally.** I chose the arm's direction arbitrarily, (1, 0.35, −0.15) pointing
     away from the hole. It has no relation to the cloud's motion or to the painted nebula.
   - **A giant random spread of gas.** The arm widens to radius 650 at its root, which reads as a
     separate big cloud.
   - **It is its own cloud, not the nebula.** The painted backdrop is still drawn too, so there are
     two nebulae that don't line up.
   - **It still doesn't match colour.** The arm is pink and glow-only; the simulated cloud is white
     and opaque. At t = 0 the arm sits on top of the cloud like a white bar.
4. Smaller issues: the early glow (~12 s) is too strong, and the image dims around 17 s.

## What I think the root causes are

- **Two different "materials":** a thin glowing emission nebula, and a thick hot blob rendered
  physically. Placing them next to each other can never look like one substance.
- **Geometry not taken from the simulation:** the arm's shape and direction were made up instead
  of following where the cloud actually is and where it goes.
- **No physical connection:** nothing joins the blob to the nebula, so the "tearing off" never
  happens on screen.

## How I would implement it (my proposal; please critique)

1. **One nebula, in 3D.** Replace the painted backdrop near the action with the 3D particle nebula,
   so there is only one nebula. Keep the painting only far away, where parallax doesn't show, and
   blend the two so their noise and colours match.
2. **Shape from the simulation.**
   - Orient the arm along the cloud's *incoming* direction (behind it, opposite its starting
     velocity −y, curving gently), so the blob looks like the leading end of a stream leaving the
     arm.
   - Near the tip, make the tube about as wide as the blob, widening slowly.
   - Keep the arm's root off screen or blended into the far nebula: no big separate cloud.
3. **Same material at the start.** Render the cloud with the nebula's emission-line look while it
   is cool, by capping its continuum or fading the blackbody in with temperature. It then shifts to
   the physical hot white/blue only as it heats near the hole. The story's colour arc: pink nebula,
   then a heating stream, then a white-hot disc.
4. **A real bridge.** Add low-mass "tail" particles to the simulation's starting conditions: a
   filament trailing behind the cloud and overlapping the arm's tip. Gravity then stretches them
   out of the arm with the blob, so the detachment is physically real on screen. This is cheap
   (a few % more particles), but it changes the simulation inputs. The production run is starting
   now without it.
5. **Check it with camera swings:** full-frame stills at t = 0, 6 and 12 s from 2–3 angles, to
   confirm the blob sits inside the nebula with consistent parallax and colour.

## Questions

- Which combination of 1–5 would make "a chunk torn off a huge nebula" most convincing? How do VFX
  teams usually make a hero object emerge from a volumetric nebula?
- How do you best match colour between a dense, optically thick emitter and a thin emission
  nebula without making the blob look flat?
- Is the "tail particles in the simulation" idea worth re-running for, or is a render-time cheat
  (static bridge particles that fade as the blob leaves) enough?
- What shape and scale should the arm have so it reads as part of a giant nebula and not a
  separate cloud, given the camera starts about 7,000 units away and swings around?
