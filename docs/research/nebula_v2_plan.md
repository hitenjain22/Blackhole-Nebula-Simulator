# Nebula v2: big, colourful, detailed, with a natural arm (plan, 2026-12-01)

Hiten (2026-12-01, after option C): "bigger nebula, more colors, more actual stuff"; "big and
impressive ... it would also look cool when the black hole warps it"; colours "not just in small
blocks ... mixed in and look good within each other"; the arm: "at the beginning it should just
be a normal looking nebula with an arm sticking out ... a tad longer and not moving. Once the
video starts we can see the end of it start to stretch from it, and that's our ball of gas";
"it should be the very end point so that it makes sense for only that part to fall inwards".

## 1. What real nebulae look like, and why (the physics we imitate)

- **Emission nebulae are HII regions**: young hot stars ionize the surrounding gas; as electrons
  recombine, hydrogen glows red-pink (H-alpha). Reflection nebulae are dust lit by stars, blue
  because dust scatters blue light best; both are often seen together (red glow, blue haze near
  the bright stars; e.g. NGC 6559) [reflection nebula, Wikipedia; NASA APOD NGC 6559].
- **Colours come in layers set by the ionizing light, not in patches**: highly ionized oxygen
  (O III, teal) sits nearest the hot stars; hydrogen (H-alpha, pink/red) everywhere ionized;
  sulfur and nitrogen (S II, N II, deep red) at the edges where the ionization front meets the
  cold cloud. Where gases overlap, colours blend into gold, brown, green and blue tones that vary
  smoothly with the mix [Hubble palette notes, NASA/Sky at Night].
- **Pillars and bright rims**: the expanding ionization front eats into a clumpy cloud; dense
  clumps shadow the gas behind them, leaving pillars pointing at the stars, with the mass in a
  head whose star-facing side is a thin bright rim, and a thinner stalk back to the parent cloud
  (M16 "Pillars of Creation", Horsehead) [arXiv 1009.0011; 2512.11207; 1711.05275].
- **Dust**: dark lanes and silhouettes where cold dusty gas sits in front of the glow; dust
  filaments can be nearly opaque.
- **Multi-scale turbulence**: cloud structure follows turbulent spectra (Kolmogorov-like
  velocities; density power-law; cloud edges fractal, dimension ~1.4); supersonic turbulence
  makes sheets and filaments [arXiv astro-ph/9903382, 2204.13760, 2007.08206].

## 2. How good-looking 3D nebulae are made (the craft)

- Common base: ray-marched fractal noise (fBm) density, domain warping for folds (subtle, or it
  turns to mush), ridged noise for filaments [pegwars 2018; 3DWorld 2015].
- Production artist (Adam Swaab, 80.lv 2025): pure render-time noise "felt very much like
  procedural noise" and was hard to direct; what worked was **art-directed large shapes**
  (density seeded with designed base shapes), moved by shaping **velocity fields** (advection)
  and a fake attraction field for large structure, then an **up-res** pass for fine detail;
  smoke-like (dark/dusty) and emissive volumes as separate layers; "layers of light and dark".
- **Curl noise** (Bridson et al. 2007): divergence-free velocity from noise; advecting a field
  along it gives swirling, wispy, smoke-like detail without blobs (Brochu & Bridson 2009). Our
  drag flow (render/nebula_drag.py) is already of this family.
- STScI's Orion fly-through (Hubble 3D): a sculpted depth model of the cavity, with separate
  layers (stars, bow shocks, a thin "veil" of gas in front) composited [NASA/STScI].

Lesson for us: today's nebula is the painting's noise recipe in a slab: it reads as soft pink
clouds ("noise"). v2 must get its look from designed structure (an HII cavity with stars, a
shell, pillars with rims, dust lanes) whose colours follow the ionization layering, plus
advected wisps for detail.

## 3. Second research pass (2026-12-01): what changed, and why

Hiten asked for a second, deeper pass. New findings that change the plan:

- **Light the nebula with real stars and let shadows make the structure.** Observations of HII
  regions (MUSE/IFU maps: N44 in the LMC, M33, Galactic regions, Leo A) agree: O III is compact
  round the ionizing stars, H-alpha fills the ionized zone, and S II / N II / O I rise outward
  and peak at the ionization front; [S II]/H-alpha marks the front [arXiv 2204.01293, 2310.01703,
  2503.07954, 2509.15305, 2512.23863]. Pillars form where dense clumps shadow the gas behind
  them from the stars [arXiv 1009.0011]. So instead of painting colours and pillars by hand, the
  bake computes how much starlight reaches each voxel (a precomputed light/shadow volume, the
  standard real-time method for shadowed clouds [Chalmers HPG 2010 volumetric shadows;
  HPG 2023 shared shadow grids]), and the colours and shapes follow:
  - ionized where enough ionizing light arrives (a Stromgren-type front: the recombinations
    along the path, ~ integral n^2 ds, use up the star's photons), neutral and dark behind dense
    clumps -> pillars pointing at the stars, with dark dusty insides, for free;
  - line emission ~ n^2 in the ionized gas (recombination); O III weighted to high ionizing flux
    per density (near the stars), S II / N II to the front (partly ionized), H-alpha everywhere
    ionized -> smooth, physically layered colour blends (gold/magenta/teal where they mix), never
    blocks; bright rims appear by themselves where a dense surface faces the stars.
- **Dust**: absorbs everywhere; scatters starlight blue near the stars (reflection haze).
  Interstellar dust: albedo ~0.5, forward scattering g > 0.5 at optical wavelengths, Henyey-
  Greenstein accurate within 10% for 0.47-0.94 um [Draine 2003, arXiv astro-ph/0304060; review
  arXiv 2009.00018]. Baked as single scattering from the light volume (phase approximated by its
  mean, a labelled simplification).
- **Wisps by advection, not more noise.** Detail that "looks like smoke, not noise" comes from
  moving the density along a divergence-free (curl-noise) flow [Bridson et al. 2007; Brochu &
  Bridson 2009], the production artist's advect-then-up-res route [80.lv 2025]; Neyret's
  Advected Textures and Kim et al.'s Wavelet Turbulence (2008) add detail where the coarse flow
  stretches [Neyret 2003; Kim et al. 2008]. We already have the tool: nebula_drag's backward map
  through a divergence-free flow. At bake time the density is sampled through a curl-noise flow
  run backward for a while: filaments, folds and streaks with no blobs or mush.
- **The arm is a pillar.** Real pillars are a dense head with a bright rim facing the stars on a
  thinner stalk; heads often hold a dense core. Our arm = a pillar whose head is the ball: put a
  star group roughly toward the hole's side so the pillar points that way; the black hole then
  tears off the pillar's head. Natural, physical, and it explains why only the end comes away.
- **Multi-resolution**: Magnor et al. compute scattering on a coarse volume first and refine
  [Wenger et al. 2012 overview, arXiv 1204.6132]; we do the same for the light volume, and store
  the nebula as two levels (coarse whole nebula, fine round the action) in one GPU texture.

## 4. The design (revised)

1. **Density** (physics-free shapes, art-directed): a big molecular cloud complex (several
   lumpy lobes, 20,000-40,000 across) with a turbulent multi-scale density (power-law spectrum),
   advected through a curl-noise flow for wisps; a cavity blown round 1-3 star groups.
2. **Light** (physics/ functions with references, rule 1): per star group, the ionizing photon
   budget consumed along each path (Stromgren column, Osterbrock & Ferland 2006) on a coarse
   light grid (~128^3, bake time, cached) -> ionized fraction and ionizing flux per voxel; dust
   transmittance of the visible starlight on the same grid.
3. **Emission** per voxel from (n, ionized fraction, flux / n): H-alpha + H-beta, O III, N II,
   S II with physics.emission_lines' colours, plus scattered blue starlight; per-line look gains
   (labelled) for the palette Hiten likes. Stored as RGB + absorption (as now).
4. **The arm** = a pillar: a stalk of the cloud toward the hole's side, its dense head the ball;
   static; the tip-only drag (sigma ~120-150) pulls the head away as the video starts.
5. **Storage**: coarse level (~80-unit voxels) for everything + fine level (~24) round the arm
   and the opening view, one rgba16f atlas texture; shader picks the fine level where it exists;
   macro skipping in both.

## 5. Risks and how each is handled

| Risk | Handling |
|---|---|
| Still "looks like noise" | structure from shadows and the cavity, not from noise; judged from 4 views (opening, 4 s, swing, near-hole as later in the video) before any clip |
| Colours blocky / garish | colours from continuous physical fields; per-line gains only scale them; compare against Hubble/JWST references (M16, Carina, Orion) side by side |
| Bake too slow / heavy (fan) | light volume coarse (~128^3, ~seconds-minutes in Numba, 3 threads), cached on disk; heavy runs only when Hiten OKs |
| GPU memory (8 GB Mac shares RAM) | two levels, budget ~600 MB, measured before use; coarser coarse level if needed |
| GPU time per frame / 1-s tile limit | macro skipping; measured tile times in every GPU test; tiles auto-sized |
| Seams between the two levels | blend over the fine level's outer cells (as the gas detail boxes do); GPU-vs-CPU tests on the seam |
| Light volume aliasing (blocky shadows) | trilinear light grid, smooth fronts (front width >= 2 light cells), test that the ionized fraction is smooth |
| Physics creep into render code | the formulas (Stromgren column, recombination emissivity, HG albedo scattering) live in physics/ with docstrings and references, Numba copies tested against them (rules 1-2) |
| The arm/drag/tint stop working with the new volume | same interfaces (Volume, drag map, colour_at); the existing tests rerun; new test: the ball's start sits in the pillar head |
| Late-story views look different (nebula now real 3D round the scene) | render late-story stills early (near-hole lensed views) so Hiten judges them too |
| Exposure balance with the gas | the same finish (k1, k2, sky level); a level knob; check frames at 0, 6, 12 s |

## 6. Steps (pictures for Hiten after each; heavy steps only with his OK)
1. physics/ functions (Stromgren column, recombination line emissivity, dust scattering) with
   tests; coarse light-volume bake (Numba) with tests.
2. Density v2 (cloud complex + cavity + curl-noise advection) and emission from the light
   volume; CPU prototype views from 4 viewpoints; palette knobs.
3. The pillar-arm and tip-only drag; prototype views.
4. Two-level atlas in the shader + GPU tests; real frames incl. a late-story lensed view.
5. Opening clip; late-story clip.

## Sources (second pass, added)
- HII ionization structure: https://arxiv.org/html/2204.01293 ; https://arxiv.org/html/2310.01703 ;
  https://arxiv.org/pdf/2503.07954 ; https://arxiv.org/pdf/2509.15305 ; https://arxiv.org/pdf/2512.23863
- Dust scattering: https://arxiv.org/abs/astro-ph/0304060 ; https://arxiv.org/pdf/2009.00018
- Nebula rendering/reconstruction (Magnor group): https://arxiv.org/pdf/1204.6132 ;
  https://graphics.tu-bs.de/upload/people/magnor/publications/vis05.pdf (not readable: TLS error) ;
  https://www.cg.cs.tu-bs.de/upload/people/magnor/publications/tvcg05.pdf
- Volumetric shadows / light volumes: https://www.cse.chalmers.se/~uffe/volumetricshadows.pdf ;
  https://diglib7.eg.org/bitstream/handle/10.2312/hpg20231136/055-064.pdf
- Detail: Advected Textures https://diglib.eg.org/items/c4bf80cc-23f0-4107-958d-e03c0b9c8ac4/full ;
  Wavelet Turbulence https://www.cs.cornell.edu/~tedkim/WTURB ; production volume rendering
  https://dl.acm.org/doi/10.1145/3084873.3084907

## Sources
- Reflection nebula: https://en.wikipedia.org/wiki/Reflection_nebula ; NGC 6559 (APOD):
  https://science.nasa.gov/image-article/apod-2001-october-23-emission-and-reflection-in-ngc-6559/
- Hubble palette / colour mixing: https://www.astronomy.com/science/why-is-one-of-the-three-filters-in-the-hubble-palette-ionized-sulfur-is-sulfur-really-that-prevalent-in-the-universe/ ;
  https://www.skyatnightmagazine.com/astrophotography/astrophoto-tips/create-hubble-palette-astro-images-astro-pixel-processor
- Pillars, rims, ionization fronts: https://arxiv.org/pdf/1009.0011 ; https://arxiv.org/html/2512.11207v1 ;
  https://arxiv.org/pdf/1711.05275 ; https://ned.ipac.caltech.edu/level5/Sept10/Elmegreen2/Elmegreen3.html
- Turbulence and structure: https://arxiv.org/pdf/astro-ph/9903382 ; https://www.arxiv.org/pdf/2204.13760 ;
  https://arxiv.org/pdf/2007.08206
- Rendering craft: http://pegwars.blogspot.com/2018/12/rendering-nebulae.html ;
  http://3dworldgen.blogspot.com/2015/08/volumetric-clouds.html ;
  https://80.lv/articles/how-to-create-gorgeous-space-nebulas-in-3d ;
  curl noise https://history.siggraph.org/?p=115355 ; https://www.cs.ubc.ca/~rbridson/docs/brochu-sca09-smoke.pdf
- STScI Orion 3D: https://science.nasa.gov/missions/hubble/nasa-space-telescopes-provide-a-3d-journey-through-the-orion-nebula
