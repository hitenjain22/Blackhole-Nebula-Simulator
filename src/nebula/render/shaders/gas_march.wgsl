// Gas along bent light rays (Phase 8, phases/phase-08-gas-rendering.md 8.4). Entry shader.
// Load order: schw_ray.wgsl, camera_rays.wgsl, gas_march.wgsl (bindings 0-2 come from
// camera_rays.wgsl; 3-6 gas; 7-8 the star cube map). Python side: nebula.render.gpu_march.
//
// Float32 twin of the CPU reference render/bent_rays.py + render/march.py (rule 2; 8.6 test
// 7 compares them). Formula copies, each mirroring a physics/ function:
//   transfer_step    -> physics.radiative_transfer.transfer_step (expm1 by series, below)
//   source / alpha   -> physics.radiative_transfer.blackbody_intensity_si, grey_absorption
//                       via render.march.GreyBlackbody: S = (sigma T_REF^4 / pi) (rho T^4 /
//                       rho) with rho T^4 stored as rho (T / T_REF)^4; alpha = kappa rho
//   proper_length    -> physics.geodesics.schw_static_proper_length
// Phase 9 colour mode (render.march.RelativisticBlackbody). The march step holds a
// "// #if COLOUR / // #else / // #endif" block: gpu_march.shader_source keeps one branch, so
// the grey and colour shaders are compiled separately (one shader with both branches ran
// ~250x slower on the Iris Plus, even with the colour branch never taken: AI_LOG 2026-11-17).
//   static_dir       -> physics.redshift.static_frame_direction
//   g, path factor   -> physics.redshift.redshift_factor, gas_frame_path_factor
//   lut_chroma       -> physics.colour.lut_chroma (log-log table, clamped at its ends)
//   emission         -> physics.colour.blackbody_xyz_lut at g T_em, bolometric_intensity_si
// Ray geometry: RK4 in phi from schw_ray.wgsl, exactly as bent_rays.ray_polyline.
//
// Textures are rg32float (r = rho, g = rho (T/T_REF)^4) sampled with 8 textureLoad calls
// (trilinear between cell centres in index space, as march._trilinear), not hardware filtering:
// hardware filter weights carry only ~8 bits (DECISIONS 2026-11-15). A texture holding array
// shape (n0, n1, n2) is width n2, height n1, depth n0: element [i, j, k] is at (k, j, i).

struct BoxParams {
    lo: vec4<f32>,      // lower corner xyz, cell size dx
    centre: vec4<f32>,  // centre xyz, half size
    n: vec4<u32>,       // cells per side, active (0/1), -, -
};
struct GasParams {
    grid: vec4<f32>,    // r_min, r_max, dln r, dtheta
    grid2: vec4<f32>,   // dphi, step fraction, T_STOP, blend cells
    model: vec4<f32>,   // kappa (code units), S scale = sigma T_REF^4 / pi (SI), haze_cut, near_fade
    ngrid: vec4<u32>,   // nr, ntheta, nphi, -
    box0: BoxParams,
    box1: BoxParams,
    bricks: vec4<f32>,  // cell size dx, -, active (1/0), -
    brick_o: vec4<i32>, // index origin (brick coordinates), -
    brick_n: vec4<u32>, // index dimensions (bricks), -
    brick_a: vec4<u32>, // atlas slots per axis (A0, A1, A2), -
    brick_lo: vec4<f32>, // box holding the bricks' home regions (BrickTexture.box_lo/hi)
    brick_hi: vec4<f32>,
    colour: vec4<f32>,  // 1 = Phase 9 colour, LUT ln T_0, LUT d ln T, LUT entries
    colour2: vec4<f32>, // q_ff (0: constant kappa), max |gamma beta| (march.GB_MAX), min rho (RHO_MIN_COLOUR), c_es
};
@group(0) @binding(3) var log_tex: texture_3d<f32>;
@group(0) @binding(4) var box0_tex: texture_3d<f32>;
@group(0) @binding(5) var box1_tex: texture_3d<f32>;
@group(0) @binding(6) var<uniform> gas: GasParams;
// Sparse bricks (render/bricks.py, gpu_march.brick_arrays): slot + 1 per brick (0 = empty)
// and the atlas of 9^3-texel bricks (8^3 cells + one-cell apron on the high side).
@group(0) @binding(9) var brick_index: texture_3d<u32>;
@group(0) @binding(10) var brick_atlas: texture_3d<f32>;
// Phase 9: rho x gamma beta (rgba32float, a unused) of each grid, and the colour table
// (ln chroma XYZ per entry, physics.colour.chroma_lut). Dummies when not in colour mode.
@group(0) @binding(11) var log_vel: texture_3d<f32>;
@group(0) @binding(12) var box0_vel: texture_3d<f32>;
@group(0) @binding(13) var box1_vel: texture_3d<f32>;
@group(0) @binding(14) var brick_vel: texture_3d<f32>;
@group(0) @binding(15) var chroma_lut: texture_2d<f32>;  // (entries x 1) rgba32float
const BRICK_I: i32 = 8;
const APRON_I: i32 = 9;
const EXIT_EPS: f32 = 1e-4;  // bricks.EXIT_EPS (in cells)
const MAX_MARCH_STEPS: u32 = 400000u;  // per ray (normal rays take < 10^4; a hang guard)

const TWO_PI_F: f32 = 6.28318531;
const U_HORIZON: f32 = 0.5;
const RADIAL_EPS: f32 = 1e-7;
// 3D nebula material (march.NEB_TAU_KEEP): the share of its optical depth it keeps
const NEB_TAU_KEEP: f32 = 1.0e-3;

// Trilinear interpolation at fractional indices (cell centres at integers); i, j clamped,
// k wrapped if wrap_k (phi) else clamped. Mirrors render.march._trilinear.
fn trilinear(t: texture_3d<f32>, fi: f32, fj: f32, fk: f32, wrap_k: bool) -> vec2<f32> {
    let dims = vec3<i32>(textureDimensions(t));  // (n2, n1, n0)
    let i0 = i32(floor(fi));
    let j0 = i32(floor(fj));
    let k0 = i32(floor(fk));
    let ti = fi - f32(i0);
    let tj = fj - f32(j0);
    let tk = fk - f32(k0);
    var acc = vec2<f32>(0.0);
    for (var di = 0; di < 2; di++) {
        let ii = clamp(i0 + di, 0, dims.z - 1);
        let wi = select(1.0 - ti, ti, di == 1);
        for (var dj = 0; dj < 2; dj++) {
            let jj = clamp(j0 + dj, 0, dims.y - 1);
            let wj = select(1.0 - tj, tj, dj == 1);
            for (var dk = 0; dk < 2; dk++) {
                var kk = k0 + dk;
                if (wrap_k) {
                    kk = ((kk % dims.x) + dims.x) % dims.x;
                } else {
                    kk = clamp(kk, 0, dims.x - 1);
                }
                let wk = select(1.0 - tk, tk, dk == 1);
                acc += wi * wj * wk * textureLoad(t, vec3<i32>(kk, jj, ii), 0).rg;
            }
        }
    }
    return acc;
}

fn sample_log(p: vec3<f32>) -> vec2<f32> {
    let r = length(p);
    if (r < gas.grid.x || r > gas.grid.y) {
        return vec2<f32>(0.0);
    }
    let fi = log(r / gas.grid.x) / gas.grid.z - 0.5;
    let fj = acos(clamp(p.z / r, -1.0, 1.0)) / gas.grid.w - 0.5;
    var ph = atan2(p.y, p.x);
    if (ph < 0.0) {
        ph += TWO_PI_F;
    }
    let fk = ph / gas.grid2.x - 0.5;
    return trilinear(log_tex, fi, fj, fk, true);
}

// Box weight: 1 inside, falling linearly to 0 over BLEND_CELLS at the faces (march._box_weight).
fn box_weight(b: BoxParams, p: vec3<f32>) -> f32 {
    let inner = b.centre.w - abs(p - b.centre.xyz);
    return clamp(min(inner.x, min(inner.y, inner.z)) / (gas.grid2.w * b.lo.w), 0.0, 1.0);
}

fn box_inside(b: BoxParams, p: vec3<f32>) -> bool {
    return all(abs(p - b.centre.xyz) <= vec3<f32>(b.centre.w));
}

fn sample_box(t: texture_3d<f32>, b: BoxParams, p: vec3<f32>) -> vec2<f32> {
    let f = (p - b.lo.xyz) / b.lo.w - 0.5;
    return trilinear(t, f.x, f.y, f.z, false);
}

// Home brick of p: the brick of cell floor(p / dx - 1/2) (bricks.home_brick). WGSL >> on i32
// is an arithmetic shift, i.e. floor division by 8 for negative indices too.
fn brick_home(p: vec3<f32>) -> vec3<i32> {
    let c = vec3<i32>(floor(p / gas.bricks.x - 0.5));
    return c >> vec3<u32>(3u);
}

// Slot + 1 of brick b, 0 if absent (bricks.home_allocated).
fn brick_slot(b: vec3<i32>) -> u32 {
    let q = b - gas.brick_o.xyz;
    let n = vec3<i32>(gas.brick_n.xyz);
    if (any(q < vec3<i32>(0)) || any(q >= n)) {
        return 0u;
    }
    return textureLoad(brick_index, vec3<i32>(q.z, q.y, q.x), 0).r;
}

fn brick_allocated(p: vec3<f32>) -> bool {
    return gas.bricks.z > 0.5 && brick_slot(brick_home(p)) != 0u;
}

// Trilinear between lattice cell centres (bricks.sample_bricks), all 8 corners read from the
// home brick's atlas block (the apron holds the neighbours' first cells). A point whose home
// brick is empty samples 0, which is exact: bricks are allocated so that a non-zero sample
// always has an allocated home brick.
fn sample_bricks(p: vec3<f32>) -> vec2<f32> {
    if (gas.bricks.z < 0.5) {
        return vec2<f32>(0.0);
    }
    let f = p / gas.bricks.x - 0.5;
    let fl = floor(f);
    let c = vec3<i32>(fl);
    let home = c >> vec3<u32>(3u);
    let slot = brick_slot(home);
    if (slot == 0u) {
        return vec2<f32>(0.0);
    }
    let s = slot - 1u;
    let a = gas.brick_a;
    let blk = vec3<i32>(i32(s / (a.y * a.z)), i32((s / a.z) % a.y), i32(s % a.z));
    let base = APRON_I * blk + (c - BRICK_I * home);
    let t = f - fl;
    var acc = vec2<f32>(0.0);
    for (var di = 0; di < 2; di++) {
        let wi = select(1.0 - t.x, t.x, di == 1);
        for (var dj = 0; dj < 2; dj++) {
            let wj = select(1.0 - t.y, t.y, dj == 1);
            for (var dk = 0; dk < 2; dk++) {
                let wk = select(1.0 - t.z, t.z, dk == 1);
                let q = base + vec3<i32>(di, dj, dk);
                acc += wi * wj * wk * textureLoad(brick_atlas, vec3<i32>(q.z, q.y, q.x), 0).rg;
            }
        }
    }
    return acc;
}

// Step limit from the bricks (march.brick_step_limit): inside the box holding the bricks, from
// a point whose home brick is empty, step only to just past that brick's far face
// (bricks.exit_distance); from outside the box, only to just inside its face
// (bricks.entry_distance).
fn brick_step_limit(p: vec3<f32>, e: vec3<f32>) -> f32 {
    if (gas.bricks.z < 0.5) {
        return 3.0e38;
    }
    let dx = gas.bricks.x;
    let lo = gas.brick_lo.xyz;
    let hi = gas.brick_hi.xyz;
    if (all(p >= lo) && all(p < hi)) {
        let b = brick_home(p);
        if (brick_slot(b) != 0u) {
            return 3.0e38;
        }
        var best = 3.0e38;
        for (var k = 0; k < 3; k++) {
            if (e[k] > 0.0) {
                best = min(best, ((f32(b[k] + 1) * 8.0 + 0.5) * dx - p[k]) / e[k]);
            } else if (e[k] < 0.0) {
                best = min(best, ((f32(b[k]) * 8.0 + 0.5) * dx - p[k]) / e[k]);
            }
        }
        return max(best, 0.0) + EXIT_EPS * dx;
    }
    var t0 = -3.0e38;
    var t1 = 3.0e38;
    for (var k = 0; k < 3; k++) {
        if (e[k] != 0.0) {
            let u = (lo[k] - p[k]) / e[k];
            let v = (hi[k] - p[k]) / e[k];
            t0 = max(t0, min(u, v));
            t1 = min(t1, max(u, v));
        } else if (p[k] < lo[k] || p[k] >= hi[k]) {
            return 3.0e38;
        }
    }
    if (t1 < max(t0, 0.0)) {
        return 3.0e38;
    }
    return max(t0, 0.0) + EXIT_EPS * dx;
}

// Fields at p: the first active box covering p, blended into the log grid plus the bricks
// (march.sample: the bricks hold particles the log grid does not, so their fields add).
fn sample_fields(p: vec3<f32>) -> vec2<f32> {
    let base = sample_log(p) + sample_bricks(p);
    if (gas.box0.n.y != 0u) {
        let w = box_weight(gas.box0, p);
        if (w > 0.0) {
            return w * sample_box(box0_tex, gas.box0, p) + (1.0 - w) * base;
        }
    }
    if (gas.box1.n.y != 0u) {
        let w = box_weight(gas.box1, p);
        if (w > 0.0) {
            return w * sample_box(box1_tex, gas.box1, p) + (1.0 - w) * base;
        }
    }
    return base;
}

// #if COLOUR
// Colour shader: density, rho T^4 and rho x gamma beta from ONE trilinear pass per grid (the
// same corner indices and weights for the two textures), combined exactly like sample_fields
// (march.sample + march.sample_rho_gb). Sharing the index maths keeps the colour shader small:
// separate samplers for the two fields made it hang the Iris Plus (AI_LOG 2026-11-17).
struct Pair { f: vec2<f32>, v: vec4<f32> };  // v: rho x (gamma beta, N4 colour tag)

fn trilinear_pair(t: texture_3d<f32>, tv: texture_3d<f32>, fi: f32, fj: f32, fk: f32,
                  wrap_k: bool) -> Pair {
    let dims = vec3<i32>(textureDimensions(t));
    let i0 = i32(floor(fi));
    let j0 = i32(floor(fj));
    let k0 = i32(floor(fk));
    let ti = fi - f32(i0);
    let tj = fj - f32(j0);
    let tk = fk - f32(k0);
    var out: Pair;
    out.f = vec2<f32>(0.0);
    out.v = vec4<f32>(0.0);
    for (var c = 0; c < 8; c++) {
        let di = c & 1;
        let dj = (c >> 1u) & 1;
        let dk = (c >> 2u) & 1;
        let ii = clamp(i0 + di, 0, dims.z - 1);
        let jj = clamp(j0 + dj, 0, dims.y - 1);
        var kk = k0 + dk;
        if (wrap_k) {
            kk = ((kk % dims.x) + dims.x) % dims.x;
        } else {
            kk = clamp(kk, 0, dims.x - 1);
        }
        let w = select(1.0 - ti, ti, di == 1) * select(1.0 - tj, tj, dj == 1)
              * select(1.0 - tk, tk, dk == 1);
        let q = vec3<i32>(kk, jj, ii);
        out.f += w * textureLoad(t, q, 0).rg;
        out.v += w * textureLoad(tv, q, 0);
    }
    return out;
}

fn sample_pair_log(p: vec3<f32>) -> Pair {
    var out: Pair;
    out.f = vec2<f32>(0.0);
    out.v = vec4<f32>(0.0);
    let r = length(p);
    if (r < gas.grid.x || r > gas.grid.y) {
        return out;
    }
    let fi = log(r / gas.grid.x) / gas.grid.z - 0.5;
    let fj = acos(clamp(p.z / r, -1.0, 1.0)) / gas.grid.w - 0.5;
    var ph = atan2(p.y, p.x);
    if (ph < 0.0) {
        ph += TWO_PI_F;
    }
    return trilinear_pair(log_tex, log_vel, fi, fj, ph / gas.grid2.x - 0.5, true);
}

fn sample_pair_box(t: texture_3d<f32>, tv: texture_3d<f32>, b: BoxParams, p: vec3<f32>) -> Pair {
    let f = (p - b.lo.xyz) / b.lo.w - 0.5;
    return trilinear_pair(t, tv, f.x, f.y, f.z, false);
}

// Bricks: rho, rho T^4 from the atlas, rho x gamma beta from the velocity atlas (same layout).
fn sample_pair_bricks(p: vec3<f32>) -> Pair {
    var out: Pair;
    out.f = vec2<f32>(0.0);
    out.v = vec4<f32>(0.0);
    if (gas.bricks.z < 0.5) {
        return out;
    }
    let f = p / gas.bricks.x - 0.5;
    let fl = floor(f);
    let c = vec3<i32>(fl);
    let home = c >> vec3<u32>(3u);
    let slot = brick_slot(home);
    if (slot == 0u) {
        return out;
    }
    let s = slot - 1u;
    let a = gas.brick_a;
    let blk = vec3<i32>(i32(s / (a.y * a.z)), i32((s / a.z) % a.y), i32(s % a.z));
    let base = APRON_I * blk + (c - BRICK_I * home);
    let t = f - fl;
    for (var k = 0; k < 8; k++) {
        let d = vec3<i32>(k & 1, (k >> 1u) & 1, (k >> 2u) & 1);
        let w = select(1.0 - t.x, t.x, d.x == 1) * select(1.0 - t.y, t.y, d.y == 1)
              * select(1.0 - t.z, t.z, d.z == 1);
        let q = base + d;
        let tq = vec3<i32>(q.z, q.y, q.x);
        out.f += w * textureLoad(brick_atlas, tq, 0).rg;
        out.v += w * textureLoad(brick_vel, tq, 0);
    }
    return out;
}

fn sample_pair(p: vec3<f32>) -> Pair {
    let lg = sample_pair_log(p);
    let bk = sample_pair_bricks(p);
    var base: Pair;
    base.f = lg.f + bk.f;
    base.v = lg.v + bk.v;
    if (gas.box0.n.y != 0u) {
        let w = box_weight(gas.box0, p);
        if (w > 0.0) {
            let bx = sample_pair_box(box0_tex, box0_vel, gas.box0, p);
            base.f = w * bx.f + (1.0 - w) * base.f;
            base.v = w * bx.v + (1.0 - w) * base.v;
            return base;
        }
    }
    if (gas.box1.n.y != 0u) {
        let w = box_weight(gas.box1, p);
        if (w > 0.0) {
            let bx = sample_pair_box(box1_tex, box1_vel, gas.box1, p);
            base.f = w * bx.f + (1.0 - w) * base.f;
            base.v = w * bx.v + (1.0 - w) * base.v;
            return base;
        }
    }
    return base;
}
// #endif

// physics.colour.lut_chroma: exp of ln chroma interpolated linearly in ln T, T clamped to the
// table (gas.colour.y = ln T_0, .z = d ln T, .w = entries).
fn lut_chroma(t: f32) -> vec3<f32> {
    let n = u32(gas.colour.w);
    let lt = clamp(log(t), gas.colour.y, gas.colour.y + gas.colour.z * f32(n - 1u));
    let pos = (lt - gas.colour.y) / gas.colour.z;
    let i = min(u32(pos), n - 2u);
    let f = pos - f32(i);
    let a = textureLoad(chroma_lut, vec2<i32>(i32(i), 0), 0).xyz;
    let b = textureLoad(chroma_lut, vec2<i32>(i32(i) + 1, 0), 0).xyz;
    return exp(a * (1.0 - f) + b * f);
}

// Local cell size of the finest grid at p (march.cell_size).
fn cell_size(p: vec3<f32>) -> f32 {
    if (gas.box0.n.y != 0u && box_inside(gas.box0, p)) {
        return gas.box0.lo.w;
    }
    if (gas.box1.n.y != 0u && box_inside(gas.box1, p)) {
        return gas.box1.lo.w;
    }
    var size = max(length(p), gas.grid.x) * min(gas.grid.z, gas.grid.w);
    if (brick_allocated(p)) {
        size = min(size, gas.bricks.x);
    }
    return size;
}

// sin(2 pi x) for x in turns, accurate to ~1e-7: the angle is folded into a quarter turn
// (sin's symmetries) and the Taylor series to y^11 is summed (next term < 6e-8 at pi/2). The
// GPU's own sin() (Metal's fast sin) is off by up to 6e-5, which the regional tags'
// exponentials and the dust amplified into 1e-3 colour differences (measured 2026-11-24,
// tests/render/test_gpu_line_probe.py; AI_LOG).
fn sin_turns(x: f32) -> f32 {
    var s = x - round(x);  // [-0.5, 0.5] turn
    if (s > 0.25) {
        s = 0.5 - s;
    } else if (s < -0.25) {
        s = -0.5 - s;
    }
    let y = 6.28318531 * s;
    let y2 = y * y;
    return y * (1.0 + y2 * (-1.0 / 6.0 + y2 * (1.0 / 120.0 + y2 * (-1.0 / 5040.0
        + y2 * (1.0 / 362880.0 + y2 * (-1.0 / 39916800.0))))));
}

// sin and cos of an angle in radians through sin_turns: the ray geometry placed points with
// Metal's fast sin / cos (off by up to 6e-5), moving them by ~r x 6e-5; a surface (the round 8
// disc) crossed at the wrong radius by that much differed from the CPU by 0.3% where its
// opacity falls steeply (AI_LOG 2026-11-26)
fn sin_acc(x: f32) -> f32 {
    return sin_turns(x * 0.159154943);
}

fn cos_acc(x: f32) -> f32 {
    return sin_turns(x * 0.159154943 + 0.25);
}

// 1 - e^-x without float32 cancellation for small x (series to x^4: relative error < 1e-8
// for x < 0.03). Mirrors the -expm1(-dtau) of physics.radiative_transfer.transfer_step.
fn one_minus_exp(x: f32) -> f32 {
    if (x < 0.03) {
        return x * (1.0 - x * (0.5 - x * (1.0 / 6.0 - x * (1.0 / 24.0))));
    }
    return 1.0 - exp(-x);
}

// (1 - e^-x) / x, finite for every x >= 0 (series below 0.03, as one_minus_exp).
fn one_minus_exp_over_x(x: f32) -> f32 {
    if (x < 0.03) {
        return 1.0 - x * (0.5 - x * (1.0 / 6.0 - x * (1.0 / 24.0)));
    }
    return (1.0 - exp(-x)) / x;
}

// Mirrors physics.geodesics.schw_static_proper_length.
fn proper_length(dl: f32, dr: f32, r: f32) -> f32 {
    return sqrt(dl * dl + dr * dr * 2.0 / (r - 2.0));
}

// intensity: grey I in .x (Phase 8), or X, Y, Z, bolometric (Phase 9 colour mode)
struct MarchState {
    intensity: vec4<f32>,
    transmission: f32,
    steps: u32,
    // #if NEB
    neb: vec3<f32>,  // the 3D nebula's own light (linear RGB, before the pixel finish)
    // #endif
};

// #if NEB
// The painted backdrop nebula made 3D (render/nebula_volume.py; DECISIONS 2026-11-30): a baked
// volume in eye-centred coordinates (X, Y azimuthal-equidistant angles about the nebula's
// centre direction, rho the distance from the eye), its glow integrated along every ray with
// the gas (front to back) and its absorption dimming everything behind it. Mirrors
// nebula_volume.coords, sample, step_limit, nebula_step, march_tail and finish_pixel.
struct NebParams {
    eye: vec4<f32>,   // eye xyz (render frame), scale (stored values / scale = per unit length)
    rot0: vec4<f32>,  // rows of R: render frame -> the nebula's frame
    rot1: vec4<f32>,
    rot2: vec4<f32>,
    lo: vec4<f32>,    // X0, Y0, rho0 (the box's lower faces), NEB_STEP
    d: vec4<f32>,     // dX, dY, drho, MACRO
    fin: vec4<f32>,   // level, k1, k2, clarity (finish_pixel)
    n: vec4<u32>,     // nx, ny, nr, TAIL_MAX_STEPS
    drag_lo: vec4<f32>,  // the drag map (render/nebula_drag.py): lower node xyz, node spacing
    drag_n: vec4<u32>,   // nodes n0, n1, n2; 1 = on
    drag_fade: vec4<f32>,  // fade_from, fade_to, DRAG_STEP_DIV, -
    layers: vec4<f32>,  // NEBL: rho_0, rho_1, rho_2 (the sheets), number of sheets
    layers2: vec4<f32>,  // NEBL: H (each sheet within rho_k +- H), -, -, -
};
// #if NEBL
// the sheets' maps (em RGB, ab) x scale, one array layer per sheet (2D: up to 8192 texels wide)
@group(0) @binding(23) var neb_tex: texture_2d_array<f32>;
// #else
// rgba16float (j RGB, alpha) x scale
@group(0) @binding(23) var neb_tex: texture_3d<f32>;
// #endif
@group(0) @binding(24) var<uniform> nbp: NebParams;
@group(0) @binding(25) var drag_tex: texture_3d<f32>;  // rgba32float: X0 xyz per node
const NEB_MACRO_MIP: i32 = 3;  // nebula_volume.MACRO_MIP: the occupancy grid
const CLEAR_GREY_F: f32 = 0.6;  // backdrop.CLEAR_GREY
const CLEAR_POW_F: f32 = 0.8;   // backdrop.CLEAR_POW
const LUMA709: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);  // backdrop.LUMA

struct NebAt { u: vec3<f32>, rho: f32 };

fn neb_coords(p: vec3<f32>) -> NebAt {  // nebula_volume.coords
    let v = p - nbp.eye.xyz;
    let vl = vec3<f32>(dot(nbp.rot0.xyz, v), dot(nbp.rot1.xyz, v), dot(nbp.rot2.xyz, v));
    let s = length(vl.xy);
    let th = atan2(s, vl.z);
    var xy = vec2<f32>(0.0);
    if (s > 0.0) {
        xy = th * vl.xy / s;
    }
    var at: NebAt;
    at.rho = length(v);
    at.u = vec3<f32>((xy.x - nbp.lo.x) / nbp.d.x, (xy.y - nbp.lo.y) / nbp.d.y,
                     (at.rho - nbp.lo.z) / nbp.d.z);
    return at;
}

// #if NEBL
// The painting's own layers as thin sheets round the eye (render/nebula_layers.py; DECISIONS
// 2026-12-04): params lo = (X0, Y0, 0, fine step), d = (dX, dY, rho_max, w), n = (nx, ny, 1,
// TAIL_MAX_STEPS), so neb_tail's sphere is rho <= rho_max; texture layer "number of sheets"
// holds their shape (folds D_k / w, thickness factor).
fn neb_bump(t: f32, w: f32) -> f32 {  // nebula_layers.bump
    if (t < 0.0 || t > w) {
        return 0.0;
    }
    let sn = sin(3.141592653589793 * t / w);
    return 8.0 * sn * sn * sn * sn / (3.0 * w);
}

fn neb_field(p: vec3<f32>) -> vec4<f32> {  // nebula_layers.sample: per unit length
    let at = neb_coords(p);
    if (at.u.x < 0.0 || at.u.y < 0.0 || at.u.x > f32(nbp.n.x) || at.u.y > f32(nbp.n.y)) {
        return vec4<f32>(0.0);
    }
    let nk = i32(nbp.layers.w);
    var near = false;
    for (var k = 0; k < nk; k++) {
        near = near || abs(at.rho - nbp.layers[k]) <= nbp.layers2.x;
    }
    if (!near) {
        return vec4<f32>(0.0);
    }
    let w = nbp.d.w;
    let g = at.u.xy - vec2<f32>(0.5);
    let fl = floor(g);
    let i0 = vec2<i32>(fl);
    let t = g - fl;
    let hi = vec2<i32>(nbp.n.xy) - vec2<i32>(1);
    var geo = vec4<f32>(0.0);  // the sheets' shape (layer nk): D_k / w, thickness factor
    for (var b = 0; b < 2; b++) {
        let wb = select(1.0 - t.y, t.y, b == 1);
        for (var a = 0; a < 2; a++) {
            let wa = select(1.0 - t.x, t.x, a == 1);
            let ij = clamp(i0 + vec2<i32>(a, b), vec2<i32>(0), hi);
            geo += wa * wb * textureLoad(neb_tex, ij, nk, 0);
        }
    }
    let wk = w * geo.w;
    var out = vec4<f32>(0.0);
    for (var k = 0; k < nk; k++) {
        let rk = nbp.layers[k] + w * geo[k];
        let be = neb_bump(rk - at.rho, wk);
        let ba = neb_bump(at.rho - rk, wk);
        if (be == 0.0 && ba == 0.0) {
            continue;
        }
        var m = vec4<f32>(0.0);
        for (var b = 0; b < 2; b++) {
            let wb = select(1.0 - t.y, t.y, b == 1);
            for (var a = 0; a < 2; a++) {
                let wa = select(1.0 - t.x, t.x, a == 1);
                let ij = clamp(i0 + vec2<i32>(a, b), vec2<i32>(0), hi);
                m += wa * wb * textureLoad(neb_tex, ij, k, 0);
            }
        }
        out += vec4<f32>(m.xyz * be, m.w * ba);
    }
    return out / nbp.eye.w;
}
// #else
fn neb_inside(u: vec3<f32>) -> bool {
    return all(u >= vec3<f32>(0.0)) && all(u <= vec3<f32>(nbp.n.xyz));
}

fn neb_sample(u: vec3<f32>) -> vec4<f32> {  // nebula_volume.sample: per unit length
    if (!neb_inside(u)) {
        return vec4<f32>(0.0);
    }
    let g = u - vec3<f32>(0.5);
    let fl = floor(g);
    let i0 = vec3<i32>(fl);
    let t = g - fl;
    let hi = vec3<i32>(nbp.n.xyz) - vec3<i32>(1);
    var acc = vec4<f32>(0.0);
    for (var c = 0; c < 2; c++) {
        let wc = select(1.0 - t.z, t.z, c == 1);
        for (var b = 0; b < 2; b++) {
            let wb = select(1.0 - t.y, t.y, b == 1);
            for (var a = 0; a < 2; a++) {
                let wa = select(1.0 - t.x, t.x, a == 1);
                let idx = clamp(i0 + vec3<i32>(a, b, c), vec3<i32>(0), hi);
                acc += wa * wb * wc * textureLoad(neb_tex, idx, 0);
            }
        }
    }
    return acc / nbp.eye.w;
}

fn neb_field(p: vec3<f32>) -> vec4<f32> {
    return neb_sample(neb_coords(p).u);
}
// #endif

fn drag_inside(p: vec3<f32>) -> bool {  // nebula_drag.inside
    if (nbp.drag_n.w == 0u) {
        return false;
    }
    let f = (p - nbp.drag_lo.xyz) / nbp.drag_lo.w;
    return all(f >= vec3<f32>(0.0)) && all(f <= vec3<f32>(nbp.drag_n.xyz) - vec3<f32>(1.0));
}

fn drag_gap(p: vec3<f32>) -> f32 {  // nebula_drag.box_distance (3e38 without a map)
    if (nbp.drag_n.w == 0u) {
        return 3.0e38;
    }
    let hi = nbp.drag_lo.xyz + (vec3<f32>(nbp.drag_n.xyz) - vec3<f32>(1.0)) * nbp.drag_lo.w;
    return length(max(max(nbp.drag_lo.xyz - p, p - hi), vec3<f32>(0.0)));
}

fn drag_source(p: vec3<f32>) -> vec3<f32> {  // nebula_drag.source
    if (!drag_inside(p)) {
        return p;
    }
    let f = (p - nbp.drag_lo.xyz) / nbp.drag_lo.w;
    let i = min(vec3<i32>(f), vec3<i32>(nbp.drag_n.xyz) - vec3<i32>(2));
    let t = f - vec3<f32>(i);
    var acc = vec3<f32>(0.0);
    for (var c = 0; c < 2; c++) {
        let wc = select(1.0 - t.z, t.z, c == 1);
        for (var b = 0; b < 2; b++) {
            let wb = select(1.0 - t.y, t.y, b == 1);
            for (var a = 0; a < 2; a++) {
                let wa = select(1.0 - t.x, t.x, a == 1);
                acc += wa * wb * wc * textureLoad(drag_tex, i + vec3<i32>(a, b, c), 0).xyz;
            }
        }
    }
    return acc;
}

fn drag_keep(p: vec3<f32>, q: vec3<f32>) -> f32 {  // nebula_drag.keep
    let z = clamp((length(p - q) - nbp.drag_fade.x) / (nbp.drag_fade.y - nbp.drag_fade.x),
                  0.0, 1.0);
    return 1.0 - z * z * (3.0 - 2.0 * z);
}

// #if NEBL
fn neb_step(p: vec3<f32>) -> f32 {  // nebula_layers.step_limit
    let fine = nbp.lo.w;
    if (drag_inside(p)) {
        return fine;
    }
    let rho = length(p - nbp.eye.xyz);
    let h = nbp.layers2.x;
    var gap = drag_gap(p);  // moved material can lie off the sheets
    for (var k = 0; k < i32(nbp.layers.w); k++) {
        let lo_s = nbp.layers[k] - h;
        let hi_s = nbp.layers[k] + h;
        if (rho >= lo_s && rho <= hi_s) {
            return fine;
        }
        gap = min(gap, select(rho - hi_s, lo_s - rho, rho < lo_s));
    }
    return max(gap, fine);
}
// #else
fn neb_step(p: vec3<f32>) -> f32 {  // nebula_volume.step_limit
    let at = neb_coords(p);
    let r_lo = nbp.lo.z;
    let r_hi = nbp.lo.z + f32(nbp.n.z) * nbp.d.z;
    let vox = min(nbp.d.z, max(at.rho, r_lo) * min(nbp.d.x, nbp.d.y));
    let half_macro = 0.5 * nbp.d.w * vox;
    let fine = nbp.lo.w * vox / nbp.drag_fade.z;
    if (drag_inside(p)) {
        return fine;
    }
    let cap = max(drag_gap(p), fine);  // no step past the drag map's box
    if (at.rho < r_lo || at.rho > r_hi) {  // half a voxel short of the shell's face
        return min(max(max(r_lo - at.rho - 0.5 * nbp.d.z, at.rho - r_hi - 0.5 * nbp.d.z),
                       half_macro), cap);
    }
    if (!neb_inside(at.u)) {
        return min(half_macro, cap);
    }
    let mm = i32(nbp.d.w);
    let mc = min(vec3<i32>(at.u) / mm, vec3<i32>(nbp.n.xyz) / mm - vec3<i32>(1));
    let occupied = textureLoad(neb_tex, mc, NEB_MACRO_MIP).r > 0.0;
    return min(select(half_macro, nbp.lo.w * vox, occupied), cap);
}

// #endif

fn neb_add(mid: vec3<f32>, ds: f32, st_in: MarchState) -> MarchState {  // nebula_step
    var st = st_in;
    var f: vec4<f32>;
    if (drag_inside(mid)) {  // nebula_volume.sample_dragged
        let q = drag_source(mid);
        f = neb_field(q) * drag_keep(mid, q);
    } else {
        f = neb_field(mid);
    }
    if (any(f != vec4<f32>(0.0))) {
        let a = f.w * ds;
        st.neb += st.transmission * ds * one_minus_exp_over_x(a) * f.xyz;
        st.transmission *= exp(-a);
    }
    return st;
}

// Beyond the gas grid (nebula_volume.march_tail): straight on from x0 along e (the escaped ray's
// last chord) inside the sphere of the box's far face round the eye.
fn neb_tail(x0: vec3<f32>, e: vec3<f32>, st_in: MarchState) -> MarchState {
    var st = st_in;
    let r_hi = nbp.lo.z + f32(nbp.n.z) * nbp.d.z;
    let q = x0 - nbp.eye.xyz;
    let b = dot(q, e);
    let disc = b * b - (dot(q, q) - r_hi * r_hi);
    if (disc <= 0.0) {
        return st;
    }
    let t_out = -b + sqrt(disc);
    var t = max(-b - sqrt(disc), 0.0);
    var k = 0u;
    loop {
        if (t >= t_out || st.transmission < gas.grid2.z || k >= nbp.n.w) {
            break;
        }
        let p = x0 + t * e;
        let ds = min(neb_step(p), t_out - t);
        st = neb_add(p + 0.5 * ds * e, ds, st);
        let t_next = t + ds;
        t = select(t_next, t + max(abs(t), 1.0) * 4.0e-7, t_next <= t);  // always move on
        k += 1u;
    }
    return st;
}

fn neb_finish(c: vec3<f32>) -> vec3<f32> {  // nebula_volume.finish_pixel (backdrop.clear_look)
    let x = c / nbp.fin.y;
    let cl = nbp.fin.w;
    if (cl <= 0.0) {
        return nbp.fin.x * x / nbp.fin.z;
    }
    let o = x - CLEAR_GREY_F * cl * min(x.r, min(x.g, x.b));
    let y = max(dot(o, LUMA709), 0.0);
    var s = 0.0;
    if (y > 0.0) {
        s = pow(max(y, 1.0e-30), CLEAR_POW_F * cl);
    }
    return nbp.fin.x * max(o * s, vec3<f32>(0.0)) / nbp.fin.z;
}
// #endif

// March the chord a -> b front to back (march.march_segment with curved = True).
fn march_chord(a: vec3<f32>, b: vec3<f32>, st_in: MarchState) -> MarchState {
    var st = st_in;
    let seg = b - a;
    let len = length(seg);
    if (len == 0.0) {
        return st;
    }
    let e = seg / len;
    let frac = gas.grid2.y;
    // #if DISC
    // round 8 surface disc: where this chord crosses the disc's plane (steady_disc.plane_crossing)
    var s_disc = -1.0;
    let da = dot(a, dp.normal.xyz);
    let db = dot(b, dp.normal.xyz);
    if (da == 0.0) {
        s_disc = 0.0;
    } else if (da * db < 0.0) {
        s_disc = da / (da - db) * len;
    }
    // #endif
    var s = 0.0;
    loop {
        if (s >= len || st.transmission < gas.grid2.z) {
            break;
        }
        let p = a + s * e;
        var ds = min(frac * cell_size(p), len - s);
        ds = min(ds, frac * cell_size(p + ds * e));
        ds = min(ds, brick_step_limit(p, e));
        // #if NEB
        ds = min(ds, neb_step(p));
        // #endif
        let mid = p + 0.5 * ds * e;
        // #if COLOUR
        let pr = sample_pair(mid);
        let f = pr.f;
        // #else
        let f = sample_fields(mid);
        // #endif
        let alpha = gas.model.x * f.x;
        let r_mid = length(mid);
        // No gas: nothing changes; also avoids 0 x infinity at r_mid = 2 exactly (march.py).
        // #if KERR
        // also no gas where the static lapse sqrt(1 - f) < 0.1 (at and inside the ergosphere
        // its colour formula divides by 0; such light is redshifted 10x and more anyway)
        if (alpha > 0.0 && r_mid > 2.0 && kerr_f(mid) < KERR_F_MAX) {
        // #else
        if (alpha > 0.0 && r_mid > 2.0) {
        // #endif
            let q = p + ds * e;
            let path = proper_length(ds, length(q) - length(p), r_mid)
                * haze_weight(f.x) * near_weight(length(mid - cam.pos.xyz));
            // #if COLOUR
            // march.RHO_MIN_COLOUR: subnormal float32 residues would give 0/0 below
            if (f.x > gas.colour2.z) {
                // Phase 9 (march.RelativisticBlackbody): blackbody at g T_em, optical depth
                // kappa rho path (gamma - gamma beta . n). S dtau is written without dividing
                // by rho (see the grey case): sigma (g T)^4 / pi = g^4 s_scale rho_t4 / rho.
                var gb = pr.v.xyz / f.x;
                let gbl = length(gb);
                if (gbl > gas.colour2.y) {
                    gb *= gas.colour2.y / gbl;  // march.GB_MAX: float32 residue guard
                }
                let rh = mid / r_mid;
                let er = dot(e, rh);
                // #if KERR
                let lapse = kerr_lapse(mid);  // physics.kerr.static_lapse (approximate Doppler)
                // #else
                let lapse = sqrt(1.0 - 2.0 / r_mid);
                // #endif
                let n_light = -normalize(e + (er / lapse - er) * rh);
                let doppler = sqrt(1.0 + dot(gb, gb)) - dot(gb, n_light);
                // camera factor sqrt(1 - 2/r_cam) from the camera itself (it moves per frame)
                // #if KERR
                let g = lapse / sqrt(1.0 - kerr.spin.z) / doppler;  // kerr.spin.z = f at the camera
                // #else
                let g = lapse / sqrt(1.0 - 2.0 / length(cam.pos.xyz)) / doppler;
                // #endif
                let t_em = T_REF_F * sqrt(sqrt(f.y / f.x));
                let g2 = g * g;
                // opacity "thermal" when gas.colour2.x > 0: physics.opacity.
                // thermal_absorption_code in the form of thermal_absorption_constants:
                // alpha = c_es rho sqrt(q (1 + q)), q = q_ff rho T^(-7/2), T in K. Written
                // without a branch or exp/log (a first version with both hung the Iris Plus, AI_LOG).
                let t_m35 = 1.0 / (t_em * t_em * t_em * sqrt(t_em));
                let q = gas.colour2.x * f.x * t_m35;
                let th = select(0.0, 1.0, gas.colour2.x > 0.0);
                let alpha_g = mix(alpha, gas.colour2.w * f.x * sqrt(q * (1.0 + q)), th);
                var dtau = alpha_g * path * doppler;
                // #if LINES
                // the 3D nebula's glow-only material (march.RelativisticBlackbody.source_and_dtau;
                // DECISIONS 2026-11-29): tags above 1 mark it; its share fneb keeps NEB_TAU_KEEP
                // of its optical depth (see-through), gives no continuum (its share is taken
                // off the blackbody) and its lines are scaled by neb_gain (lp.lock5.z; 0 = off)
                var tg = pr.v.w / f.x;
                var neb_line = 1.0;
                var neb_cont = 1.0;
                if (lp.lock5.z > 0.0) {
                    let fneb = clamp(tg - 1.0, 0.0, 1.0);
                    tg = tg - 2.0 * fneb;
                    dtau = dtau * (1.0 - (1.0 - NEB_TAU_KEEP) * fneb);
                    neb_line = 1.0 + (lp.lock5.z - 1.0) * fneb;
                    neb_cont = 1.0 - fneb;  // glow-only: no continuum from its share
                }
                // #endif
                let bol_dtau = g2 * g2 * gas.model.y * (f.y / f.x) * dtau;
                // #if LINES
                // Phase 14 N1 (march.RelativisticBlackbody with LineLook): continuum x the blend
                // factor (physics.opacity.thin_emission_fraction), plus the lines' j over the
                // gas-frame path (physics/emission_lines.py), both through the step's
                // self-absorption (1 - e^-dtau) / dtau
                let s_cont = (1.0 - lp.look.y) + lp.look.y * sqrt(q / (1.0 + q));
                let lfac = one_minus_exp_over_x(dtau);
                let w = st.transmission * s_cont * neb_cont * bol_dtau * lfac;
                var chroma = lut_chroma(g * t_em);
                var lsrc: vec4<f32>;
                if (lp.lock.x > 0.0) {  // round 7 locked recipe, drama tint (drama_tint)
                    let lo = locked_source(f.x, t_em, g, mid, tg);
                    lsrc = lo.src;
                    if (lp.lock4.y > 0.0 && lo.xyz.y > 0.0) {
                        let wt = lp.lock4.y * (1.0 - lo.fade);
                        chroma = (1.0 - wt) * chroma + wt * (chroma.y / lo.xyz.y) * lo.xyz;
                    }
                } else {
                    lsrc = line_source(f.x, t_em, g, mid);
                }
                st.intensity += w * vec4<f32>(chroma, 1.0)
                    + (st.transmission * lp.look.x * neb_line * path * doppler * lfac) * lsrc;
                // #else
                let w = st.transmission * bol_dtau * one_minus_exp_over_x(dtau);
                st.intensity += w * vec4<f32>(lut_chroma(g * t_em), 1.0);
                // #endif
                st.transmission *= exp(-dtau);
            }
            // #else
            {
                let dtau = alpha * path;
                // S (1 - e^-dtau) with S = s_scale rho_t4 / rho and dtau = kappa rho path,
                // written as s_scale rho_t4 kappa path (1 - e^-dtau) / dtau: no division by
                // rho, which in float32 can be a rounding residue at the thin edge of the gas
                // (gave inf pixels).
                let src_dtau = gas.model.y * f.y * gas.model.x * path;
                st.intensity.x += st.transmission * src_dtau * one_minus_exp_over_x(dtau);
                st.transmission *= exp(-dtau);
            }
            // #endif
        }
        // #if NEB
        st = neb_add(mid, ds, st);  // march.march_segment: after this sub-step's gas
        // #endif
        // #if DISC
        if (s <= s_disc && s_disc < s + ds) {  // march.march_segment: after this sub-step's gas
            st = disc_cross(a + s_disc * e, e, st);
        }
        // #endif
        // Always move on: s + ds rounds to s in float32 when ds (a brick-edge step of
        // EXIT_EPS cells) is below half an ulp of s (s in the thousands on wide shots); the ray
        // then marched in place forever and hung the GPU (NVIDIA Xid 109; AI_LOG 2026-11-19).
        let s_next = s + ds;
        s = select(s_next, s + max(abs(s), 1.0) * 4.0e-7, s_next <= s);
        st.steps += 1u;
        if (st.steps >= MAX_MARCH_STEPS) {  // backstop: no ray may run without end
            break;
        }
    }
    return st;
}

struct RayOut {
    intensity: vec4<f32>,
    transmission: f32,
    status: u32,
    steps: u32,
    sky_dir: vec3<f32>,  // direction on the sky seen by an escaped ray (Phase 2 bend)
    // #if NEB
    neb: vec3<f32>,  // MarchState.neb at the end of the ray (with the tail beyond the grid)
    // #endif
};

// #if KERR
// Spinning hole (Phase 11, 11.2): Hamiltonian rays in Cartesian Kerr-Schild coordinates, the
// arriving photon followed backward, fixed RK4 steps. Float32 twin of render/kerr_rays.py
// (ray_polyline, step_size, sky_direction), which mirrors physics/kerr.py (backward_rhs,
// hamiltonian_grad_x, ks_radius, metric_parts); tests: tests/render/test_kerr_gpu.py.
struct KerrCam {
    spin: vec4<f32>,  // a, r_h, f at the camera, -
    c0: vec4<f32>,    // p_mu ~ c0 - (a0 d.x + a1 d.y + a2 d.z) (kerr_rays.camera_map)
    a0: vec4<f32>,
    a1: vec4<f32>,
    a2: vec4<f32>,
};
@group(0) @binding(17) var<uniform> kerr: KerrCam;
const KERR_H_FAR: f32 = 0.02;     // kerr_rays.H_FAR
const KERR_R_NEAR: f32 = 0.5;     // kerr_rays.R_NEAR
const KERR_H_MIN: f32 = 1.0e-4;   // kerr_rays.H_MIN
const KERR_R_SKY: f32 = 1.0e6;    // kerr_rays.R_SKY
const KERR_MAX_STEPS: u32 = 20000u;  // kerr_rays.MAX_STEPS
const KERR_MARGIN: f32 = 1.0e-3;  // physics.kerr.HORIZON_MARGIN
const KERR_F_MAX: f32 = 0.99;  // march.KERR_F_MAX

fn kerr_radius(x: vec3<f32>) -> f32 {  // physics.kerr.ks_radius
    let a2 = kerr.spin.x * kerr.spin.x;
    let b = dot(x, x) - a2;
    return sqrt(0.5 * b + sqrt(0.25 * b * b + a2 * x.z * x.z));
}

fn kerr_f(x: vec3<f32>) -> f32 {  // physics.kerr.metric_parts: f = 2 r^3 / (r^4 + a^2 z^2)
    let r = kerr_radius(x);
    let a = kerr.spin.x;
    return 2.0 * r * r * r / (r * r * r * r + a * a * x.z * x.z);
}

fn kerr_lapse(x: vec3<f32>) -> f32 {  // physics.kerr.static_lapse
    return sqrt(max(1.0 - kerr_f(x), 0.0));
}

struct KerrRhs { dx: vec3<f32>, dp: vec3<f32> };

// physics.kerr.backward_rhs: (-dH/dp, +dH/dx) with p_t = -1. df/dr is written as
// 2 r^2 (3 a^2 z^2 - r^4) / D^2 (equal to hamiltonian_grad_x's form; no cancellation of
// r^6 terms in float32).
fn kerr_rhs(x: vec3<f32>, p: vec3<f32>) -> KerrRhs {
    let a = kerr.spin.x;
    let r = kerr_radius(x);
    let r2 = r * r;
    let z2 = x.z * x.z;
    let dd = r2 * r2 + a * a * z2;
    let f = 2.0 * r2 * r / dd;
    let bb = r2 + a * a;
    let l = vec3<f32>((r * x.x + a * x.y) / bb, (r * x.y - a * x.x) / bb, x.z / r);
    let s = 1.0 + dot(l, p);
    let dr = vec3<f32>(x.x * r2 * r, x.y * r2 * r, x.z * r * bb) / dd;
    var df = (2.0 * r2 * (3.0 * a * a * z2 - r2 * r2) / (dd * dd)) * dr;
    df.z += -4.0 * r2 * r * a * a * x.z / (dd * dd);
    let aa = r * (x.x * p.x + x.y * p.y) + a * (x.y * p.x - x.x * p.y);
    let da = dr * (x.x * p.x + x.y * p.y) + r * vec3<f32>(p.x, p.y, 0.0)
           + a * vec3<f32>(-p.y, p.x, 0.0);
    var dlp = (da * bb - aa * 2.0 * r * dr) / (bb * bb) - (x.z * p.z / r2) * dr;
    dlp.z += p.z / r;
    let grad = -0.5 * s * s * df - f * s * dlp;
    var out: KerrRhs;
    out.dx = -(p - f * s * l);
    out.dp = grad;
    return out;
}

struct KerrState { x: vec3<f32>, p: vec3<f32> };

fn kerr_rk4(x: vec3<f32>, p: vec3<f32>, h: f32) -> KerrState {
    let k1 = kerr_rhs(x, p);
    let k2 = kerr_rhs(x + 0.5 * h * k1.dx, p + 0.5 * h * k1.dp);
    let k3 = kerr_rhs(x + 0.5 * h * k2.dx, p + 0.5 * h * k2.dp);
    let k4 = kerr_rhs(x + h * k3.dx, p + h * k3.dp);
    var out: KerrState;
    out.x = x + h / 6.0 * (k1.dx + 2.0 * k2.dx + 2.0 * k3.dx + k4.dx);
    out.p = p + h / 6.0 * (k1.dp + 2.0 * k2.dp + 2.0 * k3.dp + k4.dp);
    return out;
}

fn kerr_step_size(r: f32) -> f32 {  // kerr_rays.step_size
    return max(KERR_H_FAR * r * min(1.0, (r - kerr.spin.y) / KERR_R_NEAR), KERR_H_MIN);
}

fn kerr_sky(x_in: vec3<f32>, p_in: vec3<f32>) -> vec3<f32> {  // kerr_rays.sky_direction
    var st: KerrState;
    st.x = x_in;
    st.p = p_in;
    for (var k = 0u; k < 200u; k++) {
        let r = kerr_radius(st.x);
        if (r >= KERR_R_SKY) {
            break;
        }
        st = kerr_rk4(st.x, st.p, 0.1 * r);
    }
    return normalize(kerr_rhs(st.x, st.p).dx);
}

// One camera ray around the spinning hole (bent_rays.march_bent_ray with spin): the RK4
// points joined by chords, one march_chord call per step (a second call site inlines a second
// copy of the march; too big for the Iris Plus compiler, AI_LOG 2026-11-19).
fn march_ray(d: vec3<f32>) -> RayOut {
    var st: MarchState;
    st.intensity = vec4<f32>(0.0);
    st.transmission = 1.0;
    st.steps = 0u;
    var res: RayOut;
    res.status = RAY_ORBITING;
    res.sky_dir = vec3<f32>(0.0);
    let r_max = gas.grid.y;
    let pc = kerr.c0 - (kerr.a0 * d.x + kerr.a1 * d.y + kerr.a2 * d.z);
    var x = cam.pos.xyz;
    var p = pc.yzw / (-pc.x);
    // #if NEB
    var last_e = vec3<f32>(0.0);  // direction of the last chord of non-zero length
    // #endif
    for (var n = 0u; n < KERR_MAX_STEPS; n++) {
        let r = kerr_radius(x);
        let nxt = kerr_rk4(x, p, kerr_step_size(r));
        let r1 = kerr_radius(nxt.x);
        var end = nxt.x;
        var done = false;
        if (r1 < kerr.spin.y + KERR_MARGIN) {
            res.status = RAY_CAPTURED;
            done = true;
        } else if (r1 > r_max && r1 > r) {
            end = x + clamp((r_max - r) / (r1 - r), 0.0, 1.0) * (nxt.x - x);
            res.status = RAY_ESCAPED;
            res.sky_dir = kerr_sky(nxt.x, nxt.p);
            done = true;
        }
        if (st.transmission >= gas.grid2.z) {
            st = march_chord(x, end, st);
        }
        // #if NEB
        if (any(end != x)) {
            last_e = normalize(end - x);
        }
        if (done && res.status == RAY_ESCAPED && st.transmission >= gas.grid2.z
            && any(last_e != vec3<f32>(0.0))) {
            st = neb_tail(end, last_e, st);  // bent_rays.march_bent_ray: the nebula beyond
        }
        // #endif
        if (done) {
            break;
        }
        x = nxt.x;
        p = nxt.p;
    }
    res.intensity = st.intensity;
    res.transmission = st.transmission;
    res.steps = st.steps;
    // #if NEB
    res.neb = st.neb;
    // #endif
    return res;
}

// #else
// Continue an outgoing ray from state (u, w) at angle phi to infinity: the escape angle
// phi_inf. Same RK4 steps and Hermite root as trace_ray (schw_ray.wgsl), so a ray gets the
// same sky direction as in the Phase 2 star renderer (tested: test_gpu_march).
fn escape_angle(u_in: f32, w_in: f32, phi_in: f32) -> f32 {
    var u = u_in;
    var w = w_in;
    var phi = phi_in;
    loop {
        if (phi >= PHI_CAP) {
            break;
        }
        let h = ray_step_size(u);
        let k1u = w;
        let k1w = ray_accel(u);
        let k2u = w + 0.5 * h * k1w;
        let k2w = ray_accel(u + 0.5 * h * k1u);
        let k3u = w + 0.5 * h * k2w;
        let k3w = ray_accel(u + 0.5 * h * k2u);
        let k4u = w + h * k3w;
        let k4w = ray_accel(u + h * k3u);
        let u1 = u + h / 6.0 * (k1u + 2.0 * k2u + 2.0 * k3u + k4u);
        let w1 = w + h / 6.0 * (k1w + 2.0 * k2w + 2.0 * k3w + k4w);
        if (u1 < 0.0) {
            return phi + ray_hermite_root(u, w, u1, w1, h) * h;
        }
        u = u1;
        w = w1;
        phi += h;
    }
    return phi;
}

fn ray_point(r: f32, ph: f32, e1: vec3<f32>, e2: vec3<f32>) -> vec3<f32> {
    return r * (cos_acc(ph) * e1 + sin_acc(ph) * e2);
}

// One bent ray from the camera in direction d (bent_rays.march_bent_ray). The geometry keeps
// going after the gas turns opaque so the escape/capture status is always known.
fn march_ray(d: vec3<f32>) -> RayOut {
    let cam_pos = cam.pos.xyz;
    let r_cam = length(cam_pos);
    let e1 = cam_pos / r_cam;
    let cos_psi = -dot(d, e1);
    let perp = d + cos_psi * e1;
    let sin_psi = length(perp);
    var st: MarchState;
    st.intensity = vec4<f32>(0.0);
    st.transmission = 1.0;
    st.steps = 0u;
    var res: RayOut;
    let r_max = gas.grid.y;
    if (sin_psi < RADIAL_EPS) {
        if (cos_psi > 0.0) {
            st = march_chord(cam_pos, 2.0 * e1, st);
            res.status = RAY_CAPTURED;
        } else {
            st = march_chord(cam_pos, max(r_max, r_cam) * e1, st);
            res.status = RAY_ESCAPED;
            res.sky_dir = e1;
            // #if NEB
            if (st.transmission >= gas.grid2.z && r_max > r_cam) {  // a chord of non-zero length
                st = neb_tail(r_max * e1, e1, st);
            }
            // #endif
        }
        res.intensity = st.intensity;
        res.transmission = st.transmission;
        res.steps = st.steps;
        // #if NEB
        res.neb = st.neb;
        // #endif
        return res;
    }
    let e2 = perp / sin_psi;
    let u_out = 1.0 / r_max;
    var u = 1.0 / r_cam;
    var w = ray_initial_slope(u, cos_psi, sin_psi);
    var phi = 0.0;
    var prev = cam_pos;
    res.status = RAY_ORBITING;
    // #if NEB
    var last_e = vec3<f32>(0.0);  // direction of the last chord of non-zero length
    // #endif
    loop {
        if (phi >= PHI_CAP) {
            break;
        }
        let h = ray_step_size(u);
        let k1u = w;
        let k1w = ray_accel(u);
        let k2u = w + 0.5 * h * k1w;
        let k2w = ray_accel(u + 0.5 * h * k1u);
        let k3u = w + 0.5 * h * k2w;
        let k3w = ray_accel(u + 0.5 * h * k2u);
        let k4u = w + h * k3w;
        let k4w = ray_accel(u + h * k3u);
        let u1 = u + h / 6.0 * (k1u + 2.0 * k2u + 2.0 * k3u + k4u);
        let w1 = w + h / 6.0 * (k1w + 2.0 * k2w + 2.0 * k3w + k4w);
        let marching = st.transmission >= gas.grid2.z;
        if (u1 >= U_HORIZON) {
            let t = (U_HORIZON - u) / (u1 - u);
            if (marching) {
                st = march_chord(prev, ray_point(2.0, phi + t * h, e1, e2), st);
            }
            res.status = RAY_CAPTURED;
            break;
        }
        if (u1 < u_out && u1 < u) {
            let t = clamp((u - u_out) / (u - u1), 0.0, 1.0);
            let x_out = ray_point(r_max, phi + t * h, e1, e2);
            if (marching && t > 0.0) {
                st = march_chord(prev, x_out, st);
            }
            res.status = RAY_ESCAPED;
            let phi_inf = escape_angle(u, w, phi);
            res.sky_dir = cos_acc(phi_inf) * e1 + sin_acc(phi_inf) * e2;
            // #if NEB
            var e_out = last_e;
            var x_tail = prev;
            if (t > 0.0) {
                if (any(x_out != prev)) {
                    e_out = normalize(x_out - prev);
                }
                x_tail = x_out;
            }
            if (st.transmission >= gas.grid2.z && any(e_out != vec3<f32>(0.0))) {
                st = neb_tail(x_tail, e_out, st);  // bent_rays.march_bent_ray
            }
            // #endif
            break;
        }
        phi += h;
        u = u1;
        w = w1;
        let next = ray_point(1.0 / u, phi, e1, e2);
        if (marching) {
            st = march_chord(prev, next, st);
        }
        // #if NEB
        if (any(next != prev)) {
            last_e = normalize(next - prev);
        }
        // #endif
        prev = next;
    }
    res.intensity = st.intensity;
    res.transmission = st.transmission;
    res.steps = st.steps;
    // #if NEB
    res.neb = st.neb;
    // #endif
    return res;
}

// #endif
// Output modes (cam.dims.w):
//   OUT_DIAGNOSTIC: (mean I, mean T of escaped sub-rays (0 for captured), captured fraction,
//                   mean sub-steps) (bent_rays.render_reference; tests 6-7)
//   OUT_PICTURE:    (mean gas I, mean of T x star radiance RGB): the stars behind the gas,
//                   dimmed by it. Star sampling as render_stars.wgsl (cam.lens.z = cube scale;
//                   mip level from the spread of the pixel's escaped sub-ray directions).
//   OUT_SKY_DIR:    (sky direction xyz, 1 if escaped else 0) of the last sub-ray (with n_sub = 1:
//                   the pixel-centre ray), to test escape directions against physics.geodesics
const OUT_DIAGNOSTIC: u32 = 0u;
const OUT_PICTURE: u32 = 1u;
const OUT_SKY_DIR: u32 = 2u;
//   OUT_COLOUR:     two vec4 per pixel: mean (X, Y, Z, bolometric) of the gas, then (mean T of
//                   escaped sub-rays, captured fraction, mean sub-steps, 0)
//                   (bent_rays.render_reference_colour; Phase 9 test 13)
//   OUT_COLOUR_PICTURE: two vec4 per pixel: mean (X, Y, Z, bolometric), then (mean of T x
//                   star radiance RGB, 0)
const OUT_COLOUR: u32 = 3u;
const OUT_COLOUR_PICTURE: u32 = 4u;
//   OUT_SKY_DIR_T:  (sky direction xyz, gas transmission T, or -1 if captured) of the last
//                   sub-ray (n_sub = 1: the pixel-centre ray): the node grid of the pinpoint
//                   stars (render/point_stars.py)
const OUT_SKY_DIR_T: u32 = 5u;
const T_REF_F: f32 = 1.0e4;  // march.T_REF
const MAX_SUB: u32 = 16u;  // n_sub <= 4
const TEXEL_ANGLE_FACE0: f32 = 0.000766990;  // as render_stars.wgsl

@group(0) @binding(7) var sky: texture_cube<f32>;
@group(0) @binding(8) var sky_sampler: sampler;
// per-pixel sub-ray count for photon-ring pixels (0: use n_sub); a 1-element buffer = none
@group(0) @binding(16) var<storage, read> sub_map: array<u32>;
const MAX_RING_SUB: u32 = 8u;
// #if LINES
// Phase 14 N1: nebula emission lines (float32 twin of physics/emission_lines.py via
// march.RelativisticBlackbody._line_source; tests/render/test_gpu_lines.py).
struct LineParams {
    look: vec4<f32>,   // gain, continuum_mix, x_h, x_o3
    look2: vec4<f32>,  // x_ns, n_cap [cm^-3], t_fade [K], fade_power
    conv: vec4<f32>,   // n_H [cm^-3] per code density, erg cm^-3 s^-1 -> W m^-3 x code length [m], log10 T0, d log10 T
    grid: vec4<f32>,   // log10 n0, d log10 n, n_T, n_n of the forbidden-line table
    abund: vec4<f32>,  // O, N, S, He per H (by number)
    wave0: vec4<f32>,  // line wavelengths [nm] in emission_lines.LINE_NAMES order
    wave1: vec4<f32>,
    wave2: vec4<f32>,
    vary: vec4<f32>,   // variety, variety_scale [code lengths], n_sat [cm^-3] (0: none), octaves
    wave_o: array<vec4<f32>, 6>,   // march.noise_waves()[0]: direction x factor, phase
    wave_ns: array<vec4<f32>, 6>,  // march.noise_waves()[1]
    look4: vec4<f32>,  // dust A_V (recipe 1), -, -, -
    wave4: vec4<f32>,  // He I 587.56, He II 468.57 nm, -, -
    refl: vec4<f32>,   // march.reflection_chroma() (X, Y, Z with Y = 1), -
    ext_av: array<vec4<f32>, 4>,  // A/A_V of the fifteen lines (EXT_LINE_NAMES order), pad
    wave_ext: array<vec4<f32>, 36>,  // march.noise_waves_ext(): 6 patterns x 6 waves
    // round 7 locked recipe (march.RelativisticBlackbody._locked_source)
    lock: vec4<f32>,   // 1 = recipe 1, o3_base, o3_teal, n0 (smooth_weight quantile)
    lock2: vec4<f32>,  // teal steepness (3 variety), n2_lo, n2_hi, s2_per_n2
    lock3: vec4<f32>,  // he1_ratio, scatter, n_reference [cm^-3], albedo
    lock4: vec4<f32>,  // av_max, drama, [O III] 4959/5007, [N II] 6548/6584
    lock5: vec4<f32>,  // [S II] 6716 share, 1 = N4 tags (LineLook.tags), neb_gain, -
    d65: vec4<f32>,    // march.D65_XYZ (Y = 1), -
};
@group(0) @binding(18) var line_cmf: texture_2d<f32>;    // 471 x 1: (xbar, ybar, zbar, 0), 360-830 nm
@group(0) @binding(19) var line_table: texture_2d<f32>;  // n_n x (6 n_T): log10 eps, line-major
@group(0) @binding(20) var<uniform> lp: LineParams;
const INV_LN10: f32 = 0.434294482;
const INV_4PI: f32 = 0.0795774715;

fn cmf_at(lam: f32) -> vec3<f32> {  // emission_lines.line_xyz (0 outside the table)
    let x = lam - 360.0;
    if (x < 0.0 || x > 470.0) {
        return vec3<f32>(0.0);
    }
    let i = min(u32(x), 469u);
    let f = x - f32(i);
    let a = textureLoad(line_cmf, vec2<i32>(i32(i), 0), 0).xyz;
    let b = textureLoad(line_cmf, vec2<i32>(i32(i) + 1, 0), 0).xyz;
    return a * (1.0 - f) + b * f;
}

fn coll_eps(k: i32, lt_in: f32, ln_in: f32) -> f32 {  // emission_lines.table_lookup
    let nt = i32(lp.grid.z);
    let nn = i32(lp.grid.w);
    let lt = clamp(lt_in, lp.conv.z, lp.conv.z + lp.conv.w * f32(nt - 1));
    let ln = clamp(ln_in, lp.grid.x, lp.grid.x + lp.grid.y * f32(nn - 1));
    let ft = (lt - lp.conv.z) / lp.conv.w;
    let fn_ = (ln - lp.grid.x) / lp.grid.y;
    let i = min(i32(floor(ft)), nt - 2);
    let j = min(i32(floor(fn_)), nn - 2);
    let a = ft - f32(i);
    let b = fn_ - f32(j);
    let row = k * nt + i;
    let v00 = textureLoad(line_table, vec2<i32>(j, row), 0).x;
    let v10 = textureLoad(line_table, vec2<i32>(j, row + 1), 0).x;
    let v01 = textureLoad(line_table, vec2<i32>(j + 1, row), 0).x;
    let v11 = textureLoad(line_table, vec2<i32>(j + 1, row + 1), 0).x;
    let v = v00 * (1.0 - a) * (1.0 - b) + v10 * a * (1.0 - b) + v01 * (1.0 - a) * b + v11 * a * b;
    return exp(v / INV_LN10);
}

// One plane wave of march.tag_noise, sin(2 pi fs (w . p) + w_phase + ph), in turns
fn wave_sin(w: vec4<f32>, pos: vec3<f32>, fs: f32, ph: f32) -> f32 {
    return sin_turns(fs * dot(w.xyz, pos) + (w.w + ph) * 0.159154943);
}

// Observed (X, Y, Z, bolometric) line radiance per code length of gas-frame path, before the
// gain: g^4 sum_l j_l CMF(lambda_l / g) x hot fade (emission_lines.line_emission_code,
// lines_to_xyz). Densities in cm^-3 as the _cgs functions.
fn line_source(rho: f32, t: f32, g: f32, pos: vec3<f32>) -> vec4<f32> {
    var x_o3 = lp.look.w;
    var x_ns = lp.look2.x;
    if (lp.vary.x > 0.0) {  // march.tag_noise: regional variety of the tags
        let n = noise_pair(pos);
        x_o3 = min(x_o3 * exp(lp.vary.x * n.x), 1.0);
        x_ns = min(x_ns * exp(lp.vary.x * n.y), 1.0);
    }
    var nh = rho * lp.conv.x;
    if (lp.vary.z > 0.0) {  // line brightness saturation (emission_lines.line_emission_code)
        nh = min(nh, lp.vary.z);
    }
    let n_p = lp.look.z * nh;
    let n_e = n_p * (1.0 + lp.abund.w);
    let lt4 = log(t * 1.0e-4);
    let ha = 2.82e-26 * exp((-0.942 - 0.031 * lt4) * lt4) * (n_e * n_p);  // Dong & Draine
    let hb = ha / 2.86;
    let hg = 0.468 * hb;
    let lt = log(t) * INV_LN10;
    let ln = log(min(n_e, lp.look2.y)) * INV_LN10;
    let c = n_e * INV_4PI;
    let o3 = c * (x_o3 * lp.abund.x * nh);
    let n2 = c * (x_ns * lp.abund.y * nh);
    let s2 = c * (x_ns * lp.abund.z * nh);
    let j0 = vec4<f32>(ha, hb, hg, coll_eps(0, lt, ln) * o3);
    let j1 = vec4<f32>(coll_eps(1, lt, ln) * o3, coll_eps(2, lt, ln) * n2,
                       coll_eps(3, lt, ln) * n2, coll_eps(4, lt, ln) * s2);
    let j8 = coll_eps(5, lt, ln) * s2;
    let ig = 1.0 / g;
    var xyz = j0.x * cmf_at(lp.wave0.x * ig) + j0.y * cmf_at(lp.wave0.y * ig)
            + j0.z * cmf_at(lp.wave0.z * ig) + j0.w * cmf_at(lp.wave0.w * ig);
    xyz += j1.x * cmf_at(lp.wave1.x * ig) + j1.y * cmf_at(lp.wave1.y * ig)
         + j1.z * cmf_at(lp.wave1.z * ig) + j1.w * cmf_at(lp.wave1.w * ig);
    xyz += j8 * cmf_at(lp.wave2.x * ig);
    let bol = j0.x + j0.y + j0.z + j0.w + j1.x + j1.y + j1.z + j1.w + j8;
    let g2 = g * g;
    let scale = lp.conv.y * g2 * g2 / (1.0 + pow(t / lp.look2.z, lp.look2.w));
    return vec4<f32>(xyz, bol) * scale;
}

// march.tag_noise on noise_waves() (patterns O++, N+), normalised as there
fn noise_pair(pos: vec3<f32>) -> vec2<f32> {
    var n = vec2<f32>(0.0);
    var f = 1.0;
    var amp = 1.0;
    var norm = 0.0;
    for (var o = 0; o < i32(lp.vary.w); o++) {
        let ph = 1.7 * f32(o);
        var s = vec2<f32>(0.0);
        for (var k = 0; k < 6; k++) {
            s += vec2<f32>(wave_sin(lp.wave_o[k], pos, f / lp.vary.y, ph),
                           wave_sin(lp.wave_ns[k], pos, f / lp.vary.y, ph));
        }
        n += amp * s;
        norm += amp * amp;
        f *= 2.37;
        amp *= 0.55;
    }
    return n * (0.577350269 / sqrt(norm));
}

// march.tag_noise on noise_waves_ext()[q]
fn noise_ext(q: i32, pos: vec3<f32>) -> f32 {
    var n = 0.0;
    var f = 1.0;
    var amp = 1.0;
    var norm = 0.0;
    for (var o = 0; o < i32(lp.vary.w); o++) {
        let ph = 1.7 * f32(o);
        var s = 0.0;
        for (var k = 0; k < 6; k++) {
            s += wave_sin(lp.wave_ext[q * 6 + k], pos, f / lp.vary.y, ph);
        }
        n += amp * s;
        norm += amp * amp;
        f *= 2.37;
        amp *= 0.55;
    }
    return n * (0.577350269 / sqrt(norm));
}

struct LockedOut {
    src: vec4<f32>,  // (X, Y, Z, bolometric) per code length, before gain and path
    xyz: vec3<f32>,  // the lines' observed XYZ before dust (the drama tint's colour)
    fade: f32,       // hot fade at T
};

// Round 7 locked recipe: physics.emission_lines.locked_emissivities_si (via
// march.RelativisticBlackbody._locked_source), with dust_av_thin_capped, the albedo return
// (D65) and scattered_light_y (coloured as march.reflection_chroma)
fn locked_source(rho: f32, t: f32, g: f32, pos: vec3<f32>, tag: f32) -> LockedOut {
    var r_o3 = lp.lock.y;
    var r_n2 = 0.5 * (lp.lock2.y + lp.lock2.z);
    var a_v = lp.look4.x;
    if (lp.vary.x > 0.0) {
        let n = noise_pair(pos);
        var w = 1.0 / (1.0 + exp(-lp.lock2.x * (n.x - lp.lock.w)));  // smooth_weight
        if (lp.lock5.y > 0.0) {  // N4: the colour tag carried with the gas (LineLook.tags)
            w = clamp(tag, 0.0, 1.0);
        }
        r_o3 = lp.lock.y + (lp.lock.z - lp.lock.y) * w;
        r_n2 = lp.lock2.y + (lp.lock2.z - lp.lock2.y) / (1.0 + exp(-lp.vary.x * n.y));
        if (a_v > 0.0) {
            a_v = a_v * exp(lp.vary.x * noise_ext(4, pos));
        }
    } else if (lp.lock5.y > 0.0) {  // N4 without the space patterns
        r_o3 = lp.lock.y + (lp.lock.z - lp.lock.y) * clamp(tag, 0.0, 1.0);
    }
    let nh_full = rho * lp.conv.x;
    var nh = nh_full;
    if (lp.vary.z > 0.0) {
        nh = min(nh, lp.vary.z);
    }
    let n_p = lp.look.z * nh;
    let n_e = n_p * (1.0 + lp.abund.w);
    let lt4 = log(t * 1.0e-4);
    let ha = 2.82e-26 * exp((-0.942 - 0.031 * lt4) * lt4) * (n_e * n_p);  // Dong & Draine
    let hb = ha / 2.86;
    let o3 = r_o3 * hb;
    let n2 = r_n2 * ha;
    let s2 = lp.lock2.w * r_n2 * ha;
    let j0 = vec4<f32>(ha, hb, 0.468 * hb, o3);
    let j1 = vec4<f32>(lp.lock4.z * o3, n2, lp.lock4.w * n2, lp.lock5.x * s2);
    let j8 = (1.0 - lp.lock5.x) * s2;
    let jhe = lp.lock3.x * hb;
    let ig = 1.0 / g;
    let c0 = cmf_at(lp.wave0.x * ig);
    let c1 = cmf_at(lp.wave0.y * ig);
    let c2 = cmf_at(lp.wave0.z * ig);
    let c3 = cmf_at(lp.wave0.w * ig);
    let c4 = cmf_at(lp.wave1.x * ig);
    let c5 = cmf_at(lp.wave1.y * ig);
    let c6 = cmf_at(lp.wave1.z * ig);
    let c7 = cmf_at(lp.wave1.w * ig);
    let c8 = cmf_at(lp.wave2.x * ig);
    let che = cmf_at(lp.wave4.x * ig);
    let g2 = g * g;
    let fade = 1.0 / (1.0 + pow(t / lp.look2.z, lp.look2.w));
    let scale = lp.conv.y * g2 * g2 * fade;
    let xyz = scale * (j0.x * c0 + j0.y * c1 + j0.z * c2 + j0.w * c3 + j1.x * c4 + j1.y * c5
                       + j1.z * c6 + j1.w * c7 + j8 * c8 + jhe * che);
    let bol = scale * (j0.x + j0.y + j0.z + j0.w + j1.x + j1.y + j1.z + j1.w + j8 + jhe);
    var out = vec4<f32>(xyz, bol);
    if (a_v > 0.0) {  // the emitter's own dust, capped (dust_av_thin_capped)
        let a = min(a_v, lp.lock4.x) * min(1.0, nh_full / lp.lock3.z);
        let t0 = j0 * pow(vec4<f32>(10.0), -0.4 * a * lp.ext_av[0]);
        let t1 = j1 * pow(vec4<f32>(10.0), -0.4 * a * lp.ext_av[1]);
        let t8 = j8 * pow(10.0, -0.4 * a * lp.ext_av[2].x);
        let the = jhe * pow(10.0, -0.4 * a * lp.ext_av[3].y);
        let xyz_d = scale * (t0.x * c0 + t0.y * c1 + t0.z * c2 + t0.w * c3 + t1.x * c4
                             + t1.y * c5 + t1.z * c6 + t1.w * c7 + t8 * c8 + the * che);
        let bol_d = scale * (t0.x + t0.y + t0.z + t0.w + t1.x + t1.y + t1.z + t1.w + t8 + the);
        let back = lp.lock3.w * (xyz.y - xyz_d.y);
        out = vec4<f32>(xyz_d + back * lp.d65.xyz, bol_d + back);
    }
    if (lp.lock3.y > 0.0 && nh > 0.0) {  // scattered light ~ n (scattered_light_y)
        let y_s = lp.lock3.y * xyz.y * (lp.lock3.z / nh);
        out += vec4<f32>(y_s * lp.refl.xyz, y_s);
    }
    return LockedOut(out, xyz, fade);
}
// #endif


// march.look_fade (look cheats, DECISIONS 2026-11-27; tests/render/test_look_fade.py): weight
// on a gas step's path. gas.model.z = haze_cut (0 = off): thin gas fades out below it;
// gas.model.w = near_fade (0 = off): gas and the surface disc fade out near the camera.
fn haze_weight(rho: f32) -> f32 {
    if (gas.model.z <= 0.0) {
        return 1.0;
    }
    let z = clamp((rho / gas.model.z - 0.1) / 0.9, 0.0, 1.0);
    return z * z * (3.0 - 2.0 * z);
}

fn near_weight(d: f32) -> f32 {
    if (gas.model.w <= 0.0) {
        return 1.0;
    }
    let z = clamp((d - 0.4 * gas.model.w) / (0.6 * gas.model.w), 0.0, 1.0);
    return z * z * (3.0 - 2.0 * z);
}

// #if DISC
// Round 8: the inner disc as a thin emitting slab. Float32 twin of
// march.RelativisticBlackbody.disc_source_and_tau (crossed in march.march_segment), with
// inner_disc.DiscSurface.at, physics.steady_disc.circular_gamma_beta_kerr and
// slab_optical_depth; tests/render/test_gpu_disc_surface.py.
struct DiscParams {
    normal: vec4<f32>,  // unit normal (prograde orbits about it), 1
    tab: vec4<f32>,     // lnr0, dlnr, n, spin
    misc: vec4<f32>,    // steady_disc.SLAB_MAX_PATH, -, -, -
};
@group(0) @binding(21) var disc_table: texture_2d<f32>;  // n x 1: (T [K], tau_perp, 0, 0)
@group(0) @binding(22) var<uniform> dp: DiscParams;

fn disc_at(r: f32) -> vec2<f32> {  // inner_disc.DiscSurface.at
    let n = i32(dp.tab.z);
    let f0 = (log(r) - dp.tab.x) / dp.tab.y - 0.5;
    if (f0 < -0.5 || f0 > f32(n) - 0.5) {
        return vec2<f32>(0.0);
    }
    let f = clamp(f0, 0.0, f32(n - 1));
    let k = min(i32(f), n - 2);
    let w = f - f32(k);
    let lo = textureLoad(disc_table, vec2<i32>(k, 0), 0).xy;
    let hi = textureLoad(disc_table, vec2<i32>(k + 1, 0), 0).xy;
    return lo * (1.0 - w) + hi * w;
}

fn disc_cross(x: vec3<f32>, e: vec3<f32>, st_in: MarchState) -> MarchState {
    var st = st_in;
    let r = length(x);
    if (r <= 2.0) {
        return st;
    }
    let td = disc_at(r);
    if (td.x <= 0.0 || td.y <= 0.0) {
        return st;
    }
    let nrm = dp.normal.xyz;
    let along = normalize(cross(nrm, x / r));
    let a = dp.tab.w;  // steady_disc.circular_gamma_beta_kerr
    let delta = r * r - 2.0 * r + a * a;
    let v = (r * r - 2.0 * a * sqrt(r) + a * a) / (sqrt(delta) * (r * sqrt(r) + a));
    let gb = (v / sqrt(1.0 - v * v)) * along;
    let rh = x / r;  // the redshift as for the gas step (march.RelativisticBlackbody)
    let er = dot(e, rh);
    // #if KERR
    let lapse = kerr_lapse(x);
    // #else
    let lapse = sqrt(1.0 - 2.0 / r);
    // #endif
    let n_light = -normalize(e + (er / lapse - er) * rh);
    let doppler = sqrt(1.0 + dot(gb, gb)) - dot(gb, n_light);
    // #if KERR
    let g = lapse / sqrt(1.0 - kerr.spin.z) / doppler;
    // #else
    let g = lapse / sqrt(1.0 - 2.0 / length(cam.pos.xyz)) / doppler;
    // #endif
    let tau = td.y * doppler / max(abs(dot(e, nrm)), 1.0 / dp.misc.x)
        * near_weight(length(x - cam.pos.xyz));  // march.look_fade near the camera
    let t_obs = g * td.x;
    let q = t_obs / T_REF_F;
    let bol = gas.model.y * (q * q) * (q * q);
    st.intensity += (st.transmission * bol * one_minus_exp(tau)) * vec4<f32>(lut_chroma(t_obs), 1.0);
    st.transmission *= exp(-tau);
    return st;
}
// #endif

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= tile.size.x || gid.y >= tile.size.y) {
        return;
    }
    let pix = tile.origin + gid.xy;
    let idx = gid.y * tile.size.x + gid.x;
    // Photon-ring pixels (render/ring_samples.py: |b - b_crit| within a few pixels) trace
    // m x m sub-rays instead of n x n: the ring is thinner than a pixel and 4 rays drew it as a
    // dotted line (DECISIONS 2026-11-19). One ray loop for both (a second inlined march loop
    // made the shader too big for the Iris Plus compiler: AI_LOG 2026-11-19).
    var m = min(cam.dims.z, 4u);
    if (arrayLength(&sub_map) == cam.dims.x * cam.dims.y) {
        m = max(m, min(sub_map[pix.y * cam.dims.x + pix.x], MAX_RING_SUB));
    }
    let total = f32(m * m);
    var acc = vec4<f32>(0.0);
    var col = vec4<f32>(0.0);
    var dirs: array<vec3<f32>, MAX_SUB>;
    var trans: array<f32, MAX_SUB>;
    var n_esc = 0u;  // escaped sub-rays kept for the sky sample (the first MAX_SUB)
    var n_esc_all = 0u;
    var mean = vec3<f32>(0.0);
    var last = vec4<f32>(0.0);
    // #if NEB
    var neb_sum = vec3<f32>(0.0);
    // #endif
    for (var b = 0u; b < m; b++) {
        for (var a = 0u; a < m; a++) {
            let d = pixel_dir(f32(pix.x) + (f32(a) + 0.5) / f32(m),
                              f32(pix.y) + (f32(b) + 0.5) / f32(m));
            let r = march_ray(d);
            // #if NEB
            neb_sum += r.neb;
            // #endif
            let escaped = r.status == RAY_ESCAPED;
            acc += vec4<f32>(r.intensity.x, select(0.0, r.transmission, escaped),
                             select(1.0, 0.0, escaped), f32(r.steps));
            col += r.intensity;
            if (cam.dims.w == OUT_SKY_DIR_T) {
                last = vec4<f32>(r.sky_dir, select(-1.0, r.transmission, escaped));
            } else {
                last = vec4<f32>(r.sky_dir, select(0.0, 1.0, escaped));
            }
            if (escaped) {
                n_esc_all += 1u;
                if (n_esc < MAX_SUB) {
                    dirs[n_esc] = r.sky_dir;
                    trans[n_esc] = r.transmission;
                    mean += r.sky_dir;
                    n_esc += 1u;
                }
            }
        }
    }
    if (cam.dims.w == OUT_DIAGNOSTIC) {
        out[idx] = acc / total;
        return;
    }
    if (cam.dims.w == OUT_COLOUR) {
        out[2u * idx] = col / total;
        out[2u * idx + 1u] = vec4<f32>(acc.y / total, acc.z / total, acc.w / total, 0.0);
        return;
    }
    if (cam.dims.w == OUT_SKY_DIR || cam.dims.w == OUT_SKY_DIR_T) {
        out[idx] = last;
        return;
    }
    // Milky Way band behind the gas: the kept escaped sub-rays (all of them unless a ring pixel
    // has more than MAX_SUB), level from their spread, scaled to all escaped rays
    var rgb = vec3<f32>(0.0);
    if (n_esc > 0u) {
        let mn = normalize(mean);
        var spread = 0.0;
        for (var k = 0u; k < n_esc; k++) {
            spread = max(spread, acos(clamp(dot(dirs[k], mn), -1.0, 1.0)));
        }
        let face_size = f32(textureDimensions(sky).x);
        let texel_angle = TEXEL_ANGLE_FACE0 * 2048.0 / face_size;
        let footprint = 2.0 * spread / f32(min(m, 4u));
        let lod = log2(max(footprint / texel_angle, 1.0));
        for (var k = 0u; k < n_esc; k++) {
            rgb += trans[k] * textureSampleLevel(sky, sky_sampler, dirs[k], lod).rgb;
        }
        rgb *= f32(n_esc_all) / f32(n_esc);
    }
    if (cam.dims.w == OUT_COLOUR_PICTURE) {
        var sky_rgb = rgb * cam.lens.z / total;
        // #if NEB
        sky_rgb += neb_finish(neb_sum / total);  // the 3D nebula, finished as the painting was
        // #endif
        out[2u * idx] = col / total;
        out[2u * idx + 1u] = vec4<f32>(sky_rgb, 0.0);
        return;
    }
    out[idx] = vec4<f32>(acc.x / total, rgb * cam.lens.z / total);
}
