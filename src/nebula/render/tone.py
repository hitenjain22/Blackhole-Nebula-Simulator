"""From linear sRGB light to display pixels without changing hue (phase-09 9.1 and 9.5).

Pipeline (readable reference; the GPU copy in Phase 9 step 9e mirrors these functions):
    linear sRGB (any brightness, possibly out of gamut)
    -> exposure (a multiplier, 2**stops)
    -> tone curve on luminance only: Y_out = filmic(Y_in), RGB scaled by Y_out / Y_in
       (keeps chromaticity exactly; a per-channel curve would shift hue toward white/cyan)
    -> gamut handling: colours still outside [0, 1] are desaturated toward the grey of the
       same luminance (never clamped per channel), by the smallest amount that brings them in
    -> sRGB transfer function (physics.colour.srgb_encode) -> 8 bits with ordered dithering.

Display mapping, not physics: no physical constants here.

Sources: luminance weights of the sRGB primaries (IEC 61966-2-1; the Y row of the inverse of
physics.colour.XYZ_TO_SRGB, Rec. ITU-R BT.709); filmic curve: K. Narkowicz 2015, "ACES Filmic
Tone Mapping Curve" (fit to the ACES reference rendering transform),
f(x) = x (2.51 x + 0.03) / (x (2.43 x + 0.59) + 0.14), clipped to [0, 1]; ordered dithering:
Bayer 1973 (4 x 4 threshold matrix).
"""

import numpy as np

from nebula.physics.colour import srgb_encode

LUMA = np.array([0.2126, 0.7152, 0.0722])  # Y of linear sRGB (BT.709 / sRGB primaries, D65)
BAYER4 = (
    np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], float) + 0.5
) / 16.0


def luminance(rgb):
    """Relative luminance Y of linear sRGB (..., 3)."""
    return np.asarray(rgb, float) @ LUMA


def filmic(y):
    """Narkowicz 2015 ACES fit on luminance: maps [0, inf) onto [0, 1], monotonic,
    f(0) = 0, slope ~0.21 at 0 and ~1 near mid grey, f -> 1.03 as y -> inf (clipped at 1)."""
    y = np.maximum(np.asarray(y, float), 0.0)
    return np.clip(y * (2.51 * y + 0.03) / (y * (2.43 * y + 0.59) + 0.14), 0.0, 1.0)


def tone_map(rgb):
    """Luminance-only tone curve: RGB * filmic(Y) / Y (chromaticity unchanged; 0 stays 0)."""
    rgb = np.asarray(rgb, float)
    y = luminance(rgb)
    scale = np.divide(filmic(y), y, out=np.zeros_like(y), where=y > 0.0)
    return rgb * scale[..., None]


def to_gamut(rgb):
    """Bring linear sRGB into [0, 1]^3 at constant luminance by desaturating toward grey (Y, Y, Y).

    rgb' = Y + s (rgb - Y) with the largest s in [0, 1] that keeps every channel in [0, 1].
    Requires 0 <= Y <= 1 (true after tone_map); in-gamut colours are returned unchanged (s = 1).
    Luminance is preserved because the weights sum to 1.
    """
    rgb = np.asarray(rgb, float)
    y = np.clip(luminance(rgb), 0.0, 1.0)[..., None]
    d = rgb - y
    with np.errstate(divide="ignore", invalid="ignore"):
        s_hi = np.where(rgb > 1.0, (1.0 - y) / d, 1.0)
        s_lo = np.where(rgb < 0.0, y / -d, 1.0)
    s = np.clip(np.minimum(s_hi, s_lo).min(axis=-1, keepdims=True), 0.0, 1.0)
    return np.clip(y + s * d, 0.0, 1.0)  # the clip only removes round-off


def display_rgb8(rgb_linear, exposure_stops=0.0, dither=True):
    """uint8 image (H, W, 3) from linear sRGB (H, W, 3): exposure, tone curve, gamut, sRGB
    encoding, ordered dithering (removes banding in smooth glows)."""
    lin = to_gamut(tone_map(np.asarray(rgb_linear, float) * 2.0**exposure_stops))
    enc = srgb_encode(lin) * 255.0
    if dither:
        h, w = enc.shape[:2]
        enc = enc + (np.tile(BAYER4, (h // 4 + 1, w // 4 + 1))[:h, :w, None] - 0.5)
    return np.clip(np.floor(enc + 0.5), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- AgX display (round 7)
# Hiten 2026-11-24 (docs/nebula-plan/08-colour-fixes.md, Fix 2; DECISIONS): the luminance-only
# filmic curve keeps colours fully saturated at every brightness (pure line colours read as
# neon) and its toe crushes faint gas. AgX (T. Sobotka's view transform, Blender's default
# since 4.0) gives bright colours a gradual path to white and keeps ~16.5 stops of range.
# CPU only: the whole display step runs in NumPy after the GPU picture (rule 7, approved).
#
# Port of three.js's AgXToneMapping (src/renderers/shaders/ShaderChunk/tonemapping_pars_
# fragment.glsl, MIT licence, (c) three.js authors), itself after Filament and
# https://github.com/EaryChow/AgX. GLSL mat3(a, b, c) takes COLUMNS a, b, c: the arrays below
# are written as in the GLSL and transposed (.T) to act on column vectors.


def rgb_to_xyz_matrix(primaries_xy, white_xy=(0.3127, 0.3290)):
    """Linear RGB -> XYZ matrix of a colour space from its primaries' and white's chromaticities
    (SMPTE RP 177-1993): columns = primaries' XYZ (Y = 1) scaled so that RGB (1, 1, 1) is the
    white with Y = 1."""
    p = np.array([[x / y, 1.0, (1.0 - x - y) / y] for x, y in primaries_xy]).T
    wx, wy = white_xy
    return p * np.linalg.solve(p, np.array([wx / wy, 1.0, (1.0 - wx - wy) / wy]))


SRGB_PRIMARIES = ((0.64, 0.33), (0.30, 0.60), (0.15, 0.06))  # IEC 61966-2-1 / BT.709, D65
REC2020_PRIMARIES = ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046))  # ITU-R BT.2020, D65
# Exact matrices (three.js types them to 4 digits, whose rows miss 1 by 1e-4: greys came out
# tinted by 2e-4; AI_LOG 2026-11-24): grey stays exactly grey.
AGX_SRGB_TO_REC2020 = np.linalg.solve(rgb_to_xyz_matrix(REC2020_PRIMARIES),
                                      rgb_to_xyz_matrix(SRGB_PRIMARIES))  # fmt: skip
AGX_REC2020_TO_SRGB = np.linalg.inv(AGX_SRGB_TO_REC2020)
AGX_INSET = np.array([[0.856627153315983, 0.137318972929847, 0.11189821299995],
                      [0.0951212405381588, 0.761241990602591, 0.0767994186031903],
                      [0.0482516061458583, 0.101439036467562, 0.811302368396859]]).T  # fmt: skip
AGX_OUTSET = np.array([[1.1271005818144368, -0.1413297634984383, -0.14132976349843826],
                       [-0.11060664309660323, 1.157823702216272, -0.11060664309660294],
                       [-0.016493938717834573, -0.016493938717834257, 1.2519364065950405]]
                      ).T  # fmt: skip
AGX_MIN_EV = -12.47393  # log2(2^-10 x 0.18): 10 stops below mid grey
AGX_MAX_EV = 4.026069  # log2(2^6.5 x 0.18): 6.5 stops above mid grey
# Blender's "Punchy" AgX look at punchy = 1 (power 1.35, saturation 1.4 on the sigmoid's
# output, luma weights BT.709); punchy in [0, 1] blends from no look. Default off (Hiten).
PUNCHY_POWER, PUNCHY_SAT = 1.35, 1.4

# Soft gamut compression before AgX (ACES Reference Gamut Compression, J. Pines / ACES 1.3:
# distance of each channel from the largest, compressed with a power curve beyond THRESHOLD;
# https://github.com/jedypod/gamut-compress). Threshold 0.8 = the inner 80% untouched (doc's
# "threshold 0.2"); power 1.2 (ACES default). Limits per channel: the largest distance among
# the nebula palette's lines at rest (H alpha ... He I 587.56; reference/scripts/
# 26_display_agx.py, expected-values §13: [O III] 495.89 in R, H gamma in G, He I 587.56 in B),
# so the most saturated line lands exactly on the sRGB edge and nothing is pinned there.
GAMUT_THRESHOLD = 0.8
GAMUT_POWER = 1.2
GAMUT_LIMITS = np.array([2.068481, 1.127982, 1.050394])


def _compress_distance(d, thr, lim, power):
    """ACES RGC power curve: d unchanged below thr; thr + s x / (1 + x^p)^(1/p) above, with
    x = (d - thr) / s and s chosen so that d = lim maps to 1."""
    s = (lim - thr) / (((1.0 - thr) / (lim - thr)) ** -power - 1.0) ** (1.0 / power)
    x = np.maximum(d - thr, 0.0) / s
    return np.where(d < thr, d, thr + s * x / (1.0 + x**power) ** (1.0 / power))


def soft_gamut_compress(rgb, threshold=GAMUT_THRESHOLD, limits=GAMUT_LIMITS, power=GAMUT_POWER):
    """Pull out-of-gamut linear sRGB (..., 3) toward the gamut without touching the inner
    colours: per channel, distance d = (max - c) / max from the largest channel; d >= threshold
    is compressed (d = limit -> 1, the gamut edge); c' = max - d' max. Pixels with max <= 0
    are returned unchanged. Hue of the largest channel and the largest value are kept."""
    rgb = np.asarray(rgb, float)
    ach = rgb.max(axis=-1, keepdims=True)
    ok = ach > 0.0
    safe = np.where(ok, ach, 1.0)
    d = (safe - rgb) / safe
    dc = _compress_distance(d, threshold, np.asarray(limits, float), power)
    return np.where(ok & (d >= threshold), safe - dc * safe, rgb)  # inner colours exactly kept


def agx_contrast(x):
    """AgX's default sigmoid, a 6th-order polynomial fit on [0, 1] (three.js
    agxDefaultContrastApprox; mean squared error 3.7e-6)."""
    x2 = x * x
    x4 = x2 * x2
    return (15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2
            + 0.1191 * x - 0.00232)  # fmt: skip


def agx_linear(rgb, punchy=0.0):
    """AgX tone mapping of linear sRGB (..., 3) (any brightness), before any gamut step:
    to Rec.2020, inset matrix, log2 encoding over [AGX_MIN_EV, AGX_MAX_EV] (clamped), sigmoid,
    optional Punchy look, outset matrix, power 2.2 back to linear, to linear sRGB (may leave
    [0, 1] slightly for saturated colours; agx() brings it in)."""
    c = np.asarray(rgb, float) @ AGX_SRGB_TO_REC2020.T @ AGX_INSET.T
    c = np.log2(np.maximum(c, 1e-10))
    c = np.clip((c - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV), 0.0, 1.0)
    c = agx_contrast(c)
    if punchy > 0.0:
        luma = c @ LUMA
        c = np.maximum(c, 0.0) ** (1.0 + punchy * (PUNCHY_POWER - 1.0))
        c = luma[..., None] + (1.0 + punchy * (PUNCHY_SAT - 1.0)) * (c - luma[..., None])
    c = c @ AGX_OUTSET.T
    c = np.maximum(c, 0.0) ** 2.2
    return c @ AGX_REC2020_TO_SRGB.T


def agx(rgb, punchy=0.0):
    """agx_linear brought into [0, 1]: luminance above 1 scaled down, then to_gamut
    (desaturation at constant luminance; three.js clamps per channel, which shifts hue)."""
    lin = agx_linear(rgb, punchy)
    y = luminance(lin)
    return to_gamut(np.where((y > 1.0)[..., None], lin / np.maximum(y, 1.0)[..., None], lin))


def display_agx(rgb, punchy=0.0):
    """Round 7 display step for linear sRGB light (already exposed): soft gamut compression,
    then AgX; linear sRGB in [0, 1]."""
    return agx(soft_gamut_compress(rgb), punchy)


# ---------------------------------------------------------------- bloom (round 7, Fix 3)


def bloom(rgb, strength=0.04, levels=5):
    """Threshold-free, energy-conserving bloom on linear light (H, W, 3) (Jimenez 2014's
    down/up-sample chain, as LearnOpenGL "Physically Based Bloom"): ``levels`` blurred copies
    at 2, 4, ... 2^levels times a base scale (height / 360 px, so the glow is the same fraction
    of the frame at any resolution), each a block average, a Gaussian blur of 1 coarse pixel
    and a bilinear upsample; their mean is renormalised per channel to the input's total light,
    and out = (1 - strength) rgb + strength blur. Look (labelled; DECISIONS 2026-11-24)."""
    from scipy.ndimage import gaussian_filter, zoom

    rgb = np.asarray(rgb, float)
    h, w = rgb.shape[:2]
    if strength <= 0.0:
        return rgb
    base = max(1, int(round(h / 360)))
    acc = np.zeros_like(rgb)
    for lvl in range(1, levels + 1):
        f = base * 2**lvl
        hh, ww = -(-h // f), -(-w // f)
        pad = np.pad(rgb, ((0, hh * f - h), (0, ww * f - w), (0, 0)), mode="edge")
        small = pad.reshape(hh, f, ww, f, 3).mean(axis=(1, 3))
        small = gaussian_filter(small, sigma=(1.0, 1.0, 0.0), mode="reflect")
        big = zoom(small, (f, f, 1), order=1, mode="nearest", grid_mode=True)[:h, :w]
        acc += big
    tot_in = rgb.sum(axis=(0, 1))
    tot_bl = acc.sum(axis=(0, 1))
    scale = np.divide(tot_in, tot_bl, out=np.zeros(3), where=tot_bl > 0.0)
    return (1.0 - strength) * rgb + strength * acc * scale


# ---------------------------------------------------------------- blue grade (colour arc)


def blue_grade(rgb, amount: float, target_rgb):
    """Move linear sRGB (..., 3) toward the colour target_rgb (linear sRGB with luminance 1) at
    each pixel's own luminance: (1 - a) rgb + a Y target. a = 0 leaves rgb unchanged; a = 1
    gives every pixel the target's colour; luminance is kept exactly (labelled look, Hiten
    2026-11-24: the end of the video "basically fully blue because it's very heated")."""
    rgb = np.asarray(rgb, float)
    if amount <= 0.0:
        return rgb
    return (1.0 - amount) * rgb + amount * luminance(rgb)[..., None] * np.asarray(target_rgb, float)
