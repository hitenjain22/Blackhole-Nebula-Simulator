"""Clarity: a finishing grade for stills meant to be shown off (Hiten 2026-11-27, frame 2376 in
4K: "keep how it looks, but there is some white haziness ... bring the clarity up a little so
that it looks crystal clear", without losing colour). A labelled look cheat applied to the
finished 8-bit picture; not physics, and the video is not graded with it.

Two steps, both in linear light:
1. Dehaze (dark-channel prior; He, Sun & Tang 2009, CVPR, "Single image haze removal using dark
   channel prior"): haze is a smooth, colourless veil added on top. Its local level is the
   blurred minimum over the RGB channels (a coloured pixel has one dark channel; a veiled pixel
   has all three lifted), and a fraction ``strength`` of it is taken off all three channels
   equally. Removing a grey amount keeps each pixel's hue and makes it more saturated, never
   less: the opposite of the haze cuts Hiten turned down.
2. Local contrast on luminance only (large-radius unsharp mask in log luminance; RGB scaled by
   the luminance ratio, so colours keep their chromaticity), lifting the detail the veil
   flattened.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, minimum_filter

LUMA = np.array([0.2126, 0.7152, 0.0722])  # Rec. 709 / sRGB luminance weights


def srgb_to_linear(c):
    """Inverse sRGB transfer (IEC 61966-2-1): encoded [0, 1] -> linear [0, 1]."""
    c = np.asarray(c, dtype=float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    """sRGB transfer (IEC 61966-2-1): linear [0, 1] -> encoded [0, 1]."""
    c = np.clip(np.asarray(c, dtype=float), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def haze_veil(lin: np.ndarray, radius: float) -> np.ndarray:
    """Local veil level (H, W) of a linear picture (H, W, 3): the dark channel (min over RGB,
    then a min over a square ~radius/2 wide), blurred with a Gaussian of sigma = radius px."""
    dark = minimum_filter(lin.min(axis=-1), size=max(1, int(radius // 2)))
    return gaussian_filter(dark, sigma=radius)


def clarity(img8, strength: float = 0.5, contrast: float = 0.3, radius_frac: float = 0.02):
    """Graded uint8 picture (H, W, 3) from a uint8 picture (H, W, 3).

    strength: fraction of the estimated grey veil removed (0 = none); contrast: local contrast
    gain on luminance (0 = none); radius_frac: the veil and contrast scale as a fraction of the
    picture height, so a 4K and a 480-px frame get the same look."""
    lin = srgb_to_linear(np.asarray(img8, dtype=float)[..., :3] / 255.0)
    radius = max(1.0, radius_frac * lin.shape[0])
    if strength > 0:
        veil = strength * haze_veil(lin, radius)[..., None]
        # haze model I = J (1 - A) + A: dividing by (1 - A) keeps full white white
        lin = np.clip((lin - veil) / (1.0 - veil), 0.0, None)
    if contrast > 0:
        y = lin @ LUMA
        ly = np.log(y + 1e-4)
        ly2 = ly + contrast * (ly - gaussian_filter(ly, sigma=3 * radius))
        lin = lin * np.clip((np.exp(ly2) - 1e-4) / (y + 1e-4), 0.0, None)[..., None]
    return np.round(linear_to_srgb(lin) * 255.0).astype(np.uint8)
