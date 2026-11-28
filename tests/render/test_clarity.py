"""The clarity grade for show-off stills (render/clarity.py; Hiten 2026-11-27)."""

import numpy as np

from nebula.render.clarity import clarity, linear_to_srgb, srgb_to_linear
from tests.helpers import check


def _scene(n=96, seed=0):
    """A colourful linear picture: smooth pink and blue blobs on black, plus a few stars."""
    y, x = np.mgrid[0:n, 0:n] / n
    pink = np.exp(-((x - 0.3) ** 2 + (y - 0.4) ** 2) / 0.02)[..., None] * [0.8, 0.2, 0.5]
    blue = np.exp(-((x - 0.7) ** 2 + (y - 0.6) ** 2) / 0.03)[..., None] * [0.2, 0.4, 0.9]
    img = pink + blue
    rng = np.random.default_rng(seed)
    img[rng.integers(0, n, 20), rng.integers(0, n, 20)] = 1.0
    return np.clip(img, 0, 1)


def _to8(lin):
    return np.round(linear_to_srgb(lin) * 255).astype(np.uint8)


def test_srgb_round_trip():
    c = np.linspace(0, 1, 101)
    check("sRGB round trip", 0.0, float(np.abs(srgb_to_linear(linear_to_srgb(c)) - c).max()),
          atol=1e-12)  # fmt: skip


def test_off_is_identity():
    img = _to8(_scene())
    check("clarity off: picture unchanged", 0, int(np.abs(clarity(img, 0.0, 0.0).astype(int)
                                                         - img).max()))  # fmt: skip


def test_removes_a_grey_veil_and_keeps_colour():
    """A flat grey veil over the scene: full-strength dehaze brings back the scene's colour
    (saturation does not drop, and the veil is mostly removed)."""
    clean = _scene()
    veil = 0.15
    hazy = clean * (1 - veil) + veil  # haze model I = J (1 - A) + A
    out = srgb_to_linear(clarity(_to8(hazy), 1.0, 0.0, radius_frac=0.05) / 255.0)

    def sat(c):
        return (c.max(-1) - c.min(-1)) / np.maximum(c.max(-1), 1e-6)

    lit = clean.max(-1) > 0.2
    check("dehaze: saturation not lower than the hazy picture (lit pixels)", True,
          bool(np.median(sat(out)[lit]) >= np.median(sat(_to8_lin(hazy))[lit])))  # fmt: skip
    dark = clean.max(-1) < 0.01
    check("dehaze: black sky back below a third of the veil", True,
          bool(np.median(out[dark]) < veil / 3))  # fmt: skip


def _to8_lin(lin):
    return srgb_to_linear(_to8(lin) / 255.0)


def test_contrast_keeps_hue():
    """Local contrast scales RGB by one factor per pixel: chromaticity (r/sum, g/sum) stays."""
    img = _to8(_scene())
    out = clarity(img, 0.0, 0.5).astype(float)
    a, b = srgb_to_linear(img / 255.0), srgb_to_linear(out / 255.0)
    keep = (a.sum(-1) > 0.1) & (b.max(-1) < 0.99)
    ca, cb = a[keep] / a[keep].sum(-1)[:, None], b[keep] / b[keep].sum(-1)[:, None]
    check("contrast: chromaticity kept (max diff, 8-bit rounding)", 0.0,
          float(np.abs(ca - cb).max()), atol=0.02)  # fmt: skip
